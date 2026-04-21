import os
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
import rasterio
import geopandas as gpd
from shapely.geometry import Point, shape
import torch
from models.common import DetectMultiBackend
from utils.general import (non_max_suppression, scale_boxes, xyxy2xywh)
from utils.augmentations import letterbox
from rasterio.mask import mask
from shapely.geometry import mapping
import fiona
import queue
import threading
from torchvision.transforms import Compose
import torch.nn.functional as F
import cv2
from PIL import Image as I
import piexif
import math
from PIL.ExifTags import TAGS
from depth_anything.dpt import DepthAnything
from depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet
from scipy.spatial import distance
from sklearn.cluster import KMeans
from scipy.ndimage import gaussian_filter1d
from scipy import signal
import time
import pandas as pd
import shutil
from scipy.optimize import linear_sum_assignment
# 全局变量用于缓存深度估计模型
_depth_model = None
_depth_transform = None
_depth_device = None

def detect_vertices_with_curvature(contour, sigma=2.0, threshold=0.1):
    """
    使用曲率分析检测轮廓顶点
    :param contour: 输入轮廓
    :param sigma: 高斯平滑参数
    :param threshold: 曲率阈值，用于检测角点
    :return: 检测到的顶点列表
    """
    # 将轮廓转换为点序列
    points = contour.reshape(-1, 2)
    
    # 计算弧长参数
    dx = np.gradient(points[:, 0])
    dy = np.gradient(points[:, 1])
    ds = np.sqrt(dx**2 + dy**2)
    
    # 计算切线角度
    theta = np.arctan2(dy, dx)
    
    # 使用高斯滤波平滑角度变化
    theta_smooth = gaussian_filter1d(theta, sigma=sigma)
    
    # 计算曲率 (角度变化率)
    dtheta = np.gradient(theta_smooth)
    curvature = dtheta / ds
    
    # 归一化曲率
    curvature = (curvature - np.min(curvature)) / (np.max(curvature) - np.min(curvature))
    
    # 找到曲率极值点 (角点候选)
    peak_indices = signal.find_peaks(curvature, height=threshold, distance=10)[0]
    
    # 提取角点坐标
    vertices = [tuple(points[i]) for i in peak_indices]
    
    return vertices, curvature

def refine_vertices_with_cornerness(contour, vertices, window_size=5):
    """
    使用角点响应函数细化顶点位置
    :param contour: 输入轮廓
    :param vertices: 初步检测到的顶点
    :param window_size: 搜索窗口大小
    :return: 细化后的顶点列表
    """
    points = contour.reshape(-1, 2)
    refined_vertices = []
    
    for vertex in vertices:
        # 找到最接近的轮廓点索引
        dists = np.linalg.norm(points - vertex, axis=1)
        idx = np.argmin(dists)
        
        # 在附近窗口内寻找最强角点
        start_idx = max(0, idx - window_size)
        end_idx = min(len(points), idx + window_size + 1)
        
        # 计算角点响应 (使用Harris角点检测原理)
        best_score = -1
        best_point = vertex
        
        for i in range(start_idx, end_idx):
            # 获取局部窗口
            window_start = max(0, i - window_size)
            window_end = min(len(points), i + window_size + 1)
            window_points = points[window_start:window_end]
            
            if len(window_points) < 3:
                continue
                
            # 计算局部梯度
            dx = np.gradient(window_points[:, 0])
            dy = np.gradient(window_points[:, 1])
            
            # 计算结构张量
            Ixx = np.mean(dx * dx)
            Ixy = np.mean(dx * dy)
            Iyy = np.mean(dy * dy)
            
            # 计算角点响应 (Harris响应函数)
            det = Ixx * Iyy - Ixy * Ixy
            trace = Ixx + Iyy
            k = 0.04  # Harris常数
            response = det - k * trace * trace
            
            if response > best_score:
                best_score = response
                best_point = tuple(points[i])
        
        refined_vertices.append(best_point)
    
    return refined_vertices

def filter_vertices_by_distance(vertices, min_distance=10):
    """
    过滤距离过近的顶点
    :param vertices: 顶点列表
    :param min_distance: 最小距离阈值
    :return: 过滤后的顶点列表
    """
    if not vertices:
        return []
    
    filtered_vertices = [vertices[0]]
    
    for i in range(1, len(vertices)):
        # 计算与上一个保留顶点的距离
        last_vertex = filtered_vertices[-1]
        current_vertex = vertices[i]
        dist = np.linalg.norm(np.array(last_vertex) - np.array(current_vertex))
        
        if dist >= min_distance:
            filtered_vertices.append(current_vertex)
    
    return filtered_vertices

def detect_contour_vertices(contour):
    """
    检测轮廓顶点的主函数
    :param contour: 输入轮廓
    :return: 检测到的顶点列表
    """
    # 第一步: 使用曲率分析检测顶点
    vertices, curvature = detect_vertices_with_curvature(contour, sigma=2.0, threshold=0.1)
    
    # 第二步: 使用角点响应细化顶点位置
    vertices = refine_vertices_with_cornerness(contour, vertices, window_size=5)
    
    # 第三步: 过滤距离过近的顶点
    vertices = filter_vertices_by_distance(vertices, min_distance=10)
    
    return vertices

def calculate_edge_widths(image_path):
    """
    计算轮廓图中每个边的宽度
    :param image_path: 输入图像路径
    :return: 各边的宽度列表
    """
    # 读取图像
    gray = cv2.imread(image_path,cv2.IMREAD_GRAYSCALE)
    if gray is None:
        print("No Image")
        return None
    
    # 转换为灰度图并二值化
    #gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
    
    # 查找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("No Contours")
        return None
    
    # 选择最大轮廓
    contour = max(contours, key=cv2.contourArea)
    
    # 使用改进的顶点检测方法
    vertices = detect_contour_vertices(contour)
    
    # 如果顶点数量不足，使用多边形近似作为备选
    if len(vertices) < 3:
        epsilon = 0.01 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertices = [tuple(point[0]) for point in approx]
    
    # 计算轮廓中心
    M = cv2.moments(contour)
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    center = (cx, cy)
    
    # 按角度对顶点排序
    def angle_from_center(point):
        return math.atan2(point[1] - cy, point[0] - cx)
    
    #vertices = [tuple(point[0]) for point in approx]
    vertices.sort(key=angle_from_center)
    
    # 创建边的列表
    edges = []
    n = len(vertices)
    for i in range(n):
        edges.append((vertices[i], vertices[(i+1) % n]))
    
    # 计算每条边的宽度
    edge_widths = []
    
    for i, edge in enumerate(edges):
        # 获取边的两个端点
        p1, p2 = edge
        
        # 计算边的方向向量
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        edge_length = math.sqrt(dx**2 + dy**2)
        
        # 计算边的法线方向（垂直方向）
        if edge_length > 0:
            nx = -dy / edge_length
            ny = dx / edge_length
        else:
            nx, ny = 0, 0
        
        # 沿着边采样多个点
        num_samples = 10
        sample_points = []
        for j in range(num_samples):
            t = j / (num_samples - 1) if num_samples > 1 else 0.5
            x = p1[0] + t * dx
            y = p1[1] + t * dy
            sample_points.append((x, y))
        
        # 对于每个采样点，计算法线方向上的宽度
        widths_at_samples = []
        
        for point in sample_points:
            # 沿着法线正方向寻找与轮廓的交点
            pos_point = np.array(point)
            step = 1
            pos_intersection = None
            
            for _ in range(100):  # 限制搜索距离
                pos_point = pos_point + step * np.array([nx, ny])
                x, y = int(pos_point[0]), int(pos_point[1])
                
                if 0 <= x < binary.shape[1] and 0 <= y < binary.shape[0]:
                    if binary[y, x] == 0:  # 找到背景点
                        pos_intersection = pos_point.copy()
                        break
                else:
                    break
            
            # 沿着法线负方向寻找与轮廓的交点
            neg_point = np.array(point)
            neg_intersection = None
            
            for _ in range(100):  # 限制搜索距离
                neg_point = neg_point - step * np.array([nx, ny])
                x, y = int(neg_point[0]), int(neg_point[1])
                
                if 0 <= x < binary.shape[1] and 0 <= y < binary.shape[0]:
                    if binary[y, x] == 0:  # 找到背景点
                        neg_intersection = neg_point.copy()
                        break
                else:
                    break
            
            # 计算两点之间的距离作为该点的宽度
            if pos_intersection is not None and neg_intersection is not None:
                width = distance.euclidean(pos_intersection, neg_intersection)
                widths_at_samples.append(width)
        
        # 计算边的平均宽度
        if widths_at_samples:
            avg_width = np.mean(widths_at_samples)
            edge_widths.append(avg_width)
        else:
            edge_widths.append(0)
    
    return edge_widths, edges, vertices, binary

def initialize_depth_model(encoder='vitl', device='cuda'):
    """初始化深度估计模型（只执行一次）"""
    global _depth_model, _depth_transform, _depth_device
    
    if _depth_model is not None and _depth_device == device:
        return _depth_model, _depth_transform
    
    model_configs = {
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
    }
    
    _depth_device = 'cuda' if torch.cuda.is_available() and device == "cuda" else 'cpu'
    
    _depth_model = DepthAnything(model_configs[encoder])
    _depth_model.load_state_dict(torch.load(f'checkpoints/depth_anything_{encoder}14.pth', 
                                          map_location=_depth_device))
    _depth_model = _depth_model.to(_depth_device)
    _depth_model.eval()
    
    _depth_transform = Compose([
        Resize(
            width=518,
            height=518,
            resize_target=False,
            keep_aspect_ratio=True,
            ensure_multiple_of=14,
            resize_method='lower_bound',
            image_interpolation_method=cv2.INTER_CUBIC,
        ),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ])
    
    return _depth_model, _depth_transform

def batch_depth_detection(image_paths, output_paths, encoder='vitl', device='cuda'):
    """批量处理深度估计"""
    model, transform = initialize_depth_model(encoder, device)
    
    # 批量读取和处理图像
    batch_images = []
    original_shapes = []
    
    for img_path in image_paths:
        raw_image = cv2.imread(img_path)
        if raw_image is None:
            print(f"无法读取图像: {img_path}")
            batch_images.append(None)
            original_shapes.append(None)
            continue
            
        image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB) / 255.0
        h, w = image.shape[:2]
        original_shapes.append((h, w))
        
        image = transform({'image': image})['image']
        batch_images.append(image)
    
    # 过滤掉无法读取的图像
    valid_indices = [i for i, img in enumerate(batch_images) if img is not None]
    valid_images = [batch_images[i] for i in valid_indices]
    
    if not valid_images:
        return
    
    # 逐个处理图像，而不是批量堆叠
    for i, idx in enumerate(valid_indices):
        image_tensor = torch.from_numpy(valid_images[i]).unsqueeze(0).to(_depth_device)
        
        with torch.no_grad():
            depth = model(image_tensor)
        
        h, w = original_shapes[idx]
        
        # 修复插值维度问题
        if len(depth.shape) == 4:
            depth = depth.squeeze(0)  # 移除批次维度
        
        # 确保深度图的维度正确
        if len(depth.shape) == 3:
            depth = depth.unsqueeze(0)  # 添加通道维度
            
        # 使用正确的插值方法
        depth = F.interpolate(depth, size=(h, w), mode='bilinear', align_corners=False)
        depth = depth.squeeze()  # 移除通道维度
        
        depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
        
        depth = depth.cpu().numpy().astype(np.uint8)
        cv2.imwrite(output_paths[idx], depth)

def process_crops_batch(crop_paths, temp_dir, resolution_h):
    """批量处理裁剪图像，返回 (max_width, angle) 列表"""
    depth_paths = [os.path.join(temp_dir, f"depth_{i}.png") for i in range(len(crop_paths))]
    batch_depth_detection(crop_paths, depth_paths)
    results = []  # 每个元素为 (max_width, angle)
    for i, depth_path in enumerate(depth_paths):
        try:
            edge_widths, edges, vertices, binary = calculate_edge_widths(depth_path)
            if edge_widths is not None and len(edge_widths) > 0:
                max_idx = np.argmax(edge_widths)
                max_edge_width = edge_widths[max_idx]
                # 获取对应的边缘线段，计算法线方向（叶片长度方向）的角度
                if edges is not None and len(edges) > max_idx:
                    edge = edges[max_idx]  # 假设 edge 为 ((x1,y1),(x2,y2))
                    x1, y1 = edge[0]
                    x2, y2 = edge[1]
                    dx = x2 - x1
                    dy = y2 - y1
                    angle_edge = math.atan2(dy, dx)          # 线段方向（弧度）
                    angle_normal = angle_edge + math.pi/2    # 法线方向（长度方向）
                else:
                    angle_normal = None
            else:
                max_edge_width = 100
                angle_normal = None
        except Exception as e:
            print(f"Error processing {depth_path}: {e}")
            max_edge_width = 100
            angle_normal = None

        max_width = max_edge_width * resolution_h   # 实际宽度（米）
        results.append((max_width, angle_normal))

        # 删除临时文件
        os.remove(crop_paths[i])
        os.remove(depth_path)

    return results


def get_tif_value(tif_path, longitude, latitude):
    """安全地获取TIFF文件在指定坐标的值，处理边界情况"""
    try:
        with rasterio.open(tif_path) as dataset:
            # 检查坐标是否在TIFF文件的边界内
            bounds = dataset.bounds
            if not (bounds.left <= longitude <= bounds.right and 
                    bounds.bottom <= latitude <= bounds.top):
                print(f"坐标 ({longitude}, {latitude}) 超出TIFF文件边界")
                return 0  # 返回默认值
            
            # 将地理坐标转换为像素坐标
            py, px = dataset.index(longitude, latitude)
            
            # 检查像素坐标是否在有效范围内
            if 0 <= py < dataset.height and 0 <= px < dataset.width:
                # 读取该像素的值
                window = rasterio.windows.Window(px, py, 1, 1)
                value = dataset.read(1, window=window)
                return value[0, 0] if value.size > 0 else 0
            else:
                print(f"像素坐标 ({px}, {py}) 超出TIFF文件尺寸")
                return 0
                
    except Exception as e:
        print(f"读取TIFF文件时出错: {e}")
        return 0

def safe_eval(formula, variables):
    """安全地计算公式，只允许数学表达式"""
    # 只允许字母、数字、数学运算符和基本函数
    allowed_chars = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-*/.()[]{} \t\n\r')
    if not all(c in allowed_chars for c in formula):
        raise ValueError("公式包含非法字符")
    
    # 只允许特定的数学函数
    allowed_names = {
        'abs': abs, 'min': min, 'max': max, 'pow': pow, 'round': round,
        'sqrt': math.sqrt, 'exp': math.exp, 'log': math.log, 'log10': math.log10,
        'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
        'asin': math.asin, 'acos': math.acos, 'atan': math.atan,
        'pi': math.pi, 'e': math.e
    }
    
    # 添加变量
    allowed_names.update(variables)
    
    # 编译并执行
    try:
        code = compile(formula, '<string>', 'eval')
        for name in code.co_names:
            if name not in allowed_names:
                raise ValueError(f"使用了不允许的函数或变量: {name}")
        return eval(code, {"__builtins__": {}}, allowed_names)
    except Exception as e:
        raise ValueError(f"公式计算错误: {str(e)}")

def save_image_stats_shp(image_stats_df, out_dir):
    """保存图片统计信息为shp文件"""
    if image_stats_df.empty:
        return
    
    try:
        # 创建几何点
        geometry = [Point(lon, lat) for lon, lat in zip(image_stats_df['longitude'], image_stats_df['latitude'])]
        
        # 创建GeoDataFrame
        gdf = gpd.GeoDataFrame(image_stats_df, geometry=geometry, crs="EPSG:4326")
        
        # 保存为shp文件
        shp_path = os.path.join(out_dir, 'image_statistics.shp')
        gdf.to_file(shp_path, encoding='utf-8')
        
        print(f"图片点位统计已保存到: {shp_path}")
        
    except Exception as e:
        print(f"保存shp文件时出错: {e}")
        # 如果geopandas不可用，保存为CSV格式
        csv_path = os.path.join(out_dir, 'image_statistics.csv')
        image_stats_df.to_csv(csv_path, index=False, encoding='utf-8')
        print(f"图片点位统计已保存为CSV格式: {csv_path}")

# Main processing function detect_pipeapple_num
def detect_pipeapple_abnormal(im_path, out_dir,height=15, formula="L*W", formula_2="L*W",device_type="cuda", progress_queue=None, total_tiles=None):
    weights = r"checkpoints/best_boluo_grass_D.pt"
    weights_F = r"checkpoints/best_boluo_grass_F.pt"
    tif_path = r"yinni_dem.tif"
    device = torch.device(device_type if torch.cuda.is_available() and device_type == "cuda" else "cpu")
    model = DetectMultiBackend(weights, device=device)
    model_F = DetectMultiBackend(weights_F, device=device)
    stride, _ = model.stride, model.names
    if not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # 初始化总的检测结果DataFrame
    if not hasattr(detect_pipeapple_abnormal, 'all_detections_df'):
        detect_pipeapple_abnormal.all_detections_df = pd.DataFrame(columns=['image_name', 'type', 'L_value', 'W_value', 'weight'])
    
    # 初始化图片点位统计DataFrame
    if not hasattr(detect_pipeapple_abnormal, 'image_stats_df'):
        detect_pipeapple_abnormal.image_stats_df = pd.DataFrame(columns=[
            'image_name', 'longitude', 'latitude', 'D_mean_L', 'D_mean_W', 
            'E_mean_L', 'E_mean_W', 'D_mean_weight', 'E_mean_weight'
        ])
    
    # 当前图片的检测结果列表
    current_detections = []
    
    # 读取EXIF信息
    try:
        img = I.open(im_path)
        exif_dict = piexif.load(img.info['exif'])
        longitude = exif_dict['GPS'][piexif.GPSIFD.GPSLongitude]
        latitude = exif_dict['GPS'][piexif.GPSIFD.GPSLatitude]
        fly_height = exif_dict['GPS'][piexif.GPSIFD.GPSAltitude]
        if isinstance(fly_height, tuple):
            # 如果是度分秒格式：[(分子, 分母), (分子, 分母), (分子, 分母)]
            if len(fly_height) == 3:
                fly_height = float(fly_height[0][0]) / float(fly_height[0][1])
            else:
                # 如果是单个分数格式
                fly_height = float(fly_height[0]) / float(fly_height[1])
        else:
            # 如果已经是数值，直接转换
            fly_height = float(fly_height)
        # 解析经纬度
        longitude = int(longitude[0][0]) + int(longitude[1][0])/60 + int(longitude[2][0])/36000000
        latitude = -int(latitude[0][0]) - int(latitude[1][0])/60 - int(latitude[2][0])/36000000
        
        # 检查经纬度是否有效
        if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
            print(f"无效的经纬度坐标: ({longitude}, {latitude})")
            # 使用默认值
            resolution_w = 0.0000001
            resolution_h = 0.0000001
            longitude = None
            latitude = None
        else:
            exif_data = img._getexif()
            zoom_value = 1
            if exif_data is not None:
                for tag_id, value in exif_data.items():
                    tag_name = TAGS.get(tag_id, tag_id)
                    if tag_name == 'DigitalZoomRatio':
                        zoom_value = float(value)
            
            f = exif_dict["Exif"][piexif.ExifIFD.FocalLength]
            f = float(f[0]) / float(f[1]) / zoom_value
            
            # 使用安全的TIFF读取函数
            altitude = height
            # 传感器尺寸（单位：mm）——根据相机型号硬编码，可后续优化
            sensor_width_mm = 6.4   # 传感器宽度
            sensor_height_mm = 4.8   # 传感器高度
            ground_width_m = (sensor_width_mm / 1000.0) * altitude / (f / 1000.0)   # 注意单位统一为米
            ground_height_m = (sensor_height_mm / 1000.0) * altitude / (f / 1000.0)
            resolution_w = ground_width_m / 4000
            resolution_h = ground_height_m / 3000

    except Exception as e:
        print(f"Error reading EXIF data: {e}")
        # 使用默认值
        resolution_w = 0.0000001
        resolution_h = 0.0000001
        longitude = None
        latitude = None

    # 预处理图像
    img0 = cv2.imread(im_path)
    if img0 is None:
        print(f"无法读取图像: {im_path}")
        return
        
    size = img0.shape
    img0_height, img0_weight = size[0], size[1]
    
    # 使用更高效的图像预处理
    img = letterbox(img0, 2080, stride=stride, auto=True)[0]  # 使用较小尺寸
    img = img / 255.
    img = img[:, :, ::-1].transpose((2, 0, 1))
    img = np.expand_dims(img, axis=0)
    img = torch.from_numpy(img.copy()).to(torch.float32).to(device)

    # 推理
    with torch.no_grad():
        pred_ybh = model(img, augment=False, visualize=False)[0]
        pred_F = model_F(img,augment=False, visualize=False)[0]
    pred_ybh = pred_ybh.clone().detach().cpu()
    pred_F = pred_F.clone().detach().cpu()
    pred_ybh = non_max_suppression(pred_ybh, 0.2, 0.25, None, False, max_det=1000)
    pred_F = non_max_suppression(pred_F, 0.2, 0.25, None, False, max_det=1000)
    # 创建临时目录用于保存裁剪的图像
    temp_dir = os.path.join(out_dir, "temp_crops")
    os.makedirs(temp_dir, exist_ok=True)
    
    crop_paths = []
    crop_info = []  # 存储裁剪图像的信息
    
    # 收集所有需要处理的裁剪区域
    for j, det_ybh in enumerate(pred_ybh):
        if len(det_ybh):
            det_ybh[:, :4] = scale_boxes(img.shape[2:], det_ybh[:, :4], img0.shape).round()
            
            for *xyxy, conf_ybh, cls_ybh in reversed(det_ybh):
                # 只处理类型D（假设cls_ybh=0代表类型D）
                if int(cls_ybh.numpy()) == 0:
                    x1, y1, x2, y2 = int(xyxy[0].cpu().numpy()), int(xyxy[1].cpu().numpy()), int(xyxy[2].cpu().numpy()), int(xyxy[3].cpu().numpy())
                    
                    # 提取矩形框区域
                    crop_img = img0[y1:y2, x1:x2]
                    if crop_img.size == 0:
                        continue
                    
                    # 保存裁剪的图像
                    crop_path = os.path.join(temp_dir, f"crop_{len(crop_paths)}.png")
                    cv2.imwrite(crop_path, crop_img)
                    crop_paths.append(crop_path)
                    crop_info.append((x1, y1, x2, y2, 0))  # 0代表类型D

    # 处理模型2检测到的类型F
    for j, det_F in enumerate(pred_F):
        if len(det_F):
            det_F[:, :4] = scale_boxes(img.shape[2:], det_F[:, :4], img0.shape).round()
            
            for *xyxy, conf_F, cls_F in reversed(det_F):
                # 处理类型F（根据您的模型调整类别索引）
                # 如果模型2专门检测F，可能所有检测结果都是F类型
                x1, y1, x2, y2 = int(xyxy[0].cpu().numpy()), int(xyxy[1].cpu().numpy()), int(xyxy[2].cpu().numpy()), int(xyxy[3].cpu().numpy())
                
                # 提取矩形框区域
                crop_img = img0[y1:y2, x1:x2]
                if crop_img.size == 0:
                    continue
                
                # 保存裁剪的图像
                crop_path = os.path.join(temp_dir, f"crop_{len(crop_paths)}.png")
                cv2.imwrite(crop_path, crop_img)
                crop_paths.append(crop_path)
                crop_info.append((x1, y1, x2, y2, 1))  # 1代表类型F

    # 收集所有真实D框坐标
    real_D_boxes = [(x1,y1,x2,y2) for (x1,y1,x2,y2,cls) in crop_info if cls == 0]
    real_E_boxes = [(x1,y1,x2,y2) for (x1,y1,x2,y2,cls) in crop_info if cls == 1]
    
    # 如果没有E叶片，则无需生成，直接使用原有crop_info（但此时可能只有D，但需求是D与E数量相同，根据实际情况处理）
    if len(real_E_boxes) == 0:
        # 没有E，可能不需要生成，保持原样
        pass
    else:
        # 计算中心点
        D_centers = [((x1+x2)/2, (y1+y2)/2) for (x1,y1,x2,y2) in real_D_boxes]
        E_centers = [((x1+x2)/2, (y1+y2)/2) for (x1,y1,x2,y2) in real_E_boxes]
        
        # 设置距离阈值（图像对角线长度的5%）
        img_diag = math.sqrt(img0_weight**2 + img0_height**2)
        dist_thresh = img_diag * 0.05
        
        # 匹配D与E（匈牙利算法）
        if len(D_centers) > 0:
            dist_matrix = np.zeros((len(E_centers), len(D_centers)))
            for i, (ex, ey) in enumerate(E_centers):
                for j, (dx, dy) in enumerate(D_centers):
                    dist_matrix[i, j] = math.hypot(ex-dx, ey-dy)
            row_ind, col_ind = linear_sum_assignment(dist_matrix)
            matched_D_for_E = [None] * len(E_centers)
            for i, j in zip(row_ind, col_ind):
                if dist_matrix[i, j] <= dist_thresh:
                    matched_D_for_E[i] = real_D_boxes[j]
        else:
            matched_D_for_E = [None] * len(E_centers)
        
        # 构建新的crop_info列表：包含所有E框 + 匹配的真实D框
        new_crop_info = []
        # 添加所有E框
        for e_box in real_E_boxes:
            new_crop_info.append((*e_box, 1))
        # 添加匹配的真实D框
        matched_D_boxes = [matched_D_for_E[i] for i in range(len(matched_D_for_E)) if matched_D_for_E[i] is not None]
        for d_box in matched_D_boxes:
            new_crop_info.append((*d_box, 0))
        
        # 需要生成的D数量 = E总数 - 已匹配的D数量
        num_to_generate = len(real_E_boxes) - len(matched_D_boxes)
        
        # 参数设置
        SCALE_FACTORS = [2.5, 3.5, 4.5]
        ASPECT_RATIO_VAR = 0.1
        CONF_THRESHOLD = 0.2
        
        # 为每个未匹配的E生成候选D框
        generated_D_boxes = []
        for i, (e_box, e_center) in enumerate(zip(real_E_boxes, E_centers)):
            if matched_D_for_E[i] is not None:
                continue
            ecx, ecy = e_center
            ex1, ey1, ex2, ey2 = e_box
            w_e = ex2 - ex1
            h_e = ey2 - ey1
            aspect_e = w_e / h_e
            
            best_cand = None
            best_conf = 0
            best_dist = float('inf')
            
            for scale in SCALE_FACTORS:
                for ar_delta in [-ASPECT_RATIO_VAR, 0, ASPECT_RATIO_VAR]:
                    area = w_e * h_e * scale * scale
                    target_aspect = aspect_e + ar_delta
                    if target_aspect <= 0: continue
                    cand_w = int(math.sqrt(area * target_aspect))
                    cand_h = int(area / cand_w)
                    cand_w = max(cand_w, w_e)
                    cand_h = max(cand_h, h_e)
                    
                    cand_x1 = int(max(0, ecx - cand_w/2))
                    cand_y1 = int(max(0, ecy - cand_h/2))
                    cand_x2 = int(min(img0_weight-1, ecx + cand_w/2))
                    cand_y2 = int(min(img0_height-1, ecy + cand_h/2))
                    
                    if (cand_x2-cand_x1) < 10 or (cand_y2-cand_y1) < 10:
                        continue
                    
                    cand_center = ((cand_x1+cand_x2)/2, (cand_y1+cand_y2)/2)
                    dist_to_e = math.hypot(cand_center[0]-ecx, cand_center[1]-ecy)
                    if dist_to_e > dist_thresh:
                        continue
                    
                    # 裁剪并推理
                    crop_img = img0[cand_y1:cand_y2, cand_x1:cand_x2]
                    if crop_img.size == 0: continue
                    
                    crop_resized = letterbox(crop_img, 1280, stride=stride, auto=True)[0]
                    crop_norm = crop_resized / 255.0
                    crop_norm = crop_norm[:, :, ::-1]  # BGR to RGB
                    crop_norm = np.ascontiguousarray(crop_norm.transpose((2, 0, 1)))
                    crop_tensor = torch.from_numpy(crop_norm).unsqueeze(0).float().to(device)
                    
                    with torch.no_grad():
                        pred = model(crop_tensor, augment=False, visualize=False)[0]
                    pred = non_max_suppression(pred, 0.2, 0.25, None, False, max_det=1)
                    
                    conf = 0
                    if len(pred[0]):
                        for det in pred[0]:
                            if int(det[5]) == 0:
                                conf = max(conf, float(det[4]))
                    
                    if conf > best_conf:
                        best_conf = conf
                        best_cand = (cand_x1, cand_y1, cand_x2, cand_y2)
                        best_dist = dist_to_e
            
            if best_cand is not None and best_conf >= CONF_THRESHOLD:
                cand_box = best_cand
            else:
                # 回退到固定放大
                scale_factor = 3
                cand_w = int(w_e * scale_factor)
                cand_h = int(h_e * scale_factor)
                cand_x1 = int(max(0, ecx - cand_w/2))
                cand_y1 = int(max(0, ecy - cand_h/2))
                cand_x2 = int(min(img0_weight-1, ecx + cand_w/2))
                cand_y2 = int(min(img0_height-1, ecy + cand_h/2))
                cand_box = (cand_x1, cand_y1, cand_x2, cand_y2)
            
            generated_D_boxes.append(cand_box)
        
        # 将生成的D框加入new_crop_info
        for d_box in generated_D_boxes:
            new_crop_info.append((*d_box, 0))
        
        # 重新生成所有裁剪图像，确保crop_paths与new_crop_info一一对应
        # 清空临时目录
        shutil.rmtree(temp_dir, ignore_errors=True)
        os.makedirs(temp_dir, exist_ok=True)
        
        new_crop_paths = []
        for idx, (x1,y1,x2,y2,cls) in enumerate(new_crop_info):
            crop_img = img0[y1:y2, x1:x2]
            if crop_img.size == 0:
                continue
            crop_path = os.path.join(temp_dir, f"crop_{idx}.png")
            cv2.imwrite(crop_path, crop_img)
            new_crop_paths.append(crop_path)
        
        # 更新crop_info和crop_paths
        crop_info = new_crop_info
        crop_paths = new_crop_paths
    # 批量处理裁剪图像
    if crop_paths:
        batch_size = 4
        max_widths = []
        angles = []
        for i in range(0, len(crop_paths), batch_size):
            batch_paths = crop_paths[i:i+batch_size]
            batch_results = process_crops_batch(batch_paths, temp_dir, resolution_h)
            for w, a in batch_results:
                max_widths.append(w)
                angles.append(a)
    else:
        max_widths = []
        angles = []

    # 绘制结果
    img_ybh = img0.copy()
    image_name = os.path.basename(im_path)

    E_detections = []
    D_detections = []

    for i, (x1, y1, x2, y2, cls_idx) in enumerate(crop_info):
        # 获取当前检测框对应的宽度和角度
        if i < len(max_widths):
            max_width = max_widths[i]
        else:
            max_width = 0
        if i < len(angles):
            angle = angles[i]   # 图像坐标系下的长度方向角度（弧度）
        else:
            angle = None

        if cls_idx == 0:  # D 类型
            if angle is not None:
                # 计算实际长度：将矩形框投影到长度方向上
                # 1. 四个角点的图像坐标
                corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
                # 2. 转换为地面坐标（米）
                ground_corners = [(x * resolution_w, y * resolution_h) for x, y in corners]
                # 3. 长度方向在地面坐标系下的向量（未归一化）
                dir_vec = (math.cos(angle) * resolution_w, math.sin(angle) * resolution_h)
                norm = math.sqrt(dir_vec[0]**2 + dir_vec[1]**2)
                if norm > 0:
                    unit_dir = (dir_vec[0]/norm, dir_vec[1]/norm)
                    proj = [p[0]*unit_dir[0] + p[1]*unit_dir[1] for p in ground_corners]
                    length_ground = max(proj) - min(proj)   # 实际长度（米）
                else:
                    # 若方向向量为零，回退到对角线
                    length_ground = math.sqrt(((x2-x1)*resolution_w)**2 + ((y2-y1)*resolution_h)**2)
            else:
                # 无法获取角度，回退到对角线
                length_ground = math.sqrt(((x2-x1)*resolution_w)**2 + ((y2-y1)*resolution_h)**2)

            # 应用缩放因子 50（与原代码的 100/2 一致）
            L_value = math.ceil(length_ground * 50 * 100) / 100
            W_value = math.ceil(max_width * 50 * 100) / 100
            detection_type = 'D'

        else:  # F 类型（E 类型），保持原方法
            dis_x = (x2 - x1) * resolution_w * 100/2
            dis_y = (y2 - y1) * resolution_h * 100/2
            L_value = math.ceil(max(dis_x, dis_y) * 100) / 100
            W_value = math.ceil(max_width * 100 * 50) / 100   # 注意 max_width 已是实际宽度（米）
            detection_type = 'E'

        # 重量计算（与原来相同）
        try:
            if cls_idx == 0:
                weight = safe_eval(formula, {'L': L_value, 'W': W_value})
                weight = round(weight, 2)
            else:
                weight = safe_eval(formula_2, {'L': L_value, 'W': W_value})
                weight = round(weight, 2)
        except Exception as e:
            print(f"公式计算错误: {e}")
            weight = 0
        
        # 添加到当前图片的检测结果
        current_detections.append({
            'type': detection_type,
            'L_value': L_value,
            'W_value': W_value,
            'weight': weight
        })
        
        # 添加到总的检测结果
        detect_pipeapple_abnormal.all_detections_df = pd.concat([
            detect_pipeapple_abnormal.all_detections_df,
            pd.DataFrame([{
                'image_name': image_name,
                'type': detection_type,
                'L_value': L_value,
                'W_value': W_value,
                'weight': weight
            }])
        ], ignore_index=True)
        
        # 分类存储用于统计
        if detection_type == 'D':
            D_detections.append({'L_value': L_value, 'W_value': W_value, 'weight': weight})
        else:  # F类型
            E_detections.append({'L_value': L_value, 'W_value': W_value, 'weight': weight})
        
        # 根据类型设置颜色
        color = (255, 0, 0) if cls_idx == 0 else (0, 0, 255)  # D类型用红色，F类型用蓝色
        
        # 绘制矩形框
        img_ybh = cv2.rectangle(img_ybh, (x1, y1), (x2, y2), color, 2)
        
        # 添加文本信息
        text = f"{detection_type}: L:{L_value} W:{W_value} Weight:{weight}"
        cv2.putText(img_ybh, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # 计算统计信息
    if longitude is not None and latitude is not None:
        # 计算E类型的平均长度和宽度
        E_mean_L = np.mean([d['L_value'] for d in E_detections]) if E_detections else 0
        E_mean_W = np.mean([d['W_value'] for d in E_detections]) if E_detections else 0
        
        # 计算D类型的平均长度和宽度
        D_mean_L = np.mean([d['L_value'] for d in D_detections]) if D_detections else 0
        D_mean_W = np.mean([d['W_value'] for d in D_detections]) if D_detections else 0
        
        # 计算总重量
        D_total_weight = sum(d['weight'] for d in D_detections)
        D_avg_weight = D_total_weight / len(D_detections) if (D_detections) else 0

        E_total_weight = sum(m['weight'] for m in E_detections)
        E_avg_weight = E_total_weight / len(E_detections) if (E_detections) else 0
        # 添加到图片统计DataFrame
        image_stats_row = {
            'image_name': image_name,
            'longitude': longitude,
            'latitude': latitude,
            'D_mean_L': round(D_mean_L, 2),
            'D_mean_W': round(D_mean_W, 2),
            'E_mean_L': round(E_mean_L, 2),
            'E_mean_W': round(E_mean_W, 2),
            'D_mean_weight': round(D_avg_weight, 2),
            'E_mean_weight': round(E_avg_weight, 2)
        }
        
        detect_pipeapple_abnormal.image_stats_df = pd.concat([
            detect_pipeapple_abnormal.image_stats_df,
            pd.DataFrame([image_stats_row])
        ], ignore_index=True)
        
        # 保存shp文件
        save_image_stats_shp(detect_pipeapple_abnormal.image_stats_df, out_dir)

    # 保存当前图片的检测结果到CSV
    if current_detections:
        current_df = pd.DataFrame(current_detections)
        csv_filename = os.path.splitext(image_name)[0] + '.csv'
        csv_path = os.path.join(out_dir, csv_filename)
        current_df.to_csv(csv_path, index=False)
    
    # 保存结果图像
    output_path = os.path.join(out_dir, image_name)
    cv2.imwrite(output_path, img_ybh)
    
    # 保存总的检测结果到CSV（每次检测都保存，以便实时查看）
    all_detections_csv_path = os.path.join(out_dir, 'all_detections.csv')
    detect_pipeapple_abnormal.all_detections_df.to_csv(all_detections_csv_path, index=False)
    
    shutil.rmtree(temp_dir, ignore_errors=True)



# GUI Application
class PineappleApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Plant Weight Detector")
        self.geometry("600x800")  # 增加高度以容纳两个公式输入框

        # Input folder
        self.input_dir_label = tk.Label(self, text="Input Folder:")
        self.input_dir_label.pack(pady=5)
        self.input_dir_entry = tk.Entry(self, width=50)
        self.input_dir_entry.pack(pady=5)
        self.input_dir_button = tk.Button(self, text="Browse", command=self.select_input_dir)
        self.input_dir_button.pack(pady=5)

        # Output folder
        self.output_dir_label = tk.Label(self, text="Output Folder:")
        self.output_dir_label.pack(pady=5)
        self.output_dir_entry = tk.Entry(self, width=50)
        self.output_dir_entry.pack(pady=5)
        self.output_dir_button = tk.Button(self, text="Browse", command=self.select_output_dir)
        self.output_dir_button.pack(pady=5)
        # Height input
        self.height_label = tk.Label(self, text="Flight Height (meters):")
        self.height_label.pack(pady=5)
        self.height_entry = tk.Entry(self, width=20)
        self.height_entry.insert(0, "15")  # 默认值，可根据需要修改
        self.height_entry.pack(pady=5)

        # Formula input for D type
        self.formula_frame_d = tk.Frame(self)
        self.formula_frame_d.pack(pady=10, fill=tk.X, padx=20)
        
        self.formula_label_d = tk.Label(self.formula_frame_d, text="Weight Formula for D (use L and W):")
        self.formula_label_d.grid(row=0, column=0, sticky=tk.W)
        
        # 默认公式1
        default_formula_d = "L *0.1 + W*0.1"  # 示例公式
        
        self.formula_entry_d = tk.Entry(self.formula_frame_d, width=50)
        self.formula_entry_d.insert(0, default_formula_d)
        self.formula_entry_d.grid(row=1, column=0, sticky=tk.W+tk.E, pady=5)
        
        # 公式说明
        self.formula_help_d = tk.Label(self.formula_frame_d, 
                                      text="Example formulas: L*W*0.1, (L+W)/2, sqrt(L*W), L*W*W*0.001",
                                      font=("Arial", 8), fg="gray")
        self.formula_help_d.grid(row=2, column=0, sticky=tk.W)
        
        self.formula_frame_d.columnconfigure(0, weight=1)

        # Formula input for E type
        self.formula_frame_e = tk.Frame(self)
        self.formula_frame_e.pack(pady=10, fill=tk.X, padx=20)
        
        self.formula_label_e = tk.Label(self.formula_frame_e, text="Weight Formula for E (use L and W):")
        self.formula_label_e.grid(row=0, column=0, sticky=tk.W)
        
        # 默认公式2
        default_formula_e = "L *0.08 + W*0.12"  # 示例公式，可以与公式1不同
        
        self.formula_entry_e = tk.Entry(self.formula_frame_e, width=50)
        self.formula_entry_e.insert(0, default_formula_e)
        self.formula_entry_e.grid(row=1, column=0, sticky=tk.W+tk.E, pady=5)
        
        # 公式说明
        self.formula_help_e = tk.Label(self.formula_frame_e, 
                                      text="Example formulas: L*W*0.15, (L+W)*0.2, sqrt(L*W)*0.5",
                                      font=("Arial", 8), fg="gray")
        self.formula_help_e.grid(row=2, column=0, sticky=tk.W)
        
        self.formula_frame_e.columnconfigure(0, weight=1)

        # Device selection
        self.device_label = tk.Label(self, text="Device:")
        self.device_label.pack(pady=5)
        self.device_var = tk.StringVar(value="cuda")
        self.device_gpu = tk.Radiobutton(self, text="GPU (CUDA)", variable=self.device_var, value="cuda")
        self.device_gpu.pack(pady=2)
        self.device_cpu = tk.Radiobutton(self, text="CPU", variable=self.device_var, value="cpu")
        self.device_cpu.pack(pady=2)

        # Progress bar
        self.progress_label = tk.Label(self, text="Progress:")
        self.progress_label.pack(pady=5)
        self.progress_var = tk.IntVar()
        self.progress_bar = ttk.Progressbar(self, orient="horizontal", length=400, mode="determinate",
                                            variable=self.progress_var)
        self.progress_bar.pack(pady=5)

        # Progress text (show "x/y")
        self.progress_text = tk.Label(self, text="0/0", font=("Arial", 12))
        self.progress_text.pack(pady=5)

        # Start button
        self.start_button = tk.Button(self, text="Start Processing", command=self.start_processing)
        self.start_button.pack(pady=20)

    def select_input_dir(self):
        input_dir = filedialog.askdirectory()
        self.input_dir_entry.delete(0, tk.END)
        self.input_dir_entry.insert(0, input_dir)

    def select_output_dir(self):
        output_dir = filedialog.askdirectory()
        self.output_dir_entry.delete(0, tk.END)
        self.output_dir_entry.insert(0, output_dir)

    def validate_formula(self, formula):
        """验证公式是否包含L和W，并且语法正确"""
        if 'L' not in formula or 'W' not in formula:
            return False, "公式必须包含L和W变量"
        
        try:
            # 测试公式是否有效
            safe_eval(formula, {'L': 1.0, 'W': 1.0})
            return True, "公式有效"
        except Exception as e:
            return False, f"公式错误: {str(e)}"

    def start_processing(self):
        input_dir = self.input_dir_entry.get()
        output_dir = self.output_dir_entry.get()
        device_type = self.device_var.get()
        formula_d = self.formula_entry_d.get().strip()
        formula_e = self.formula_entry_e.get().strip()
        height_str = self.height_entry.get().strip()
        # 验证高度输入
        try:
            height = float(height_str)
            if height <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Input Error", "请输入有效的正数作为飞行高度（米）")
            return
        # 验证公式1（D类型）
        is_valid_d, message_d = self.validate_formula(formula_d)
        if not is_valid_d:
            messagebox.showerror("Formula Error", f"D类型公式错误: {message_d}")
            return

        # 验证公式2（E类型）
        is_valid_e, message_e = self.validate_formula(formula_e)
        if not is_valid_e:
            messagebox.showerror("Formula Error", f"E类型公式错误: {message_e}")
            return

        tifs = [os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.endswith(".jpg") or f.endswith(".jpeg") or f.endswith(".JPG")]
        if not tifs:
            messagebox.showerror("Error", "No JPG files found in the input folder!")
            return

        os.makedirs(output_dir, exist_ok=True)

        self.progress_bar["maximum"] = len(tifs)

        # Update the total progress count
        total_files = len(tifs)
        self.progress_text.config(text=f"0/{total_files}")

        # Queue for communication between worker threads and main thread
        progress_queue = queue.Queue()

        def process_images():
            completed = 0
            for i, tif in enumerate(tifs, start=1):  # Enumerate to keep track of the index
                detect_pipeapple_abnormal(tif, output_dir, height=height,
                                      formula=formula_d, formula_2=formula_e,
                                      device_type=device_type,
                                      progress_queue=progress_queue)
                completed += 1
                self.progress_var.set(completed)
                self.progress_text.config(text=f"{completed}/{total_files}")
                self.update_idletasks()
            messagebox.showinfo("Completed", "All files have been processed successfully!")

        # Start processing images in a background thread
        threading.Thread(target=process_images, daemon=True).start()
if __name__ == "__main__":
    app = PineappleApp()
    app.mainloop()
