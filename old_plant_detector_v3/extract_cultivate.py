import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from rasterio.io import MemoryFile
import cv2
import numpy as np
import geopandas as gpd
from shapely.geometry import LineString
import pandas as pd
from shapely.ops import unary_union
from rasterio.features import shapes
from shapely.geometry import shape

def downsample_tif_in_memory(input_path, scale_factor):
    """
    对 TIF 图像进行下采样，不保存文件，直接返回数据和元数据
    :return: data (numpy array), out_meta (dict)
    """
    with rasterio.open(input_path) as dataset:
        # 1. 计算新尺寸
        new_height = int(dataset.height * scale_factor)
        new_width = int(dataset.width * scale_factor)

        # 2. 读取数据并重采样
        data = dataset.read(
            out_shape=(dataset.count, new_height, new_width),
            resampling=Resampling.bilinear
        )

        # 3. 更新地理仿射变换矩阵
        # 直接使用 scale_factor 的倒数来缩放像素尺寸
        new_transform = dataset.transform * dataset.transform.scale(
            (dataset.width / data.shape[-1]),
            (dataset.height / data.shape[-2])
        )

        # 4. 更新配置参数
        out_meta = dataset.meta.copy()
        out_meta.update({
            "height": new_height,
            "width": new_width,
            "transform": new_transform
        })

        # 返回数据和元数据，供下一个函数使用
        return data, out_meta


def process_points_to_plant_region(points_path, big_plot_path, buffer_dist):
    """
    功能：点缓冲 -> 合并成一个面 -> 用大图框裁剪 -> 返回结果
    :param points_path: 输入点要素路径
    :param big_plot_path: 大图框（裁剪边界）路径
    :param buffer_dist: 缓冲距离（单位：米）
    :param output_path: 如果提供路径，则保存结果
    :return: 裁剪后的 GeoDataFrame
    """
    # 1. 加载数据并统一投影至 Web Mercator (确保缓冲距离单位为米)
    target_crs = "EPSG:3857"
    points_gdf = gpd.read_file(points_path).to_crs(target_crs)
    big_plot_gdf = gpd.read_file(big_plot_path).to_crs(target_crs)

    if points_gdf.empty:
        print("输入点数据为空。")
        return None

    # 2. 点缓冲与合并 (Dissolve/Unary Union)
    # buffer 生成圆圈，unary_union 将重叠的部分融合为一个整体
    # print(f"正在进行 {buffer_dist} 米缓冲并合并...")
    buffered_geom = points_gdf.geometry.buffer(buffer_dist).unary_union

    # 包装成 GeoDataFrame 方便后续空间操作
    merged_gdf = gpd.GeoDataFrame(geometry=[buffered_geom], crs=target_crs)
    # 修复潜在的拓扑无效性
    merged_gdf['geometry'] = merged_gdf.make_valid()

    # 3. 使用大图框裁剪 (Clip)
    # clip 函数会保留 merged_gdf 中落在 big_plot_gdf 内部的部分
    # print("正在使用大图框进行裁剪...")
    clipped_gdf = gpd.clip(merged_gdf, big_plot_gdf)

    # 4. 导出结果
    if not clipped_gdf.empty:
        return clipped_gdf
    else:
        print("裁剪后结果为空（缓冲区域与大图框无交集）。")
        return None

def extract_green_regions_from_tif(input_tif, min_area=2.0):
    """
    通过 RGB 比较提取绿色区域 (G > R 且 G > B)
    :param data: 下采样后的 numpy 数组 (bands, height, width)
    :param meta: 元数据
    :param min_area: 最小面积过滤，剔除杂色碎点
    """
    data, meta = downsample_tif_in_memory(input_tif, scale_factor=0.1)

    # 假设波段顺序为 R=1, G=2, B=3 (标准 TIF)
    r = data[0].astype(np.float32)
    g = data[1].astype(np.float32)
    b = data[2].astype(np.float32)

    # 核心逻辑：绿色分量占优
    # 也可以使用更复杂的指数如 ExG = 2g - r - b
    green_mask = ((g > r) & (g > b) & (g > 30)).astype(np.uint8)

    # 将 mask (0, 1) 转换为矢量形状
    results = (
        {'properties': {'raster_val': v}, 'geometry': s}
        for i, (s, v) in enumerate(shapes(green_mask, mask=green_mask, transform=meta['transform']))
    )

    geoms = [shape(feature['geometry']) for feature in results]
    if not geoms:
        return None

    gdf_green = gpd.GeoDataFrame(geometry=geoms, crs=meta['crs'])

    # 转换到 Web Mercator 计算面积并过滤碎点
    target_crs = "EPSG:3857"
    gdf_green = gdf_green.to_crs(target_crs)
    gdf_green = gdf_green[gdf_green.geometry.area > min_area]

    return gdf_green

def process_enhanced_plant_region(input_tif, points_gdf, big_plot_gdf, buffer_dist=0.3):
    """
    结合点位缓冲和 TIF 绿色提取结果
    """
    tif_green_gdf = extract_green_regions_from_tif(input_tif, min_area=2.0)
    target_crs = "EPSG:3857"

    # 1. 处理点位
    point_buffers = points_gdf.geometry.buffer(buffer_dist).unary_union
    point_buffers = point_buffers.buffer(buffer_dist)
    point_buffers = point_buffers.buffer(-buffer_dist)
    # 2. 结合 TIF 绿色区域
    all_plant_geoms = [point_buffers]
    if tif_green_gdf is not None and not tif_green_gdf.empty:
        # 确保坐标系一致
        tif_green_geom = tif_green_gdf.to_crs(target_crs).unary_union
        all_plant_geoms.append(tif_green_geom)

    # 合并两者
    combined_plant = unary_union(all_plant_geoms)

    # 3. 用大图框裁剪并修复
    plant_gdf = gpd.GeoDataFrame(geometry=[combined_plant], crs=target_crs)
    plant_gdf['geometry'] = plant_gdf.make_valid()

    # 限制在种植范围内
    final_plant = gpd.clip(plant_gdf, big_plot_gdf)

    return final_plant