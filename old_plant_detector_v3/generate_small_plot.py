# 栅格提取道路-道路转面-裁剪掉道路-迭代求凸包
from extract_lines_functions import extract_lines
import rasterio
import numpy as np
import cv2
import os
from rasterio import features
import geopandas as gpd
from shapely.geometry import shape

import rasterio
from rasterio.enums import Resampling
import numpy as np
import cv2

def process_strict_land(input_path, scale=0.1):
    """
    input_path: TIF文件路径
    scale: 下采样比例，0.1 表示长宽各缩小为原来的 10%
    """
    with rasterio.open(input_path) as src:
        # 1. 计算下采样后的新尺寸
        new_height = int(src.height * scale)
        new_width = int(src.width * scale)

        # 2. 读取数据并进行重采样
        # out_shape 定义了读取后的数组大小
        img = src.read(
            [1, 2, 3],
            out_shape=(3, new_height, new_width),
            resampling=Resampling.bilinear # 使用双线性插值进行下采样
        )

        # 3. 更新地理信息 (关键：调整 transform)
        # 缩放矩阵，使得下采样后的像素依然对应正确的地理位置
        new_transform = src.transform * src.transform.scale(
            (src.width / img.shape[-1]),
            (src.height / img.shape[-2])
        )

        meta = src.meta.copy()
        meta.update({
            'height': new_height,
            'width': new_width,
            'transform': new_transform,
            'count': 1,
            'dtype': 'uint8',
            'nodata': 0
        })

        # 转为 (H, W, C) 以便 OpenCV 处理
        img_rgb = np.transpose(img, (1, 2, 0))

        # 归一化到 8-bit
        if img_rgb.max() > 255:
            img_8bit = (img_rgb / (img_rgb.max() / 255)).astype(np.uint8)
        else:
            img_8bit = img_rgb.astype(np.uint8)

    # --- 严格条件提取 ---
    r, g, b = img_8bit[:, :, 0].astype(float), img_8bit[:, :, 1].astype(float), img_8bit[:, :, 2].astype(float)
    ratio_rb = r / (b + 1e-6) > 1
    ratio_rg = r / (g + 1e-6) > 1
    brightness = r > 50

    # 生成初始掩膜
    initial_mask = (ratio_rb & ratio_rg & brightness).astype(np.uint8) * 255

    # --- 形态学开运算 ---
    kernel = np.ones((3, 3), np.uint8)
    refined_mask = cv2.morphologyEx(initial_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # 返回下采样后的掩膜和更新后的地理信息
    return refined_mask, meta

def raster_to_shp_and_erase(mask_array, meta, target_gdf):
    """
    1. 直接接收内存中的 mask 数组转为矢量
    2. 从 target_shp_path 中擦除掉该矢量区域
    3. 保存结果
    """
    # --- 第一部分：内存中的栅格数组转矢量 ---
    # 从 meta 中提取地理信息
    transform = meta['transform']
    crs = meta['crs']

    # 提取值为 255 (或非0) 的区域
    mask = (mask_array > 0)
    shapes_gen = features.shapes(mask_array, mask=mask, transform=transform)

    results = []
    for s, v in shapes_gen:
        results.append({
            'geometry': shape(s),
            'pixel_val': int(v)
        })

    if not results:
        print("掩膜中没有有效数据，跳过擦除操作，直接复制原图。")
        # 如果没有要擦除的，可以直接读取原图并保存，或者直接返回
        return

    # 构造擦除层 (Erase Layer)
    erase_gdf = gpd.GeoDataFrame(results, crs=crs)
    # 关键：先合并擦除层，极大提高计算差集（Difference）的速度
    erase_union = erase_gdf.unary_union

    # 坐标系对齐
    if target_gdf.crs != erase_gdf.crs:
        # print("坐标系不一致，正在重投影...")
        target_gdf = target_gdf.to_crs(erase_gdf.crs)

    # 使用 overlay 方法更稳健，或者直接使用 geometry.difference
    # 这里采用 geometry.difference 并确保它是对每一个要素操作
    target_gdf['geometry'] = target_gdf.geometry.difference(erase_union)
    # --- 第三部分：清洗数据 (拆分多部件、过滤碎小、重置索引) ---
    # 1. 过滤掉被完全擦除变为空的要素
    # 2. explode 将 MultiPolygon 拆分为独立的 Polygon
    final_gdf = target_gdf[~target_gdf.is_empty].explode(index_parts=False).copy()
    # 重置索引
    final_gdf = final_gdf.reset_index(drop=True)

    return final_gdf.to_crs("EPSG:3857")  # 返回结果供下一步迭代凸包使用

def iterative_convex_hull_merge(input_shp, big_plot_gdf, lines_gdf):
    # 1. 加载数据
    gdf = input_shp.to_crs("EPSG:3857")
    lines_gdf = lines_gdf.to_crs("EPSG:3857")
    # 确保没有空几何体
    gdf = gdf[~gdf.is_empty].copy()

    previous_count = len(gdf)
    iteration = 0

    gdf.geometry = gdf.geometry.difference(lines_gdf.geometry.unary_union.buffer(0.5))

    while True:
        iteration += 1
        # print(f"第 {iteration} 次迭代开始，当前要素数量: {previous_count}")
        # --- 步骤 A: 合并重叠部分并消除边界 ---
        # unary_union 会将所有相交/重叠的几何体融合成一个大的几何对象
        merged_geom = gdf.geometry.unary_union  #.buffer(-0.5)
        # --- 步骤 B: 拆分成单个要素 (Explode) ---
        # 将 MultiPolygon 拆分为独立的 Polygon
        new_gdf = gpd.GeoDataFrame(geometry=[merged_geom], crs=gdf.crs)
        new_gdf = new_gdf.explode(index_parts=False).reset_index(drop=True)
        # --- 步骤 C: 求每个要素的凸包 (Convex Hull) ---

        new_gdf = new_gdf.geometry.convex_hull.unary_union
        new_gdf = new_gdf.intersection(big_plot_gdf.unary_union)
        new_gdf = gpd.GeoDataFrame(geometry=[new_gdf], crs=gdf.crs).explode(index_parts=False).reset_index(drop=True)

        current_count = len(new_gdf)

        # 检查停止条件：如果合并后要素数量不再减少，说明已经没有重叠
        if current_count == previous_count:
            # print(f"收敛完成。最终要素数量: {current_count}")
            gdf = new_gdf
            break

        # 更新状态进入下一次循环
        gdf = new_gdf
        previous_count = current_count

    # 2. 保存结果
    gdf.geometry = new_gdf.geometry.buffer(-0.25)
    return gdf.to_crs("EPSG:3857")

def generate_small_plot_main(input_tif, big_plot_gdf, scale=0.1):
    road_tif, meta = process_strict_land(input_tif, scale)
    temp_small_plot = raster_to_shp_and_erase(road_tif, meta, big_plot_gdf)
    lines_gdf = extract_lines(input_tif, simplify_tol=0.05)
    convex_hull = iterative_convex_hull_merge(temp_small_plot, big_plot_gdf, lines_gdf)

    return convex_hull, lines_gdf
