# 线段提取-线段完善-拓扑网络-线段筛选
import cv2
import pandas as pd
import rasterio
from shapely.ops import linemerge, unary_union
from rasterio.windows import Window
from rasterio.io import MemoryFile
from rasterio.enums import Resampling
from shapely.geometry import LineString, MultiLineString
import geopandas as gpd
from shapely.ops import unary_union, polygonize
from shapely.geometry import LineString, Polygon
import numpy as np


# # --- 1. 下采样函数：确保单波段和元数据一致性 ---
# def downsample_tif_in_memory(input_path, scale_factor):
#     """
#     对 TIF 进行下采样并转为单波段灰度数据
#     """
#     with rasterio.open(input_path) as dataset:
#         new_height = int(dataset.height * scale_factor)
#         new_width = int(dataset.width * scale_factor)
#
#         # 明确读取第1个波段，确保 data 是 (H, W) 的 2D 数组
#         data = dataset.read(
#             1,
#             out_shape=(new_height, new_width),
#             resampling=Resampling.bilinear
#         )
#
#         # 更新地理变换参数
#         new_transform = dataset.transform * dataset.transform.scale(
#             (dataset.width / new_width),
#             (dataset.height / new_height)
#         )
#
#         # 构造单波段元数据
#         out_meta = dataset.meta.copy()
#         out_meta.update({
#             "driver": "GTiff",
#             "height": new_height,
#             "width": new_width,
#             "count": 1,  # 关键：强制设为单波段
#             "transform": new_transform
#         })
#         return data, out_meta
#
#
# # --- 2. 算法一：Hough 变换提取线 ---
# def extract_lines1(data, meta, min_pixel_length=20):
#     line_features = []
#     with MemoryFile() as memfile:
#         with memfile.open(**meta) as src:
#             # 关键修复：明确写入到第1波段，解决 Source Shape 冲突
#             src.write(data, 1)
#             crs = src.crs
#             h, w = src.height, src.width
#
#             n_cols, n_rows = 2, 2
#             w_step, h_step = w // n_cols, h // n_rows
#             overlap = 100
#
#             for r in range(n_rows):
#                 for c in range(n_cols):
#                     off_x = max(0, c * w_step - overlap)
#                     off_y = max(0, r * h_step - overlap)
#                     win_w = min(w, (c + 1) * w_step + overlap) - off_x
#                     win_h = min(h, (r + 1) * h_step + overlap) - off_y
#
#                     window = Window(off_x, off_y, win_w, win_h)
#                     img = src.read(1, window=window)
#                     if img.size == 0: continue
#
#                     win_transform = src.window_transform(window)
#                     img_res = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
#                     blurred = cv2.GaussianBlur(img_res, (7, 7), 0)
#                     edges = cv2.Canny(blurred, 50, 180)
#
#                     lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=40,
#                                             minLineLength=min_pixel_length, maxLineGap=10)
#
#                     if lines is not None:
#                         for line in lines:
#                             x1, y1, x2, y2 = line[0]
#                             line_features.append(LineString([win_transform * (x1, y1), win_transform * (x2, y2)]))
#
#     if line_features:
#         # 线缝合逻辑
#         merged = linemerge(unary_union(line_features))
#         geoms = list(merged.geoms) if isinstance(merged, MultiLineString) else [merged]
#         return gpd.GeoDataFrame({'geometry': geoms}, crs=crs)
#     return None
#
# # --- 3. 算法二：LSD 算法提取线 ---
# def extract_lines2(data, meta, min_pixel_length=25):
#     line_features = []
#     with MemoryFile() as memfile:
#         with memfile.open(**meta) as src:
#             src.write(data, 1)
#             crs = src.crs
#             h, w = src.height, src.width
#
#             n_cols, n_rows = 2, 2
#             w_step, h_step = w // n_cols, h // n_rows
#             overlap = 150
#
#             lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
#             clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
#
#             for r in range(n_rows):
#                 for c in range(n_cols):
#                     off_x = max(0, c * w_step - overlap)
#                     off_y = max(0, r * h_step - overlap)
#                     win_w = min(w, (c + 1) * w_step + overlap) - off_x
#                     win_h = min(h, (r + 1) * h_step + overlap) - off_y
#
#                     window = Window(off_x, off_y, win_w, win_h)
#                     img = src.read(1, window=window)
#                     if img.size == 0 or np.all(img == 0): continue
#
#                     win_transform = src.window_transform(window)
#                     img_8u = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
#                     img_enhanced = clahe.apply(img_8u)
#                     blurred = cv2.bilateralFilter(img_enhanced, d=9, sigmaColor=75, sigmaSpace=75)
#
#                     lines, _, _, _ = lsd.detect(blurred)
#                     if lines is not None:
#                         for line in lines:
#                             x1, y1, x2, y2 = line[0]
#                             if np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) < min_pixel_length: continue
#                             line_features.append(LineString([win_transform * (x1, y1), win_transform * (x2, y2)]))
#
#     if line_features:
#         merged = linemerge(unary_union(line_features))
#         geoms = list(merged.geoms) if isinstance(merged, MultiLineString) else [merged]
#         return gpd.GeoDataFrame({'geometry': geoms}, crs=crs)
#     return None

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

def extract_lines1(data, meta, line_thickness=0.4, gap_to_break=0.3):
    """
    接收内存中的 tif 数据进行霍夫变换，直接返回 GeoDataFrame
    :param data: 上一个函数返回的 numpy 数组
    :param meta: 上一个函数返回的元数据字典
    :return: gdf_final (GeoDataFrame 对象) 或 None
    """
    line_features = []

    # 使用 MemoryFile 将内存数据包装成类似文件的对象，以便沿用原有的 window 处理逻辑
    with MemoryFile() as memfile:
        with memfile.open(**meta) as src:
            src.write(data)  # 将数据写入内存文件

            crs = src.crs
            h, w = src.height, src.width

            # --- 设置分块参数 ---
            n_cols, n_rows = 2, 2
            w_step, h_step = w // n_cols, h // n_rows
            overlap = 100

            for r in range(n_rows):
                for c in range(n_cols):
                    base_x, base_y = c * w_step, r * h_step
                    base_w = w_step if (c < n_cols - 1) else (w - base_x)
                    base_h = h_step if (r < n_rows - 1) else (h - base_y)

                    off_x, off_y = max(0, base_x - overlap), max(0, base_y - overlap)
                    win_w = min(w, base_x + base_w + overlap) - off_x
                    win_h = min(h, base_y + base_h + overlap) - off_y

                    window = Window(off_x, off_y, win_w, win_h)
                    # 从内存对象中读取局部块
                    img = src.read(1, window=window)

                    if img.size == 0: continue

                    win_transform = src.window_transform(window)

                    # --- 图像处理与霍夫变换 ---
                    img_res = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    blurred = cv2.GaussianBlur(img_res, (7, 7), 0)
                    edges = cv2.Canny(blurred, 50, 200)

                    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=40,
                                            minLineLength=25, maxLineGap=6)

                    if lines is not None:
                        for line in lines:
                            x1, y1, x2, y2 = line[0]
                            p1 = win_transform * (x1, y1)
                            p2 = win_transform * (x2, y2)
                            line_features.append(LineString([p1, p2]))

    gdf_lines = gpd.GeoDataFrame({'geometry': line_features}, crs=crs)
    return gdf_lines

def extract_lines2(data, meta, line_thickness=0.3, min_pixel_length=20):
    """
    使用 LSD 算法处理内存中的数据，不落盘，直接返回 GeoDataFrame
    """
    line_features = []

    # 使用 MemoryFile 包装内存数据
    with MemoryFile() as memfile:
        with memfile.open(**meta) as src:
            src.write(data)  # 写入内存

            crs = src.crs
            h, w = src.height, src.width

            # --- 分块设置 ---
            n_cols, n_rows = 2, 2
            w_step, h_step = w // n_cols, h // n_rows
            overlap = 150

            # 初始化 LSD 检测器与 CLAHE
            lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

            for r in range(n_rows):
                for c in range(n_cols):
                    # 计算窗口
                    off_x = max(0, c * w_step - overlap)
                    off_y = max(0, r * h_step - overlap)
                    win_w = min(w, (c + 1) * w_step + overlap if c < n_cols - 1 else w) - off_x
                    win_h = min(h, (r + 1) * h_step + overlap if r < n_rows - 1 else h) - off_y

                    window = Window(off_x, off_y, win_w, win_h)
                    img = src.read(1, window=window)

                    if img.size == 0 or np.all(img == 0):
                        continue

                    win_transform = src.window_transform(window)

                    # --- 1. 预处理增强 ---
                    img_8u = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    img_enhanced = clahe.apply(img_8u)
                    # 双边滤波：保边去噪
                    blurred = cv2.bilateralFilter(img_enhanced, d=9, sigmaColor=75, sigmaSpace=75)

                    # --- 2. LSD 线段提取 ---
                    lines, _, _, _ = lsd.detect(blurred)

                    if lines is not None:
                        for line in lines:
                            x1, y1, x2, y2 = line[0]
                            # 长度过滤
                            length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                            if length < min_pixel_length:
                                continue

                            # 像素 -> 地理坐标
                            p1 = win_transform * (x1, y1)
                            p2 = win_transform * (x2, y2)
                            line_features.append(LineString([p1, p2]))

    gdf_lines = gpd.GeoDataFrame({'geometry': line_features}, crs=crs)
    return gdf_lines

def filter_isolated_lines(gdf, min_neighbors=1, tolerance=0.1):
    """
    删除没有拓扑关联的孤立线段
    :param gdf: 输入的 GeoDataFrame
    :param min_neighbors: 至少要连接多少个其他线段才保留
    :param tolerance: 查找邻居时的容差（米/度）
    """
    if gdf.empty:
        return gdf

    # 1. 确保有空间索引
    sindex = gdf.sindex

    keep_indices = []

    # 将几何转换为列表以加快访问
    geometries = gdf.geometry.values

    for i, line in enumerate(geometries):
        # 查找与当前线段 bounding box 相交的所有线段索引
        # (buffer 一下用于处理微小缝隙)
        possible_matches_index = list(sindex.intersection(line.buffer(tolerance).bounds))

        # 排除掉自己本身
        if i in possible_matches_index:
            possible_matches_index.remove(i)

        # 检查实际的拓扑连接
        neighbor_count = 0
        for match_idx in possible_matches_index:
            if line.intersects(geometries[match_idx].buffer(tolerance)):
                neighbor_count += 1

        # 如果邻居数量达到阈值，则保留
        if neighbor_count >= min_neighbors:
            keep_indices.append(i)

    filtered_gdf = gdf.iloc[keep_indices].copy()

    # print(f"孤立线清理：从 {len(gdf)} 条减至 {len(filtered_gdf)} 条 (删除了 {len(gdf) - len(filtered_gdf)} 条)。")
    return filtered_gdf.reset_index(drop=True)

def extend_line(line, distance):
    """仅对端点进行微量延伸，保持中间形状不变"""
    coords = list(line.coords)
    if len(coords) < 2: return line

    # 起点方向延伸
    p0, p1 = np.array(coords[0]), np.array(coords[1])
    vec_s = p0 - p1
    norm_s = np.linalg.norm(vec_s)
    if norm_s > 0:
        new_start = p0 + (vec_s / norm_s) * distance
        coords[0] = tuple(new_start)

    # 终点方向延伸
    pn_1, pn = np.array(coords[-2]), np.array(coords[-1])
    vec_e = pn - pn_1
    norm_e = np.linalg.norm(vec_e)
    if norm_e > 0:
        new_end = pn + (vec_e / norm_e) * distance
        coords[-1] = tuple(new_end)

    return LineString(coords)

def merge_overlapping_lines(gdf, extend_dist=2.0, tolerance=1.0):
    """
    更严谨的拓扑合并：延伸 -> 吸附 -> 溶解 -> 炸开
    """
    if gdf.empty: return gdf

    # 1. 投影转换
    original_crs = gdf.crs
    working_gdf = gdf.to_crs("EPSG:3857")

    # 2. 几何预处理：延伸
    # 稍微延伸是为了让原本没碰到的线产生交叉
    extended_geoms = [extend_line(geom, extend_dist) for geom in working_gdf.geometry]

    # 3. 拓扑核心操作：Unary Union
    # unary_union 会在所有交点处打断线段，并合并完全重合的线段
    # print("正在进行拓扑溶解与打断...")
    merged_lines = unary_union(extended_geoms)

    # 4. 包装并清理
    # unary_union 可能返回 LineString 或 MultiLineString
    if merged_lines.geom_type == 'LineString':
        result_geoms = [merged_lines]
    else:
        result_geoms = list(merged_lines.geoms)

    # 5. 可选：再次简化以去除微小折点
    result_gdf = gpd.GeoDataFrame(geometry=result_geoms, crs="EPSG:3857")
    result_gdf = result_gdf.explode(index_parts=False).reset_index(drop=True)

    # 过滤掉由于延伸和打断产生的极短残留线段（碎屑）
    result_gdf = result_gdf[result_gdf.geometry.length > (extend_dist * 0.5)]

    # print(f"拓扑处理完成，生成 {len(result_gdf)} 条线段。")
    return result_gdf.to_crs(original_crs)

# 获取拓扑网格
def extend_line_simple(line, dist):
    """简单的线段两端延伸"""
    coords = list(line.coords)
    if len(coords) < 2: return line
    # 起点延伸
    p0, p1 = np.array(coords[0]), np.array(coords[1])
    coords[0] = tuple(p0 + (p0 - p1) / np.linalg.norm(p0 - p1) * dist)
    # 终点延伸
    pn_1, pn = np.array(coords[-2]), np.array(coords[-1])
    coords[-1] = tuple(pn + (pn - pn_1) / np.linalg.norm(pn - pn_1) * dist)
    return LineString(coords)

def topo_to_grids(lines_gdf, big_plot_gdf=None, extend_dist=2.0):
    """
    将线要素拓扑成闭合网格
    :param lines_gdf: 提取的道路/线条 GDF
    :param big_plot_gdf: 可选，用于裁剪的背景大图框
    :param extend_dist: 延伸距离，用于强行闭合微小间隙
    """
    if lines_gdf.empty: return lines_gdf

    # 1. 统一投影 (确保单位为米)
    target_crs = "EPSG:3857"
    working_lines = lines_gdf.to_crs(target_crs)

    # 2. 预处理：延伸线段以闭合间隙
    # print(f"正在延伸线段 ({extend_dist}m)...")
    extended_geoms = [extend_line_simple(geom, extend_dist) for geom in working_lines.geometry]

    # 3. 拓扑打断 (Noding)
    # 这一步极其重要：它在所有交点处将线切开
    # print("正在进行拓扑打断...")
    noded_lines = unary_union(extended_geoms)

    # 4. 自动构建面 (Polygonize)
    # print("正在从线网构建闭合多边形...")
    # polygonize 返回一个迭代器，包含所有识别出的闭合环
    polygons = list(polygonize(noded_lines))

    if not polygons:
        # print("未发现闭合区域。")
        return gpd.GeoDataFrame(geometry=[], crs=target_crs)

    # 5. 包装成 GeoDataFrame
    grid_gdf = gpd.GeoDataFrame(geometry=polygons, crs=target_crs)

    # 6. [可选] 空间过滤：只保留在大图框内的网格
    if big_plot_gdf is not None:
        big_plot_3857 = big_plot_gdf.to_crs(target_crs)
        # 仅保留中心点在种植区内的网格，或者进行 clip
        grid_gdf = gpd.clip(grid_gdf, big_plot_3857)

    # 过滤掉面积过小的异常碎屑 (例如 < 1平方米)
    grid_gdf = grid_gdf[grid_gdf.geometry.area > 1.0].reset_index(drop=True)

    grid_gdf = grid_gdf.explode(index_parts=False)
    grid_gdf = grid_gdf[grid_gdf.geometry.type.isin(['Polygon', 'MultiPolygon'])]

    # print(f"成功拓扑出 {len(grid_gdf)} 个闭合网格。")
    return grid_gdf.to_crs(lines_gdf.crs)

# --- 4. 结果合并与保存 ---
def extract_lines(input_path, simplify_tol=0.05):
    """
    运行两种算法并合并最终的 LineString 结果
    """
    # print("运行算法 1 (Hough)...")
    # gdf1 = extract_lines1(data, meta)
    # # print("运行算法 2 (LSD)...")
    # gdf2 = extract_lines2(data, meta)

    # 暂不用复杂线性提取
    data, meta = downsample_tif_in_memory(input_path, scale_factor=0.1)
    gdf1 = extract_lines1(data, meta, line_thickness=0.25, gap_to_break=0.3)
    # # 2. 运行第二个算法 (LSD)
    # gdf2 = extract_lines2(data, meta, line_thickness=0.25, min_pixel_length=20)
    #
    # results = []
    # if gdf1 is not None and not gdf1.empty: results.append(gdf1)
    # if gdf2 is not None and not gdf2.empty: results.append(gdf2)
    #
    # if not results:
    #     print("未检测到有效直线。")
    #     return
    #
    # # 合并、去重、缝合
    # combined_gdf = gpd.GeoDataFrame(pd.concat(results, ignore_index=True), crs=meta['crs'])

    combined_gdf = gdf1
    # 空间拓扑合并逻辑
    final_union = unary_union(combined_gdf.geometry.tolist())
    final_merged = linemerge(final_union)

    # 包装回列表
    if isinstance(final_merged, LineString):
        final_list = [final_merged]
    elif hasattr(final_merged, 'geoms'):
        final_list = list(final_merged.geoms)
    else:
        final_list = [final_merged]

    gdf_final = gpd.GeoDataFrame({'geometry': final_list}, crs=meta['crs'])

    # 几何简化与长度过滤
    gdf_final['geometry'] = gdf_final.geometry.simplify(simplify_tol)
    gdf_final = gdf_final[gdf_final.geometry.length > 0.5]  # 过滤掉极短残留

    # gdf_final = filter_isolated_lines(gdf_final, min_neighbors=1, tolerance=0.1)
    return gdf_final.to_crs("EPSG:3857")


import geopandas as gpd
from shapely.ops import snap, linemerge, unary_union

def merge_and_filter_lines(gdf, tolerance=0.1, min_length=0.5):
    """
    1. 在指定容差内将断开的线段端点对齐 (Snap)
    2. 将对齐后的线段合并为长线 (LineMerge)
    3. 过滤掉长度小于阈值的线段 (Length Filter)
    """
    if gdf.empty:
        return gdf

    # --- 步骤 1: 提取所有几何体并进行自对齐 (Self-Snap) ---
    # 这一步是解决“视觉相连但坐标微差”的关键
    combined_geom = gdf.geometry.unary_union
    snapped_geom = snap(combined_geom, combined_geom, tolerance=tolerance)

    # --- 步骤 2: 真正缝合线段 ---
    # linemerge 会将首尾相接的 LineString 合并为一条长的 LineString
    merged_geom = linemerge(snapped_geom)

    # --- 步骤 3: 转换回 GeoDataFrame 并打散 (Explode) ---
    # 合并后可能得到 MultiLineString，需要炸开成单行记录
    new_gdf = gpd.GeoDataFrame(geometry=[merged_geom], crs=gdf.crs)
    new_gdf = new_gdf.explode(index_parts=False).reset_index(drop=True)

    # --- 步骤 4: 长度过滤 ---
    # 剔除掉那些合并后依然很短的碎线
    filtered_gdf = new_gdf[new_gdf.geometry.length > min_length].copy()

    return filtered_gdf.reset_index(drop=True)

# 使用示例：