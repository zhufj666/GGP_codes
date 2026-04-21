import tifffile as tiff
import matplotlib.pyplot as plt
import matplotlib
from scipy import ndimage  # 用于形态学处理
import rasterio
from rasterio.features import shapes, rasterize
import geopandas as gpd
from shapely.geometry import Polygon, shape
import numpy as np
from scipy.ndimage import label
import warnings
import os
# 忽略所有警告
warnings.filterwarnings("ignore")
# 如果你想彻底一点（屏蔽底层 C 库发出的警告）
os.environ['PYTHONWARNINGS'] = 'ignore'

def mask_to_shapefile_fast(tif_path, min_area=100, morphology_size=3, max_green_ratio=0.3):
    with rasterio.open(tif_path) as src:
        # 1. 快速读取与计算掩码
        red, green, blue = src.read(1), src.read(2), src.read(3)
        initial_mask = ((red > green) & (red > blue)).astype(np.uint8)

        # 2. 形态学处理
        struct = np.ones((morphology_size, morphology_size))
        mask = ndimage.binary_closing(initial_mask, structure=np.ones((morphology_size * 2, morphology_size * 2)))
        mask = ndimage.binary_opening(mask, structure=struct).astype(np.uint8)

        # 3. 核心优化：连通域标记 (不需要转矢量就能统计)
        # labeled_array: 每个像素点的值就是它所属连通域的 ID
        # num_features: 总共有多少个独立连通域
        labeled_array, num_features = label(mask)

        if num_features == 0:
            return None

        # 4. 向量化统计
        # 计算每个 ID 对应的像素总数 (面积)
        all_counts = np.bincount(labeled_array.ravel())

        # 计算每个 ID 内部绿波段占优的像素数
        is_green_dominant = (green > red) & (green > blue)
        green_counts = np.bincount(labeled_array.ravel(), weights=is_green_dominant.ravel())

        # 5. 生成筛选掩码
        # 排除 ID=0 (背景)，计算比例并判断面积
        pixel_indices = np.arange(num_features + 1)
        area_mask = all_counts > min_area

        # 避免除以 0
        with np.errstate(divide='ignore', invalid='ignore'):
            ratios = green_counts / all_counts
        ratio_mask = ratios <= max_green_ratio

        # 最终保留的 ID 列表
        keep_ids = pixel_indices[area_mask & ratio_mask & (pixel_indices > 0)]

        # 6. 将保留的 ID 重新映射回二值图进行矢量化
        # 只保留 keep_ids 列表里的像素，其余变回 0
        final_mask = np.where(np.isin(labeled_array, keep_ids), 1, 0).astype(np.uint8)

        # 7. 栅格转矢量 (此时已经是过滤干净的数据，速度极快)
        transform = src.transform
        crs = src.crs
        results = (
            {'properties': {'area': float(all_counts[int(v)])}, 'geometry': s}
            for i, (s, v) in enumerate(shapes(final_mask, mask=(final_mask == 1), transform=transform))
        )

        gdf = gpd.GeoDataFrame.from_features(list(results), crs=crs)
        return gdf


def post_process_gdf(src_gdf, overlay_shp_path, min_short_side=1.0):
    """
    第二步：空间覆盖筛选与最小外包矩形过滤
    """
    if src_gdf.empty:
        print("输入 GDF 为空，跳过后续处理。")
        return src_gdf

    # 1. 加载范围限制 shp
    gdf_overlay = gpd.read_file(overlay_shp_path)

    # 统一坐标系
    if src_gdf.crs != gdf_overlay.crs:
        gdf_overlay = gdf_overlay.to_crs(src_gdf.crs)

    # 2. 空间筛选：完全包含在 overlay 区域内
    combined_overlay = gdf_overlay.unary_union
    gdf_filtered = src_gdf[src_gdf.geometry.within(combined_overlay)].copy()

    if gdf_filtered.empty:
        print("筛选后无剩余矢量。")
        return gdf_filtered

    # 3. 计算最小外包矩形的最短边
    def get_min_side(geom):
        mbr = geom.minimum_rotated_rectangle
        if not isinstance(mbr, Polygon): return 0
        x, y = mbr.exterior.coords.xy
        # 计算前两条邻边的长度
        d1 = np.sqrt((x[0] - x[1]) ** 2 + (y[0] - y[1]) ** 2)
        d2 = np.sqrt((x[1] - x[2]) ** 2 + (y[1] - y[2]) ** 2)
        return min(d1, d2)

    gdf_filtered['short_side'] = gdf_filtered.geometry.apply(get_min_side)

    # 4. 短边阈值过滤
    gdf_final = gdf_filtered[gdf_filtered['short_side'] >= min_short_side].copy()

    # 整理 ID
    gdf_final['poly_id'] = range(1, len(gdf_final) + 1)
    return gdf_final[['poly_id', 'area', 'geometry']]

# 调用函数
tif_path = r"B:\BaiduNetdiskDownload\植株数量\DJI_20260121102801_523G1_PC2\DJI_20260121102801_523G1_PC2.tif"
dikuai_path = r"B:\BaiduNetdiskDownload\植株数量\DJI_20260121102801_523G1_PC2\DJI_20260121102801_523G1_PC2 Plot Smoothed.shp"
result_path = r"B:\BaiduNetdiskDownload\植株数量\DJI_20260121102801_523G1_PC2\result.shp"
result_path2 = r"B:\BaiduNetdiskDownload\植株数量\DJI_20260121102801_523G1_PC2\result2.shp"

gdf = mask_to_shapefile_fast(tif_path, min_area=0.5, morphology_size=4, max_green_ratio=0.2)
gdf2 = post_process_gdf(gdf, dikuai_path, min_short_side=1.5) #后处理
gdf2.to_file(result_path2, encoding='utf-8')