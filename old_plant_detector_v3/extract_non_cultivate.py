from generate_small_plot import generate_small_plot_main
from extract_cultivate import process_enhanced_plant_region

import geopandas as gpd
from shapely.ops import unary_union
import warnings
from shapely.errors import ShapelyDeprecationWarning

# 1. 禁用标准的 Python 警告
warnings.filterwarnings("ignore")

# 2. 专门针对 Shapely 的警告（有时 filterwarnings 过滤不干净）
warnings.filterwarnings("ignore", category=ShapelyDeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

def subtract_features_from_bigplot(small_plot_gdf, plant_region_gdf, area_threshold=2.0):
    """
    功能：从大图框中减去线(已是面状)和种植区，分离碎块并删除小面积部分。
    :param big_plot_path: 字符串路径
    :param lines_gdf: 传入的 GeoDataFrame (已是面状要素)
    :param plant_region_gdf: 传入的 GeoDataFrame (面)
    :param area_threshold: 面积阈值（平方米），小于此值的碎块将被删除
    """
    target_crs = "EPSG:3857"

    # 确保大图框合并为一个整体几何对象进行减法
    small_plot_gdf_geom = small_plot_gdf.geometry.make_valid().unary_union
    plant_region_gdf_geom = plant_region_gdf.geometry.make_valid().unary_union

    # 执行减法
    final_geom = small_plot_gdf_geom.difference(plant_region_gdf_geom)

    # 4. 分离多部件要素 (Explode)
    # 减法后可能会产生多个不相连的区域，将其拆分为独立的行
    # print("正在分离多部件要素...")
    result_gdf = gpd.GeoDataFrame(geometry=[final_geom], crs=target_crs)
    result_gdf = result_gdf.explode(index_parts=False).reset_index(drop=True)

    # 5. 过滤掉面积过小的碎块
    if not result_gdf.empty:
        # print(f"正在过滤面积小于 {area_threshold} 平方米的碎块...")
        # 此时投影为 3857，area 单位为平方米
        result_gdf = result_gdf[result_gdf.geometry.area >= area_threshold].copy()

    # 6. 最终清理：确保只返回有效多边形
    result_gdf = result_gdf[
        (result_gdf.geometry.notnull()) &
        (~result_gdf.geometry.is_empty) &
        (result_gdf.geometry.type.isin(['Polygon', 'MultiPolygon']))
    ]

    print(f"处理完成。剩余有效区块数量: {len(result_gdf)}")
    return result_gdf

input_path = r'F:\飞鸟\20260205印尼算法\DJI_20251124091120_544C1_PC3\DJI_20251124091120_544C1_PC3.tif'
big_plot_path = r'F:\飞鸟\20260205印尼算法\DJI_20251124091120_544C1_PC3\DJI_20251124091120_544C1_PC3 Plot Smoothed.shp'
points_path = r'F:\飞鸟\20260205印尼算法\DJI_20251124091120_544C1_PC3\DJI_20251124091120_544C1_PC3_points_test.shp'


big_plot_gdf = gpd.read_file(big_plot_path).to_crs("EPSG:3857")
points_gdf = gpd.read_file(points_path).to_crs("EPSG:3857")

import os
output_path = r'F:\飞鸟\20260205印尼算法\results_check7'
if not os.path.exists(output_path): os.makedirs(output_path)

small_plot,lines_gdf = generate_small_plot_main(input_path, big_plot_gdf, scale=0.1)
small_plot.to_file(os.path.join(output_path,'small_plot2.shp'), encoding='utf-8')
lines_gdf.to_file(os.path.join(output_path,'lines.shp'), encoding='utf-8')
cultivate_region = process_enhanced_plant_region(input_path, points_gdf, big_plot_gdf, buffer_dist=0.3)
cultivate_region.to_file(os.path.join(output_path,'cultivate_region.shp'), encoding='utf-8')
results = subtract_features_from_bigplot(small_plot, cultivate_region, area_threshold=2.0)
results.to_file(os.path.join(output_path,'results.shp'), encoding='utf-8')


