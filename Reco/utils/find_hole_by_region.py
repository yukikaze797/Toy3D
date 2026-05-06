import numpy as np
import math
from shapely.geometry import Point, Polygon
from collections import defaultdict
import heapq
from slice_mesh import distance, load_mesh, region_growing_find_all_surfaces, find_hole_candidate_regions_by_slice
from slice_mesh import calculate_region_center, slice_mesh_with_connected_contours_fixed,get_region_boundary_as_lines_3d_direct
from slice_mesh import project_lines_to_2d_with_basis, force_close_line, reconstruct_2d_contours
import open3d as o3d
from slice_mesh import assign_colors_to_region_num
from slice_mesh import visualize_hole_candidate_regions,find_hole_candidate_regions_by_slice_with_boundary_filtering
from slice_mesh import generate_region,setup_logging
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
import os
import time
from stl import mesh


# 全局常量定义
def analyze_holes_in_all_region_slices(stl_file_path=r"D:\Code\Test_SAMPLE\Slope.STL", slice_offset=0.0, log_file_path=None):
    """
    加载STL，找到所有连通域，对每个连通域进行一次切片，
    并分析切片结果中是否存在孔洞（即多边形的内环）。
    最后打印出所有包含孔洞的区域ID及其详细信息。

    :param stl_file_path: STL文件路径
    :param slice_offset: 切片偏移量 (mm)
    :param log_file_path: 日志文件路径
    """
    if log_file_path is None:
        log_file_path = f"hole_analysis_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logger = setup_logging(log_file_path)
    logger.info(f"[所有连通域孔洞分析] 开始处理，偏移量: {slice_offset} mm")
    start_time = time.time()

    # 1. 加载原始STL模型 (兼容处理)
    original_mesh_o3d = None
    stl_mesh_for_analysis = None
    
    original_mesh_o3d, stl_mesh_for_analysis = load_mesh(stl_file_path=stl_file_path)

    logger.info("✅ STL 文件加载完成，开始连通域分析。")

    # 3. 对原始STL格式进行连通域生长分析
    all_regions = region_growing_find_all_surfaces(stl_mesh_for_analysis, angle_threshold_deg=1.0)
    
    if not all_regions:
        logger.info("❌ 未找到任何连通区域，退出。")
        return

    logger.info(f"--- 找到 {len(all_regions)} 个连通区域 ---")

    # 4. 初始化存储孔洞信息的列表
    regions_with_holes = []

    # 5. 遍历所有区域进行切片和孔洞分析
    for i, region in enumerate(all_regions):
        logger.info(f"  正在处理区域 #{region['id']} (面数: {region['face_count']}, 面积: {region['total_area']:.2f})")
        
        region_face_indices = region['face_indices']
        # **应用法向量修正**
        region_normal = -region['normal']

        # --- 计算区域的质心作为基准平面原点 ---
        region_vertices_set = set()
        for face_idx in region_face_indices:
            face_tri = stl_mesh_for_analysis.vectors[face_idx]
            for vertex in face_tri:
                region_vertices_set.add(tuple(vertex))
        region_vertices_array = np.array(list(region_vertices_set))
        base_origin = np.mean(region_vertices_array, axis=0)
        # ----------------------------------------

        current_origin = base_origin + region_normal * slice_offset

        # --- 执行切片 (对整个模型切片) ---
        slice_lines_3d, _ = slice_mesh_with_connected_contours_fixed(
            original_mesh_o3d, 
            region_normal, 
            current_origin, 
            faces_to_check=None # 对整个模型切片
        )
        logger.debug(f"      -> 沿法向量 {region_normal} 对整个模型切片，获得 {len(slice_lines_3d)} 条切片线。")

        if not slice_lines_3d:
            logger.debug(f"      -> 区域 #{region['id']} 切片结果为空，无孔洞分析。")
            continue # 跳过此区域

        # 6. 投影到2D
        projected_lines_2d = project_lines_to_2d_with_basis(slice_lines_3d, region_normal, current_origin)
        
        # 7. 强制闭合线条
        processed_lines_2d = [force_close_line(line, tolerance=1e-4) for line in projected_lines_2d]

        # 8. 轮廓重建
        resolution = 0.01 # 可以根据需要调整
        logger.debug(f"      -> 开始轮廓重建，容差: {resolution}, 最小面积: {resolution**2}")
        contour_result = reconstruct_2d_contours(processed_lines_2d, tolerance=resolution, min_area=resolution**2)
        polygons = contour_result['polygons']
        logger.debug(f"      -> 轮廓重建完成，得到 {len(polygons)} 个多边形。")

        # 9. 检查孔洞
        holes_found_in_this_region = False
        hole_details_for_this_region = {
            'region_id': region['id'],
            'face_count': region['face_count'],
            'total_area': region['total_area'],
            'slice_offset_used': slice_offset,
            'polygon_count': len(polygons),
            'holes': [] # 存储每个有多边形内环的详细信息
        }

        for poly_index, poly in enumerate(polygons):
            if poly.interiors: # 如果这个多边形有内环
                holes_found_in_this_region = True
                hole_info = {
                    'polygon_index': poly_index,
                    'exterior_area': poly.area,
                    'hole_count': len(poly.interiors),
                    'hole_areas': [h.area for h in poly.interiors],
                    'exterior_coords_count': len(list(poly.exterior.coords)),
                    'interior_coords_counts': [len(list(h.coords)) for h in poly.interiors]
                }
                hole_details_for_this_region['holes'].append(hole_info)

        # 10. 如果此区域发现了孔洞，添加到总列表
        if holes_found_in_this_region:
            regions_with_holes.append(hole_details_for_this_region)
            logger.info(f"      -> ✅ 区域 #{region['id']} 中发现孔洞！")

    # 11. 分析完成，打印结果
    end_time = time.time()
    elapsed_time = end_time - start_time
    logger.info(f"\n所有连通域孔洞分析完成。总耗时: {elapsed_time:.2f} 秒")

    if not regions_with_holes:
        print("\n✅ 分析完成，未在任何区域的切片中发现孔洞。")
        logger.info("  -> 未发现任何包含孔洞的区域。")
    else:
        print(f"\n✅ 分析完成！共在 {len(regions_with_holes)} 个区域的切片中发现孔洞。详细信息如下：")
        logger.info(f"  -> 共发现 {len(regions_with_holes)} 个包含孔洞的区域。")
        
        for hole_detail in regions_with_holes:
            print(f"\n--- 区域 #{hole_detail['region_id']} ---")
            print(f"  面数量: {hole_detail['face_count']}")
            print(f"  区域面积: {hole_detail['total_area']:.4f}")
            print(f"  使用偏移量: {hole_detail['slice_offset_used']}")
            print(f"  重建多边形数量: {hole_detail['polygon_count']}")
            print(f"  包含孔洞的多边形详情:")
            for hole in hole_detail['holes']:
                print(f"    - 多边形索引 {hole['polygon_index']}: {hole['hole_count']} 个孔, 外边界面积 {hole['exterior_area']:.4f}")
                print(f"      孔面积: {[f'{a:.4f}' for a in hole['hole_areas']]}")
                print(f"      外边界点数: {hole['exterior_coords_count']}, 内边界点数: {hole['interior_coords_counts']}")


def find_hole_candidate(all_regions,stl_mesh_for_analysis,original_mesh_o3d,logger,offset=0.1,):
    start_time = time.time()
    regions_with_holes = []

    # 5. 遍历所有区域进行切片和孔洞分析
    for i, region in enumerate(all_regions):
        logger.info(f"  正在处理区域 #{region['id']} (面数: {region['face_count']}, 面积: {region['total_area']:.2f})")
        
        region_face_indices = region['face_indices']
        # **应用法向量修正**
        region_normal = -region['normal']

        # --- 计算区域的质心作为基准平面原点 ---
        region_vertices_set = set()
        for face_idx in region_face_indices:
            face_tri = stl_mesh_for_analysis.vectors[face_idx]
            for vertex in face_tri:
                region_vertices_set.add(tuple(vertex))
        region_vertices_array = np.array(list(region_vertices_set))
        base_origin = np.mean(region_vertices_array, axis=0)
        # ----------------------------------------

        current_origin = base_origin + region_normal * offset

        # --- 执行切片 (对整个模型切片) ---
        slice_lines_3d, _ = slice_mesh_with_connected_contours_fixed(
            original_mesh_o3d, 
            region_normal, 
            current_origin, 
            faces_to_check=None # 对整个模型切片
        )
        logger.debug(f"      -> 沿法向量 {region_normal} 对整个模型切片，获得 {len(slice_lines_3d)} 条切片线。")

        if not slice_lines_3d:
            logger.debug(f"      -> 区域 #{region['id']} 切片结果为空，无孔洞分析。")
            continue # 跳过此区域

        # 6. 投影到2D
        projected_lines_2d = project_lines_to_2d_with_basis(slice_lines_3d, region_normal, current_origin)
        
        # 7. 强制闭合线条
        processed_lines_2d = [force_close_line(line, tolerance=1e-4) for line in projected_lines_2d]

        # 8. 轮廓重建
        resolution = 0.01 # 可以根据需要调整
        logger.debug(f"      -> 开始轮廓重建，容差: {resolution}, 最小面积: {resolution**2}")
        contour_result = reconstruct_2d_contours(processed_lines_2d, tolerance=resolution, min_area=resolution**2)
        polygons = contour_result['polygons']
        logger.debug(f"      -> 轮廓重建完成，得到 {len(polygons)} 个多边形。")

        # 9. 检查孔洞
        holes_found_in_this_region = False
        hole_details_for_this_region = {
            'region_id': region['id'],
            'face_count': region['face_count'],
            'total_area': region['total_area'],
            'slice_offset_used': offset,
            'polygon_count': len(polygons),
            'holes': [] # 存储每个有多边形内环的详细信息
        }

        for poly_index, poly in enumerate(polygons):
            if poly.interiors: # 如果这个多边形有内环
                holes_found_in_this_region = True
                hole_info = {
                    'polygon_index': poly_index,
                    'exterior_area': poly.area,
                    'hole_count': len(poly.interiors),
                    'hole_areas': [h.area for h in poly.interiors],
                    'exterior_coords_count': len(list(poly.exterior.coords)),
                    'interior_coords_counts': [len(list(h.coords)) for h in poly.interiors]
                }
                hole_details_for_this_region['holes'].append(hole_info)

        # 10. 如果此区域发现了孔洞，添加到总列表
        if holes_found_in_this_region:
            regions_with_holes.append(hole_details_for_this_region)
            logger.info(f"      -> ✅ 区域 #{region['id']} 中发现孔洞！")

    # 11. 分析完成，打印结
    return regions_with_holes


def generate_hole_and_depth_candidates(hole_candidates, all_regions):
    """
    生成孔洞候选集和深度追踪候选集
    Input: hole_candidates (来自find_hole_candidate), all_regions
    Output: A_set (孔洞区域), B_set (深度追踪目标)
    """
    print(f"🎯 生成孔洞和深度候选集...")
    
    # A_set: 包含孔洞的区域ID集合
    A_set = {candidate['region_id'] for candidate in hole_candidates}
    
    # B_set: 所有其他区域（用于深度追踪）
    all_region_ids = {region['id'] for region in all_regions}
    B_set = all_region_ids - A_set
    
    print(f"   ✅ A_set (孔洞区域): {len(A_set)} 个")
    print(f"   ✅ B_set (深度追踪目标): {len(B_set)} 个")
    
    return A_set, B_set

def select_base_hole_region(A_set, all_regions):
    """
    从A_set中选择基准孔洞区域
    Input: A_set, all_regions
    Output: 基准区域对象
    """
    print(f"🎯 选择基准孔洞区域...")
    
    if not A_set:
        print("   ❌ A_set为空，无法选择基准区域")
        return None
    
    # 选择A_set中面积最大的区域作为基准（或者第一个）
    A_set_list = list(A_set)
    
    # 找到对应的区域对象
    for region in all_regions:
        if region['id'] in A_set_list:
            print(f"   ✅ 选择基准区域: ID {region['id']}, 面数 {region['face_count']}, 面积 {region['total_area']:.4f}")
            return region
    
    return None

def build_local_coordinate_system(normal, negative_normal):
    """
    构建局部坐标系
    Input: normal, negative_normal
    Output: coordinate_system (目前简化返回法向量信息)
    """
    print(f"🎯 构建局部坐标系...")
    
    # 这里可以构建完整的坐标系，目前简化处理
    coordinate_system = {
        'normal': normal,
        'negative_normal': negative_normal
    }
    
    print(f"   ✅ 坐标系构建完成")
    return coordinate_system

def project_region_to_2D(region, coordinate_system, original_mesh_o3d, stl_mesh_for_analysis, offset=0.1):
    """
    将区域投影到2D
    Input: region, coordinate_system, mesh objects, offset
    Output: projection_result (包含外环、内环等)
    """
    print(f"   📐 投影区域 {region['id']} 到2D...")
    
    region_face_indices = region['face_indices']
    region_normal = -region['normal']

    # 计算区域的质心作为基准平面原点
    region_vertices_set = set()
    for face_idx in region_face_indices:
        face_tri = stl_mesh_for_analysis.vectors[face_idx]
        for vertex in face_tri:
            region_vertices_set.add(tuple(vertex))
    region_vertices_array = np.array(list(region_vertices_set))
    base_origin = np.mean(region_vertices_array, axis=0)
    current_origin = base_origin + region_normal * offset

    # 执行切片
    slice_lines_3d, _ = slice_mesh_with_connected_contours_fixed(
        original_mesh_o3d, 
        region_normal, 
        current_origin, 
        faces_to_check=None
    )

    if not slice_lines_3d:
        print(f"   ❌ 区域 {region['id']} 切片失败")
        return {'outer_loop': None, 'inner_loops': [], 'all_polygons': []}

    # 投影到2D
    projected_lines_2d = project_lines_to_2d_with_basis(slice_lines_3d, region_normal, current_origin)
    
    # 强制闭合线条
    processed_lines_2d = [force_close_line(line, tolerance=1e-4) for line in projected_lines_2d]

    # 轮廓重建
    resolution = 0.01
    contour_result = reconstruct_2d_contours(processed_lines_2d, tolerance=resolution, min_area=resolution**2)
    polygons = contour_result['polygons']

    # 分离外环和内环
    outer_loops = []
    inner_loops = []
    
    for poly in polygons:
        if poly.exterior:
            outer_loops.append(poly.exterior)
        for interior in poly.interiors:
            inner_loops.append(interior)
    
    projection_result = {
        'outer_loop': outer_loops[0] if outer_loops else None,
        'inner_loops': inner_loops,
        'all_polygons': polygons
    }
    
    print(f"   ✅ 投影完成: 外环{'存在' if projection_result['outer_loop'] else '不存在'}, 内环数量 {len(inner_loops)}")
    return projection_result

def compute_centroid(shape):
    """
    计算形状的质心
    """
    if hasattr(shape, 'coords'):
        coords = list(shape.coords)
        x_coords = [p[0] for p in coords]
        y_coords = [p[1] for p in coords]
        return Point(sum(x_coords)/len(x_coords), sum(y_coords)/len(y_coords))
    else:
        # 如果是Point对象，直接返回
        return shape


def initialize_paths(inner_loops):
    """
    初始化孔洞路径
    Input: inner_loops (内环列表)
    Output: paths (每个内环对应一个空列表)
    """
    print(f"🎯 初始化 {len(inner_loops)} 条孔洞路径...")
    
    paths = [[] for _ in range(len(inner_loops))]
    print(f"   ✅ 路径初始化完成: {len(paths)} 条路径")
    
    return paths

def compute_distance_with_mesh(region1, region2, stl_mesh_for_analysis):
    """
    使用STL网格计算两个区域之间的距离
    """
    # 使用区域面片的顶点计算重心
    region1_vertices = set()
    for face_idx in region1['face_indices']:
        face_tri = stl_mesh_for_analysis.vectors[face_idx]
        for vertex in face_tri:
            region1_vertices.add(tuple(vertex))
    region1_array = np.array(list(region1_vertices))
    center1 = np.mean(region1_array, axis=0)
    
    region2_vertices = set()
    for face_idx in region2['face_indices']:
        face_tri = stl_mesh_for_analysis.vectors[face_idx]
        for vertex in face_tri:
            region2_vertices.add(tuple(vertex))
    region2_array = np.array(list(region2_vertices))
    center2 = np.mean(region2_array, axis=0)
    
    distance = np.linalg.norm(center1 - center2)
    return distance



def compute_distance(region1, region2):
    """
    计算两个区域之间的距离（例如重心距离）
    """
    # 简化计算：使用区域重心之间的距离
    region1_vertices = set()
    for face_idx in region1['face_indices']:
        face_tri = region1['vectors'][face_idx]
        for vertex in face_tri:
            region1_vertices.add(tuple(vertex))
    region1_array = np.array(list(region1_vertices))
    center1 = np.mean(region1_array, axis=0)
    
    region2_vertices = set()
    for face_idx in region2['face_indices']:
        face_tri = region2['vectors'][face_idx]
        for vertex in face_tri:
            region2_vertices.add(tuple(vertex))
    region2_array = np.array(list(region2_vertices))
    center2 = np.mean(region2_array, axis=0)
    
    distance = np.linalg.norm(center1 - center2)
    return distance
def dynamic_matching_loop(A0, A_set, B_set, all_regions, origin_mesh_o3d, stl_mesh_for_analysis, 
                         F_A0, loop_0, inner_loops_0, centroids_0, hole_paths):
    """
    动态匹配循环 - 核心追踪逻辑
    """
    print(f"\n🔍 Step 6: 开始动态匹配循环...")
    
    # 创建区域映射
    region_map = {region['id']: region for region in all_regions}
    
    # 当前处理层初始化
    current_layer = A0
    current_depth_index = 0
    
    # 距离容差和空间容差（这些应该是全局常量）
    area_tolerance = 10.0  # 面积容差
    spatial_tolerance = 5.0  # 空间容差
    
    iteration_count = 0
    max_iterations = 50  # 防止无限循环
    
    while B_set and any(len(path) == 0 for path in hole_paths) and iteration_count < max_iterations:
        iteration_count += 1
        print(f"\n   🔄 迭代 {iteration_count}:")
        
        matched_B = None
        matched_hole_index = -1
        
        # 从 B_set 中查找下一个可能的延续层
        for B_j_id in list(B_set):  # 转换为列表避免迭代时修改集合
            B_j = region_map[B_j_id]
            
            # 投影 B_j 到与 A0 相同的坐标系 F(A0)
            F_Bj_projection = project_region_to_2D(B_j, F_A0, origin_mesh_o3d, stl_mesh_for_analysis, offset=0.1)
            ex_loop_Bj = F_Bj_projection['outer_loop']
            
            if ex_loop_Bj is None:
                continue
            
            # 检查强约束：几何守恒
            expected_total_area = calculate_area(loop_0) if loop_0 is not None else 0
            actual_available_area = calculate_area(ex_loop_Bj)
            
            area_diff = abs(expected_total_area - actual_available_area)
            
            if area_diff < area_tolerance:
                # 检查弱约束：质心接近
                for i, centroid_i in enumerate(centroids_0):
                    if len(hole_paths[i]) == 0:  # 只处理尚未追踪的路径
                        candidate_centroid = compute_centroid(ex_loop_Bj)
                        dist_to_centroid = distance(centroid_i, candidate_centroid)
                        
                        if dist_to_centroid < spatial_tolerance:
                            matched_B = B_j
                            matched_hole_index = i
                            break  # 找到匹配的孔洞索引，跳出内层循环
                            
                    if matched_B is not None:
                        break  # 找到匹配的 B_j，跳出外层循环
            
            if matched_B is not None:
                break
        
        if matched_B is None:
            print(f"     ❌ 本轮未找到满足条件的匹配，停止追踪")
            break
        
        print(f"     ✅ 找到匹配: ID {matched_B['id']}, 对应孔洞索引 {matched_hole_index}")
        
        # Step 6: 计算当前层深度
        depth_value = compute_distance_with_mesh(current_layer, matched_B, stl_mesh_for_analysis)
        hole_paths[matched_hole_index].append(depth_value)
        
        print(f"     📏 计算深度: {depth_value:.4f}, 路径长度: {len(hole_paths[matched_hole_index])}")
        
        # Step 7: 动态更新集合
        B_set.remove(matched_B['id'])  # 从 B_set 移除已匹配的 B(j)
        A_set.discard(matched_B['id'])  # 从 A_set 移除（如果 B(j) 同时属于 A_set）
        
        print(f"     🗂️ 更新集合: B_set剩余 {len(B_set)}, A_set剩余 {len(A_set)}")
        
        # Step 8: 更新当前层，继续下一轮
        current_layer = matched_B
        current_depth_index += 1
        
        # 如果所有路径都已填充，提前结束
        if all(len(path) > 0 for path in hole_paths):
            print(f"     🎯 所有路径均已填充，提前结束追踪")
            break
    
    print(f"\n   ✅ 动态匹配循环结束，总共进行了 {iteration_count} 次迭代")
    
    return hole_paths

def calculate_area(shape):
    """
    计算形状的面积
    """
    if shape is None:
        return 0
    
    try:
        if hasattr(shape, 'area'):
            return shape.area
        elif hasattr(shape, 'coords'):
            from shapely.geometry import Polygon
            coords = list(shape.coords)
            if len(coords) >= 3:
                poly = Polygon(coords)
                return poly.area
    except:
        pass
    
    return 0
def distance(point1, point2):
    """
    计算两点间的欧几里得距离
    """
    return ((point1.x - point2.x)**2 + (point1.y - point2.y)**2)**0.5


def main():
    stl_path = r"D:\Code\Test_SAMPLE\hole_on_slope.STL"
    log_file_path = 'find_hole_by_region.py'
    logger = setup_logging(log_file_path=log_file_path)
    origin_mesh_o3d, stl_mesh_for_analysis = load_mesh(stl_file_path=stl_path)
    
    all_regions = region_growing_find_all_surfaces(stl_mesh=stl_mesh_for_analysis, angle_threshold_deg=1.0)
    all_regions = sorted(all_regions, key=lambda x: x['total_area'], reverse=True)
    
    hole_candidates = find_hole_candidate(
        all_regions=all_regions,
        stl_mesh_for_analysis=stl_mesh_for_analysis,
        original_mesh_o3d=origin_mesh_o3d,
        logger=logger,
        offset=0.1
    )
    
    print(f"\n✅ 孔洞候选分析完成，找到 {len(hole_candidates)} 个带孔区域")
    
    # # Step 1: 生成候选集
    # print(f"\n🔍 Step 1: 生成孔洞和深度候选集...")
    # A_set, B_set = generate_hole_and_depth_candidates(hole_candidates, all_regions)
    
    # # Step 2: 选取基准孔洞区域
    # print(f"\n🔍 Step 2: 选取基准孔洞区域...")
    # A0 = select_base_hole_region(A_set, all_regions)
    # if A0 is None:
    #     print("❌ 无法选择基准区域，程序终止")
    #     return
    
    # # Step 3: 构建局部坐标系
    # print(f"\n🔍 Step 3: 构建局部坐标系...")
    # F_A0 = build_local_coordinate_system(A0['normal'], -A0['normal'])
    
    # # Step 4: 投影A0，获取内环及其质心
    # print(f"\n🔍 Step 4: 投影基准区域并获取内环...")
    # F_A0_projection = project_region_to_2D(A0, F_A0, origin_mesh_o3d, stl_mesh_for_analysis, offset=0.1)
    # loop_0 = F_A0_projection['outer_loop']
    # inner_loops_0 = F_A0_projection['inner_loops']
    # centroids_0 = [compute_centroid(inner) for inner in inner_loops_0]
    
    # print(f"   基准区域投影: 外环{'存在' if loop_0 else '不存在'}, 内环数量 {len(inner_loops_0)}")
    
    # # Step 5: 初始化路径
    # print(f"\n🔍 Step 5: 初始化孔洞路径...")
    # hole_paths = initialize_paths(inner_loops_0)
    
    # print(f"\n✅ 初始设置完成！")
    # print(f"   - 基准区域: ID {A0['id']}")
    # print(f"   - 内环数量: {len(inner_loops_0)}")
    # print(f"   - 初始化路径: {len(hole_paths)} 条")
    # print(f"   - 待追踪区域: {len(B_set)} 个")
    
    # # Step 6: 动态匹配循环
    # final_hole_paths = dynamic_matching_loop(
    #     A0, A_set.copy(), B_set.copy(), all_regions, 
    #     origin_mesh_o3d, stl_mesh_for_analysis, 
    #     F_A0, loop_0, inner_loops_0, centroids_0, hole_paths
    # )
    
    # # Step 7: 输出结果
    # print(f"\n📊 最终结果:")
    # for i, path in enumerate(final_hole_paths):
    #     print(f"   - 路径 {i+1}: {len(path)} 个深度点 -> {path}")
    # # 计算最终的详细结果
    # print(f"\n🎯 详细追踪结果:")
    # base_region = A0  # 基准区域
    # tracked_regions = []  # 存储被追踪的区域ID

    # # 获取追踪的区域（包括基准区域和后续匹配的区域）
    # tracked_regions.append(base_region['id'])

    # # 重新执行匹配过程来获取完整轨迹
    # current_layer = A0
    # temp_B_set = B_set.copy()  # 临时B_set用于重建轨迹
    # region_map = {region['id']: region for region in all_regions}

    # # 重新执行匹配来获取完整轨迹
    # trajectory_regions = [A0]
    # current_layer = A0
    # max_steps = 100  # 防止无限循环
    # steps = 0

    # while temp_B_set and steps < max_steps:
    #     matched_B = None
    #     for B_j_id in list(temp_B_set):
    #         B_j = region_map[B_j_id]
            
    #         # 投影 B_j 到与 A0 相同的坐标系 F(A0)
    #         F_Bj_projection = project_region_to_2D(B_j, F_A0, origin_mesh_o3d, stl_mesh_for_analysis, offset=0.1)
    #         ex_loop_Bj = F_Bj_projection['outer_loop']
            
    #         if ex_loop_Bj is None:
    #             continue
            
    #         # 简单的距离检查（不考虑复杂的几何约束，仅为了重建轨迹）
    #         depth_value = compute_distance_with_mesh(current_layer, B_j, stl_mesh_for_analysis)
    #         if depth_value < 50:  # 距离阈值
    #             matched_B = B_j
    #             break
        
    #     if matched_B is None:
    #         break
        
    #     trajectory_regions.append(matched_B)
    #     temp_B_set.remove(matched_B['id'])
    #     current_layer = matched_B
    #     steps += 1

    # # 输出详细信息
    # for idx, region in enumerate(trajectory_regions):
    #     # 计算3D质心
    #     region_vertices = set()
    #     for face_idx in region['face_indices']:
    #         face_tri = stl_mesh_for_analysis.vectors[face_idx]
    #         for vertex in face_tri:
    #             region_vertices.add(tuple(vertex))
    #     region_vertices_array = np.array(list(region_vertices))
    #     centroid_3d = np.mean(region_vertices_array, axis=0)
        
    #     print(f"   区域 {region['id']}:")
    #     print(f"     - 孔数量: {'未知' if idx == 0 else '1'} (基准区域/追踪区域)")  
    #     print(f"     - 3D质心: [{centroid_3d[0]:.2f}, {centroid_3d[1]:.2f}, {centroid_3d[2]:.2f}]")
    #     print(f"     - 深度: {'基准层' if idx == 0 else f'{compute_distance_with_mesh(A0, region, stl_mesh_for_analysis):.2f} mm'}")





if __name__ == "__main__":
    main()
    # stl_path = r"D:\Code\Test_SAMPLE\Slope.STL"
    # analyze_holes_in_all_region_slices(stl_path,slice_offset=0.1)

