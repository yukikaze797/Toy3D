from collections import defaultdict
import heapq
import math
from random import random

import numpy as np
from shapely import LineString, Point, Polygon, unary_union
from scipy.spatial import cKDTree
import logging
import os
import open3d as o3d
import matplotlib.pyplot as plt
import shapely
from stl import mesh
import svgwrite
from collections import defaultdict
import heapq
from shapely.geometry import Point
from reconstruct_2d_shape import reconstruct_2d_contours_final as reconstruct_2d_contours
from reconstruct_2d_shape import project_lines_to_2d_with_basis, force_close_line
#基础加载
def setup_logging(log_file_path="visualize_all_region_slices.log"):
    """配置日志记录器"""
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)  # 设置最低记录级别

    # 防止重复添加处理器
    if not logger.handlers:
        # 创建文件处理器
        file_handler = logging.FileHandler(log_file_path, mode='w', encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)

        # 创建控制台处理器 (可选)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO) # 控制台只显示 INFO 及以上级别

        # 创建格式器
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        # 添加处理器到日志记录器
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    return logger

def load_mesh(stl_file_path):
    logger = setup_logging("loadmesh.log")
    original_mesh_o3d = None
    stl_mesh_for_analysis = None
    
    if os.path.exists(stl_file_path):
        try:
            # 尝试加载 Open3D mesh 用于切片
            original_mesh_o3d = o3d.io.read_triangle_mesh(stl_file_path)
            logger.info("成功使用 Open3D 直接加载 STL 用于切片。")
            if not original_mesh_o3d.has_triangle_normals():
                original_mesh_o3d.compute_triangle_normals()
            
            # **关键修改**: 同时也加载 numpy-stl mesh 用于连通域分析
            stl_mesh_for_analysis = mesh.Mesh.from_file(stl_file_path)
            logger.info("成功使用 numpy-stl 加载 STL 用于连通域分析。")
            
        except Exception as e:
            logger.info(f"Open3D 直接加载失败，原因: {e}")
            try:
                # 如果 Open3D 失败，尝试只用 numpy-stl
                stl_mesh_for_analysis = mesh.Mesh.from_file(stl_file_path)
                logger.info("成功使用 numpy-stl 加载 STL 用于连通域分析。")
                
                # 同时也尝试构建 Open3D mesh 用于切片
                vertices_stl = stl_mesh_for_analysis.vectors.reshape(-1, 3)
                unique_vertices, indices = np.unique(vertices_stl, axis=0, return_inverse=True)
                triangles_indices = indices.reshape(-1, 3)

                vertices_o3d = o3d.utility.Vector3dVector(unique_vertices)
                triangles_o3d = o3d.utility.Vector3iVector(triangles_indices)
                
                original_mesh_o3d = o3d.geometry.TriangleMesh(vertices_o3d, triangles_o3d)
                original_mesh_o3d.compute_triangle_normals()
                logger.info("成功使用 numpy-stl 数据构建 Open3D mesh 用于切片。")
                
            except Exception as e2:
                logger.error(f"使用 numpy-stl 加载也失败: {e2}")
                return
    else:
        logger.error(f"❌ 未找到 STL 文件: {stl_file_path}")
        return

    # 2. 检查是否都成功加载了
    if original_mesh_o3d is None or stl_mesh_for_analysis is None:
        logger.error("❌ 无法加载STL文件（Open3D或numpy-stl）用于后续处理，退出。")
        if original_mesh_o3d is None:
            logger.error("  -> Open3D mesh 加载失败。")
        if stl_mesh_for_analysis is None:
            logger.error("  -> numpy-stl mesh 加载失败。")
        return
    return original_mesh_o3d, stl_mesh_for_analysis

def save_candicate_slice_to_svg(result_input, U, V, plane_origin, offset_mm, normal_vector, output_dir, stl_name, hole_id, region_id):
    """
    将2D切片结果保存为SVG文件，按照指定路径结构
    
    Args:
        result_input (list or dict): 切片结果
        U, V (np.array): 投影基向量
        plane_origin (np.array): 平面原点
        offset_mm (float): 偏移量
        normal_vector (np.array): 法向量
        output_dir (str): 主输出目录 (D:/Code/svg/)
        stl_name (str): STL文件名（不含扩展名）
        hole_id (int): 孔ID
        region_id (int): 区域ID
    """
    # 构建完整路径: D:\Code\svg\[stl_name]\slope\hole_indicate[unique_id]_region_[region_id]\[normal]_offset_[offset]mm.svg
    hole_dir = f"hole_indicate{hole_id}_region_{region_id}"
    full_dir = os.path.join(output_dir, stl_name, "slope", hole_dir)
    os.makedirs(full_dir, exist_ok=True)
    
    # 格式化法向量为文件名友好格式
    norm_str = f"[{normal_vector[0]:.3f},{normal_vector[1]:.3f},{normal_vector[2]:.3f}]"
    norm_str_clean = norm_str.replace('.', '_').replace('-', 'm').replace(',', '_')
    
    # 构建文件名
    filename = f"{norm_str_clean}_offset_{offset_mm:.2f}mm.svg"
    filepath = os.path.join(full_dir, filename)
    
    print(f"  [SVG保存] 正在保存: {filepath}")
    
    # 获取边界用于画布大小
    if isinstance(result_input, dict):
        polygons = result_input.get('polygons', [])
        lines_remaining = result_input.get('lines', [])
        all_geoms_for_bounds = []
        for p in polygons:
            all_geoms_for_bounds.extend(p.exterior.coords)
            for h in p.interiors:
                all_geoms_for_bounds.extend(h.coords)
        all_geoms_for_bounds.extend([(pt[0], pt[1]) for l in lines_remaining for pt in l.coords])
    elif isinstance(result_input, list):
        projected_lines_2d = result_input
        all_geoms_for_bounds = [(pt[0], pt[1]) for l in projected_lines_2d for pt in l.coords]
    else:
        print("    [SVG保存] 输入格式错误，必须是 list 或 dict。")
        return

    if not all_geoms_for_bounds:
        print("    [SVG保存] 无几何体可绘制，创建空SVG。")
        dwg = svgwrite.Drawing(filepath, size=("100px", "100px"), profile='full')
        dwg.set_desc(title=f"Empty Slice at offset {offset_mm:.2f}mm", desc="No geometry found.")
        dwg.save()
        print(f"  [SVG保存] 成功保存空文件至: {filepath}")
        return

    xs = [p[0] for p in all_geoms_for_bounds]
    ys = [p[1] for p in all_geoms_for_bounds]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    # 设置画布尺寸，留出10%的边距
    margin = 0.1 * max(max_x - min_x, max_y - min_y)
    canvas_width = (max_x - min_x + 2 * margin) * 10
    canvas_height = (max_y - min_y + 2 * margin) * 10
    
    # SVG坐标变换函数
    def to_svg_coords(x, y):
        svg_x = (x - min_x + margin) * 10
        svg_y = canvas_height - (y - min_y + margin) * 10
        return svg_x, svg_y

    # 创建SVG文档
    dwg = svgwrite.Drawing(filepath, size=(f"{canvas_width}px", f"{canvas_height}px"), profile='full')

    # 添加元数据
    metadata_text = (
        f"Plane Normal: [{normal_vector[0]:.6f}, {normal_vector[1]:.6f}, {normal_vector[2]:.6f}]\n"
        f"Offset from Base: {offset_mm:.6f} mm\n"
        f"Projection Basis U: [{U[0]:.6f}, {U[1]:.6f}, {U[2]:.6f}]\n"
        f"Projection Basis V: [{V[0]:.6f}, {V[1]:.6f}, {V[2]:.6f}]\n"
        f"Plane Origin: [{plane_origin[0]:.6f}, {plane_origin[1]:.6f}, {plane_origin[2]:.6f}]\n"
        f"Scale: 1 unit = 1 mm"
    )
    dwg.set_desc(title=f"Slice at offset {offset_mm:.2f}mm", desc=metadata_text)

    if isinstance(result_input, dict):
        # 处理重建结果
        for poly in polygons:
            path_data_parts = []
            # 外边界
            exterior_coords = list(poly.exterior.coords)
            if len(exterior_coords) > 1:
                if exterior_coords[0] != exterior_coords[-1]:
                    exterior_coords.append(exterior_coords[0])
                path_m = f"M {' '.join([f'{to_svg_coords(*p)[0]},{to_svg_coords(*p)[1]}' for p in exterior_coords[:1]])}"
                path_l = f"L {' '.join([f'{to_svg_coords(*p)[0]},{to_svg_coords(*p)[1]}' for p in exterior_coords[1:]])}"
                path_data_parts.append(f"{path_m} {path_l} Z")
            
            # 内边界
            for interior_ring in poly.interiors:
                interior_coords = list(interior_ring.coords)
                if len(interior_coords) > 1:
                    if interior_coords[0] != interior_coords[-1]:
                        interior_coords.append(interior_coords[0])
                    path_m = f"M {' '.join([f'{to_svg_coords(*p)[0]},{to_svg_coords(*p)[1]}' for p in interior_coords[:1]])}"
                    path_l = f"L {' '.join([f'{to_svg_coords(*p)[0]},{to_svg_coords(*p)[1]}' for p in interior_coords[1:]])}"
                    path_data_parts.append(f"{path_m} {path_l} Z")
            
            final_path_data = " ".join(path_data_parts)
            dwg.add(dwg.path(d=final_path_data, fill="lightgray", stroke="black", stroke_width=1))

        # 绘制剩余线段
        for line in lines_remaining:
            points_svg = [to_svg_coords(p[0], p[1]) for p in line.coords]
            path_data = "M " + " L ".join([f"{x},{y}" for x, y in points_svg])
            dwg.add(dwg.path(d=path_data, fill="none", stroke="red", stroke_width=1))

    elif isinstance(result_input, list):
        # 处理原始线段
        for line in projected_lines_2d:
            points_svg = [to_svg_coords(p[0], p[1]) for p in line.coords]
            path_data = "M " + " L ".join([f"{x},{y}" for x, y in points_svg])
            dwg.add(dwg.path(d=path_data, fill="none", stroke="black", stroke_width=1))

    dwg.save()
    print(f"  [SVG保存] 成功保存至: {filepath}")


def calculate_face_properties(stl_mesh):
    """计算STL网格中每个三角形面的面积和法线。"""
    face_normals = stl_mesh.normals
    face_areas = stl_mesh.areas
    face_normals_unit = face_normals / np.linalg.norm(face_normals, axis=1, keepdims=True)
    return face_normals_unit, face_areas

def build_adjacency_list(stl_mesh):
    """构建面与面之间的邻接列表。"""
    edge_to_faces = {}
    triangles = stl_mesh.vectors

    for i, tri in enumerate(triangles):
        for j in range(3):
            v1 = tuple(tri[j])
            v2 = tuple(tri[(j + 1) % 3])
            edge_key = tuple(sorted([v1, v2]))

            if edge_key not in edge_to_faces:
                edge_to_faces[edge_key] = []
            edge_to_faces[edge_key].append(i)

    adjacency_list = [[] for _ in range(len(triangles))]
    for face_indices in edge_to_faces.values():
        if len(face_indices) == 2:
            f1, f2 = face_indices
            adjacency_list[f1].append(f2)
            adjacency_list[f2].append(f1)

    return adjacency_list

def distance(p1, p2):
    """计算两点间距离"""
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**0.5

# 连通域

def region_growing_find_all_surfaces(stl_mesh, angle_threshold_deg=10.0):
    """使用连通域生长算法找到所有由相似法线组成的连通区域。"""
    print("[连通域生长] 开始分析所有连通区域...")

    face_normals, face_areas = calculate_face_properties(stl_mesh)
    num_faces = len(face_normals)
    adjacency_list = build_adjacency_list(stl_mesh)

    # 将 numpy 类型转换为 Python 原生类型以供格式化
    area_index_heap = [(-float(area), i) for i, area in enumerate(face_areas)]
    heapq.heapify(area_index_heap)

    processed_faces = set()
    all_found_regions = []
    region_counter = 0

    angle_threshold_rad = np.radians(angle_threshold_deg)
    cos_angle_threshold = np.cos(angle_threshold_rad)

    while area_index_heap:
        neg_area, seed_idx = heapq.heappop(area_index_heap)
        seed_area = -neg_area # neg_area 已经是 float

        if seed_idx in processed_faces:
            continue

        # print(f"[连通域生长] 开始处理种子面 {seed_idx} (面积: {seed_area:.2f})")

        current_region_indices = set([seed_idx])
        current_region_queue = [seed_idx]
        seed_normal = face_normals[seed_idx]

        while current_region_queue:
            current_face_idx = current_region_queue.pop(0)

            for neighbor_idx in adjacency_list[current_face_idx]:
                if neighbor_idx in processed_faces or neighbor_idx in current_region_indices:
                    continue

                neighbor_normal = face_normals[neighbor_idx]
                dot_product = np.dot(seed_normal, neighbor_normal)

                if dot_product > cos_angle_threshold:
                    current_region_indices.add(neighbor_idx)
                    current_region_queue.append(neighbor_idx)

        # 计算当前区域的总属性
        total_area = float(sum(face_areas[idx] for idx in current_region_indices))
        face_count = len(current_region_indices)

        normals_of_region = face_normals[list(current_region_indices)]
        avg_normal = np.mean(normals_of_region, axis=0)
        avg_normal = avg_normal / np.linalg.norm(avg_normal) if np.linalg.norm(avg_normal) > 0 else avg_normal

        region_info = {
            'id': region_counter,
            'normal': avg_normal,
            'total_area': total_area,
            'face_count': face_count,
            'face_indices': list(current_region_indices),
            'seed_idx': seed_idx
        }
        all_found_regions.append(region_info)

        # print(f"  -> 区域 #{region_counter} 生长完成，包含 {face_count} 个面，总面积: {total_area:.2f}，法线: ({avg_normal[0]:.3f}, {avg_normal[1]:.3f}, {avg_normal[2]:.3f})")

        processed_faces.update(current_region_indices)
        region_counter += 1

    print(f"[连通域生长] 完成。总共找到 {len(all_found_regions)} 个连通区域。")
    return all_found_regions

def find_largest_inclined_surface(all_regions, vertical_threshold_deg=10.0):
    """
    从所有连通域中找到面积最大的，并判断它是否是斜面。
    
    Args:
        all_regions (list): region_growing_find_all_surfaces 的返回结果。
        vertical_threshold_deg (float): 判断斜面的垂直角度阈值。法线与 Z 轴夹角在此范围内则视为非斜面。
    
    Returns:
        dict or None: 如果找到符合条件的斜面，返回其信息；否则返回 None。
    """
    if not all_regions:
        print("没有找到任何连通区域。")
        return None

    # 按面积降序排序
    sorted_regions = sorted(all_regions, key=lambda x: x['total_area'], reverse=True)
    
    z_axis = np.array([0.0, 0.0, 1.0])
    vertical_threshold_rad = np.radians(vertical_threshold_deg)
    cos_vertical_threshold = np.cos(vertical_threshold_rad)
    
    for region in sorted_regions:
        normal = region['normal']
        # 计算法线与 Z 轴的夹角余弦值
        dot_with_z = abs(np.dot(normal, z_axis)) # abs 因为要考虑法线朝下/朝上的情况
        
        if dot_with_z > cos_vertical_threshold:
             print(f"区域 #{region['id']} (面积: {region['total_area']:.2f}) 接近水平面或竖直面，法线: ({normal[0]:.3f}, {normal[1]:.3f}, {normal[2]:.3f}), 夹角余弦: {dot_with_z:.3f}. 跳过。")
             continue # 跳过水平/竖直面
        
        print(f"找到面积最大的斜面候选: 区域 #{region['id']}, 面积: {region['total_area']:.2f}, 法线: ({normal[0]:.3f}, {normal[1]:.3f}, {normal[2]:.3f})")
        return region # 返回第一个找到的（即面积最大的）斜面
    
    print("在所有区域中，未找到符合斜面条件的区域（排除了水平和接近竖直的面）。")
    return None

def generate_region(mesh):
    all_regions = region_growing_find_all_surfaces(mesh, angle_threshold_deg=1.0)
    sorted_regions = sorted(all_regions, key=lambda x: x['total_area'], reverse=True)
    return sorted_regions

def find_hole_candidate_regions_by_slice(stl_mesh_for_analysis, original_mesh_o3d, slice_offset=0.0):
    """
    通过切片分析找到带孔的候选区域
    """
    all_regions = generate_region(stl_mesh_for_analysis)
    all_regions = sorted(all_regions, key=lambda r: r['total_area'], reverse=True)
    hole_candidate_regions = []
    
    for region in all_regions:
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
        current_origin = base_origin + region_normal * slice_offset
        
        # 获取切片线
        slice_lines_3d, _ = slice_mesh_with_connected_contours_fixed(original_mesh_o3d, region_normal, current_origin, faces_to_check=None)
        if not slice_lines_3d:
            continue

        # 投影到2D
        projected_lines_2d, _, _, _ = project_lines_to_2d_with_basis(slice_lines_3d, region_normal, current_origin, return_basis=True)
        processed_lines_2d = [force_close_line(line, tolerance=1e-4) for line in projected_lines_2d]
        resolution = 0.01
        contour_result = reconstruct_2d_contours(processed_lines_2d, tolerance=resolution, min_area=resolution**2)
        polygons = contour_result['polygons']

        # 检查是否有孔洞
        has_holes = any(len(poly.interiors) > 0 for poly in polygons)
        if has_holes:
            hole_candidate_regions.append({
                'region_id': region['id'],
                'region_info': region,
                'has_holes': True
            })
    
    return hole_candidate_regions

def find_parallel_regions(all_regions, reference_normal, angle_tolerance=1.0):
    """
    找到与参考法向量平行的区域
    """
    parallel_regions = []
    cos_tolerance = math.cos(math.radians(angle_tolerance))
    
    for region in all_regions:
        region_normal = -region['normal']
        cos_angle = abs(np.dot(reference_normal, region_normal))
        
        # 检查是否平行（角度小于容差）或反向平行
        if cos_angle > cos_tolerance:
            parallel_regions.append(region)
    
    return parallel_regions

def calculate_region_center(stl_mesh_for_analysis, face_indices):
    """
    计算区域的中心点
    """
    vertices_set = set()
    for face_idx in face_indices:
        face_tri = stl_mesh_for_analysis.vectors[face_idx]
        for vertex in face_tri:
            vertices_set.add(tuple(vertex))
    vertices_array = np.array(list(vertices_set))
    return np.mean(vertices_array, axis=0)

def visualize_hole_candidate_regions(stl_file_path=r"D:\Code\Test_SAMPLE\Slope.STL", 
                                   slice_offset=0.0, 
                                   show_boundary=True,
                                   use_boundary_filtering=True):
    """
    专门针对检测到孔洞的区域进行切片和可视化，突出显示这些区域的特征。
    """
    # 1. 加载STL并找到所有连通域
    original_mesh_o3d, stl_mesh_for_analysis = load_mesh(stl_file_path)
    all_regions = region_growing_find_all_surfaces(stl_mesh_for_analysis, angle_threshold_deg=1.0)
    all_regions = sorted(all_regions, key=lambda r: r['total_area'], reverse=True)

    # 2. 遍历所有区域，找出包含孔洞的候选区域
    hole_candidate_regions = []
    region_contour_data = []  # 存储区域ID和对应的轮廓数据
    
    print(f"总共找到 {len(all_regions)} 个连通区域，开始筛选包含孔洞的区域...")
    
    for region in all_regions[:10]:
        region_face_indices = region['face_indices']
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
        
        # 获取连通域边界线
        boundary_lines_3d = get_region_boundary_as_lines_3d_direct(stl_mesh_for_analysis, region_face_indices)
        if not boundary_lines_3d:
            continue
        
        # 获取切片线
        slice_lines_3d, _ = slice_mesh_with_connected_contours_fixed(original_mesh_o3d, region_normal, current_origin, faces_to_check=None)
        
        # 【关键修复】始终使用边界线和切片线来检测孔洞，但根据show_boundary决定最终显示
        all_lines_for_detection = boundary_lines_3d + slice_lines_3d  # 始终包含边界用于检测
        
        if not all_lines_for_detection:
            continue
        
        # 投影到2D（用于检测孔洞）
        projected_lines_for_detection = project_lines_to_2d_with_basis(all_lines_for_detection, region_normal, current_origin)
        
        # 【改进的边界内过滤】
        if use_boundary_filtering and slice_lines_3d:
            # 分离边界线和切片线
            boundary_count = len(boundary_lines_3d)
            boundary_lines_2d = projected_lines_for_detection[:boundary_count]
            slice_lines_2d = projected_lines_for_detection[boundary_count:]
            
            # 构建边界区域，使用缓冲区来处理精度问题
            boundary_polygons = []
            for line_2d in boundary_lines_2d:
                if len(line_2d.coords) >= 3:
                    try:
                        coords = list(line_2d.coords)
                        # 检查是否闭合，不闭合则闭合
                        if coords[0] != coords[-1]:
                            coords.append(coords[0])
                        
                        if len(coords) >= 3:
                            # 创建多边形并稍微扩展以容忍精度误差
                            polygon = Polygon(coords)
                            if polygon.is_valid and polygon.area > 1e-8:
                                # 添加小缓冲区来处理精度问题
                                buffered_polygon = polygon.buffer(1e-6, join_style=2)  # round join
                                if buffered_polygon.is_valid:
                                    boundary_polygons.append(buffered_polygon)
                                else:
                                    boundary_polygons.append(polygon)  # 回退到原始多边形
                    except Exception as e:
                        print(f"构建边界多边形时出错: {e}")
                        continue
            
            if boundary_polygons:
                # 合并边界多边形
                try:
                    if len(boundary_polygons) == 1:
                        combined_boundary = boundary_polygons[0]
                    else:
                        combined_boundary = unary_union(boundary_polygons)
                    
                    # 使用点在多边形内的方法来判断线段是否在边界内
                    filtered_slice_lines_2d = []
                    for line_2d in slice_lines_2d:
                        coords = list(line_2d.coords)
                        
                        # 检查线段的关键点是否在边界内
                        points_inside = 0
                        total_points = len(coords)
                        
                        for coord in coords:
                            point = Point(coord)
                            if combined_boundary.contains(point) or combined_boundary.touches(point):
                                points_inside += 1
                        
                        # 如果大部分点都在边界内，则保留该线段
                        if points_inside / total_points > 0.5:  # 超过一半的点在边界内
                            filtered_slice_lines_2d.append(line_2d)
                        else:
                            # 更精细的检查：检查线段中心点
                            if total_points > 0:
                                center_point = Point(coords[total_points // 2])
                                if combined_boundary.contains(center_point) or combined_boundary.touches(center_point):
                                    filtered_slice_lines_2d.append(line_2d)
                    
                    # 用于检测的完整线：边界线 + 过滤后的切片线
                    detection_projected_lines = boundary_lines_2d + filtered_slice_lines_2d
                except Exception as e:
                    print(f"边界过滤过程中出错，使用原始投影: {e}")
                    detection_projected_lines = projected_lines_for_detection
            else:
                # 如果无法构建边界多边形，使用原始投影
                detection_projected_lines = projected_lines_for_detection
        else:
            # 不需要过滤的情况
            detection_projected_lines = projected_lines_for_detection
        
        # 基于检测用的线进行轮廓重建和孔洞检测
        processed_detection_lines = []
        boundary_count_in_proj = len(boundary_lines_3d)
        
        for j, line_2d in enumerate(detection_projected_lines):
            if j < boundary_count_in_proj:
                # 边界线用较大容差强制闭合
                closed_line = force_close_line(line_2d, tolerance=1e-3)
                processed_detection_lines.append(closed_line)
            else:
                # 切片线用较小容差
                processed_detection_lines.append(force_close_line(line_2d, tolerance=1e-6))
        
        # 轮廓重建（用于检测）
        detection_contour_result = reconstruct_2d_contours(processed_detection_lines, tolerance=0.01, min_area=0.0001)
        
        # 检查是否存在孔洞（内部环）- 这一步不应该受show_boundary影响
        has_holes = any(len(poly.interiors) > 0 for poly in detection_contour_result['polygons'])
        
        if has_holes:
            # 现在根据show_boundary参数准备显示用的数据
            if show_boundary:
                display_lines_3d = boundary_lines_3d + slice_lines_3d
            else:
                display_lines_3d = slice_lines_3d
                
            if display_lines_3d:
                # 投影用于显示的线
                display_projected_lines = project_lines_to_2d_with_basis(display_lines_3d, region_normal, current_origin)
                
                # 处理显示用的线
                processed_display_lines = []
                display_boundary_count = len(boundary_lines_3d) if show_boundary else 0
                
                for j, line_2d in enumerate(display_projected_lines):
                    if j < display_boundary_count:
                        # 边界线用较大容差强制闭合
                        closed_line = force_close_line(line_2d, tolerance=1e-3)
                        processed_display_lines.append(closed_line)
                    else:
                        # 切片线用较小容差
                        processed_display_lines.append(force_close_line(line_2d, tolerance=1e-6))
                
                # 轮廓重建（用于显示）
                display_contour_result = reconstruct_2d_contours(processed_display_lines, tolerance=0.01, min_area=0.0001)
                
                hole_candidate_regions.append(region)
                region_contour_data.append({
                    'region_id': region['id'],
                    'contour_result': display_contour_result,  # 使用显示用的结果
                    'region_info': region,
                    'has_holes': True,
                    'hole_count': sum(len(poly.interiors) for poly in display_contour_result['polygons'])  # 实际显示的孔数
                })
    
    print(f"检测到 {len(hole_candidate_regions)} 个包含孔洞的候选区域。")
    
    if not hole_candidate_regions:
        print("没有找到包含孔洞的区域。")
        return
    
    # 3. 可视化所有包含孔洞的区域
    draw_2d_lines_with_candidates(region_contour_data, show_boundary=show_boundary, 
                                 title=f"Hole Candidate Regions (Offset: {slice_offset}mm)")
    print(f"连通域总数：{len(all_regions)}，包含孔洞的候选区域数：{len(hole_candidate_regions)}。")

def draw_2d_lines_with_candidates(region_contour_data, show_boundary=True, title="Hole Candidate Regions"):
    """
    专门绘制包含孔洞的区域的2D轮廓
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    
    nums = len(region_contour_data)
    if nums == 0:
        print("没有数据可绘制。")
        return
    
    cols = min(5, nums)  # 最多5列
    rows = (nums + cols - 1) // cols  # 向上取整
    
    # 创建子图
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    
    # 处理单个子图或单行子图的情况
    if nums == 1:
        axes = [axes] if hasattr(axes, '__iter__') else [axes]
    elif rows == 1:
        if cols > 1:
            axes = axes if hasattr(axes, '__iter__') else [axes]
        else:
            axes = [axes] if hasattr(axes, '__iter__') else [axes]
    else:
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    print(f"准备绘制 {nums} 个包含孔洞的区域...")
    
    # 遍历每个区域的数据进行绘制
    for i, region_data in enumerate(region_contour_data):
        contour_result = region_data['contour_result']
        region_id = region_data['region_id']
        hole_count = region_data['hole_count']
        
        ax = axes[i]
        ax_segments = []
        ax_colors = []
        ax_linewidths = []
        
        # 绘制多边形的外边界 (轮廓重建后的结果)
        for poly in contour_result['polygons']:
            # 绘制外边界
            exterior_coords = np.array(list(poly.exterior.coords))
            ax_segments.append(exterior_coords)
            ax_colors.append('green')  # 重建的外边界用绿色
            ax_linewidths.append(2.0)
            
            # 绘制多边形的孔洞边界 (轮廓重建后的结果)
            for j, interior_ring in enumerate(poly.interiors):
                interior_coords = np.array(list(interior_ring.coords))
                ax_segments.append(interior_coords)
                ax_colors.append('black')  # 孔洞边界用黑色
                ax_linewidths.append(1.5)
        
        # 绘制未能闭合的线条 (轮廓重建后剩余的线条)
        for line in contour_result['lines']:
            coords = np.array(line.coords)
            if len(coords) >= 2:
                ax_segments.append(coords)
                ax_colors.append('gray')  # 未闭合线条用灰色
                ax_linewidths.append(1.0)
        
        if ax_segments:
            # 创建LineCollection并添加到子图
            lc = LineCollection(ax_segments, colors=ax_colors, linewidths=ax_linewidths, alpha=0.8)
            ax.add_collection(lc)
            
            # 设置子图标题，包含区域信息和孔洞数量
            content_desc = "Bound+Slice" if show_boundary else "Slice Only"
            ax.set_title(f'Region {region_id}\n(H:{hole_count} holes)')
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.set_aspect('equal')
            
            # 设置坐标轴范围，使其更紧凑
            all_x = [p[0] for seg in ax_segments for p in seg]
            all_y = [p[1] for seg in ax_segments for p in seg]
            if all_x and all_y:
                margin = max(max(all_x) - min(all_x), max(all_y) - min(all_y)) * 0.1
                ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
                ax.set_ylim(min(all_y) - margin, max(all_y) + margin)
        else:
            # 如果没有线段，也隐藏坐标轴
            ax.set_title(f'Region {region_id} (No Result)')
            ax.axis('off')
        
        print(f"  绘制区域 {region_id}: {hole_count} 个孔洞")
    
    # 隐藏多余的子图
    for j in range(len(region_contour_data), len(axes)):
        axes[j].axis('off')
    
    # 设置总标题
    plt.suptitle(f'{title} (Total: {nums} regions with holes)', fontsize=14)
    plt.tight_layout()
    plt.show()
    plt.close(fig)
 

def visualize_hole_candidate_regions_test(stl_file_path=r"D:\Code\Test_SAMPLE\Slope.STL", 
                                   slice_offset=0.0, 
                                   show_boundary=True,
                                   use_boundary_filtering=True):
    """
    专门针对检测到孔洞的区域进行切片和可视化，突出显示这些区域的特征。
    """
    # 1. 加载STL并找到所有连通域
    original_mesh_o3d, stl_mesh_for_analysis = load_mesh(stl_file_path)
    all_regions = region_growing_find_all_surfaces(stl_mesh_for_analysis, angle_threshold_deg=1.0)
    all_regions = sorted(all_regions, key=lambda r: r['total_area'], reverse=True)

    # 2. 遍历所有区域，找出包含孔洞的候选区域
    hole_candidate_regions = []
    region_contour_data = []  # 存储区域ID和对应的轮廓数据
    
    print(f"总共找到 {len(all_regions)} 个连通区域，开始筛选包含孔洞的区域...")
    
    for region in all_regions[:10]:
        region_face_indices = region['face_indices']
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
        
        # 获取连通域边界线
        boundary_lines_3d = get_region_boundary_as_lines_3d_direct(stl_mesh_for_analysis, region_face_indices)
        if not boundary_lines_3d:
            continue
        
        # 获取切片线
        slice_lines_3d, _ = slice_mesh_with_connected_contours_fixed(original_mesh_o3d, region_normal, current_origin, faces_to_check=None)
        
        # 检查是否有足够的线进行分析
        if not slice_lines_3d and not boundary_lines_3d:
            continue
        
        # 【关键步骤1】用于检测的线处理
        # 投影所有线到2D
        all_lines_for_detection = boundary_lines_3d + slice_lines_3d
        projected_lines_for_detection = project_lines_to_2d_with_basis(all_lines_for_detection, region_normal, current_origin)
        
        # 分离边界线和切片线
        boundary_count = len(boundary_lines_3d)
        boundary_lines_2d = projected_lines_for_detection[:boundary_count]
        slice_lines_2d = projected_lines_for_detection[boundary_count:]
        
        # 【应用边界过滤】- 使用您提供的函数
        if use_boundary_filtering and slice_lines_2d:
            filtered_lines_for_detection = filter_lines_by_boundary(
                projected_lines_for_detection, 
                boundary_lines_2d, 
                slice_lines_2d
            )
        else:
            filtered_lines_for_detection = projected_lines_for_detection
        
        # 处理用于检测的线（区分边界线和切片线）
        processed_detection_lines = []
        for idx, line_2d in enumerate(filtered_lines_for_detection):
            if idx < len(boundary_lines_2d):  # 这是边界线
                closed_line = force_close_line(line_2d, tolerance=1e-3)
                processed_detection_lines.append(closed_line)
            else:  # 这是切片线（已过滤）
                processed_detection_lines.append(force_close_line(line_2d, tolerance=1e-6))
        
        # 轮廓重建（用于检测孔洞）
        detection_contour_result = reconstruct_2d_contours(processed_detection_lines, tolerance=0.01, min_area=0.0001)
        
        # 检查是否存在孔洞（内部环）
        has_holes = any(len(poly.interiors) > 0 for poly in detection_contour_result['polygons'])
        
        if has_holes:
            # 【关键步骤2】用于显示的线处理
            # 准备显示的3D线
            if show_boundary:
                display_lines_3d = boundary_lines_3d + slice_lines_3d
            else:
                display_lines_3d = slice_lines_3d
            
            # 投影显示线到2D
            display_projected_lines = project_lines_to_2d_with_basis(display_lines_3d, region_normal, current_origin)
            
            # 处理显示线
            processed_display_lines = []
            display_boundary_count = len(boundary_lines_3d) if show_boundary else 0
            
            for idx, line_2d in enumerate(display_projected_lines):
                if show_boundary and idx < display_boundary_count:  # 边界线
                    closed_line = force_close_line(line_2d, tolerance=1e-3)
                    processed_display_lines.append(closed_line)
                else:  # 切片线
                    processed_display_lines.append(force_close_line(line_2d, tolerance=1e-6))
            
            # 轮廓重建（用于显示）
            display_contour_result = reconstruct_2d_contours(processed_display_lines, tolerance=0.01, min_area=0.0001)
            
            hole_candidate_regions.append(region)
            region_contour_data.append({
                'region_id': region['id'],
                'contour_result': display_contour_result,  # 使用显示用的结果
                'region_info': region,
                'has_holes': True,
                'hole_count': sum(len(poly.interiors) for poly in display_contour_result['polygons'])  # 实际显示的孔数
            })
    
    print(f"检测到 {len(hole_candidate_regions)} 个包含孔洞的候选区域。")
    
    if not hole_candidate_regions:
        print("没有找到包含孔洞的区域。")
        return
    
    # 3. 可视化所有包含孔洞的区域
    draw_2d_lines_with_candidates(region_contour_data, show_boundary=show_boundary, 
                                 title=f"Hole Candidate Regions (Offset: {slice_offset}mm)")
    print(f"连通域总数：{len(all_regions)}，包含孔洞的候选区域数：{len(hole_candidate_regions)}。")

def find_hole_candidate_regions_by_slice_with_boundary_filtering(stl_mesh_for_analysis, original_mesh_o3d, slice_offset=0.0):
    """
    通过切片分析找到带孔的候选区域 - 增强版（添加边界过滤）
    """
    from shapely.geometry import Polygon, Point
    from shapely.ops import unary_union
    
    all_regions = generate_region(stl_mesh_for_analysis)
    all_regions = sorted(all_regions, key=lambda r: r['total_area'], reverse=True)
    hole_candidate_regions = []
    
    for region in all_regions:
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
        current_origin = base_origin + region_normal * slice_offset
        
        # 获取连通域边界线
        boundary_lines_3d = get_region_boundary_as_lines_3d_direct(stl_mesh_for_analysis, region_face_indices)
        if not boundary_lines_3d:
            continue
        
        # 获取切片线
        slice_lines_3d, _ = slice_mesh_with_connected_contours_fixed(original_mesh_o3d, region_normal, current_origin, faces_to_check=None)
        if not slice_lines_3d:
            continue

        # 【新增】投影边界线和切片线
        all_lines_3d = boundary_lines_3d + slice_lines_3d
        projected_lines_2d, _, _, _ = project_lines_to_2d_with_basis(all_lines_3d, region_normal, current_origin, return_basis=True)
        
        # 分离边界线和切片线
        boundary_count = len(boundary_lines_3d)
        boundary_lines_2d = projected_lines_2d[:boundary_count]
        slice_lines_2d = projected_lines_2d[boundary_count:]
        
        # 【核心】边界过滤：只保留边界内的切片线
        filtered_slice_lines_2d = []
        
        # 构建边界区域
        boundary_polygons = []
        for line_2d in boundary_lines_2d:
            if len(line_2d.coords) >= 3:
                try:
                    coords = list(line_2d.coords)
                    # 检查是否闭合，不闭合则闭合
                    if coords[0] != coords[-1]:
                        coords.append(coords[0])
                    
                    if len(coords) >= 3:
                        # 创建多边形并稍微扩展以容忍精度误差
                        polygon = Polygon(coords)
                        if polygon.is_valid and polygon.area > 1e-8:
                            # 添加小缓冲区来处理精度问题
                            buffered_polygon = polygon.buffer(1e-6, join_style=2)  # round join
                            if buffered_polygon.is_valid:
                                boundary_polygons.append(buffered_polygon)
                            else:
                                boundary_polygons.append(polygon)  # 回退到原始多边形
                except Exception as e:
                    print(f"构建边界多边形时出错: {e}")
                    continue
        
        if boundary_polygons:
            # 合并边界多边形
            try:
                if len(boundary_polygons) == 1:
                    combined_boundary = boundary_polygons[0]
                else:
                    combined_boundary = unary_union(boundary_polygons)
                
                # 过滤切片线：只保留边界内的线
                for line_2d in slice_lines_2d:
                    coords = list(line_2d.coords)
                    
                    # 检查线段的关键点是否在边界内
                    points_inside = 0
                    total_points = len(coords)
                    
                    for coord in coords:
                        point = Point(coord)
                        if combined_boundary.contains(point) or combined_boundary.touches(point):
                            points_inside += 1
                    
                    # 如果大部分点都在边界内，则保留该线段
                    if points_inside / total_points > 0.5:  # 超过一半的点在边界内
                        filtered_slice_lines_2d.append(line_2d)
                    else:
                        # 更精细的检查：检查线段中心点
                        if total_points > 0:
                            center_point = Point(coords[total_points // 2])
                            if combined_boundary.contains(center_point) or combined_boundary.touches(center_point):
                                filtered_slice_lines_2d.append(line_2d)
            except Exception as e:
                print(f"边界过滤过程中出错，使用原始切片线: {e}")
                filtered_slice_lines_2d = slice_lines_2d
        else:
            # 如果无法构建边界多边形，使用原始切片线
            filtered_slice_lines_2d = slice_lines_2d

        # 【重要】使用过滤后的切片线进行孔洞检测
        # 结合边界线和过滤后的切片线
        combined_lines_2d = boundary_lines_2d + filtered_slice_lines_2d
        
        # 处理线条：边界线用大容差，切片线用小容差
        processed_lines_2d = []
        for idx, line in enumerate(combined_lines_2d):
            if idx < len(boundary_lines_2d):  # 边界线
                closed_line = force_close_line(line, tolerance=1e-3)
                processed_lines_2d.append(closed_line)
            else:  # 切片线
                processed_lines_2d.append(force_close_line(line, tolerance=1e-6))

        resolution = 0.01
        contour_result = reconstruct_2d_contours(processed_lines_2d, tolerance=resolution, min_area=resolution**2)
        polygons = contour_result['polygons']

        # 检查是否有孔洞（基于复合轮廓）
        has_holes = any(len(poly.interiors) > 0 for poly in polygons)
        if has_holes:
            hole_candidate_regions.append({
                'region_id': region['id'],
                'region_info': region,
                'has_holes': True,
                'hole_count': sum(len(poly.interiors) for poly in polygons),
                'boundary_lines_2d': boundary_lines_2d,  # 保留边界信息用于调试
                'filtered_slice_lines_2d': filtered_slice_lines_2d  # 保留过滤后切片线信息
            })
    
    return hole_candidate_regions




# 切片3D网格并返回3D交线段和2D投影线段
def slice_mesh_with_plane_origin(original_mesh_o3d, plane_normal, plane_origin, faces_to_check=None):
    """
    对网格进行一次切片，返回与平面相交的线段 (3D) 和 投影后的 2D 线段。
    
    Args:
        original_mesh_o3d (open3d.geometry.TriangleMesh): 要切片的网格。
        plane_normal (np.array): 切片平面法线 (单位向量)。
        plane_origin (np.array): 切片平面上一点。
        faces_to_check (set or list, optional): 要检查的面的索引集合。如果为 None，则检查所有面。
    
    Returns:
        tuple: 
            - List[LineString]: 3D 交线段列表。
            - List[LineString]: 投影到切片平面的 2D 交线段列表。
    """
    print(f"  [切片] 对 {len(faces_to_check) if faces_to_check is not None else '所有'} 个面进行切片...")
    vertices = np.asarray(original_mesh_o3d.vertices)
    triangles = np.asarray(original_mesh_o3d.triangles)
    
    if faces_to_check is None:
        faces_to_check = range(len(triangles))
    
    all_intersections_3d = []
    all_intersections_2d = []

    for face_idx in faces_to_check:
        tri_indices = triangles[face_idx]
        v0 = vertices[tri_indices[0]]
        v1 = vertices[tri_indices[1]]
        v2 = vertices[tri_indices[2]]
        
        face_vertices = [v0, v1, v2]
        intersecting_edge_points_3d = []
        
        for i in range(3):
            edge_start = face_vertices[i]
            edge_end = face_vertices[(i+1)%3]
            
            d1 = np.dot(edge_start - plane_origin, plane_normal)
            d2 = np.dot(edge_end - plane_origin, plane_normal)

            if d1 * d2 < 0: # 边与平面相交
                t = d1 / (d1 - d2)
                intersection_point_3d = edge_start + t * (edge_end - edge_start)
                intersecting_edge_points_3d.append(intersection_point_3d)
        
        if len(intersecting_edge_points_3d) == 2:
            p1_3d, p2_3d = intersecting_edge_points_3d
            all_intersections_3d.append(LineString([p1_3d, p2_3d]))

            # --- 新增：将3D交点投影到2D切片平面坐标系 ---
            # 方法：构建切片平面的局部坐标系 (U, V, N)，然后将点投影到 U-V 平面
            # 这里使用 Gram-Schmidt 过程构造正交基
            n = plane_normal / np.linalg.norm(plane_normal)
            # 找一个不平行于 n 的向量 w
            w = np.array([1., 0., 0.]) if abs(n[0]) < 0.9 else np.array([0., 1., 0.])
            u = w - np.dot(w, n) * n
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            
            # 将3D点投影到切片平面，并转换为2D坐标
            p1_proj = p1_3d - plane_origin
            p2_proj = p2_3d - plane_origin
            
            p1_2d = np.array([np.dot(p1_proj, u), np.dot(p1_proj, v)])
            p2_2d = np.array([np.dot(p2_proj, u), np.dot(p2_proj, v)])
            
            all_intersections_2d.append(LineString([tuple(p1_2d), tuple(p2_2d)]))
    
    print(f"  [切片] 找到 {len(all_intersections_3d)} 条3D交线段，{len(all_intersections_2d)} 条2D投影线段。")
    return all_intersections_3d, all_intersections_2d # <--- 返回 2D 线段

def slice_mesh_with_connected_contours(original_mesh_o3d, plane_normal, plane_origin, faces_to_check=None):
    """
    调试版切片：打印详细中间步骤，查找错误源头
    """
    print(f"  [切片] 对 {len(faces_to_check) if faces_to_check is not None else '所有'} 个面进行连接式切片...")

    vertices = np.asarray(original_mesh_o3d.vertices, dtype=np.float64)
    triangles = np.asarray(original_mesh_o3d.triangles)

    if faces_to_check is None:
        faces_to_check = range(len(triangles))

    # Step 1: 计算每个三角形与平面的交线
    face_intersections = {}  # {face_idx: (intersection_point1, intersection_point2)}

    for face_idx in faces_to_check:
        tri_indices = triangles[face_idx]
        # 创建顶点的独立副本，避免潜在的内存共享问题
        v0 = np.copy(vertices[tri_indices[0]])
        v1 = np.copy(vertices[tri_indices[1]])
        v2 = np.copy(vertices[tri_indices[2]])

        # 计算三个顶点到平面的距离
        dists = [
            np.dot(v0 - plane_origin, plane_normal),
            np.dot(v1 - plane_origin, plane_normal),
            np.dot(v2 - plane_origin, plane_normal)
        ]

        # 找到符号变化的边（与平面相交的边）
        intersecting_edges = []
        edge_indices = [] # 记录是哪条边
        for i in range(3):
            j = (i + 1) % 3
            if dists[i] * dists[j] < 0:  # 符号不同，说明边与平面相交
                t = dists[i] / (dists[i] - dists[j])
                # 使用独立副本进行计算
                if i == 0 and j == 1:
                    intersection_point = v0 + t * (v1 - v0)
                elif i == 1 and j == 2:
                    intersection_point = v1 + t * (v2 - v1)
                else: # i == 2 and j == 0
                    intersection_point = v2 + t * (v0 - v2)
                
                intersecting_edges.append(intersection_point)
                edge_indices.append((i, j)) # 记录边的顶点索引

        if len(intersecting_edges) == 2:  # 三角形与平面相交通常产生一条线段
            face_intersections[face_idx] = (intersecting_edges[0], intersecting_edges[1])
            # Debug print: 打印每个面的计算细节
            print(f"    Face {face_idx}: V{list(tri_indices)} -> Distances {[f'{d:.6f}' for d in dists]}, "
                  f"Edges {edge_indices}, Intersections: [{tuple(intersecting_edges[0])}, {tuple(intersecting_edges[1])}]")
        elif len(intersecting_edges) > 0: # 如果有交点但不是2个
             print(f"    Face {face_idx}: UNEXPECTED INTERSECTIONS COUNT: {len(intersecting_edges)}, "
                   f"Edges {edge_indices}, Points: {[tuple(p) for p in intersecting_edges]}")


    # Step 2: 构建边的邻接关系（这才是关键！）
    # 找到相邻三角形的交线应该首尾相连
    all_intersection_segments = []

    # 将所有交线段存储为 (start_point, end_point) 的形式
    for face_idx, (pt1, pt2) in face_intersections.items():
        all_intersection_segments.append((pt1, pt2, face_idx))
        
    # Debug print: 打印所有收集到的线段
    print(f"\n  [Debug] Total raw intersection segments found: {len(all_intersection_segments)}")
    for i, (p1, p2, fidx) in enumerate(all_intersection_segments):
        print(f"    Segment {i} (Face {fidx}): {tuple(p1)} -> {tuple(p2)}")
    print("")


    # Step 3: 连接相邻的线段，形成连续的轮廓
    connected_chains = connect_segments(all_intersection_segments)

    # Step 4: 转换为 LineString 格式
    chains_3d = []
    for chain in connected_chains:
        if len(chain) >= 2:
            chains_3d.append(LineString(chain))

    # Step 5: 投影到2D
    chains_2d = project_3d_to_2d_with_basis(chains_3d, plane_normal, plane_origin)

    print(f"  [切片] 生成 {len(chains_3d)} 条连续3D线段，{len(chains_2d)} 条2D线段。")
    return chains_3d, chains_2d


def slice_mesh_with_connected_contours_fixed(original_mesh_o3d, plane_normal, plane_origin, faces_to_check=None):
    """
    修复版切片：约束参数t以避免交点恰好是原始顶点
    """
    print(f"  [切片] 对 {len(faces_to_check) if faces_to_check is not None else '所有'} 个面进行连接式切片...")

    vertices = np.asarray(original_mesh_o3d.vertices, dtype=np.float64)
    triangles = np.asarray(original_mesh_o3d.triangles)

    if faces_to_check is None:
        faces_to_check = range(len(triangles))

    # Step 1: 计算每个三角形与平面的交线
    face_intersections = {}  # {face_idx: (intersection_point1, intersection_point2)}
    epsilon = 1e-10 # 一个极小的数，用于避免除零和约束t

    for face_idx in faces_to_check:
        tri_indices = triangles[face_idx]
        # 创建顶点的独立副本，避免潜在的内存共享问题
        v0 = np.copy(vertices[tri_indices[0]])
        v1 = np.copy(vertices[tri_indices[1]])
        v2 = np.copy(vertices[tri_indices[2]])

        # 计算三个顶点到平面的距离
        dists = [
            np.dot(v0 - plane_origin, plane_normal),
            np.dot(v1 - plane_origin, plane_normal),
            np.dot(v2 - plane_origin, plane_normal)
        ]

        # 找到符号变化的边（与平面相交的边）
        intersecting_edges = []
        for i in range(3):
            j = (i + 1) % 3
            dist_diff = dists[i] - dists[j]
            # 检查分母是否足够大，避免除零，并且两距离符号不同
            if abs(dist_diff) > epsilon and dists[i] * dists[j] < 0:
                t = dists[i] / dist_diff
                # 约束 t 值，使其远离 0 和 1，防止交点成为原始顶点
                t_constrained = max(min(t, 1.0 - epsilon), epsilon)
                
                # 使用独立副本和约束后的 t 进行计算
                if i == 0 and j == 1:
                    intersection_point = v0 + t_constrained * (v1 - v0)
                elif i == 1 and j == 2:
                    intersection_point = v1 + t_constrained * (v2 - v1)
                else: # i == 2 and j == 0
                    intersection_point = v2 + t_constrained * (v0 - v2)
                
                intersecting_edges.append(intersection_point)

        if len(intersecting_edges) == 2:  # 三角形与平面相交通常产生一条线段
            face_intersections[face_idx] = (intersecting_edges[0], intersecting_edges[1])

    # Step 2: 构建边的邻接关系
    all_intersection_segments = []

    # 将所有交线段存储为 (start_point, end_point) 的形式
    for face_idx, (pt1, pt2) in face_intersections.items():
        all_intersection_segments.append((pt1, pt2, face_idx))

    # Step 3: 连接相邻的线段，形成连续的轮廓
    connected_chains = connect_segments(all_intersection_segments)

    # Step 4: 转换为 LineString 格式
    chains_3d = []
    for chain in connected_chains:
        if len(chain) >= 2:
            chains_3d.append(LineString(chain))

    # Step 5: 投影到2D
    chains_2d = project_3d_to_2d_with_basis(chains_3d, plane_normal, plane_origin)

    # print(f"  [切片] 生成 {len(chains_3d)} 条连续3D线段，{len(chains_2d)} 条2D线段。")
    return chains_3d, chains_2d

# 2D线段
def project_3d_to_2d_with_basis(chains_3d, plane_normal, plane_origin):
    """使用平面基底将3D线段投影到2D"""
    # 构建切片平面的正交基
    n = plane_normal / np.linalg.norm(plane_normal)
    if abs(n[2]) < 0.9:
        u = np.cross(n, [0, 0, 1])
    else:
        u = np.cross(n, [1, 0, 0])
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    v = v / np.linalg.norm(v)
    
    chains_2d = []
    for chain_3d in chains_3d:
        coords_3d = list(chain_3d.coords)
        coords_2d = []
        
        for pt_3d in coords_3d:
            rel_pos = np.array(pt_3d) - plane_origin
            u_coord = np.dot(rel_pos, u)
            v_coord = np.dot(rel_pos, v)
            coords_2d.append((u_coord, v_coord))
        
        if len(coords_2d) >= 2:
            try:
                chain_2d = LineString(coords_2d)
                if not chain_2d.is_empty and chain_2d.length > 1e-10:
                    chains_2d.append(chain_2d)
            except:
                continue
    
    return chains_2d

def connect_segments(segments):
    """
    将零散的线段连接成连续的链
    segments: [(pt1, pt2, face_idx), ...]
    """
    if not segments:
        return []
    
    # 转换为更易处理的格式
    available_segments = [(tuple(pt1), tuple(pt2)) for pt1, pt2, _ in segments]
    used = [False] * len(available_segments)
    
    chains = []
    
    for i, (start1, start2) in enumerate(available_segments):
        if used[i]:
            continue
            
        # 开始一个新的链
        current_chain = [start1, start2]
        used[i] = True
        extended = True
        
        while extended:
            extended = False
            
            # 寻找可以连接的下一个线段
            for j, (seg_start, seg_end) in enumerate(available_segments):
                if used[j]:
                    continue
                
                # 检查是否可以连接到链的末尾
                if np.allclose(current_chain[-1], seg_start, atol=1e-6):
                    current_chain.append(seg_end)
                    used[j] = True
                    extended = True
                    break
                elif np.allclose(current_chain[-1], seg_end, atol=1e-6):
                    current_chain.append(seg_start)
                    used[j] = True
                    extended = True
                    break
                # 检查是否可以连接到链的开头
                elif np.allclose(current_chain[0], seg_start, atol=1e-6):
                    current_chain.insert(0, seg_end)
                    used[j] = True
                    extended = True
                    break
                elif np.allclose(current_chain[0], seg_end, atol=1e-6):
                    current_chain.insert(0, seg_start)
                    used[j] = True
                    extended = True
                    break
    
        if len(current_chain) >= 2:
            chains.append(current_chain)
    
    return chains

def compute_hole_local_axes_and_range_from_interiors(interiors_2d_points_list, x_axis_2d_guess, y_axis_2d_guess):
    """
    根据孔洞的2D内环轮廓点，使用提供的初始轴猜测，计算更精确的局部坐标系(X,Y)和在该坐标系下的范围。
    如果初始猜测不可靠，则回退到PCA。
    这个版本直接接收点列表。
    """
    all_2d_points = np.vstack(interiors_2d_points_list)
    if len(all_2d_points) < 2:
        raise ValueError("孔口边界点数量不足以计算范围")

    # 方法1: 尝试使用主轴对齐矩形 (Minimum Bounding Rectangle-like)
    # 找到一个更好的角度来对齐坐标系
    # 使用PCA作为初始估计
    centroid_2d = np.mean(all_2d_points, axis=0)
    centered_points = all_2d_points - centroid_2d
    cov_matrix = np.cov(centered_points.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    order = np.argsort(eigenvalues)[::-1]
    principal_axes_2d = eigenvectors[:, order].T # shape (2, 2), 每行是一个轴

    # 投影所有点到这两个主轴上，找到范围
    projections_pca = centered_points @ principal_axes_2d.T # shape (N, 2)
    mins_pca = np.min(projections_pca, axis=0)
    maxs_pca = np.max(projections_pca, axis=0)
    range_pca = maxs_pca - mins_pca

    # 选择范围更大的轴作为X轴
    if range_pca[0] >= range_pca[1]:
        x_axis_2d = principal_axes_2d[0]
        y_axis_2d = principal_axes_2d[1]
        x_min, x_max = mins_pca[0], maxs_pca[0]
        y_min, y_max = mins_pca[1], maxs_pca[1]
    else:
        x_axis_2d = principal_axes_2d[1]
        y_axis_2d = principal_axes_2d[0]
        x_min, x_max = mins_pca[1], maxs_pca[1]
        y_min, y_max = mins_pca[0], maxs_pca[0]

    return x_axis_2d, y_axis_2d, x_min, x_max, y_min, y_max

def filter_lines_by_boundary(projected_lines_2d, boundary_lines_2d, slice_lines_2d, tolerance=1e-6):
    """
    根据边界线过滤切片线，只保留边界内的切片线段
    """
    if not boundary_lines_2d or not slice_lines_2d:
        return projected_lines_2d  # 如果没有边界或切片线，返回原始线

    # 构建2D边界多边形
    boundary_polygons = []
    for line_2d in boundary_lines_2d:
        if len(line_2d.coords) >= 3:
            try:
                coords = list(line_2d.coords)
                # 检查是否闭合，不闭合则闭合
                if coords[0] != coords[-1]:
                    coords.append(coords[0])
                
                if len(coords) >= 3:
                    # 创建多边形并稍微扩展以容忍精度误差
                    polygon = Polygon(coords)
                    if polygon.is_valid and polygon.area > 1e-8:
                        # 添加小缓冲区来处理精度问题
                        buffered_polygon = polygon.buffer(1e-6, join_style=2)  # round join
                        if buffered_polygon.is_valid:
                            boundary_polygons.append(buffered_polygon)
                        else:
                            boundary_polygons.append(polygon)  # 回退到原始多边形
            except Exception as e:
                print(f"构建边界多边形时出错: {e}")
                continue

    if not boundary_polygons:
        return projected_lines_2d  # 如果无法构建边界多边形，返回原始线

    # 合并边界多边形
    try:
        if len(boundary_polygons) == 1:
            combined_boundary = boundary_polygons[0]
        else:
            combined_boundary = unary_union(boundary_polygons)

        # 使用点在多边形内的方法来判断线段是否在边界内
        filtered_slice_lines_2d = []
        for line_2d in slice_lines_2d:
            coords = list(line_2d.coords)
            
            # 检查线段的关键点是否在边界内
            points_inside = 0
            total_points = len(coords)
            
            for coord in coords:
                point = Point(coord)
                if combined_boundary.contains(point) or combined_boundary.touches(point):
                    points_inside += 1
            
            # 如果大部分点都在边界内，则保留该线段
            if points_inside / total_points > 0.5:  # 超过一半的点在边界内
                filtered_slice_lines_2d.append(line_2d)
            else:
                # 更精细的检查：检查线段中心点
                if total_points > 0:
                    center_point = Point(coords[total_points // 2])
                    if combined_boundary.contains(center_point) or combined_boundary.touches(center_point):
                        filtered_slice_lines_2d.append(line_2d)

        # 重新组合：边界线 + 过滤后的切片线
        return boundary_lines_2d + filtered_slice_lines_2d
    except Exception as e:
        print(f"边界过滤过程中出错，返回原始投影: {e}")
        return projected_lines_2d



# 3D线段
def get_region_boundary_as_lines_3d_direct(stl_mesh, region_face_indices):
    """
    直接使用 numpy-stl 的数据提取连通域的边界线 (3D)。
    避免了 numpy-stl 与 open3d 顶点不一致的问题。
    
    Args:
        stl_mesh (stl.mesh.Mesh): 原始STL网格对象。
        region_face_indices (set or list): 连通域包含的面的索引集合。

    Returns:
        list: 一个包含 LineString 对象的列表，代表连通域的3D外边界。
    """
    print("  [边界提取] 开始提取连通域外边界 (直接版)...")
    region_face_set = set(region_face_indices)

    # 1. 构建一个映射：边 -> [面索引列表]
    # 边的定义是两个顶点的元组（排序以忽略方向）
    edge_to_faces = {}
    vectors = stl_mesh.vectors # shape: (N, 3, 3)

    for face_idx in region_face_set:
        tri_vectors = vectors[face_idx] # shape: (3, 3)
        # 遍历三角形的三条边
        for j in range(3):
            v1 = tuple(tri_vectors[j])
            v2 = tuple(tri_vectors[(j + 1) % 3])
            # 使用排序后的元组作为边的唯一标识，避免方向问题 (v1,v2) 和 (v2,v1) 视为同一条边
            edge_key = tuple(sorted([v1, v2]))

            if edge_key not in edge_to_faces:
                edge_to_faces[edge_key] = []
            edge_to_faces[edge_key].append(face_idx)

    # 2. 找出只属于连通域内一个面的边（即边界边）
    boundary_edges = []
    for edge_key, faces in edge_to_faces.items():
        faces_in_region = [f for f in faces if f in region_face_set]
        if len(faces_in_region) == 1:
            # 这条边只属于连通域内的一个面，是外边界
            # edge_key 是一个元组 ((x1,y1,z1), (x2,y2,z2))，它是排序过的
            # 我们需要找到原始的、未排序的顶点对 (v1, v2)，以保持正确的方向
            # 这个唯一的面就是边界边所在的面
            boundary_face_idx = faces_in_region[0]
            boundary_tri_vectors = vectors[boundary_face_idx]

            # 在这个面的三条边中找到与 edge_key 匹配的那条
            for k in range(3):
                bv1 = tuple(boundary_tri_vectors[k])
                bv2 = tuple(boundary_tri_vectors[(k + 1) % 3])
                if set([bv1, bv2]) == set(edge_key): # 比较集合，忽略顺序
                    # 找到了，添加原始顺序的边
                    boundary_edges.append((bv1, bv2))
                    break # 找到后跳出内层循环

    # 3. 将边界边转换为 Shapely LineString 对象
    boundary_lines_3d = []
    for v1_tuple, v2_tuple in boundary_edges:
        # 直接使用找到的顶点坐标创建 LineString
        boundary_lines_3d.append(LineString([v1_tuple, v2_tuple]))
    
    print(f"  [边界提取] 提取了 {len(boundary_lines_3d)} 条外边界线段。")
    return boundary_lines_3d

def get_region_boundary_as_lines_3d_open3d(open3d_mesh, region_face_indices):
    """
    Open3D格式网格的边界线提取函数
    """
    
    
    # 确保网格有三角形法线
    if not open3d_mesh.has_triangle_normals():
        open3d_mesh.compute_triangle_normals()
    
    # 获取网格的顶点
    vertices = np.asarray(open3d_mesh.vertices)
    triangles = np.asarray(open3d_mesh.triangles)
    
    # 创建一个集合来存储区域内的面
    region_faces_set = set(region_face_indices)
    
    # 找到区域边界上的边
    boundary_edges = set()
    internal_edges = set()
    
    for face_idx in region_face_indices:
        triangle = triangles[face_idx]
        # 获取三角形的三条边
        edges = [
            tuple(sorted([triangle[0], triangle[1]])),
            tuple(sorted([triangle[1], triangle[2]])),
            tuple(sorted([triangle[2], triangle[0]]))
        ]
        
        for edge in edges:
            # 检查这条边的对面是否有邻居面也在区域内
            neighbor_faces = []
            for other_face_idx in range(len(triangles)):
                if other_face_idx == face_idx:
                    continue
                other_triangle = triangles[other_face_idx]
                other_edges = [
                    tuple(sorted([other_triangle[0], other_triangle[1]])),
                    tuple(sorted([other_triangle[1], other_triangle[2]])),
                    tuple(sorted([other_triangle[2], other_triangle[0]]))
                ]
                if edge in other_edges:
                    neighbor_faces.append(other_face_idx)
            
            # 如果对面的面不在区域内，则这条边是边界边
            is_boundary_edge = False
            for neighbor_face_idx in neighbor_faces:
                if neighbor_face_idx not in region_faces_set:
                    is_boundary_edge = True
                    break
            
            if is_boundary_edge:
                boundary_edges.add(edge)
            else:
                internal_edges.add(edge)
    
    # 将边界边转换为3D线段
    boundary_lines_3d = []
    for edge in boundary_edges:
        v1_idx, v2_idx = edge
        v1 = vertices[v1_idx]
        v2 = vertices[v2_idx]
        # 创建一个包含两个端点的线段
        line_segment = np.array([v1, v2])
        boundary_lines_3d.append(line_segment)
    
    return boundary_lines_3d


def calculate_projection_length_along_normal(mesh_o3d, normal_vector):
    """
    计算网格在指定法向量方向上的投影长度。

    Args:
        mesh_o3d (o3d.geometry.TriangleMesh): Open3D 网格.
        normal_vector (numpy.ndarray): 单位法向量 (3,) 或未归一化向量 (3,)。

    Returns:
        float: 投影长度.
    """
    vertices = np.asarray(mesh_o3d.vertices)
    unit_normal = normal_vector / np.linalg.norm(normal_vector)
    # 计算每个顶点在法线方向上的投影值
    projections = np.dot(vertices, unit_normal)
    min_proj = np.min(projections)
    max_proj = np.max(projections)
    projection_length = max_proj - min_proj
    return projection_length
# 边界框
def draw_hole_bounding_box(region_info, initial_slice_offset, estimated_depth, hole_polygon, color=None):
    """
    为单个孔洞绘制3D有向包围盒 (OBB)。

    Args:
        region_info (dict): 包含 'region_normal', 'slice_origin', 'basis_u', 'basis_v', 'basis_n' 等信息的字典。
        initial_slice_offset (float): 孔口的切片偏移量 (通常就是 slice_origin 的计算依据，这里可能不再直接用到，因为 origin 已知)。
        estimated_depth (float): 估算的孔洞深度。
        hole_polygon (Shapely Polygon): 具有 interiors 的 Shapely 多边形对象。
        color (tuple, optional): RGB颜色 (r, g, b) in [0, 1]. Defaults to None (随机色).

    Returns:
        o3d.geometry.LineSet: 表示包围盒的线条集合。
    """
    slice_origin = region_info['slice_origin']
    u_3d = region_info['basis_u']
    v_3d = region_info['basis_v']
    n_3d = region_info['basis_n'] # region_normal 应该与 n_3d 相同或相反

    if estimated_depth <= 0:
        print(f"  警告：为区域 {region_info['region_id']} 绘制包围盒时，深度无效 ({estimated_depth:.3f})。")
        return None

    # --- 1. 提取孔口内环的2D点 ---
    interiors_2d_points_list = [np.array(interior.coords) for interior in hole_polygon.interiors]

    if not interiors_2d_points_list:
        print(f"  警告：孔洞多边形没有内环，无法绘制包围盒。")
        return None

    # --- 2. 计算局部坐标系和范围 ---
    try:
        # 初始猜测可以是 u_3d, v_3d 投影到2D后 (即 (1,0), (0,1) 方向)
        # 但我们已经在 project_lines_to_2d_with_basis 中使用了 u, v 作为基
        # 所以在2D空间中，u_2d_guess = (1, 0), v_2d_guess = (0, 1)
        # 这可能不够好，最好还是用PCA或其他方法
        # 这里直接调用改进的函数
        x_axis_2d, y_axis_2d, x_min, x_max, y_min, y_max = compute_hole_local_axes_and_range_from_interiors(
            interiors_2d_points_list, x_axis_2d_guess=(1, 0), y_axis_2d_guess=(0, 1)
        )
    except Exception as e:
        print(f"  警告：计算区域 {region_info['region_id']} 的局部轴时出错: {e}")
        return None

    # --- 3. 将2D轴转换回3D ---
    # x_axis_3d = x_axis_2d[0] * u_3d + x_axis_2d[1] * v_3d
    # y_axis_3d = y_axis_2d[0] * u_3d + y_axis_2d[1] * v_3d
    # 这等价于 basis_matrix_2d_to_3d @ [axis_2d]
    basis_matrix_2d_to_3d = np.column_stack((u_3d, v_3d)) # 3x2 matrix
    x_axis_3d = basis_matrix_2d_to_3d @ x_axis_2d # np.dot(basis_matrix_2d_to_3d, x_axis_2d)
    y_axis_3d = basis_matrix_2d_to_3d @ y_axis_2d # np.dot(basis_matrix_2d_to_3d, y_axis_2d)

    # 归一化 (PCA已经归一化，但为了保险)
    x_axis_3d = x_axis_3d / np.linalg.norm(x_axis_3d)
    y_axis_3d = y_axis_3d / np.linalg.norm(y_axis_3d)


    # --- 4. 定义深度方向范围 ---
    z_start = 0 # 原点在孔口
    z_end = estimated_depth # 深度方向是 -n_3d

    # --- 5. 计算8个顶点 ---
    local_corners = np.array([
        [x_min, y_min, z_start],
        [x_max, y_min, z_start],
        [x_max, y_max, z_start],
        [x_min, y_max, z_start],
        [x_min, y_min, z_end],
        [x_max, y_min, z_end],
        [x_max, y_max, z_end],
        [x_min, y_max, z_end]
    ])

    # 构建从局部坐标系到世界坐标系的变换矩阵 (列向量形式)
    R_cols = np.column_stack((x_axis_3d, y_axis_3d, n_3d)) # 3x3 matrix
    world_corners = slice_origin + local_corners @ R_cols.T # (8, 3) @ (3, 3) -> (8, 3)

    # --- 6. 创建 LineSet ---
    lines = [
        [0, 1], [1, 2], [2, 3], [3, 0], # 上表面
        [4, 5], [5, 6], [6, 7], [7, 4], # 下表面
        [0, 4], [1, 5], [2, 6], [3, 7]  # 连接上下表面的边
    ]

    box_lineset = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(world_corners),
        lines=o3d.utility.Vector2iVector(lines)
    )

    if color is None:
        # 生成随机颜色
        color = plt.cm.hsv(np.random.rand())[:3] # 生成一个HSV颜色并取RGB部分

    box_lineset.colors = o3d.utility.Vector3dVector(np.tile(color, (len(lines), 1)))

    return box_lineset


def is_parallel_to_axis_planes(normal, tolerance=0.01):
    """
    判断法向量是否平行于坐标轴平面(XY, XZ, YZ)
    通过检查法向量是否接近单位向量(0,0,1), (0,1,0), (1,0,0)及其负方向
    """
    # 单位向量，表示各坐标轴平面的法向量
    axis_normals = [
        np.array([1, 0, 0]),   # YZ平面
        np.array([-1, 0, 0]),  # YZ平面反向
        np.array([0, 1, 0]),   # XZ平面
        np.array([0, -1, 0]),  # XZ平面反向
        np.array([0, 0, 1]),   # XY平面
        np.array([0, 0, -1])   # XY平面反向
    ]
    
    normal_normalized = normal / np.linalg.norm(normal)
    
    for axis_normal in axis_normals:
        # 计算法向量与坐标轴法向量的夹角余弦值
        cos_angle = abs(np.dot(normal_normalized, axis_normal))
        # 如果余弦值接近1（角度接近0度），则认为平行
        if abs(cos_angle - 1.0) < tolerance:
            return True, axis_normal
    
    return False, None
def project_point_to_2d(point_3d, plane_normal, plane_origin, u_axis, v_axis):
    """
    将3D点投影到由法向量定义的2D平面上
    
    参数:
    - point_3d: 3D点坐标 [x, y, z]
    - plane_normal: 平面法向量
    - plane_origin: 平面原点
    - u_axis: 平面U轴（X轴方向）
    - v_axis: 平面V轴（Y轴方向）
    
    返回:
    - [u, v] 2D坐标
    """
    point_3d = np.array(point_3d)
    plane_origin = np.array(plane_origin)
    
    # 计算点相对于平面原点的向量
    relative_vector = point_3d - plane_origin
    
    # 投影到u轴和v轴上
    u_coord = np.dot(relative_vector, u_axis)
    v_coord = np.dot(relative_vector, v_axis)
    
    return np.array([u_coord, v_coord])

def visualize_holes_with_transparency(
    stl_file_path: str,
    original_mesh_o3d: o3d.geometry.TriangleMesh,
    sorted_regions_with_holes: list,
    estimate_depths: bool,
    draw_hole_bounding_box_func, # Pass the draw_hole_bounding_box function as an argument
    all_region_results: dict # 添加所有区域结果的字典
):
    """
    Uses trimesh to visualize the STL model with transparency,
    highlighting specific regions,绘制所有孔的边界框, and showing the coordinate frame.

    Args:
        stl_file_path (str): Path to the original STL file.
        original_mesh_o3d (o3d.geometry.TriangleMesh): The original Open3D mesh object.
        sorted_regions_with_holes (list): List of region details containing face indices and hole info.
        estimate_depths (bool): Whether to draw bounding boxes.
        draw_hole_bounding_box_func (callable): The function to draw bounding boxes (from your existing code).
        all_region_results (dict): Dictionary containing results from depth estimation for all regions.
    """
    original_mesh = original_mesh_o3d
    original_mesh.compute_vertex_normals() # Ensure normals are computed for proper lighting

    # --- Define base color for the main model (Gray Wireframe) ---
    base_model_color = [0.7, 0.7, 0.7] # Light gray for the main model wireframe

    # --- Create LineSet for the base model (simulating transparency) ---
    base_model_lines = o3d.geometry.LineSet.create_from_triangle_mesh(original_mesh)
    base_model_lines.paint_uniform_color(base_model_color)

    # --- Create LineSet for highlighted regions ---
    # We need to extract the faces belonging to the highlighted regions
    all_face_indices_set = set(range(len(np.asarray(original_mesh.triangles))))
    highlighted_face_indices_all = set()
    for detail in sorted_regions_with_holes:
         highlighted_face_indices_all.update(detail['region_face_indices'])

    # Create a mask for highlighted faces
    highlight_mask = np.zeros(len(np.asarray(original_mesh.triangles)), dtype=bool)
    highlight_mask[list(highlighted_face_indices_all)] = True

    # Extract the submesh geometry (vertices and faces) for highlighted parts
    if np.any(highlight_mask):
        # Get all unique vertices involved in highlighted faces
        highlighted_triangle_indices = np.where(highlight_mask)[0]
        highlighted_triangles = np.asarray(original_mesh.triangles)[highlight_mask]
        unique_vertex_indices = np.unique(highlighted_triangles.flatten())
        
        # Create a mapping from old vertex indices to new ones for the submesh
        old_to_new_v_map = {old_idx: new_idx for new_idx, old_idx in enumerate(unique_vertex_indices)}
        
        # Get the new vertices and faces for the submesh
        submesh_vertices = o3d.utility.Vector3dVector(np.asarray(original_mesh.vertices)[unique_vertex_indices])
        new_triangle_indices = [[old_to_new_v_map[old_idx] for old_idx in triangle] for triangle in highlighted_triangles]
        submesh_triangles = o3d.utility.Vector3iVector(new_triangle_indices)
        
        # Create the submesh object
        submesh = o3d.geometry.TriangleMesh(submesh_vertices, submesh_triangles)
        submesh.compute_vertex_normals() # Compute normals for the submesh too
        # Create LineSet for the highlighted submesh
        highlight_lines = o3d.geometry.LineSet.create_from_triangle_mesh(submesh)
        highlight_lines.paint_uniform_color([1.0, 1.0, 0.0]) # Bright yellow for highlights

        print(f"   -> 高亮子网格线集创建完成，包含 {len(highlight_lines.lines)} 条线。") # Debug Print
        logging.getLogger().info(f"   -> 高亮子网格线集创建完成，包含 {len(highlight_lines.lines)} 条线。") # Debug Log
    
    else:
        highlight_lines = None # No highlights to add
        print("   -> 没有找到需要高亮的面片。") # Debug Print
        logging.getLogger().info("   -> 没有找到需要高亮的面片。") # Debug Log

    # --- Create Bounding Box LineSets for ALL HOLES using the original hole information ---
    bbox_geometries = []
    if estimate_depths:
        for detail in sorted_regions_with_holes:
            region_id = detail['region_id']
            
            # 检查是否在深度估算结果中有该区域的信息
            if region_id in all_region_results:
                region_holes = all_region_results[region_id]
                
                # 同时检查原始的detail中是否有holes信息（用于获取多边形对象）
                original_holes = detail.get('holes', [])
                
                if region_holes and len(region_holes) > 0:
                    print(f"     -> 为区域 {region_id} 准备生成 {len(region_holes)} 个孔的边界框")
                    
                    # 遍历估算结果中的孔
                    for hole_idx, (hole_id, hole_info) in enumerate(region_holes.items()):
                        # 获取估算的深度
                        estimated_depth = hole_info['depth']
                        
                        # 尝试从原始的detail['holes']中找到对应的多边形对象
                        # 假设原始holes列表中的顺序与估算结果中的顺序相对应
                        hole_polygon = None
                        if hole_idx < len(original_holes):
                            if 'poly_object' in original_holes[hole_idx] and original_holes[hole_idx]['poly_object'] is not None:
                                hole_polygon = original_holes[hole_idx]['poly_object']
                        
                        # 如果仍然没有多边形对象，尝试从hole_info中查找
                        if hole_polygon is None and 'poly_object' in hole_info:
                            hole_polygon = hole_info['poly_object']
                        
                        # 为每个孔使用不同的颜色
                        colors = [
                            [1.0, 0.0, 0.0],  # 红色
                            [0.0, 1.0, 0.0],  # 绿色
                            [0.0, 0.0, 1.0],  # 蓝色
                            [1.0, 1.0, 0.0],  # 黄色
                            [1.0, 0.0, 1.0],  # 品红
                            [0.0, 1.0, 1.0],  # 青色
                            [1.0, 0.5, 0.0],  # 橙色
                            [0.5, 0.0, 1.0],  # 紫色
                        ]
                        color = colors[hole_idx % len(colors)]
                        
                        # 如果多边形存在，则绘制边界框
                        if hole_polygon is not None:
                            try:
                                # 调用现有的draw_hole_bounding_box函数来绘制每个孔的边界框
                                bbox_lines_o3d = draw_hole_bounding_box_func(
                                    region_info=detail,
                                    initial_slice_offset=detail['slice_offset_used'],
                                    estimated_depth=estimated_depth,
                                    hole_polygon=hole_polygon,
                                    color=color
                                )
                                if bbox_lines_o3d:
                                    bbox_geometries.append(bbox_lines_o3d)
                                    print(f"       -> 为区域 {region_id} 的孔 {hole_id} 生成边界框，深度: {estimated_depth:.3f}mm，颜色: {color}")
                                else:
                                    print(f"       -> 为区域 {region_id} 的孔 {hole_id} 生成边界框失败（返回None）")
                            except Exception as e:
                                print(f"       -> 为区域 {region_id} 的孔 {hole_id} 生成边界框时出错: {e}")
                        else:
                            print(f"       -> 为区域 {region_id} 的孔 {hole_id} 缺少多边形数据，无法生成边界框")
                else:
                    print(f"     -> 区域 {region_id} 没有检测到孔洞，跳过边界框生成")
            else:
                print(f"     -> 区域 {region_id} 没有深度估算结果，跳过边界框生成")
                
                # 尝试使用原始的holes信息（如果有的话）
                original_holes = detail.get('holes', [])
                if original_holes and len(original_holes) > 0:
                    print(f"     -> 使用原始孔洞信息为区域 {region_id} 生成边界框")
                    for hole_idx, hole_info in enumerate(original_holes):
                        if 'poly_object' in hole_info and hole_info['poly_object'] is not None:
                            hole_polygon = hole_info['poly_object']
                            
                            # 为每个孔使用不同的颜色
                            colors = [
                                [1.0, 0.0, 0.0],  # 红色
                                [0.0, 1.0, 0.0],  # 绿色
                                [0.0, 0.0, 1.0],  # 蓝色
                                [1.0, 1.0, 0.0],  # 黄色
                                [1.0, 0.0, 1.0],  # 品红
                                [0.0, 1.0, 1.0],  # 青色
                                [1.0, 0.5, 0.0],  # 橙色
                                [0.5, 0.0, 1.0],  # 紫色
                            ]
                            color = colors[hole_idx % len(colors)]
                            
                            try:
                                # 使用默认深度值绘制边界框
                                bbox_lines_o3d = draw_hole_bounding_box_func(
                                    region_info=detail,
                                    initial_slice_offset=detail['slice_offset_used'],
                                    estimated_depth=1.0,  # 默认深度
                                    hole_polygon=hole_polygon,
                                    color=color
                                )
                                if bbox_lines_o3d:
                                    bbox_geometries.append(bbox_lines_o3d)
                                    print(f"       -> 为区域 {region_id} 的原始孔 {hole_idx+1} 生成边界框，颜色: {color}")
                            except Exception as e:
                                print(f"       -> 为区域 {region_id} 的原始孔 {hole_idx+1} 生成边界框时出错: {e}")

    # --- Create Coordinate Frame ---
    # Get the bounding box of the original mesh to determine a good size for the frame
    bbox_min = original_mesh.get_min_bound()
    bbox_max = original_mesh.get_max_bound()
    diag_length = np.linalg.norm(bbox_max - bbox_min)
    frame_size = max(diag_length * 0.1, 1.0) # Make frame 10% of diagonal length, minimum 1 unit
    origin = [(bbox_min[0] + bbox_max[0]) / 2, (bbox_min[1] + bbox_max[1]) / 2, bbox_min[2]] # Place at bottom center
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=frame_size, origin=origin)

    # --- Setup and Run Open3D Visualizer ---
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="STL Model with Holes Highlighted (Wireframe View)")

    # Get render options
    render_opt = vis.get_render_option()
    # Set background color (optional, light gray here)
    render_opt.background_color = np.array([0.9, 0.9, 0.9])
    # Set line width for better visibility of wireframes
    render_opt.line_width = 2.0 # Adjust thickness as needed

    # Add geometries to the visualizer
    vis.add_geometry(base_model_lines) # Add transparent/base model wireframe
    if highlight_lines:
        vis.add_geometry(highlight_lines) # Add highlighted region wireframe
    for geom in bbox_geometries:
        vis.add_geometry(geom) # Add bounding box lines
    vis.add_geometry(coord_frame) # Add coordinate frame

    print("   3D可视化窗口已打开。您可以旋转、缩放和平移来查看模型。")
    print("   关闭窗口以结束程序。")
    logging.getLogger().info("   3D可视化窗口已打开。")

    # Run the visualizer
    vis.run()
    vis.destroy_window()

    print("   3D可视化窗口已关闭。")
    logging.getLogger().info("   3D可视化窗口已关闭。")


def assign_colors_to_mesh(original_mesh, all_regions):
    """为原始网格分配顶点颜色，基于连通域。"""
    print("[颜色分配] 开始为网格顶点分配颜色...")
    
    vertices = np.asarray(original_mesh.vertices)
    triangles = np.asarray(original_mesh.triangles)
    num_vertices = len(vertices)
    num_triangles = len(triangles)
    
    vertex_colors = np.zeros((num_vertices, 3))

    def generate_random_color():
        return [random.random(), random.random(), random.random()]

    color_map = {}

    for region in all_regions:
        region_id = region['id']
        face_indices = region['face_indices']
        
        if region_id not in color_map:
            color_map[region_id] = generate_random_color()
        
        color = color_map[region_id]
        
        faces_vertex_indices = triangles[face_indices].flatten()
        vertex_colors[faces_vertex_indices] = color

    # 创建一个新的网格对象而不是修改原始网格
    colored_mesh = o3d.geometry.TriangleMesh()
    colored_mesh.vertices = o3d.utility.Vector3dVector(vertices)
    colored_mesh.triangles = o3d.utility.Vector3iVector(triangles)
    colored_mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
    
    # 复制法线（如果存在）
    if original_mesh.has_triangle_normals():
        colored_mesh.triangle_normals = original_mesh.triangle_normals
    if original_mesh.has_vertex_normals():
        colored_mesh.vertex_normals = original_mesh.vertex_normals
    
    print("[颜色分配] 完成。")
    return colored_mesh  # 返回新的网格对象
def assign_colors_to_region(mesh_o3d, all_regions, hole_region_ids=None):
    """
    根据连通域给网格分配颜色。
    Args:
        mesh_o3d: Open3D TriangleMesh 对象。
        all_regions: region_growing_find_all_surfaces 返回的区域列表。
        hole_region_ids: 一个包含检测到孔洞的区域ID的集合或列表。
    """
    if hole_region_ids is None:
        hole_region_ids = set()
    else:
        # 将其转换为集合以便快速查找
        hole_region_ids = set(hole_region_ids)

    num_triangles = len(mesh_o3d.triangles)
    colors = np.zeros((num_triangles, 3)) # 初始化颜色数组为黑色 (稍后会设置为灰色)

    # 先将所有面设置为灰色
    gray_color = np.array([0.5, 0.5, 0.5]) # 定义灰色
    colors[:] = gray_color # 将整个颜色数组填充为灰色

    # 为检测到孔洞的连通域分配红色
    for region in all_regions:
        if region['id'] in hole_region_ids:
            # 如果该区域ID在hole_region_ids集合中，则将其所有面设置为红色
            red_color = np.array([1.0, 0.0, 0.0]) # 定义红色
            for face_idx in region['face_indices']:
                colors[face_idx] = red_color

    # 将颜色数组赋值给网格
    # 注意：Open3D 通常是给顶点上色，而不是给面（三角形）上色。
    # 为了给面精确上色，我们需要将面的颜色分配给构成它的顶点。
    # 但是，如果一个顶点属于多个不同颜色的面，就需要决定它的颜色。
    # 一种方法是为每个三角形创建独立的顶点副本（即展开网格），但这会增加内存。
    # 另一种方法是尝试给顶点上色，但效果可能不如面着色理想。

    # 方法一：尝试直接给顶点上色（可能会有混合颜色）
    # 这种方法适用于顶点只属于同一颜色区域的情况，但如果有共享顶点跨越不同区域则效果不佳。
    # vertex_colors = np.zeros((len(mesh_o3d.vertices), 3))
    # # 这里比较复杂，因为需要知道每个顶点属于哪些面，然后决定颜色
    # # 不推荐直接用这种方法给面精确着色

    # 方法二：创建一个顶点颜色数组，基于三角形的颜色
    # 我们先创建一个三角形颜色数组，然后将其映射到顶点。
    # 但Open3D的draw_geometries并不总是能完美处理复杂的顶点颜色插值来模拟面颜色。

    # 为了获得最佳的面着色效果，最可靠的方法是：
    # 1. 创建一个新的mesh，其中每个三角形都有自己的独立顶点（即没有共享顶点）。
    # 2. 为这个新mesh的每个顶点分配其所属三角形的颜色。

    # 获取原始mesh的顶点和三角形
    original_vertices = np.asarray(mesh_o3d.vertices)
    original_triangles = np.asarray(mesh_o3d.triangles)

    # 创建新的顶点和颜色数组，每个三角形有3个独立的顶点
    new_vertices = np.zeros((len(original_triangles) * 3, 3))
    new_colors = np.zeros((len(original_triangles) * 3, 3))

    for i, triangle in enumerate(original_triangles):
        start_idx = i * 3
        # 获取三角形的三个顶点
        new_vertices[start_idx:start_idx+3] = original_vertices[triangle]
        # 为这三个顶点分配对应三角形的颜色
        new_colors[start_idx:start_idx+3] = colors[i]

    # 创建一个新的mesh对象用于可视化
    new_mesh = o3d.geometry.TriangleMesh()
    new_mesh.vertices = o3d.utility.Vector3dVector(new_vertices)
    # 每个三角形由3个连续的顶点组成，所以索引是 0,1,2; 3,4,5; 6,7,8; ...
    num_new_triangles = len(original_triangles)
    new_triangle_indices = np.arange(num_new_triangles * 3).reshape(-1, 3)
    new_mesh.triangles = o3d.utility.Vector3iVector(new_triangle_indices)
    new_mesh.vertex_colors = o3d.utility.Vector3dVector(new_colors)

    # 注意：由于顶点不再共享，法线可能也需要重新计算，但对于可视化目的通常不是必需的。
    # new_mesh.compute_vertex_normals() # 可选

    return new_mesh # 返回新的mesh对象，其中包含了颜色信息
def assign_colors_to_region_num(mesh_o3d, all_regions, hole_region_ids=None, highlight_single_region=None, 
                          single_region_color=(0.0, 0.0, 1.0)):  # 默认蓝色高亮
    """
    根据连通域给网格分配颜色。
    Args:
        mesh_o3d: Open3D TriangleMesh 对象。
        all_regions: region_growing_find_all_surfaces 返回的区域列表。
        hole_region_ids: 一个包含检测到孔洞的区域ID的集合或列表。
        highlight_single_region: 单个区域ID，如果提供则仅高亮该区域。
        single_region_color: 高亮单个区域时使用的颜色 (R, G, B)，默认蓝色。
    """
    if hole_region_ids is None:
        hole_region_ids = set()
    else:
        # 将其转换为集合以便快速查找
        if isinstance(hole_region_ids, (int, float)):
            hole_region_ids = {int(hole_region_ids)}
        else:
            hole_region_ids = set(hole_region_ids)

    num_triangles = len(mesh_o3d.triangles)
    colors = np.zeros((num_triangles, 3)) # 初始化颜色数组为黑色 (稍后会设置为灰色)

    # 先将所有面设置为灰色
    gray_color = np.array([0.5, 0.5, 0.5]) # 定义灰色
    colors[:] = gray_color # 将整个颜色数组填充为灰色

    # 如果指定了要高亮的单个区域，优先处理
    if highlight_single_region is not None:
        target_region_id = int(highlight_single_region)
        target_color = np.array(single_region_color)
        
        for region in all_regions:
            if region['id'] == target_region_id:
                for face_idx in region['face_indices']:
                    colors[face_idx] = target_color
                break  # 找到目标区域后退出循环
    else:
        # 为检测到孔洞的连通域分配红色
        for region in all_regions:
            if region['id'] in hole_region_ids:
                # 如果该区域ID在hole_region_ids集合中，则将其所有面设置为红色
                red_color = np.array([1.0, 0.0, 0.0]) # 定义红色
                for face_idx in region['face_indices']:
                    colors[face_idx] = red_color

    # 创建新的顶点和颜色数组，每个三角形有3个独立的顶点
    original_vertices = np.asarray(mesh_o3d.vertices)
    original_triangles = np.asarray(mesh_o3d.triangles)

    # 创建一个新的mesh对象用于可视化
    new_mesh = o3d.geometry.TriangleMesh()
    
    # 为每个三角形创建独立的顶点以保留面颜色
    new_vertices = []
    new_colors = []
    new_triangles = []
    
    for i, triangle in enumerate(original_triangles):
        # 每个三角形使用3个新的顶点
        start_vertex_idx = len(new_vertices)
        
        # 添加三角形的3个顶点
        for j in range(3):
            vertex_idx = triangle[j]
            new_vertices.append(original_vertices[vertex_idx])
            new_colors.append(colors[i])  # 使用对应三角形的颜色
        
        # 添加新的三角形索引
        new_triangles.append([start_vertex_idx, start_vertex_idx + 1, start_vertex_idx + 2])
    
    # 设置新网格的数据
    new_mesh.vertices = o3d.utility.Vector3dVector(np.array(new_vertices))
    new_mesh.triangles = o3d.utility.Vector3iVector(np.array(new_triangles))
    new_mesh.vertex_colors = o3d.utility.Vector3dVector(np.array(new_colors))

    return new_mesh # 返回新的mesh对象，其中包含了颜色信息