from collections import defaultdict
import time

import numpy as np
import pyrender
from stl import mesh
import open3d as o3d
from open3d.visualization import rendering
import os
import random
import heapq
from shapely.geometry import Point, Polygon, LineString
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from open3d.visualization import rendering
from shapely.ops import linemerge, polygonize, unary_union, snap
from scipy.optimize import minimize_scalar
import svgwrite
import logging
from shapely.ops import unary_union
import warnings
import math
import trimesh
from trimesh.path.entities import Line as PathLineEntity
from scipy.spatial import cKDTree
from find_holes import analyze_holes_from_slice_data
from reconstruct_2d_shape import reconstruct_2d_contours_final as reconstruct_2d_contours
from hole_track import analyze_hole_details_adaptive,save_hole_analysis_report
from slice_mesh import calculate_projection_length_along_normal, slice_mesh_with_connected_contours_fixed as slice_mesh_with_plane
from slice_mesh import load_mesh,is_parallel_to_axis_planes
from slice_mesh import draw_hole_bounding_box as draw_hole_bounding_box
from slice_mesh import save_candicate_slice_to_svg,filter_lines_by_boundary
from reconstruct_2d_shape import project_lines_to_2d_with_basis as project_lines_to_2d_with_basis
from shapely import GeometryCollection, MultiLineString, area as shapely_area
# 基本函数存放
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

        print(f"[连通域生长] 开始处理种子面 {seed_idx} (面积: {seed_area:.2f})")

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

        print(f"  -> 区域 #{region_counter} 生长完成，包含 {face_count} 个面，总面积: {total_area:.2f}，法线: ({avg_normal[0]:.3f}, {avg_normal[1]:.3f}, {avg_normal[2]:.3f})")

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

def get_region_boundary_as_lines_3d(stl_mesh, region_face_indices, original_mesh_o3d):
    """
    获取连通域的边界线段 (3D)。
    通过查找只属于连通域内一个面的边来确定外边界。
    
    Args:
        stl_mesh (stl.mesh.Mesh): 原始STL网格对象。
        region_face_indices (set or list): 连通域包含的面的索引集合。
        original_mesh_o3d (open3d.geometry.TriangleMesh): 用于获取3D顶点坐标的Open3D网格。
    
    Returns:
        list: 一个包含 LineString 对象的列表，代表连通域的3D外边界。
    """
    print("  [边界提取] 开始提取连通域外边界...")
    region_face_set = set(region_face_indices) # 转换为集合以加快查找速度
    vertices = np.asarray(original_mesh_o3d.vertices)
    
    # 1. 构建一个映射：边 -> [面索引列表]
    edge_to_faces = {}
    vectors = stl_mesh.vectors # shape: (N, 3, 3)
    
    for face_idx in region_face_set:
        tri_vectors = vectors[face_idx] # shape: (3, 3)
        for i in range(3):
            # 获取边的两个顶点
            v1 = tuple(tri_vectors[i])
            v2 = tuple(tri_vectors[(i + 1) % 3])
            # 使用排序后的元组作为边的唯一标识，避免方向问题 (v1,v2) 和 (v2,v1) 视为同一条边
            edge_key = tuple(sorted([v1, v2]))
            
            if edge_key not in edge_to_faces:
                edge_to_faces[edge_key] = []
            edge_to_faces[edge_key].append(face_idx)

    # 2. 找出只属于连通域内一个面的边（即边界边）
    boundary_edges = []
    for edge_key, faces in edge_to_faces.items():
        # 如果一条边只属于一个面，那它一定是边界边
        # 或者，如果一条边属于两个面，但只有一个面在当前连通域内，那它也是边界边
        faces_in_region = [f for f in faces if f in region_face_set]
        if len(faces_in_region) == 1:
            # 这条边只属于连通域内的一个面，是外边界
            boundary_edges.append(edge_key)

    # 3. 将边界边转换为 LineString 对象
    boundary_lines_3d = []
    for v1_tuple, v2_tuple in boundary_edges:
        # 在 Open3D mesh 中查找对应的顶点索引和坐标
        idx1 = -1
        idx2 = -1
        for i, vert in enumerate(vertices):
            if idx1 == -1 and np.allclose(vert, v1_tuple):
                idx1 = i
            if idx2 == -1 and np.allclose(vert, v2_tuple):
                idx2 = i
            if idx1 != -1 and idx2 != -1:
                break
        
        if idx1 == -1 or idx2 == -1:
            print(f"    警告: 在 Open3D mesh 中未找到边界边的一个或多个顶点: {v1_tuple} -> {v2_tuple}")
            continue

        # 获取实际的3D坐标
        p1 = vertices[idx1]
        p2 = vertices[idx2]
        
        # 添加边作为 LineString
        boundary_lines_3d.append(LineString([p1, p2]))
    
    print(f"  [边界提取] 提取了 {len(boundary_lines_3d)} 条外边界线段。")
    return boundary_lines_3d

#获取连通域边界
def get_region_boundary_as_lines_3d_kdtree(stl_mesh, region_face_indices, original_mesh_o3d, tolerance=1e-6):
    """
    使用 KDTree 进行快速最近邻查找的优化版本。
    预计在几秒到几十秒内完成，保持精确性。
    这个函数会有很严重的精度误差
    """
    print("  [边界提取] 开始提取连通域外边界 (KDTree版)...")
    
    vertices = np.asarray(original_mesh_o3d.vertices, dtype=np.float64)
    vectors = stl_mesh.vectors
    region_face_set = set(region_face_indices)
    
    # 构建 KDTree（这会很高效）
    tree = cKDTree(vertices)
    
    # 构建边到面的映射
    edge_to_faces = defaultdict(list)
    
    for face_idx in region_face_set:
        tri_vectors = vectors[face_idx]
        for i in range(3):
            v1 = tuple(tri_vectors[i])
            v2 = tuple(tri_vectors[(i + 1) % 3])
            edge_key = tuple(sorted([v1, v2]))
            edge_to_faces[edge_key].append(face_idx)

    # 找出边界边
    boundary_edges = []
    for edge, faces in edge_to_faces.items():
        faces_in_region = [f for f in faces if f in region_face_set]
        if len(faces_in_region) == 1:
            boundary_edges.append(edge)

    # 使用 KDTree 进行快速查找（这是关键优化）
    boundary_lines_3d = []
    for v1, v2 in boundary_edges:
        # 查找最近的顶点，限制在容差范围内
        distances1, indices1 = tree.query(v1, distance_upper_bound=tolerance)
        distances2, indices2 = tree.query(v2, distance_upper_bound=tolerance)
        
        # 检查是否找到了有效顶点
        if distances1 <= tolerance and distances2 <= tolerance:
            p1 = vertices[indices1]
            p2 = vertices[indices2]
            boundary_lines_3d.append(LineString([p1, p2]))
        else:
            print(f"    警告: 未找到顶点 {v1} 或 {v2} (距离: {distances1}, {distances2})")

    print(f"  [边界提取] 提取了 {len(boundary_lines_3d)} 条外边界线段。")
    return boundary_lines_3d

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


def distance(p1, p2):
    """计算两点间距离"""
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**0.5


def check_holes_in_slice_result(lines_3d, plane_normal, plane_origin, resolution=0.01):
    """
    检查一组3D线段（切片结果）在投影到切片平面上后是否存在孔洞。
    
    Args:
        lines_3d (list): 3D线段列表 (LineString objects)。
        plane_normal (np.array): 切片平面法线。
        plane_origin (np.array): 切片平面上一点。
        resolution (float): 用于Shapely操作的分辨率/容差。
    
    Returns:
        tuple: (holes_found: bool, hole_polygons: list)
    """
    print(f"  [孔洞检测] 分析 {len(lines_3d)} 条线段...")
    
    if not lines_3d:
        print("    [孔洞检测] 输入线段为空。")
        return False, []

    # 1. 投影到2D平面
    world_up = np.array([0, 0, 1])
    if abs(np.dot(plane_normal, world_up)) > 0.999:
        world_up = np.array([1, 0, 0])
    
    U = np.cross(plane_normal, world_up)
    U = U / np.linalg.norm(U)
    V = np.cross(plane_normal, U)
    V = V / np.linalg.norm(V)
    
    projected_lines_2d = []
    for line_3d in lines_3d:
        coords_3d = list(line_3d.coords)
        projected_coords_2d = []
        for p3d in coords_3d:
            p3d_vec = np.array(p3d) - plane_origin
            u_coord = np.dot(p3d_vec, U)
            v_coord = np.dot(p3d_vec, V)
            projected_coords_2d.append((u_coord, v_coord))
        
        if len(projected_coords_2d) >= 2:
            projected_lines_2d.append(LineString(projected_coords_2d))

    if not projected_lines_2d:
        print("    [孔洞检测] 投影后的2D线段为空。")
        return False, []
        
    # 2. 使用 Shapely 合并线段，形成多边形
    merged_geometry = unary_union(projected_lines_2d)
    print(f"    [孔洞检测] Shapely 合并后得到的几何体类型: {merged_geometry.geom_type}")

    # 3. 检查是否存在孔洞
    holes_found = False
    hole_polygons = []

    if hasattr(merged_geometry, 'geoms'):
        for geom in merged_geometry.geoms:
            if geom.geom_type == 'Polygon' and len(geom.interiors) > 0:
                holes_found = True
                print(f"    [孔洞检测] 在 Polygon 中发现 {len(geom.interiors)} 个孔洞。")
                hole_polygons.extend(list(geom.interiors))
    elif merged_geometry.geom_type == 'Polygon' and len(merged_geometry.interiors) > 0:
        holes_found = True
        print(f"    [孔洞检测] 发现 {len(merged_geometry.interiors)} 个孔洞。")
        hole_polygons.extend(list(merged_geometry.interiors))
    else:
        print(f"    [孔洞检测] 合并结果为 {merged_geometry.geom_type}，不是带孔的 Polygon。")

    return holes_found, hole_polygons

def save_slice_to_svg_boundary(result_input, plane_normal, U_unused, V_unused, plane_origin, offset_mm, normal_vector, output_dir, stl_filename):
    """
    更新版SVG保存函数，区分边界线和内部切片线
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 格式化法向量为字符串，用于文件名
    norm_str = f"[{normal_vector[0]:.3f},{normal_vector[1]:.3f},{normal_vector[2]:.3f}]"
    norm_str_clean = norm_str.replace('.', '_').replace('-', 'm').replace(',', '_')
    
    if isinstance(result_input, dict):
        # 处理轮廓重建结果
        filename_suffix = "_recon"
        polygons = result_input.get('polygons', [])
        lines_remaining = result_input.get('lines', [])
        
        all_geoms_for_bounds = []
        for p in polygons:
            all_geoms_for_bounds.extend(p.exterior.coords)
            for h in p.interiors:
                all_geoms_for_bounds.extend(h.coords)
        all_geoms_for_bounds.extend([(pt[0], pt[1]) for l in lines_remaining for pt in l.coords])
        
    elif isinstance(result_input, list):
        # 处理线段列表
        filename_suffix = ""
        all_lines_2d = result_input
        all_geoms_for_bounds = [(pt[0], pt[1]) for l in all_lines_2d for pt in l.coords]
    else:
        print("    [SVG保存] 输入格式错误，必须是 list 或 dict。")
        return

    if not all_geoms_for_bounds:
        print("    [SVG保存] 无几何体可绘制，跳过。")
        filename = f"{stl_filename}{filename_suffix}_{norm_str_clean}_step_{offset_mm:.2f}mm.svg"
        filepath = os.path.join(output_dir, filename)
        dwg = svgwrite.Drawing(filepath, size=("100px", "100px"), profile='full')
        dwg.set_desc(title=f"Empty Slice at offset {offset_mm:.2f}mm", desc="No geometry found.")
        dwg.save()
        return

    xs = [p[0] for p in all_geoms_for_bounds]
    ys = [p[1] for p in all_geoms_for_bounds]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    # 设置画布尺寸，留出10%的边距
    margin = 0.1 * max(max_x - min_x, max_y - min_y)
    canvas_width = (max_x - min_x + 2 * margin) * 10
    canvas_height = (max_y - min_y + 2 * margin) * 10
    
    def to_svg_coords(x, y):
        svg_x = (x - min_x + margin) * 10
        svg_y = canvas_height - (y - min_y + margin) * 10
        return svg_x, svg_y

    filename = f"{stl_filename}{filename_suffix}_{norm_str_clean}_step_{offset_mm:.2f}mm.svg"
    filepath = os.path.join(output_dir, filename)
    print(f"  [SVG保存] 正在保存: {filepath}")
    
    dwg = svgwrite.Drawing(filepath, size=(f"{canvas_width}px", f"{canvas_height}px"), profile='full')

    # 添加元数据描述
    metadata_text = (
        f"Plane Normal: [{normal_vector[0]:.6f}, {normal_vector[1]:.6f}, {normal_vector[2]:.6f}]\n"
        f"Offset from Base: {offset_mm:.6f} mm\n"
        f"Plane Origin: [{plane_origin[0]:.6f}, {plane_origin[1]:.6f}, {plane_origin[2]:.6f}]\n"
        f"Scale: 1 unit = 1 mm"
    )
    dwg.set_desc(title=f"Slice at offset {offset_mm:.2f}mm", desc=metadata_text)

    if isinstance(result_input, dict):
        # 处理重建结果
        for poly in polygons:
            # 绘制外边界（粗黑线）
            exterior_coords = list(poly.exterior.coords)
            points_svg = [to_svg_coords(*p) for p in exterior_coords]
            path_data = "M " + " L ".join([f"{x},{y}" for x, y in points_svg])
            dwg.add(dwg.path(d=path_data, fill="lightgray", stroke="black", stroke_width=2))
            
            # 绘制内部孔洞边界（细红线）
            for interior_ring in poly.interiors:
                interior_coords = list(interior_ring.coords)
                points_svg = [to_svg_coords(*p) for p in interior_coords]
                path_data = "M " + " L ".join([f"{x},{y}" for x, y in points_svg])
                dwg.add(dwg.path(d=path_data, fill="none", stroke="red", stroke_width=1))
        
        # 绘制剩余的线段
        for line in lines_remaining:
            points_svg = [to_svg_coords(*p) for p in line.coords]
            path_data = "M " + " L ".join([f"{x},{y}" for x, y in points_svg])
            dwg.add(dwg.path(d=path_data, fill="none", stroke="blue", stroke_width=1))

    elif isinstance(result_input, list):
        # 处理线段列表 - 这里你可以根据需要区分边界线和内部线
        for i, line in enumerate(all_lines_2d):
            points_svg = [to_svg_coords(*p) for p in line.coords]
            path_data = "M " + " L ".join([f"{x},{y}" for x, y in points_svg])
            # 假设前N条是边界线（取决于你的具体实现）
            if i < 10:  # 假设前10条是边界线，实际应根据你的逻辑调整
                stroke_color = "black"
                stroke_width = 2
            else:
                stroke_color = "blue"  
                stroke_width = 1
            dwg.add(dwg.path(d=path_data, fill="none", stroke=stroke_color, stroke_width=stroke_width))

    dwg.save()
    print(f"  [SVG保存] 成功保存至: {filepath}")
def save_slice_to_svg(result_input, U, V, plane_origin, offset_mm, normal_vector, output_dir, stl_filename):
    """
    将2D切片结果（支持 LineString 列表 或 {'polygons': [...], 'lines': [...]} 字典）保存为SVG文件。
    如果输入是 LineString 列表，则按原逻辑处理。
    如果输入是字典，则分别绘制多边形（外边界填充，内边界镂空）和线段。
    
    Args:
        result_input (list or dict): 
            - 如果是 list[LineString]: 旧的投影后线段列表。
            - 如果是 dict: 轮廓重建结果 {'polygons': [Polygon], 'lines': [LineString]}
        U (np.array): 投影基向量1。
        V (np.array): 投影基向量2。
        plane_origin (np.array): 切片平面原点。
        offset_mm (float): 切片相对于基准平面的偏移量 (mm)。
        normal_vector (np.array): 切片平面法向量。
        output_dir (str): 输出目录。
        stl_filename (str): STL文件名（不含扩展名）。
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 格式化法向量为字符串，用于文件名
    norm_str = f"[{normal_vector[0]:.3f},{normal_vector[1]:.3f},{normal_vector[2]:.3f}]"
    norm_str_clean = norm_str.replace('.', '_').replace('-', 'm').replace(',', '_')
    
    # 根据输入类型调整文件名
    if isinstance(result_input, dict):
        filename_suffix = "_recon"
        polygons = result_input.get('polygons', [])
        lines_remaining = result_input.get('lines', [])
        all_geoms_for_bounds = []
        for p in polygons:
            all_geoms_for_bounds.extend(p.exterior.coords)
            for h in p.interiors:
                all_geoms_for_bounds.extend(h.coords)
        all_geoms_for_bounds.extend([(pt[0], pt[1]) for l in lines_remaining for pt in l.coords])
    elif isinstance(result_input, list):
        filename_suffix = ""
        projected_lines_2d = result_input
        all_geoms_for_bounds = [(pt[0], pt[1]) for l in projected_lines_2d for pt in l.coords]
    else:
        print("    [SVG保存] 输入格式错误，必须是 list 或 dict。")
        return

    if not all_geoms_for_bounds:
        print("    [SVG保存] 无几何体可绘制，跳过。")
        # 仍然创建一个空的SVG文件
        filename = f"{stl_filename}{filename_suffix}_{norm_str_clean}_step_{offset_mm:.2f}mm.svg"
        filepath = os.path.join(output_dir, filename)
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
    canvas_width = (max_x - min_x + 2 * margin) * 10 # 1 unit = 10px for better visibility
    canvas_height = (max_y - min_y + 2 * margin) * 10
    
    # SVG 坐标系：左上角为 (0, 0)，Y轴向下为正。
    # 我们的2D坐标系是 Y向上为正，所以需要翻转Y轴。
    def to_svg_coords(x, y):
        svg_x = (x - min_x + margin) * 10
        svg_y = canvas_height - (y - min_y + margin) * 10
        return svg_x, svg_y

    # 创建SVG文档
    filename = f"{stl_filename}{filename_suffix}_{norm_str_clean}_step_{offset_mm:.2f}mm.svg"
    filepath = os.path.join(output_dir, filename)
    print(f"  [SVG保存] 正在保存: {filepath}")
    
    dwg = svgwrite.Drawing(filepath, size=(f"{canvas_width}px", f"{canvas_height}px"), profile='full')

    # 添加元数据描述 (Description element)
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
        # --- 处理重建结果 ---
        for poly in polygons:
            # 1. 构建路径数据
            path_data_parts = []
            # 添加外边界 (逆时针，用于填充)
            exterior_coords = list(poly.exterior.coords)
            if len(exterior_coords) > 1:
                if exterior_coords[0] != exterior_coords[-1]: # 确保闭合
                    exterior_coords.append(exterior_coords[0])
                path_m = f"M {' '.join([f'{to_svg_coords(*p)[0]},{to_svg_coords(*p)[1]}' for p in exterior_coords[:1]])}"
                path_l = f"L {' '.join([f'{to_svg_coords(*p)[0]},{to_svg_coords(*p)[1]}' for p in exterior_coords[1:]])}"
                path_data_parts.append(f"{path_m} {path_l} Z") # Z 表示闭合
            
            # 2. 添加内边界 (顺时针，用于镂空)
            for interior_ring in poly.interiors:
                interior_coords = list(interior_ring.coords)
                if len(interior_coords) > 1:
                    if interior_coords[0] != interior_coords[-1]: # 确保闭合
                        interior_coords.append(interior_coords[0])
                    path_m = f"M {' '.join([f'{to_svg_coords(*p)[0]},{to_svg_coords(*p)[1]}' for p in interior_coords[:1]])}"
                    path_l = f"L {' '.join([f'{to_svg_coords(*p)[0]},{to_svg_coords(*p)[1]}' for p in interior_coords[1:]])}"
                    path_data_parts.append(f"{path_m} {path_l} Z") # Z 表示闭合
            
            # 3. 合并路径并添加到SVG
            final_path_data = " ".join(path_data_parts)
            dwg.add(dwg.path(d=final_path_data, fill="lightgray", stroke="black", stroke_width=1))

        # 绘制剩余的线段
        for line in lines_remaining:
            points_svg = [to_svg_coords(p[0], p[1]) for p in line.coords]
            path_data = "M " + " L ".join([f"{x},{y}" for x, y in points_svg])
            dwg.add(dwg.path(d=path_data, fill="none", stroke="red", stroke_width=1)) # 用红色表示未闭合的线

    elif isinstance(result_input, list):
        # --- 处理原始线段列表 (兼容旧逻辑) ---
        for line in projected_lines_2d:
            points_svg = [to_svg_coords(p[0], p[1]) for p in line.coords]
            path_data = "M " + " L ".join([f"{x},{y}" for x, y in points_svg])
            dwg.add(dwg.path(d=path_data, fill="none", stroke="black", stroke_width=1))

    # 保存SVG文件
    dwg.save()
    print(f"  [SVG保存] 成功保存至: {filepath}")
def perform_multiple_slices_and_check_holes(stl_mesh, largest_inclined_region, original_mesh_o3d, num_slices=5, step_size=0.1, resolution=0.01, save_svg=True):
    """
    在连通域法线方向上进行多次切片，并检测每次切片结果中的孔洞。
    可选地将每次切片结果保存为SVG。
    
    Args:
        stl_mesh (stl.mesh.Mesh): 用于获取面和顶点信息的原始STL网格。
        largest_inclined_region (dict): 找到的最大斜面信息。
        original_mesh_o3d (open3d.geometry.TriangleMesh): 用于获取3D顶点坐标的Open3D网格。
        num_slices (int): 切片次数 (奇数更佳，包含中心平面)。
        step_size (float): 每次偏移的距离 (mm)。
        resolution (float): 用于Shapely操作的分辨率/容差 (现在用于轮廓重建)。
        save_svg (bool): 是否保存SVG文件。
    
    Returns:
        list: 一个包含每次切片结果的列表，每个元素是 (offset_distance, holes_found, hole_details)。
    """
    print(f"[多次切片与孔洞检测] 开始沿法线方向进行 {num_slices} 次切片...")

    region_face_indices = largest_inclined_region['face_indices']
    region_normal = largest_inclined_region['normal']

    # --- 修正部分：获取连通域所有顶点，计算中心点作为基准 ---
    # 使用 numpy-stl 的 vectors 属性
    region_vectors = stl_mesh.vectors[list(region_face_indices)] # shape: (N, 3, 3)
    region_vertices_3d = region_vectors.reshape(-1, 3) # shape: (N*3, 3) 将所有顶点铺平
    base_origin = np.mean(region_vertices_3d, axis=0)
    # --- 修正结束 ---

    slice_results = []

    # 构建邻接面集合
    adjacency_list = build_adjacency_list(stl_mesh)
    faces_to_check = set(region_face_indices)
    for face_idx in region_face_indices:
        faces_to_check.update(adjacency_list[face_idx])
    faces_to_check = faces_to_check - set(region_face_indices)
    print(f"  [多次切片] 将检查连通域自身({len(region_face_indices)}个面) 和 {len(faces_to_check)} 个外部邻接面。")

    # 准备SVG输出目录
    stl_base_name = os.path.splitext(os.path.basename(STL_path))[0] # 确保 STL_path 是全局变量或传入
    svg_output_dir = os.path.join(r"D:\Code\svg", stl_base_name, "slope")
    
    # 确定偏移范围
    offsets = np.linspace(- (num_slices // 2) * step_size, (num_slices // 2) * step_size, num_slices)

    for offset in offsets:
        print(f"  [切片 #{list(offsets).index(offset)+1}/{num_slices}] 偏移量: {offset:.3f} mm")
        
        current_origin = base_origin + region_normal * offset
        
        # 1. 获取连通域边界
        # boundary_lines_3d = get_region_boundary_as_lines_3d(stl_mesh, region_face_indices, original_mesh_o3d)
        # boundary_lines_3d = get_region_boundary_as_lines_3d_optimized(stl_mesh, region_face_indices, original_mesh_o3d, tolerance=1e-6)
        # boundary_lines_3d = get_region_boundary_as_lines_3d_gpu(stl_mesh, region_face_indices, original_mesh_o3d, tolerance=1e-6)
        boundary_lines_3d = get_region_boundary_as_lines_3d_direct(stl_mesh, region_face_indices)


        # 2. 对邻接面进行切片
        slice_lines_3d,slice_lines_2d_unused= slice_mesh_with_plane(original_mesh_o3d, region_normal, current_origin, faces_to_check)
        
        

        # 3. 合并边界线和切片线
        all_lines_3d = boundary_lines_3d + slice_lines_3d
        
        # 4. 投影到2D (为了轮廓重建和SVG保存)
        world_up = np.array([0, 0, 1])
        if abs(np.dot(region_normal, world_up)) > 0.999:
            world_up = np.array([1, 0, 0])
        U = np.cross(region_normal, world_up)
        U = U / np.linalg.norm(U)
        V = np.cross(region_normal, U)
        V = V / np.linalg.norm(V)
        
        projected_lines_2d = []
        for line_3d in all_lines_3d:
            coords_3d = list(line_3d.coords)
            projected_coords_2d = []
            for p3d in coords_3d:
                p3d_vec = np.array(p3d) - current_origin
                u_coord = np.dot(p3d_vec, U)
                v_coord = np.dot(p3d_vec, V)
                projected_coords_2d.append((u_coord, v_coord))
            if len(projected_coords_2d) >= 2:
                projected_lines_2d.append(LineString(projected_coords_2d))
        projected_lines_2d = [force_close_line(line, tolerance=1e-3) for line in projected_lines_2d]
        # --- 新增：轮廓重建 ---
        # contour_result = reconstruct_2d_contours(projected_lines_2d, tolerance=resolution, min_area=resolution**2) # 使用 resolution 作为容差和最小面积
        contour_result = reconstruct_2d_contours(projected_lines_2d, tolerance=resolution, min_area=resolution**2)
        polygons = contour_result['polygons']
        lines_remaining = contour_result['lines'] # 可能有一些无法闭合的线条

        # --- 检查孔洞 (基于重建的轮廓) ---
        holes_found = any(len(poly.interiors) > 0 for poly in polygons)
        hole_details = []
        if holes_found:
            for i, poly in enumerate(polygons):
                if poly.interiors:
                    hole_details.append({
                        'region_id': i,
                        'exterior_area': poly.area,
                        'hole_count': len(poly.interiors),
                        'hole_areas': [h.area for h in poly.interiors],
                        'exterior_coords': list(poly.exterior.coords) if poly.exterior else [],
                        'interior_coords': [list(h.coords) for h in poly.interiors] # 保存孔洞坐标
                    })

        # 6. 保存SVG (使用重建后的轮廓)
        if save_svg:
             # contour_result, # <--- 传入 {'polygons': [...], 'lines': [...]}
            save_slice_to_svg(
                projected_lines_2d,
                U, V, current_origin, offset, region_normal,
                svg_output_dir, stl_base_name
            )
            save_slice_to_svg(
                contour_result,  # 重建的轮廓
                U, V, current_origin, offset, region_normal,
                svg_output_dir, f"{stl_base_name}_recon"
            )

        slice_results.append((offset, holes_found, hole_details))
        
        if holes_found:
            print(f"    -> 在偏移 {offset:.3f} mm 处检测到孔洞！")
        else:
            print(f"    -> 在偏移 {offset:.3f} mm 处未检测到孔洞。")

    print(f"[多次切片与孔洞检测] 完成。")
    return slice_results
def perform_multiple_slices_and_check_holes_fiexd(stl_mesh, stl_path, largest_inclined_region, original_mesh_o3d, num_slices=5, step_size=0.1, resolution=0.01, save_svg=True):
    """
    在连通域法线方向上进行多次切片，并检测每次切片结果中的孔洞。
    """
    print(f"[多次切片与孔洞检测] 开始沿法线方向进行 {num_slices} 次切片...")

    region_face_indices = largest_inclined_region['face_indices']
    region_normal = largest_inclined_region['normal']

    # --- 获取连通域所有顶点，计算中心点作为基准 ---
    region_vectors = stl_mesh.vectors[list(region_face_indices)] # shape: (N, 3, 3)
    region_vertices_3d = region_vectors.reshape(-1, 3) # shape: (N*3, 3) 将所有顶点铺平
    base_origin = np.mean(region_vertices_3d, axis=0)

    slice_results = []

    # 构建邻接面集合（这些是要被切片的面）
    adjacency_list = build_adjacency_list(stl_mesh)
    faces_to_check = set(region_face_indices)
    for face_idx in region_face_indices:
        faces_to_check.update(adjacency_list[face_idx])
    faces_to_check = faces_to_check - set(region_face_indices)  # 只取邻接面，不包括连通域本身
    print(f"  [多次切片] 将检查连通域自身({len(region_face_indices)}个面) 和 {len(faces_to_check)} 个外部邻接面。")

    # 准备SVG输出目录
    stl_base_name = os.path.splitext(os.path.basename(stl_path))[0]
    svg_output_dir = os.path.join(r"D:\Code\svg", stl_base_name, "slope")
    
    offsets = np.linspace(- (num_slices // 2) * step_size, (num_slices // 2) * step_size, num_slices)

    for offset in offsets:
        print(f"  [切片 #{list(offsets).index(offset)+1}/{num_slices}] 偏移量: {offset:.3f} mm")
        
        current_origin = base_origin + region_normal * offset
        
        # 1. 获取连通域边界线（这形成了一个封闭的区域）
        boundary_lines_3d = get_region_boundary_as_lines_3d_direct(
            stl_mesh, region_face_indices,
        )
        
        # 2. 对邻接面进行切片（这些是穿过连通域区域的内部结构）
        slice_lines_3d, slice_lines_2d_unused = slice_mesh_with_plane(
            original_mesh_o3d, region_normal, current_origin, faces_to_check
        )
        
        # 3. 重要：将边界线和切片线合并
        all_lines_3d = boundary_lines_3d + slice_lines_3d
        print(f"    合并后: 边界线 {len(boundary_lines_3d)}, 切片线 {len(slice_lines_3d)}, 总计 {len(all_lines_3d)}")
        
        # 4. 投影到2D切片平面
        projected_lines_2d = project_lines_to_2d_with_basis(all_lines_3d, region_normal, current_origin)
        
        # 5. 强制闭合边界线（确保连通域边界是封闭的）
        processed_lines_2d = []
        for i, line in enumerate(projected_lines_2d):
            if i < len(boundary_lines_3d):  # 这些是边界线，需要强制闭合
                closed_line = force_close_line(line, tolerance=1e-3)
                processed_lines_2d.append(closed_line)
            else:  # 这些是切片线，按需处理
                processed_lines_2d.append(force_close_line(line, tolerance=1e-6))
        
        # 6. 轮廓重建 - 这里是关键！边界线 + 内部切片线应该能形成带孔的多边形
        contour_result = reconstruct_2d_contours(processed_lines_2d, tolerance=resolution, min_area=resolution**2)
        polygons = contour_result['polygons']
        lines_remaining = contour_result['lines']

        # 7. 检查孔洞：如果多边形有内部环（interiors），则说明有孔洞
        holes_found = any(len(poly.interiors) > 0 for poly in polygons)
        hole_details = []
        if holes_found:
            for i, poly in enumerate(polygons):
                if poly.interiors:
                    hole_details.append({
                        'region_id': i,
                        'exterior_area': poly.area,
                        'hole_count': len(poly.interiors),
                        'hole_areas': [h.area for h in poly.interiors],
                        'exterior_coords': list(poly.exterior.coords) if poly.exterior else [],
                        'interior_coords': [list(h.coords) for h in poly.interiors]
                    })

        # 8. 保存SVG
        if save_svg:
            # 保存原始线段（区分边界和内部）
            save_slice_to_svg_boundary(
                processed_lines_2d,
                region_normal, np.array([1,0,0]), np.array([0,0,1]), current_origin, 
                offset, region_normal, svg_output_dir, stl_base_name
            )
            # 保存重建的轮廓
            save_slice_to_svg_boundary(
                contour_result,
                region_normal, np.array([1,0,0]), np.array([0,0,1]), current_origin, 
                offset, region_normal, svg_output_dir, f"{stl_base_name}_recon"
            )

        slice_results.append((offset, holes_found, hole_details))
        
        if holes_found:
            print(f"    -> 在偏移 {offset:.3f} mm 处检测到孔洞！")
        else:
            print(f"    -> 在偏移 {offset:.3f} mm 处未检测到孔洞。")

    print(f"[多次切片与孔洞检测] 完成。")
    return slice_results

def preprocess_lines_for_polygonize(lines, tolerance=1e-5):
    """用 snap 合并接近的端点，提高 polygonize 成功率。"""
    if not lines:
        return lines
    
    # 先合并所有线段成一个几何体（用于找参考点）
    merged = unary_union(lines)
    
    # 将所有线段吸附到 merged 上（即让端点对齐到最近的顶点）
    snapped = snap(lines, merged, tolerance=tolerance)
    
    # 再次强制闭合（因为 snap 不保证闭合）
    snapped = [force_close_line(line, tolerance) for line in snapped]
    
    return snapped
def force_close_line(line, tolerance=1e-6):
    """如果线段首尾距离小于 tolerance，则将其闭合（重复首点）。"""
    if line.is_empty or len(list(line.coords)) < 2:
        return line
    
    coords = list(line.coords)
    p0 = np.array(coords[0])
    p_last = np.array(coords[-1])
    
    if np.linalg.norm(p0 - p_last) < tolerance:
        # 已经接近闭合，创建新线段（避免修改原对象）
        new_coords = coords + [coords[0]]
        try:
            return LineString(new_coords)
        except:
            return line  # 回退到原线段
    return line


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


def see_all_region(STL_path  
):
    """"
    古老的主函数，用于加载STL文件，执行连通域分析，并输出结果。
    """
    # STL_path = r"D:\Code\Test_SAMPLE\hole_on_slope.STL" # 请替换为您的STL文件路径
    start_time = time.time()
    all_regions = None
    
    original_mesh_o3d, stl_mesh_for_analysis = load_mesh(STL_path)
    all_regions = region_growing_find_all_surfaces(stl_mesh_for_analysis, angle_threshold_deg=1.0)

    

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"\n总耗时: {elapsed_time:.2f} 秒")
    # 最后可视化整个网格并根据连通域着色（如果需要）
    colored_mesh = assign_colors_to_mesh(original_mesh_o3d, all_regions)
    o3d.visualization.draw_geometries([colored_mesh], mesh_show_wireframe=True, mesh_show_back_face=False)
    

# --- 主程序入口 ---
def visualize_all_region_boundaries():
    #用来检查get_region_boundary_as_lines_3d函数是否能正确提取边界线并可视化
    STL_path = r"D:\Code\Test_SAMPLE\hole_on_slope.stl"

    start_time = time.time()
    original_mesh = None
    
    # 1. 加载原始STL模型 (兼容处理)
    if os.path.exists(STL_path):
        try:
            original_mesh = o3d.io.read_triangle_mesh(STL_path)
            print("成功使用 Open3D 直接加载 STL。")
            if not original_mesh.has_triangle_normals():
                original_mesh.compute_triangle_normals()
        except Exception as e:
            print(f"Open3D 直接加载失败，原因: {e}")
            try:
                stl_mesh = mesh.Mesh.from_file(STL_path)
                vertices_stl = stl_mesh.vectors.reshape(-1, 3)
                unique_vertices, indices = np.unique(vertices_stl, axis=0, return_inverse=True)
                triangles_indices = indices.reshape(-1, 3)

                vertices_o3d = o3d.utility.Vector3dVector(unique_vertices)
                triangles_o3d = o3d.utility.Vector3iVector(triangles_indices)
                
                original_mesh = o3d.geometry.TriangleMesh(vertices_o3d, triangles_o3d)
                original_mesh.compute_triangle_normals()
                print("成功使用 numpy-stl 加载并转换为 Open3D mesh。")
            except Exception as e2:
                print(f"使用 numpy-stl 加载也失败: {e2}")
                original_mesh = None
    else:
        print(f"警告: 未找到 STL 文件: {STL_path}")
        return

    if original_mesh is None:
        print("❌ 无法加载STL文件，退出。")
        return

    # 2. 对原始STL格式进行连通域生长分析
    stl_mesh_for_analysis = mesh.Mesh.from_file(STL_path)
    all_regions = region_growing_find_all_surfaces(stl_mesh_for_analysis, angle_threshold_deg=1.0)

    print(f"\n--- 总共找到 {len(all_regions)} 个连通区域 ---")

    # 3. 动态确定子图网格布局 (例如，每行5个子图)
    num_regions = len(all_regions)
    cols = 5
    rows = (num_regions + cols - 1) // cols  # 向上取整
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4)) # 每个子图大约4x4英寸
    # 如果只有一个子图，axes 不是数组，需要特殊处理
    if num_regions == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes # 如果只有一行，保持为一维数组
    else:
        axes = axes.flatten() # 将多维数组展平以便于迭代

    # 4. 遍历所有区域，提取边界并投影到2D
    print("--- 开始提取并投影所有区域的边界线 ---")
    for i, region in enumerate(all_regions):
        print(f"  正在处理区域 #{region['id']} (面数: {region['face_count']}, 面积: {region['total_area']:.2f})")
        
        # 获取该区域的3D边界线 (使用新函数)
        boundary_lines_3d = get_region_boundary_as_lines_3d_direct(
            stl_mesh_for_analysis, region['face_indices']
        )
        
        # boundary_lines_3d = get_region_boundary_as_lines_3d(
        #     stl_mesh_for_analysis, region['face_indices'], original_mesh
        # )
        
        if not boundary_lines_3d:
            print(f"    ⚠️ 区域 #{region['id']} 未提取到边界线。")
            # 即使没有边界线，也要设置子图标题并隐藏坐标轴
            axes[i].set_title(f'Region {region["id"]} (No Boundary)')
            axes[i].axis('off') # 隐藏无内容的子图
            continue

        # --- 计算区域的质心作为平面原点 ---
        # 从STL mesh中获取该区域涉及的所有顶点
        region_vertices = set()
        for face_idx in region['face_indices']:
            face_tri = stl_mesh_for_analysis.vectors[face_idx] # shape (3, 3)
            for vertex in face_tri:
                region_vertices.add(tuple(vertex))
        
        if not region_vertices:
            print(f"    ⚠️ 区域 #{region['id']} 无法获取顶点。")
            axes[i].set_title(f'Region {region["id"]} (No Vertices)')
            axes[i].axis('off')
            continue
        
        region_vertices_array = np.array(list(region_vertices))
        centroid = np.mean(region_vertices_array, axis=0)
        # -----------------------------

        # 使用区域的平均法线作为投影平面的法线
        plane_normal = region['normal']
        plane_origin = centroid
        
        # 投影到2D
        try:
            projected_lines_2d = project_lines_to_2d_with_basis(boundary_lines_3d, plane_normal, plane_origin)
        except TypeError as e:
            print(f"    错误: project_lines_to_2d_with_basis 调用失败: {e}")
            axes[i].set_title(f'Region {region['id']} (Projection Error)')
            axes[i].axis('off')
            continue

        if not projected_lines_2d:
            print(f"    ⚠️ 区域 #{region['id']} 投影到2D失败或无有效线段。")
            axes[i].set_title(f'Region {region["id"]} (Proj Failed)')
            axes[i].axis('off')
            continue

        # 将2D线段绘制到当前区域对应的子图上
        ax = axes[i]
        segments = []
        for line_2d in projected_lines_2d:
            coords = np.array(line_2d.coords)
            if len(coords) >= 2:
                segments.append(coords)
        
        if segments:
            # 固定颜色，例如蓝色，或者也可以用随机色
            color = 'blue'
            lc = LineCollection(segments, colors=[color], linewidths=1.5, alpha=0.8)
            ax.add_collection(lc)
            ax.set_title(f'Region {region["id"]} ({region["face_count"]} faces)')
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.set_aspect('equal')
            
            # 设置坐标轴范围，使其更紧凑
            all_x = [p[0] for seg in segments for p in seg]
            all_y = [p[1] for seg in segments for p in seg]
            if all_x and all_y:
                margin = max(max(all_x) - min(all_x), max(all_y) - min(all_y)) * 0.1
                ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
                ax.set_ylim(min(all_y) - margin, max(all_y) + margin)
        else:
            # 如果投影后没有线段，也隐藏坐标轴
            ax.set_title(f'Region {region["id"]} (No Proj Segments)')
            ax.axis('off')

    # 5. 隐藏多余的子图
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"\n2D子图可视化完成。总耗时: {elapsed_time:.2f} 秒")
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.suptitle('All Region Boundaries Projected to 2D (Subplots)', fontsize=16)
    print("--- 2D子图可视化完成 ---")
    plt.tight_layout()
    plt.show()
def visualize_all_region_slices(stl_file_path=r"D:\Code\Test_SAMPLE\hole_on_slope.STL", slice_offset=0.0, show_boundary=True,log_file_path=None):
    """
    加载STL，找到所有连通域，对每个连通域进行一次切片，
    并将所有切片的2D线条（轮廓重建后）可视化在多个matplotlib子图中。
    结果在一个独立的matplotlib窗口中展示。
    
    :param stl_file_path: STL文件路径
    :param slice_offset: 切片偏移量 (mm)
    :param show_boundary: 是否显示连通域的边界线 (True/False)
    """
    if log_file_path is None:
        log_file_path = f"visualize_all_region_slices_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logger = setup_logging(log_file_path)
    logger.info(f"[所有连通域切片可视化] 开始处理，偏移量: {slice_offset} mm, 显示连通域边界: {show_boundary}")
    start_time = time.time()
    # 1. 加载原始STL模型 (兼容处理)
    original_mesh_o3d = None
    stl_mesh_for_analysis = None
    
    original_mesh_o3d, stl_mesh_for_analysis = load_mesh(stl_file_path)

    # 2. 检查是否都成功加载了
    if original_mesh_o3d is None or stl_mesh_for_analysis is None:
        logger.error("❌ 无法加载STL文件（Open3D或numpy-stl）用于后续处理，退出。")
        if original_mesh_o3d is None:
            logger.error("  -> Open3D mesh 加载失败。")
        if stl_mesh_for_analysis is None:
            logger.error("  -> numpy-stl mesh 加载失败。")
        return

    logger.info("✅ STL 文件加载完成，开始连通域分析。")

    # 3. 对原始STL格式进行连通域生长分析
    all_regions = region_growing_find_all_surfaces(stl_mesh_for_analysis, angle_threshold_deg=1.0)
    all_regions = sorted(all_regions, key=lambda r: r['face_count'], reverse=True) # 按面数排序，方便后续处理
    if not all_regions:
        logger.info("❌ 未找到任何连通区域，退出。")
        return

    logger.info(f"--- 找到 {len(all_regions)} 个连通区域 ---")

    # 4. 动态确定子图网格布局 (例如，每行最多5个子图)
    num_regions = len(all_regions[:20])
    cols = min(5, num_regions) # 最多5列
    rows = (num_regions + cols - 1) // cols # 向上取整
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4)) # 每个子图大约4x4英寸
    logger.info(f"  准备 {rows} 行 x {cols} 列 的子图网格。")

    # 处理单个子图或单行子图的情况
    if num_regions == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes if cols > 1 else [axes] # 如果只有一行且多于1个图，保持为数组；如果只有一个图，变为列表
    else:
        axes = axes.flatten() # 将多维数组展平以便于迭代

    # 5. 遍历所有区域进行切片和可视化
    for i, region in enumerate(all_regions[:20]):
        logger.info(f"  正在处理区域 #{region['id']} (面数: {region['face_count']}, 面积: {region['total_area']:.2f})")
        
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

        # 6. 获取连通域边界线
        boundary_lines_3d = get_region_boundary_as_lines_3d_direct(stl_mesh_for_analysis, region_face_indices)
        logger.debug(f"      -> 提取到 {len(boundary_lines_3d)} 条连通域边界线。")
        # 7. 构建邻接面集合并进行切片
        adjacency_list = build_adjacency_list(stl_mesh_for_analysis)
        # faces_to_check = set(region_face_indices)
        # for face_idx in region_face_indices:
        #     faces_to_check.update(adjacency_list[face_idx])
        # faces_to_check = faces_to_check - set(region_face_indices)
         # 注释掉，避免输出过多

        #set(region_face_indices)
        slice_lines_3d, _ = slice_mesh_with_plane(original_mesh_o3d, region_normal, current_origin, faces_to_check=None)
        logger.debug(f"      -> 对连通域自身切片，获得 {len(slice_lines_3d)} 条切片线。")
        # 8. 根据参数决定合并哪些线
        if show_boundary:
            # 包含连通域边界线和内部切片线
            all_lines_3d = boundary_lines_3d + slice_lines_3d
            logger.debug(f"    -> 包含 {len(boundary_lines_3d)} 条边界线 和 {len(slice_lines_3d)} 条切片线。")
        else:
            # 仅包含内部切片线
            all_lines_3d = slice_lines_3d
            logger.debug(f"    -> 仅包含 {len(slice_lines_3d)} 条切片线。")

        if not all_lines_3d:
            logger.warning(f"    ⚠️ 区域 #{region['id']} 未提取到任何线条。")
            # 即使没有线条，也要设置子图标题并隐藏坐标轴
            axes[i].set_title(f'Region {region["id"]} (No Lines)')
            axes[i].axis('off')
            continue

        # 9. 投影到2D
        projected_lines_2d = project_lines_to_2d_with_basis(all_lines_3d, region_normal, current_origin)
        
        # 10. 强制闭合边界线
        processed_lines_2d = []
        # 注意：这里的逻辑也需要根据 show_boundary 调整
        for j, line_2d in enumerate(projected_lines_2d):
            # 如果显示边界，则前 len(boundary_lines_3d) 条是边界，需要强闭合
            # 如果不显示边界，则所有线都是切片线，用较小的容差闭合
            if show_boundary and j < len(boundary_lines_3d):
                closed_line = force_close_line(line_2d, tolerance=1e-3)
                processed_lines_2d.append(closed_line)
            else:
                processed_lines_2d.append(force_close_line(line_2d, tolerance=1e-6))

        # 11. 轮廓重建
        resolution = 0.01 # 可以根据需要调整
        logger.debug(f"      -> 开始轮廓重建，容差: {resolution}, 最小面积: {resolution**2}")
        contour_result = reconstruct_2d_contours(processed_lines_2d, tolerance=resolution, min_area=resolution**2)
        polygons = contour_result['polygons']
        lines_remaining = contour_result['lines']
        logger.debug(f"      -> 轮廓重建完成，得到 {len(polygons)} 个多边形 和 {len(lines_remaining)} 条未闭合线。")
        # 12. 检查孔洞
        holes_found = any(len(poly.interiors) > 0 for poly in polygons)
        hole_details = []
        if holes_found:
            for k, poly in enumerate(polygons):
                if poly.interiors:
                    hole_details.append({
                        'region_id': k,
                        'exterior_area': poly.area,
                        'hole_count': len(poly.interiors),
                        'hole_areas': [h.area for h in poly.interiors],
                        'exterior_coords': list(poly.exterior.coords) if poly.exterior else [],
                        'interior_coords': [list(h.coords) for h in poly.interiors]
                    })
            logger.debug(f"      -> 发现孔洞，详情: {len(hole_details)} 个区域包含孔洞。")

        # 13. 绘制到当前子图
        ax = axes[i]
        ax_segments = []
        ax_colors = []

        # 绘制多边形的外边界 (轮廓重建后的结果)
        for poly in polygons:
            exterior_coords = np.array(list(poly.exterior.coords))
            ax_segments.append(exterior_coords)
            ax_colors.append('green') # 重建的外边界用绿色

            # 绘制多边形的孔洞边界 (轮廓重建后的结果)
            for interior_ring in poly.interiors:
                interior_coords = np.array(list(interior_ring.coords))
                ax_segments.append(interior_coords)
                ax_colors.append('red') # 孔洞边界用红色

        # 绘制未能闭合的线条 (轮廓重建后剩余的线条)
        for line in lines_remaining:
            coords = np.array(line.coords)
            if len(coords) >= 2:
                ax_segments.append(coords)
                ax_colors.append('gray') # 未闭合线条用灰色

        if ax_segments:
            lc = LineCollection(ax_segments, colors=ax_colors, linewidths=1.5, alpha=0.8)
            ax.add_collection(lc)
            # 根据是否显示边界更新标题
            content_desc = "Bound+Slice" if show_boundary else "Slice Only"
            ax.set_title(f'Region {region["id"]}\n({region["face_count"]} faces, {content_desc}, H:{len(hole_details)})')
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
            # 如果投影后没有线段，也隐藏坐标轴
            logger.debug(f"      -> 区域 #{region['id']} 无任何线段可供绘制。")
            ax.set_title(f'Region {region["id"]} (No Result)')
            ax.axis('off')

        logger.debug(f"    -> 区域 #{region['id']} 切片可视化完成。")

    # 14. 隐藏多余的子图
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    end_time = time.time()
    elapsed_time = end_time - start_time
    logger.info(f"\n所有连通域切片可视化完成。总耗时: {elapsed_time:.2f} 秒")
    
    # 根据参数更新总标题
    content_desc = "Boundary + Slice" if show_boundary else "Slice Only"
    plt.suptitle(f'All Region Slices at Offset {slice_offset}mm (Content: {content_desc}, Total: {len(all_regions)} regions)', fontsize=14)
    logger.info("--- 所有切片子图可视化完成 ---")
    plt.tight_layout()
    plt.show()
    plt.close(fig)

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
        slice_lines_3d, _ = slice_mesh_with_plane(original_mesh_o3d, region_normal, current_origin, faces_to_check=None)
        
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
     

def generate_region(mesh):
    all_regions = region_growing_find_all_surfaces(mesh, angle_threshold_deg=1.0)
    sorted_regions = sorted(all_regions, key=lambda x: x['total_area'], reverse=True)
    return sorted_regions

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
        slice_lines_3d, _ = slice_mesh_with_plane(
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

def analyze_holes(stl_file_path=r"D:\Code\Test_SAMPLE\Slope.STL", slice_offset=0.0, log_file_path=None,visualize_on=True, estimate_depths=False,use_boundary_filtering=True):
    """
    这是一个更简化的版本，专注于分析所有连通域切片中的孔洞情况，并打印结果。
    """
    start_time = time.time()
    if log_file_path is None:
        log_file_path = f"analyze_holes_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logger = setup_logging(log_file_path)
    original_mesh_o3d,stl_mesh_for_analysis = load_mesh(stl_file_path)
    all_regions = generate_region(stl_mesh_for_analysis)#按面积降序
    logger.info(f"--- 找到 {len(all_regions)} 个连通区域 ---")

    regions_with_holes = []
    sorted_regions_with_holes = []

    stl_name = os.path.splitext(os.path.basename(stl_file_path))[0]
    svg_output_base = r"D:\Code\svg"
    
    all_region_results = {}

    #开始切片
    for i, region in enumerate(all_regions):
        logger.info(f"  正在处理区域 #{region['id']} (面数: {region['face_count']}, 面积: {region['total_area']:.2f})")
        region_normal = -region['normal']
        is_parallel, parallel_axis = is_parallel_to_axis_planes(region_normal)
        
        if is_parallel:
            logger.info(f"      -> 区域 #{region['id']} 法向量平行于坐标轴平面，跳过此区域 (法向量: {region_normal})")
            print(f"      -> 区域 #{region['id']} 法向量平行于坐标轴平面，跳过此区域")
            continue  # 跳过此区域
        region_face_indices = region['face_indices']
        
        # --- 计算区域的质心作为基准平面原点 ---
        region_vertices_set = set()
        for face_idx in region_face_indices:
            face_tri = stl_mesh_for_analysis.vectors[face_idx]
            for vertex in face_tri:
                region_vertices_set.add(tuple(vertex))
        region_vertices_array = np.array(list(region_vertices_set))
        base_origin = np.mean(region_vertices_array, axis=0)
        # ----------------------------------------
        boundary_lines_3d = get_region_boundary_as_lines_3d_direct(stl_mesh_for_analysis, region_face_indices)
        current_origin = base_origin + region_normal * slice_offset
        slice_lines_3d, _ = slice_mesh_with_plane(original_mesh_o3d, region_normal, current_origin, faces_to_check=None)
        if not slice_lines_3d:
            logger.debug(f"      -> 区域 #{region['id']} 切片结果为空，无孔洞分析。")
            continue # 跳过此区域
        
        projected_lines_2d,u,v,n= project_lines_to_2d_with_basis(slice_lines_3d, region_normal, current_origin, return_basis=True)
        
        if use_boundary_filtering and boundary_lines_3d and slice_lines_3d:
            boundary_count = len(boundary_lines_3d)
            boundary_lines_2d = projected_lines_2d[:boundary_count]
            slice_lines_2d = projected_lines_2d[boundary_count:]
            
            # 过滤切片线
            filtered_projected_lines_2d = filter_lines_by_boundary(
                projected_lines_2d, 
                boundary_lines_2d, 
                slice_lines_2d
            )
        else:
            # 不过滤或没有边界线，使用原始投影
            filtered_projected_lines_2d = projected_lines_2d
        
        
        processed_lines_2d = [force_close_line(line, tolerance=1e-4) for line in projected_lines_2d]
        resolution = 0.01
        contour_result = reconstruct_2d_contours(processed_lines_2d, tolerance=resolution, min_area=resolution**2)
        polygons = contour_result['polygons']

        

        holes_found_in_this_region = False
        hole_details_for_this_region = {
            'region_id': region['id'],
            'face_count': region['face_count'],
            'total_area': region['total_area'],
            'slice_offset_used': slice_offset,
            'polygon_count': len(polygons),
            'region_normal': region_normal,
            'region_face_indices': region_face_indices,
            'slice_origin': current_origin,
            'basis_u': u,
            'basis_v': v,
            'basis_n': n,
            'holes': []
        }
        for poly_index, poly in enumerate(polygons):
            if poly.interiors:  # 如果这个多边形有内环
                poly_with_interiors = poly
                holes_found_in_this_region = True
                hole_info = {
                    'polygon_index': poly_index,
                    'exterior_area': poly.area,
                    'hole_count': len(poly.interiors),
                    'hole_areas': [h.area for h in poly.interiors],
                    'poly_object': poly_with_interiors
                }
                hole_details_for_this_region['holes'].append(hole_info)
        if holes_found_in_this_region:
            regions_with_holes.append(hole_details_for_this_region)
            logger.info(f"      -> ✅ 区域 #{region['id']} 中发现孔洞！")

        end_time = time.time()
        elapsed_time = end_time - start_time
        if not regions_with_holes:
            print("\n✅ 分析完成，未在任何区域的切片中发现孔洞。")
            logger.info("  -> 未发现任何包含孔洞的区域。")
        else:
            # 按总面积降序排序
            sorted_regions_with_holes = sorted(regions_with_holes, key=lambda x: x['total_area'], reverse=True)
            
            print(f"\n✅ 分析完成！共在 {len(sorted_regions_with_holes)} 个区域的切片中发现孔洞。")
            print("以下是按面积降序排列的候选区域信息：\n")
            logger.info(f"  -> 共发现 {len(sorted_regions_with_holes)} 个包含孔洞的区域。")
            logger.info("  -> 按面积降序排列的候选区域信息：")

            for detail in sorted_regions_with_holes:
                info_str = (f"ID: {detail['region_id']:>3}, "
                            f"法向: ({detail['region_normal'][0]:>8.3f}, {detail['region_normal'][1]:>8.3f}, {detail['region_normal'][2]:>8.3f}), "
                            f"面积: {detail['total_area']:>8.2f}, "
                            f"面数: {detail['face_count']:>4}, "
                            f"多边形数: {detail['polygon_count']:>2}, "
                            f"孔洞组数: {len(detail['holes']):>2}")
                
                print(info_str)
                logger.info(info_str)
    
    if estimate_depths:
        print("\n🔍 开始估算孔洞深度...")
        counter = 0
        for detail in sorted_regions_with_holes:
            print(f"\n  正在估算区域 #{detail['region_id']} 的深度...")
            # 这里需要传入 stl_mesh_for_analysis，你可能需要将其从函数开头的变量传递进来
            # 或者在需要的地方重新加载一次stl_mesh_for_analysis
            # estimated_depth = estimate_hole_depth(
            #     original_mesh_o3d=original_mesh_o3d,
            #     stl_mesh_for_analysis=stl_mesh_for_analysis, # 需要确保这个变量在此处可用
            #     region_info=detail,
            #     initial_slice_offset=detail['slice_offset_used'], # 使用你最初切片的偏移量作为孔口起点
            #     # max_depth=2.0, # 示例参数
            #     step_size=0.1, # 示例参数
            #     area_threshold_ratio=0.1 # 示例参数
            # )
            # estimated_depth = estimate_hole_depth2(
            #     original_mesh_o3d=original_mesh_o3d,
            #     stl_mesh_for_analysis=stl_mesh_for_analysis, # 需要确保这个变量在此处可用
            #     region_info=detail,
            #     initial_slice_offset=detail['slice_offset_used'], # 使用你最初切片的偏移量作为孔口起点
            #     # max_depth=2.0, # 示例参数
            #     step_size=0.1, # 示例参数
                
            # )

            # estimated_depth = estimate_hole_depth_with_svg_saving(
            #     original_mesh_o3d=original_mesh_o3d,
            #     stl_mesh_for_analysis=stl_mesh_for_analysis,
            #     region_info=detail,
            #     initial_slice_offset=detail['slice_offset_used'],
            #     max_depth=10,  # 可以根据需要调整
            #     step_size=0.1,  # 可以根据需要调整
            #     # area_threshold_ratio=0.9,  # 可以根据需要调整
            #     svg_output_base="D:/Code/svg/",
            #     stl_path=stl_file_path,
            #     hole_id=counter+1,  # 使用在sorted_regions_with_holes中的索引
            #     region_id=detail['region_id']
            # )
            # detail['estimated_depth'] = estimated_depth # 将深度信息存回detail字典
            # print(f"  区域 #{detail['region_id']} 估算深度: {estimated_depth:.3f}")
            region_hole_results = estimate_hole_depth_with_svg_saving_and_multi_holes(
                original_mesh_o3d=original_mesh_o3d,
                stl_mesh_for_analysis=stl_mesh_for_analysis,
                region_info=detail,
                initial_slice_offset=detail['slice_offset_used'],
                max_depth=30,  # 可以根据需要调整
                step_size=0.1,  # 可以根据需要调整
                svg_output_base="D:/Code/svg/",
                stl_path=stl_file_path,
                hole_id=counter+1,
                region_id=detail['region_id']
            )
            counter += 1
            all_region_results[detail['region_id']] = region_hole_results
            for hole_id, hole_result in region_hole_results.items():
                print(f"    区域 {detail['region_id']} - 子孔 {hole_id}: 深度={hole_result['depth']:.3f}mm")
    print(f"\n总耗时: {elapsed_time:.2f} 秒")
    print(f"\n📊 最终结果结构:")
    for region_id, holes in all_region_results.items():
        print(f"  区域 {region_id}: {len(holes)} 个子孔")
        for hole_id, data in holes.items():
            print(f"    - {hole_id}: 深度={data['depth']:.3f}mm, 位置={data['centroid']}")
    if visualize_on:
        visualize_holes_with_transparency(
            stl_file_path=stl_file_path,
            original_mesh_o3d=original_mesh_o3d,
            sorted_regions_with_holes=sorted_regions_with_holes,
            estimate_depths=estimate_depths,
            draw_hole_bounding_box_func=draw_hole_bounding_box, # Pass the actual function object
            all_region_results=all_region_results
        )
        # print("\n🔍 正在生成3D可视化...")
        # logger.info("  -> 开始生成3D可视化。")
        # geometries_to_add = [] 
        # # 创建一个点云来可视化找到的区域
        # # 获取模型顶点和三角形
        # vertices = np.asarray(original_mesh_o3d.vertices)
        # triangles = np.asarray(original_mesh_o3d.triangles)
        # normals = np.asarray(original_mesh_o3d.triangle_normals) if original_mesh_o3d.has_triangle_normals() else None
        # # 创建颜色数组，初始为灰色 (代表未选中)
        # colors = np.tile([0.5, 0.5, 0.5], (len(vertices), 1))

        # # 为找到的区域的面设置颜色 (例如，黄色)
        # highlight_color = [1.0, 1.0, 0.0]  # Yellow
        # highlight_alpha = 0.3 
        # for detail in sorted_regions_with_holes:
        #     face_indices = detail['region_face_indices']
        #     # 获取这些面的所有顶点索引
        #     vertex_indices_for_faces = triangles[face_indices].flatten()
        #     # 为这些顶点设置高亮颜色
        #     colors[vertex_indices_for_faces] = highlight_color

        # # 创建一个新的 mesh 对象用于可视化
        # vis_mesh = o3d.geometry.TriangleMesh(
        #     vertices=o3d.utility.Vector3dVector(vertices),
        #     triangles=o3d.utility.Vector3iVector(triangles)
        # )
        # if normals is not None:
        #     vis_mesh.triangle_normals = o3d.utility.Vector3dVector(normals)
        # # 应用颜色
        # vis_mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

        # # # 创建可视化窗口
        # vis = o3d.visualization.Visualizer()
        # vis.create_window(window_name=f'Hole Analysis Visualization - {os.path.basename(stl_file_path)}')
        # vis.add_geometry(vis_mesh)
        
        
        # #绘制bbox

        # if estimate_depths:
        #     for detail in sorted_regions_with_holes:
        #         if 'estimated_depth' in detail and detail['estimated_depth'] > 0:
        #             # 选择第一个有孔的多边形来绘制包围盒 (或者可以为每个有孔的多边形都绘制)
        #             # 这里假设 detail['holes'][0]['poly_object'] 是我们要绘制的多边形
        #             if detail['holes']: # 确保有孔
        #                 hole_poly = detail['holes'][0]['poly_object'] # 取第一个孔的多边形
        #                 bbox_geom = draw_hole_bounding_box(
        #                     region_info=detail,
        #                     initial_slice_offset=detail['slice_offset_used'],
        #                     estimated_depth=detail['estimated_depth'],
        #                     hole_polygon=hole_poly, # 传入具体的多边形对象
        #                     color=None # 或者指定特定颜色
        #                 )
        #                 if bbox_geom:
        #                     geometries_to_add.append(bbox_geom)
                            
        # axis_size = 0.1 * np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))  # 自适应大小
        # axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_size, origin=[0, 0, 0])
        
        # for geom in geometries_to_add:
        #     vis.add_geometry(geom)
        # # 可选：设置渲染选项
        # render_option = vis.get_render_option()
        # render_option.mesh_show_wireframe = True  # 显示网格线，便于观察
        # render_option.mesh_show_back_face = False # 不显示背面
        
        # vis.add_geometry(axis)
        # # 运行可视化
        # print("   3D窗口已打开。关闭窗口以继续程序。")
        # vis.run()
        # vis.destroy_window()
        # print("   3D可视化窗口已关闭。")
        # logger.info("  -> 3D可视化窗口已关闭。")    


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


def estimate_hole_depth(original_mesh_o3d, stl_mesh_for_analysis, region_info, initial_slice_offset, max_depth=10,step_size=0.05, area_threshold_ratio=0.1):
    """
    估算指定区域孔洞的深度。

    Args:
        original_mesh_o3d (o3d.geometry.TriangleMesh): 原始网格 (Open3D格式).
        stl_mesh_for_analysis (numpy-stl mesh object): 用于分析的网格 (numpy-stl格式).
        region_info (dict): 包含 'region_normal', 'region_face_indices', 'total_area' 等信息的字典.
        initial_slice_offset (float): 孔口的初始偏移量.
        max_depth (float): 最大探测深度.
        step_size (float): 切片步长.
        area_threshold_ratio (float): 面积阈值比例，低于此比例认为接近底部.

    Returns:
        float: 估算的孔洞深度.
    """
    
    region_normal = region_info['region_normal']
    region_face_indices = region_info['region_face_indices']
    max_depth = calculate_projection_length_along_normal(original_mesh_o3d, region_normal)
    print(f"  根据模型投影计算的最大探测深度: {max_depth:.3f}")
    # --- 修正：计算初始孔口面积 ---
    # 首先，计算区域的质心作为基准平面原点
    region_vertices_set = set()
    for face_idx in region_face_indices:
        face_tri = stl_mesh_for_analysis.vectors[face_idx]
        for vertex in face_tri:
            region_vertices_set.add(tuple(vertex))
    region_vertices_array = np.array(list(region_vertices_set))
    base_origin = np.mean(region_vertices_array, axis=0)

    initial_origin = base_origin + region_normal * initial_slice_offset

    initial_slice_lines_3d, _ = slice_mesh_with_plane(original_mesh_o3d, region_normal, initial_origin, faces_to_check=None)
    if not initial_slice_lines_3d:
        print("  警告：初始切片失败，无法估算深度。")
        return 0.0

    projected_initial_lines_2d = project_lines_to_2d_with_basis(initial_slice_lines_3d, region_normal, initial_origin)
    processed_initial_lines_2d = [force_close_line(line, tolerance=1e-4) for line in projected_initial_lines_2d]
    initial_contour_result = reconstruct_2d_contours(processed_initial_lines_2d, tolerance=0.01, min_area=0.01**2)
    initial_polygons = initial_contour_result['polygons']

    # --- 关键修正：安全计算初始面积 ---
    initial_area = 0.0
    if initial_polygons:
        for poly in initial_polygons:
            try:
                # 假设 poly 是一个 Shapely Polygon 对象
                # 计算整个多边形的面积（包括外环包围的总面积，减去内环面积）
                # 如果只想知道外轮廓包围的面积，可以用 shapely_area(poly.exterior)
                # 但通常计算 poly.area 更合适，它会自动处理内外环
                poly_area = poly.area
                if poly_area > initial_area: # 取最大的那个面积，通常是外轮廓
                     initial_area = poly_area
                # print(f"      -> 初始多边形 {poly}: area={poly_area}") # Debugging line
            except AttributeError as e:
                print(f"      -> 警告：无法获取多边形面积，对象类型: {type(poly)}, 错误: {e}")
                continue
    else:
        print("      -> 警告：初始切片未生成任何多边形。")
        return 0.0

    if initial_area <= 0:
        print(f"  警告：初始孔口面积无效 ({initial_area:.6f})，无法估算深度。")
        return 0.0

    print(f"  初始孔口面积: {initial_area:.4f}")

    # --- 深度探测循环 ---
    depth = 0.0
    current_offset = initial_slice_offset + step_size
    stable_counter = 0
    stable_threshold = 3
    while depth < max_depth:
        current_origin = base_origin + region_normal * current_offset # 使用相同的原点计算方式

        slice_lines_3d, _ = slice_mesh_with_plane(original_mesh_o3d, region_normal, current_origin, faces_to_check=None)

        if not slice_lines_3d:
            # 切片为空，认为已到达底部
            print(f"  在 offset={current_offset:.3f} 处切片为空，估算深度约为 {depth:.3f}")
            return depth

        projected_lines_2d = project_lines_to_2d_with_basis(slice_lines_3d, region_normal, current_origin)
        processed_lines_2d = [force_close_line(line, tolerance=1e-4) for line in projected_lines_2d]
        contour_result = reconstruct_2d_contours(processed_lines_2d, tolerance=0.01, min_area=0.01**2)
        polygons = contour_result['polygons']

        # --- 关键修正：安全计算当前面积 ---
        current_area = 0.0
        if polygons:
             for poly in polygons:
                 try:
                     poly_area = poly.area
                     if poly_area > current_area: # 同样取最大面积
                         current_area = poly_area
                     # print(f"      -> 当前多边形 {poly}: area={poly_area}") # Debugging line
                 except AttributeError as e:
                     print(f"      -> 警告：无法获取当前多边形面积，对象类型: {type(poly)}, 错误: {e}")
                     continue
        # 如果 polygons 为空，current_area 保持为 0.0

        if current_area / initial_area < area_threshold_ratio:
            # 面积显著减小，认为接近底部
            stable_counter += 1
            if stable_counter >= stable_threshold:
                print(f"  连续 {stable_threshold} 次面积 < 阈值，在 depth={depth:.3f} 停止")
                return depth - (stable_threshold - 1) * step_size  # 回退几步
            # print(f"  在 offset={current_offset:.3f} 处面积减小至 {current_area:.4f} ({current_area/initial_area:.2%} of initial)，估算深度约为 {depth:.3f}")
            # return depth

        depth += step_size
        current_offset += step_size

    print(f"  已达到最大探测深度 {max_depth:.3f}，未找到底部。")
    return max_depth # 或者返回 -1 表示未找到
 
def estimate_hole_depth_with_svg_saving_and_multi_holes(original_mesh_o3d, stl_mesh_for_analysis, region_info, initial_slice_offset, 
                                               max_depth=10, step_size=0.05, xy_tolerance=0.1, area_tolerance=0.05,
                                               svg_output_base="D:/Code/svg/", stl_path=None, hole_id=1, region_id=1,
                                               min_valid_depth=0.1):  # 添加最小有效深度参数
    """
    改进版带SVG保存功能的深度估算 - 使用统一输出目录，支持多孔洞跟踪，内部添加深度过滤
    """
    region_normal = region_info['region_normal']
    region_face_indices = region_info['region_face_indices']
    max_projection_depth = calculate_projection_length_along_normal(original_mesh_o3d, region_normal)
    print(f"  根据模型投影计算的最大探测深度: {max_projection_depth:.3f}")
    
    # 动态调整最大深度，不要超过模型实际深度太多
    actual_max_depth = min(max_depth, max_projection_depth)
    print(f"  实际使用的最大探测深度: {actual_max_depth:.3f}")
    
    # 提取STL名称并创建统一输出目录
    if stl_path:
        stl_name = os.path.splitext(os.path.basename(stl_path))[0]
    else:
        stl_name = "unknown_model"
    
    # 创建统一的输出目录，按照您的示例格式
    unified_output_dir = os.path.join(svg_output_base, stl_name, f"hole_indicate{hole_id}_region_{region_id}")
    os.makedirs(unified_output_dir, exist_ok=True)
    print(f"  所有切片将保存到: {unified_output_dir}")
    
    # 计算区域中心点
    region_vertices_set = set()
    for face_idx in region_face_indices:
        face_tri = stl_mesh_for_analysis.vectors[face_idx]
        for vertex in face_tri:
            region_vertices_set.add(tuple(vertex))
    region_vertices_array = np.array(list(region_vertices_set))
    base_origin = np.mean(region_vertices_array, axis=0)

    initial_origin = base_origin + region_normal * initial_slice_offset

    initial_slice_lines_3d, _ = slice_mesh_with_plane(original_mesh_o3d, region_normal, initial_origin, faces_to_check=None)
    if not initial_slice_lines_3d:
        print("  警告：初始切片失败，无法估算深度。")
        return {}

    projected_initial_lines_2d, u_basis, v_basis, n_basis = project_lines_to_2d_with_basis(initial_slice_lines_3d, region_normal, initial_origin, return_basis=True)
    processed_initial_lines_2d = [force_close_line(line, tolerance=1e-4) for line in projected_initial_lines_2d]
    initial_contour_result = reconstruct_2d_contours(processed_initial_lines_2d, tolerance=0.01, min_area=0.01**2)
    initial_polygons = initial_contour_result['polygons']

    # 提取所有内部环路作为潜在孔洞入口，但要去除重复
    potential_holes = []
    unique_positions = []  # 存储已发现的唯一位置
    
    if initial_polygons:
        for poly_idx, poly in enumerate(initial_polygons):
            try:
                # 提取所有内部环路
                for interior_idx, interior_ring in enumerate(poly.interiors):
                    inner_poly = Polygon(list(interior_ring.coords))
                    inner_area = inner_poly.area
                    if inner_area > 1e-6:
                        # 计算中心点
                        centroid = inner_poly.centroid
                        center_x, center_y = centroid.x, centroid.y
                        
                        # 检查是否与已有位置重复
                        is_duplicate = False
                        for existing_pos in unique_positions:
                            dx = center_x - existing_pos[0]
                            dy = center_y - existing_pos[1]
                            distance = math.sqrt(dx*dx + dy*dy)
                            if distance < xy_tolerance :  # 使用更严格的容差
                                is_duplicate = True
                                break
                        
                        if not is_duplicate:
                            unique_positions.append((center_x, center_y))
                            potential_holes.append({
                                'id': f"hole_{len(potential_holes)+1}",
                                'initial_position': [center_x, center_y, initial_slice_offset],
                                'initial_shape': list(interior_ring.coords),
                                'initial_area': inner_area,
                                'current_position': [center_x, center_y, initial_slice_offset],
                                'current_area': inner_area,
                                'start_offset': initial_slice_offset,
                                'current_offset': initial_slice_offset,
                                'depth': 0,
                                'is_active': True,
                                'trace_points': [(center_x, center_y, initial_slice_offset)],
                                'matched_in_current_slice': False
                            })
                
                # 如果没有内部环路，但外边界面积足够大，也作为一个潜在孔
                # if not poly.interiors and poly.area > 1e-4:
                #     centroid = poly.centroid
                #     center_x, center_y = centroid.x, centroid.y
                    
                #     # 检查是否与已有位置重复
                #     is_duplicate = False
                #     for existing_pos in unique_positions:
                #         dx = center_x - existing_pos[0]
                #         dy = center_y - existing_pos[1]
                #         distance = math.sqrt(dx*dx + dy*dy)
                #         if distance < xy_tolerance * 0.5:
                #             is_duplicate = True
                #             break
                    
                #     if not is_duplicate:
                #         unique_positions.append((center_x, center_y))
                #         potential_holes.append({
                #             'id': f"hole_{len(potential_holes)+1}",
                #             'initial_position': [center_x, center_y, initial_slice_offset],
                #             'initial_shape': list(poly.exterior.coords),
                #             'initial_area': poly.area,
                #             'current_position': [center_x, center_y, initial_slice_offset],
                #             'current_area': poly.area,
                #             'start_offset': initial_slice_offset,
                #             'current_offset': initial_slice_offset,
                #             'depth': 0,
                #             'is_active': True,
                #             'trace_points': [(center_x, center_y, initial_slice_offset)],
                #             'matched_in_current_slice': False
                #         })
                        
            except Exception as e:
                print(f"      -> 警告：处理初始多边形时出错: {e}")
                continue

    print(f"  初始切片识别出 {len(potential_holes)} 个潜在孔洞")
    for i, hole in enumerate(potential_holes):
        print(f"    孔洞 {i+1}: 面积={hole['initial_area']:.4f}, 位置=({hole['initial_position'][0]:.2f},{hole['initial_position'][1]:.2f})")

    # 保存初始切片
    save_candicate_slice_to_svg(
        initial_contour_result, u_basis, v_basis, initial_origin, 
        initial_slice_offset, region_normal, unified_output_dir, stl_name, hole_id, region_id
    )

    # 开始深度探测循环
    depth = 0.0
    current_offset = initial_slice_offset + step_size
    slice_count = 1
    no_slice_count = 0  # 连续无切片计数器
    max_no_slice_before_termination = 7  # 连续7次无切片就终止

    active_holes = potential_holes[:]  # 复制活动孔洞列表

    while depth < actual_max_depth and len(active_holes) > 0:
        current_origin = base_origin + region_normal * current_offset

        slice_lines_3d, _ = slice_mesh_with_plane(original_mesh_o3d, region_normal, current_origin, faces_to_check=None)

        if not slice_lines_3d:
            print(f"  在 offset={current_offset:.3f} 处切片为空")
            no_slice_count += 1
            
            # 如果连续多次切片为空，终止
            if no_slice_count >= max_no_slice_before_termination:
                print(f"  连续 {no_slice_count} 次无切片，停止探测")
                break
        else:
            no_slice_count = 0  # 重置计数器
            
            # 重置匹配标志
            for hole in active_holes:
                hole['matched_in_current_slice'] = False
            
            # 处理当前切片
            projected_lines_2d, u_basis, v_basis, n_basis = project_lines_to_2d_with_basis(slice_lines_3d, region_normal, current_origin, return_basis=True)
            processed_lines_2d = [force_close_line(line, tolerance=1e-4) for line in projected_lines_2d]
            contour_result = reconstruct_2d_contours(processed_lines_2d, tolerance=0.01, min_area=0.01**2)
            
            # 保存当前切片
            save_candicate_slice_to_svg(
                contour_result, u_basis, v_basis, current_origin, 
                current_offset, region_normal, unified_output_dir, stl_name, hole_id, region_id
            )

            # 获取当前切片的多边形
            current_polygons = contour_result['polygons']
            current_features = []
            
            if current_polygons:
                for poly in current_polygons:
                    try:
                        # 提取所有内部环路
                        for interior_ring in poly.interiors:
                            inner_poly = Polygon(list(interior_ring.coords))
                            inner_area = inner_poly.area
                            if inner_area > 1e-6:
                                centroid = inner_poly.centroid
                                center_x, center_y = centroid.x, centroid.y
                                current_features.append({
                                    'position': [center_x, center_y, current_offset],
                                    'area': inner_area,
                                    'shape': list(interior_ring.coords),
                                    'polygon': inner_poly
                                })
                        
                        # # 如果没有内部环路，但外边界面积足够大
                        # if not poly.interiors and poly.area > 1e-4:
                        #     centroid = poly.centroid
                        #     center_x, center_y = centroid.x, centroid.y
                        #     current_features.append({
                        #         'position': [center_x, center_y, current_offset],
                        #         'area': poly.area,
                        #         'shape': list(poly.exterior.coords),
                        #         'polygon': poly
                        #     })
                                
                    except Exception as e:
                        print(f"      -> 警告：处理当前多边形时出错: {e}")
                        continue

            # 匹配当前特征到已知孔洞 - 使用全局最优匹配策略
            used_features = set()
            
            # 为每个孔洞找到最佳匹配
            for hole in active_holes:
                best_match = None
                min_distance = float('inf')
                best_feature_idx = -1
                
                for feat_idx, feature in enumerate(current_features):
                    if feat_idx in used_features:
                        continue  # 跳过已被其他孔洞匹配的特征
                        
                    # 计算2D平面上的距离
                    dx = feature['position'][0] - hole['current_position'][0]
                    dy = feature['position'][1] - hole['current_position'][1]
                    distance = math.sqrt(dx*dx + dy*dy)
                    
                    # 检查面积相似性
                    area_diff = abs(feature['area'] - hole['current_area']) / hole['current_area']
                    
                    # 如果位置接近且面积相似，则考虑匹配
                    if distance <= xy_tolerance and area_diff <= area_tolerance:
                        if distance < min_distance:
                            min_distance = distance
                            best_match = feature
                            best_feature_idx = feat_idx
                
                if best_match and best_feature_idx != -1:
                    # 更新孔洞信息
                    hole['current_position'] = best_match['position']
                    hole['current_area'] = best_match['area']
                    hole['current_offset'] = current_offset
                    hole['depth'] = current_offset - hole['start_offset']
                    hole['trace_points'].append((best_match['position'][0], best_match['position'][1], current_offset))
                    hole['matched_in_current_slice'] = True
                    used_features.add(best_feature_idx)
                else:
                    # 如果找不到匹配，标记为未匹配
                    hole['matched_in_current_slice'] = False

            # 移除长时间未找到匹配的孔洞
            active_holes = [hole for hole in active_holes if hole['matched_in_current_slice'] or len(hole['trace_points']) > slice_count - 10]

        depth += step_size
        current_offset += step_size
        slice_count += 1

    # 合并过于接近的孔洞（在最后阶段处理可能的重复）
    final_holes = merge_close_holes(potential_holes, xy_tolerance )

    # 构建最终结果 - 在这里过滤掉深度小于阈值的结果
    final_results = {}
    for idx, hole in enumerate(final_holes):
        # 过滤掉深度小于最小有效深度的结果
        if hole['depth'] >= min_valid_depth:
            hole_id_key = f"hole_{idx+1}"
            final_results[hole_id_key] = {
                'depth': hole['depth'],
                'centroid': (hole['initial_position'][0], hole['initial_position'][1]),
                'area': hole['initial_area'],
                'shape': 'circular' if len(hole['initial_shape']) < 10 else 'irregular',
                'initial_area': hole['initial_area'],
                'type': 'interior_hole',
                'termination_reason': 'completed' if hole['depth'] < actual_max_depth else 'reached_max',
                'start_offset': hole['start_offset'],
                'end_offset': hole['current_offset'],
                'trace_points': hole['trace_points']
            }
        else:
            print(f"    -> 过滤孔洞 {idx+1}: 深度 {hole['depth']:.3f}mm 小于最小有效深度 {min_valid_depth}mm")

    print(f"  区域 #{region_id} 完成，识别出 {len(final_results)} 个有效孔 (过滤掉了深度小于{min_valid_depth}mm的结果):")
    for hole_id_key, result in final_results.items():
        print(f"    {hole_id_key}: 深度={result['depth']:.3f}mm, 类型={result['type']}, "
              f"起始偏移={result['start_offset']:.3f}, 结束偏移={result['end_offset']:.3f}, "
              f"初始面积={result['initial_area']:.4f}")

    return final_results

def merge_close_holes(holes, position_tolerance):
    """合并位置过于接近的孔洞"""
    if not holes:
        return holes
        
    merged_holes = []
    processed = set()
    
    for i, hole1 in enumerate(holes):
        if i in processed:
            continue
            
        # 寻找与当前孔洞接近的所有孔洞
        close_holes = [hole1]
        close_indices = [i]
        
        for j, hole2 in enumerate(holes[i+1:], i+1):
            if j in processed:
                continue
                
            # 计算初始位置距离
            dx = hole1['initial_position'][0] - hole2['initial_position'][0]
            dy = hole1['initial_position'][1] - hole2['initial_position'][1]
            distance = math.sqrt(dx*dx + dy*dy)
            
            if distance < position_tolerance:
                close_holes.append(hole2)
                close_indices.append(j)
        
        # 合并这些接近的孔洞
        if len(close_holes) > 1:
            # 创建合并后的孔洞，使用第一个孔洞的大部分属性
            merged_hole = {
                'id': f"merged_hole_{len(merged_holes)+1}",
                'initial_position': [
                    sum(h['initial_position'][0] for h in close_holes) / len(close_holes),
                    sum(h['initial_position'][1] for h in close_holes) / len(close_holes),
                    close_holes[0]['initial_position'][2]
                ],
                'initial_shape': close_holes[0]['initial_shape'],
                'initial_area': sum(h['initial_area'] for h in close_holes) / len(close_holes),
                'current_position': close_holes[-1]['current_position'],
                'current_area': close_holes[-1]['current_area'],
                'start_offset': min(h['start_offset'] for h in close_holes),
                'current_offset': max(h['current_offset'] for h in close_holes),
                'depth': max(h['depth'] for h in close_holes),
                'is_active': any(h['is_active'] for h in close_holes),
                'trace_points': sorted(
                    [pt for h in close_holes for pt in h['trace_points']], 
                    key=lambda x: x[2]  # 按z坐标排序
                )
            }
            merged_holes.append(merged_hole)
        else:
            # 没有需要合并的，直接添加原孔洞
            merged_holes.append(hole1)
        
        # 标记这些孔洞为已处理
        processed.update(close_indices)
    
    return merged_holes


#深度估算
def analyze_hole_depth_by_region_stacking(stl_file_path=r"D:\Code\Test_SAMPLE\Slope.STL", 
                                        slice_offset=0.0, 
                                        log_file_path=None, 
                                        visualize_on=True):
    """
    使用连通域叠加法来分析孔洞深度的新方法
    """
    start_time = time.time()
    if log_file_path is None:
        log_file_path = f"analyze_hole_depth_by_region_stacking_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logger = setup_logging(log_file_path)
    original_mesh_o3d, stl_mesh_for_analysis = load_mesh(stl_file_path)
    
    # 1. 获取所有连通域并按面积降序排序
    all_regions = generate_region(stl_mesh_for_analysis)
    all_regions = sorted(all_regions, key=lambda r: r['total_area'], reverse=True)
    
    logger.info(f"--- 找到 {len(all_regions)} 个连通区域 ---")
    print(f"找到 {len(all_regions)} 个连通区域")
    
    # 2. 找到带孔的候选区域（通过切片分析）
    hole_candidate_regions = find_hole_candidate_regions_by_slice(stl_mesh_for_analysis, original_mesh_o3d, slice_offset)
    
    if not hole_candidate_regions:
        print("未找到带孔的候选区域")
        logger.info("未找到带孔的候选区域")
        return
    
    print(f"找到 {len(hole_candidate_regions)} 个带孔候选区域")
    logger.info(f"找到 {len(hole_candidate_regions)} 个带孔候选区域")
    
    # 3. 对每个带孔区域进行深度分析
    depth_analysis_results = []
    
    for candidate_region in hole_candidate_regions:
        region_id = candidate_region['region_id']
        region_info = next(r for r in all_regions if r['id'] == region_id)
        region_normal = -region_info['normal']
        
        print(f"\n分析区域 #{region_id} (面积: {region_info['total_area']:.2f}) 的深度...")
        logger.info(f"分析区域 #{region_id} (面积: {region_info['total_area']:.2f}) 的深度...")
        
        # 找到与当前区域法向量平行的所有区域
        parallel_regions = find_parallel_regions(all_regions, region_normal, angle_tolerance=5.0)
        
        # 按面积降序排序
        parallel_regions_sorted = sorted(parallel_regions, key=lambda r: r['total_area'], reverse=True)
        
        # 排除当前区域本身
        other_parallel_regions = [r for r in parallel_regions_sorted if r['id'] != region_id]
        
        if not other_parallel_regions:
            print(f"  区域 #{region_id} 没有找到平行的其他区域")
            continue
        
        # 计算各区域在法线方向上的距离
        base_center = calculate_region_center(stl_mesh_for_analysis, region_info['face_indices'])
        
        # 按法线方向距离排序（沿法向反方向）
        regions_with_distances = []
        for reg in other_parallel_regions:
            reg_center = calculate_region_center(stl_mesh_for_analysis, reg['face_indices'])
            distance = np.dot((reg_center - base_center), -region_normal)  # 沿法向反方向的距离
            regions_with_distances.append({
                'region': reg,
                'distance': distance,
                'center': reg_center
            })
        
        # 按距离排序（最近的在前面）
        regions_with_distances.sort(key=lambda x: x['distance'])
        
        # 进行叠加分析
        stacking_result = perform_region_stacking_analysis(
            stl_mesh_for_analysis, 
            region_info, 
            regions_with_distances,
            region_normal
        )
        
        if stacking_result:
            depth_analysis_results.append({
                'base_region_id': region_id,
                'base_region_info': region_info,
                'stacking_result': stacking_result,
                'parallel_regions': regions_with_distances
            })
    
    # 4. 输出结果
    print(f"\n=== 深度分析结果 ===")
    valid_results = []
    for result in depth_analysis_results:
        base_id = result['base_region_id']
        stacking = result['stacking_result']
        max_depth = stacking.get('max_depth', 0)
        
        # 过滤掉深度为0的孔
        if max_depth > 1:
            is_through_hole = stacking.get('is_through_hole', False)
            result['actual_max_depth'] = max_depth  # 添加实际深度信息
            
            valid_results.append(result)
            
            print(f"区域 {base_id}: 最大深度 = {max_depth:.3f}mm, 是否通孔 = {is_through_hole}")
            logger.info(f"区域 {base_id}: 最大深度 = {max_depth:.3f}mm, 是否通孔 = {is_through_hole}")
            
            # 显示堆叠详情
            for layer in stacking.get('layers', []):
                print(f"  距离: {layer['distance']:.3f}mm, 面积: {layer['area']:.3f}")
        else:
            print(f"区域 {base_id}: 深度为0，已过滤")
            logger.info(f"区域 {base_id}: 深度为0，已过滤")
    
    print(f"\n有效结果数量: {len(valid_results)}")
    logger.info(f"有效结果数量: {len(valid_results)}")
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"\n总耗时: {elapsed_time:.2f} 秒")
    logger.info(f"总耗时: {elapsed_time:.2f} 秒")
    
    return valid_results


def find_hole_candidate_regions_by_slice(stl_mesh_for_analysis, original_mesh_o3d, slice_offset=0.0):
    """
    通过切片分析找到带孔的候选区域
    """
    all_regions = generate_region(stl_mesh_for_analysis)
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
        slice_lines_3d, _ = slice_mesh_with_plane(original_mesh_o3d, region_normal, current_origin, faces_to_check=None)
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


def find_parallel_regions(all_regions, reference_normal, angle_tolerance=5.0):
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


def perform_region_stacking_analysis_with_individual_holes(stl_mesh_for_analysis, base_region, 
                                                         regions_with_distances, region_normal, 
                                                         original_mesh_o3d):
    """
    执行区域叠加分析，同时分析单个孔洞的详细信息
    """
    # 获取基础区域的边界投影
    base_boundary_lines_3d = get_region_boundary_as_lines_3d_direct(stl_mesh_for_analysis, base_region['face_indices'])
    if not base_boundary_lines_3d:
        return None
    
    base_origin = calculate_region_center(stl_mesh_for_analysis, base_region['face_indices'])
    base_projected_boundary, u, v, _ = project_lines_to_2d_with_basis(base_boundary_lines_3d, region_normal, base_origin, return_basis=True)
    
    # 构建基础区域的2D多边形
    base_boundary_coords = []
    for line in base_projected_boundary:
        coords = list(line.coords)
        if coords[0] != coords[-1]:
            coords.append(coords[0])  # 闭合
        base_boundary_coords.extend(coords)
    
    if len(base_boundary_coords) < 3:
        return None
    
    base_polygon = Polygon(base_boundary_coords)
    if not base_polygon.is_valid:
        base_polygon = base_polygon.buffer(0)  # 尝试修复
    
    if not base_polygon.is_valid or base_polygon.area <= 0:
        return None
    
    # 分析各层的填充情况
    layers = []
    filled_area = base_polygon  # 当前已填充的区域
    
    for reg_dist_info in regions_with_distances:
        region = reg_dist_info['region']
        distance = reg_dist_info['distance']
        
        # 获取当前层的边界
        layer_boundary_lines_3d = get_region_boundary_as_lines_3d_direct(stl_mesh_for_analysis, region['face_indices'])
        if not layer_boundary_lines_3d:
            continue
        
        layer_origin = calculate_region_center(stl_mesh_for_analysis, region['face_indices'])
        layer_projected_boundary, _, _, _ = project_lines_to_2d_with_basis(layer_boundary_lines_3d, region_normal, layer_origin, return_basis=True)
        
        # 构建当前层的2D多边形
        layer_boundary_coords = []
        for line in layer_projected_boundary:
            coords = list(line.coords)
            if coords[0] != coords[-1]:
                coords.append(coords[0])  # 闭合
            layer_boundary_coords.extend(coords)
        
        if len(layer_boundary_coords) < 3:
            continue
        
        layer_polygon = Polygon(layer_boundary_coords)
        if not layer_polygon.is_valid:
            layer_polygon = layer_polygon.buffer(0)  # 尝试修复
        
        if not layer_polygon.is_valid or layer_polygon.area <= 0:
            continue
        
        # 检查当前层是否在基础区域内
        layer_in_base = layer_polygon.intersection(base_polygon)
        
        if not layer_in_base.is_empty and layer_in_base.area > 1e-6:
            # 计算填充率
            expected_area = layer_in_base.area
            current_filled_area_in_layer = filled_area.intersection(layer_in_base)
            fill_rate = current_filled_area_in_layer.area / expected_area if expected_area > 0 else 0
            
            layer_info = {
                'region_id': region['id'],
                'distance': distance,
                'area': layer_in_base.area,
                'fill_rate': fill_rate,
                'layer_polygon': layer_in_base
            }
            layers.append(layer_info)
            
            # 更新已填充区域
            filled_area = filled_area.union(layer_in_base).intersection(base_polygon)
            
            # 检查是否完全填充或达到通孔条件
            remaining_area = base_polygon.difference(filled_area)
            if remaining_area.area < 1e-6:  # 基本完全填充
                break
    
    # 计算最大深度
    max_depth = max([layer['distance'] for layer in layers], default=0) if layers else 0
    
    # 判断是否为通孔
    is_through_hole = False
    if layers:
        farthest_layer = max(layers, key=lambda x: x['distance'])
        base_area = base_polygon.area
        farthest_area = farthest_layer['area']
        if abs(farthest_area - base_area) / base_area < 0.1:  # 面积相差10%以内
            is_through_hole = True
    
    # 分析单个孔洞
    individual_holes = analyze_individual_holes_from_stacking(
        stl_mesh_for_analysis, original_mesh_o3d, base_region, 
        regions_with_distances, region_normal, base_polygon, base_origin, u, v
    )
    
    return {
        'base_polygon': base_polygon,
        'layers': layers,
        'max_depth': max_depth,
        'is_through_hole': is_through_hole,
        'final_remaining_area': base_polygon.difference(filled_area).area,
        'individual_holes': individual_holes  # 新增：单个孔洞信息
    }

def analyze_individual_holes_from_stacking(stl_mesh_for_analysis, original_mesh_o3d,
                                         base_region, regions_with_distances, 
                                         region_normal, base_polygon, base_origin, u, v):
    """
    从叠加分析中提取单个孔洞的详细信息
    """
    # 首先获取基础区域的切片，找出孔洞轮廓
    base_boundary_lines_3d = get_region_boundary_as_lines_3d_direct(stl_mesh_for_analysis, base_region['face_indices'])
    if not base_boundary_lines_3d:
        return []
    
    # 重构基础区域的2D多边形，识别内外环
    base_projected_boundary, _, _, _ = project_lines_to_2d_with_basis(base_boundary_lines_3d, region_normal, base_origin, return_basis=True)
    processed_lines_2d = [force_close_line(line, tolerance=1e-4) for line in base_projected_boundary]
    contour_result = reconstruct_2d_contours(processed_lines_2d, tolerance=0.01, min_area=1e-6)
    base_polygons = contour_result['polygons']
    
    # 提取基础区域中的孔洞（内环）
    base_holes = []
    for poly in base_polygons:
        for interior_idx, interior_ring in enumerate(poly.interiors):
            hole_polygon = Polygon(interior_ring.coords)
            base_holes.append({
                'hole_polygon': hole_polygon,
                'hole_id': f"{base_region['id']}_hole_{interior_idx}",
                'original_coords': interior_ring.coords[:]
            })
    
    # 分析每个基础孔洞的深度和形状
    individual_holes = []
    for base_hole in base_holes:
        hole_polygon_2d = base_hole['hole_polygon']
        hole_3d_coords = base_hole['original_coords']
        
        # 找到对应的深度区域
        corresponding_depth_region = find_corresponding_depth_region(
            stl_mesh_for_analysis, original_mesh_o3d,
            hole_polygon_2d, base_origin, u, v, 
            regions_with_distances, region_normal
        )
        
        if corresponding_depth_region:
            depth_region = corresponding_depth_region['region']
            depth_distance = corresponding_depth_region['distance']
            
            # 获取深度区域的真实边界形状
            depth_boundary_lines_3d = get_region_boundary_as_lines_3d_direct(
                stl_mesh_for_analysis, depth_region['face_indices']
            )
            
            if depth_boundary_lines_3d:
                depth_origin = calculate_region_center(stl_mesh_for_analysis, depth_region['face_indices'])
                depth_projected_boundary, _, _, _ = project_lines_to_2d_with_basis(
                    depth_boundary_lines_3d, region_normal, depth_origin, return_basis=True
                )
                
                # 重构深度区域的2D多边形
                depth_processed_lines = [force_close_line(line, tolerance=1e-4) for line in depth_projected_boundary]
                depth_contour_result = reconstruct_2d_contours(depth_processed_lines, tolerance=0.01, min_area=1e-6)
                depth_polygons = depth_contour_result['polygons']
                
                # 找到与基础孔洞对应的形状
                target_shape_2d = find_matching_shape_in_depth_region(
                    hole_polygon_2d, depth_polygons
                )
                
                if target_shape_2d:
                    # 检查是否为通孔
                    is_through_hole = check_if_through_hole(
                        original_mesh_o3d, hole_3d_coords, region_normal
                    )
                    
                    # 计算3D质心
                    centroid_2d = target_shape_2d.centroid
                    centroid_3d = base_origin + centroid_2d.x * u + centroid_2d.y * v
                    
                    hole_data = {
                        'hole_id': base_hole['hole_id'],
                        'region_id': base_region['id'],
                        'depth': depth_distance if not is_through_hole else float('inf'),
                        'is_through_hole': is_through_hole,
                        'shape_2d': target_shape_2d,
                        'shape_type': classify_hole_shape(target_shape_2d),
                        'area': target_shape_2d.area,
                        'perimeter': target_shape_2d.length,
                        'centroid_2d': (centroid_2d.x, centroid_2d.y),
                        'centroid_3d': centroid_3d,
                        'bounds': target_shape_2d.bounds,
                        'original_3d_coords': hole_3d_coords
                    }
                    
                    individual_holes.append(hole_data)
    
    return individual_holes


def identify_holes_on_inclined_surfaces(
    stl_mesh_for_analysis,
    original_mesh_o3d,
    output_dir="D:/Code/svg/",
    stl_name="model",
    angle_threshold_deg=10.0,  # 与坐标轴夹角大于此值的面被视为斜面
    area_threshold=10.0,       # 面积阈值，过滤小面积面
    slice_density=1.0,         # 切片密度（mm），越小越密集
    xy_tolerance=0.1,          # 平面坐标容差
    area_tolerance=0.1,        # 面积容差
    min_depth_mm=0.5,          # 最小深度阈值
    target_axis='any'          # 'x', 'y', 'z', 或 'any'，指定要分析哪个轴向的斜面
):
    """
    识别模型斜面上的孔洞（按照连通域-倾斜面-有孔区域-连续切片-分析的流程）
    
    Args:
        stl_mesh_for_analysis: numpy-stl mesh对象，用于连通域分析
        original_mesh_o3d: Open3D mesh对象，用于切片
        output_dir: 输出SVG文件的根目录
        stl_name: 模型名称（不含扩展名）
        angle_threshold_deg: 与坐标轴夹角阈值，大于此值的面被视为斜面
        area_threshold: 面积阈值，过滤小面积面
        slice_density: 切片间距（mm）
        xy_tolerance: 平面坐标容差
        area_tolerance: 面积容差
        min_depth_mm: 最小深度阈值
        target_axis: 目标轴向 ('x', 'y', 'z', 'any')
    
    Returns:
        dict: 包含斜面上孔洞信息的字典
    """
    print(f"[斜面孔识别] 开始分析模型 '{stl_name}' 的斜面孔洞...")
    
    # 1. 连通域分析：使用连通域算法找到所有相似法线的区域
    all_regions = region_growing_find_all_surfaces(stl_mesh_for_analysis, angle_threshold_deg=1.0)
    all_regions = sorted(all_regions, key=lambda x: x['total_area'], reverse=True)
    
    # 2. 倾斜面筛选：过滤出相对于指定轴倾斜的面区域
    inclined_regions = []
    z_axis = np.array([0.0, 0.0, 1.0])
    x_axis = np.array([1.0, 0.0, 0.0])
    y_axis = np.array([0.0, 1.0, 0.0])
    
    cos_threshold = np.cos(np.radians(angle_threshold_deg))
    
    for region in all_regions[:50]:
        normal = region['normal']
        
        # 确保法线是数值数组
        if isinstance(normal, str):
            import ast
            try:
                normal = np.array(ast.literal_eval(normal))
            except:
                continue  # 跳过无法解析的法线
        
        # 计算法线与各坐标轴的夹角余弦值
        dot_with_z = abs(np.dot(normal, z_axis))
        dot_with_x = abs(np.dot(normal, x_axis))
        dot_with_y = abs(np.dot(normal, y_axis))
        
        # 根据目标轴向筛选斜面
        is_inclined = False
        primary_axis = None
        
        if target_axis == 'x' or target_axis == 'any':
            # 与X轴夹角大于angle_threshold_deg的面
            if dot_with_x < cos_threshold:
                is_inclined = True
                primary_axis = 'x'
        
        if target_axis == 'y' or target_axis == 'any':
            # 与Y轴夹角大于angle_threshold_deg的面
            if dot_with_y < cos_threshold:
                is_inclined = True
                primary_axis = 'y'
        
        if target_axis == 'z' or target_axis == 'any':
            # 与Z轴夹角大于angle_threshold_deg的面
            if dot_with_z < cos_threshold:
                is_inclined = True
                primary_axis = 'z'
        
        # 同时满足面积要求
        if is_inclined and region['total_area'] > area_threshold:
            region['primary_axis'] = primary_axis  # 添加主轴信息
            region['normal'] = normal  # 更新法线为数组形式
            inclined_regions.append(region)
    
    print(f"[斜面孔识别] 找到 {len(inclined_regions)} 个符合条件的倾斜面区域")
    
    # 3. 对每个倾斜面区域进行孔洞检测
    inclined_holes_results = {}
    
    for i, region in enumerate(inclined_regions):
        primary_axis = region['primary_axis']
        print(f"[斜面孔识别] 正在分析第 {i+1}/{len(inclined_regions)} 个倾斜面区域 (主轴: {primary_axis.upper()})...")
        
        region_face_indices = region['face_indices']
        region_normal = -region['normal']  # 反转法线方向
        
        # 确保法线是浮点数组
        region_normal = np.asarray(region_normal, dtype=np.float64)
        
        # 计算区域的中心点作为切片平面的原点
        region_vertices_set = set()
        for face_idx in region_face_indices:
            face_tri = stl_mesh_for_analysis.vectors[face_idx]
            for vertex in face_tri:
                region_vertices_set.add(tuple(vertex))
        region_vertices_array = np.array(list(region_vertices_set))
        plane_origin = np.mean(region_vertices_array, axis=0)
        
        # 获取区域的边界线
        boundary_lines_3d = get_region_boundary_as_lines_3d_direct(stl_mesh_for_analysis, region_face_indices)
        
        if not boundary_lines_3d:
            print(f"  -> 无法获取区域边界线，跳过")
            continue
        
        # 检测该倾斜面区域中是否存在孔洞（通过单一切片判断）
        has_holes = check_if_region_has_holes(
            original_mesh_o3d,
            region_normal,
            plane_origin,
            boundary_lines_3d,
            area_threshold
        )
        
        if not has_holes:
            print(f"  -> 倾斜面区域 {region['id']} 未发现孔洞，跳过详细分析")
            continue
            
        print(f"  -> 发现倾斜面区域 {region['id']} 中存在孔洞，进行连续切片分析...")
        
        # 4. 有孔区域的连续切片
        # 计算沿着法线方向的投影长度，确定切片范围
        projection_length = calculate_projection_length_along_normal(original_mesh_o3d, region_normal)
        
        # 执行一系列平行切片
        slice_results = []
        num_slices = max(2, int(projection_length / slice_density))
        
        # 为当前倾斜面区域准备切片数据，以便传递给孔洞分析函数
        inclined_slice_data = {
            'slices': [],
            'normal': region_normal,
            'origin': plane_origin,
            'primary_axis': primary_axis
        }
        
        for j in range(num_slices):
            # 计算当前切片的偏移量
            offset_ratio = j / (num_slices - 1) if num_slices > 1 else 0.5
            current_offset = projection_length * offset_ratio - projection_length/2
            current_origin = plane_origin + region_normal * current_offset
            
            # 执行切片
            slice_lines_3d, _ = slice_mesh_with_plane(
                original_mesh_o3d, 
                region_normal, 
                current_origin, 
                faces_to_check=None
            )
            
            if not slice_lines_3d:
                continue
                
            # 将3D切片线投影到2D
            projected_lines_2d, _, _, _ = project_lines_to_2d_with_basis(
                slice_lines_3d + boundary_lines_3d, 
                region_normal, 
                current_origin, 
                return_basis=True
            )
            
            # 分离边界线和切片线
            boundary_count = len(boundary_lines_3d)
            boundary_lines_2d = projected_lines_2d[:boundary_count]
            slice_lines_2d = projected_lines_2d[boundary_count:]
            #  构建边界多边形以过滤切片线
            boundary_polygons = []
            for line_2d in boundary_lines_2d:
                if len(line_2d.coords) >= 3:
                    try:
                        coords = list(line_2d.coords)
                        if coords[0] != coords[-1]:
                            coords.append(coords[0])
                        if len(coords) >= 3:
                            polygon = Polygon(coords)
                            if polygon.is_valid and polygon.area > 1e-8:
                                buffered_polygon = polygon.buffer(1e-6, join_style=2)
                                if buffered_polygon.is_valid:
                                    boundary_polygons.append(buffered_polygon)
                                else:
                                    boundary_polygons.append(polygon)
                    except Exception as e:
                        print(f"  -> 构建边界多边形时出错: {e}")
                        continue
            
            if boundary_polygons:
                try:
                    if len(boundary_polygons) == 1:
                        combined_boundary = boundary_polygons[0]
                    else:
                        combined_boundary = unary_union(boundary_polygons)
                    
                    # 过滤切片线：只保留边界内的线
                    filtered_slice_lines_2d = []
                    for line_2d in slice_lines_2d:
                        coords = list(line_2d.coords)
                        points_inside = 0
                        total_points = len(coords)
                        for coord in coords:
                            point = Point(coord)
                            if combined_boundary.contains(point) or combined_boundary.touches(point):
                                points_inside += 1
                        
                        if points_inside / total_points > 0.5:
                            filtered_slice_lines_2d.append(line_2d)
                except Exception as e:
                    print(f"  -> 边界过滤出错，使用原始切片线: {e}")
                    filtered_slice_lines_2d = slice_lines_2d
            else:
                filtered_slice_lines_2d = slice_lines_2d
            # 不再过滤，直接使用所有切片线
            # filtered_slice_lines_2d = slice_lines_2d
            
            # 处理线条：边界线用大容差，切片线用小容差
            processed_lines_2d = []
            for idx, line in enumerate(boundary_lines_2d + filtered_slice_lines_2d):
                if idx < len(boundary_lines_2d):  # 边界线
                    closed_line = force_close_line(line, tolerance=1e-3)
                    processed_lines_2d.append(closed_line)
                else:  # 切片线
                    processed_lines_2d.append(force_close_line(line, tolerance=1e-6))
            
            # 轮廓重建
            resolution = 0.01
            contour_result = reconstruct_2d_contours(processed_lines_2d, tolerance=resolution, min_area=resolution**2)
            
            # 检查是否有孔洞
            polygons = contour_result['polygons']
            holes_in_slice = []
            for poly_idx, poly in enumerate(polygons):
                if len(poly.interiors) > 0:
                    hole_count = len(poly.interiors)
                    holes_in_slice.append({
                        'polygon_idx': poly_idx,
                        'hole_count': hole_count,
                        'interior_rings': poly.interiors,
                        'exterior_coords': list(poly.exterior.coords)
                    })
            
            if holes_in_slice:
                slice_results.append({
                    'slice_index': j,
                    'offset': current_offset,
                    'origin': current_origin,
                    'holes': holes_in_slice,
                    'contour_result': contour_result
                })
                
                # 保存当前切片的SVG - 修正参数数量
                # 计算投影基向量
                U = np.cross(region_normal, [1,0,0]) if abs(region_normal[2]) < 0.9 else np.cross(region_normal, [0,1,0])
                V = np.cross(region_normal, U)
                
                # 归一化
                U = U / np.linalg.norm(U)
                V = V / np.linalg.norm(V)
                
                save_candicate_slice_to_svg(
                    contour_result, 
                    U.astype(np.float64),           # U
                    V.astype(np.float64),           # V
                    plane_origin.astype(np.float64), # plane_origin
                    current_offset,                 # offset_mm
                    region_normal.astype(np.float64), # normal_vector
                    output_dir, 
                    stl_name, 
                    f"inclined_{region['id']}_axis_{primary_axis}", # hole_id
                    region['id']                    # region_id (现在是第10个参数)
                )
            
            # 将当前切片结果转换为SVG内容字符串，用于后续分析
            if processed_lines_2d:  # 只有当有线条时才创建SVG
                # 创建SVG内容字符串
                dwg = svgwrite.Drawing(size=("100px", "100px"), profile='full')
                
                # 获取边界用于画布大小
                all_geoms_for_bounds = [(pt[0], pt[1]) for l in processed_lines_2d for pt in l.coords]
                if all_geoms_for_bounds:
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
                    
                    # 绘制线条
                    for line in processed_lines_2d:
                        points_svg = [to_svg_coords(p[0], p[1]) for p in line.coords]
                        path_data = "M " + " L ".join([f"{x},{y}" for x, y in points_svg])
                        dwg.add(dwg.path(d=path_data, fill="none", stroke="black", stroke_width=1))
                
                svg_content = dwg.tostring()
                
                # 添加到倾斜切片数据中，模拟三轴切片格式
                # 根据主轴创建相应轴向的数据结构
                inclined_slice_data['slices'].append({
                    'filename': f"inclined_{region['id']}_slice_{j}",
                    'height': float(current_offset),  # 使用偏移量作为高度
                    'svg_content': svg_content
                })
        
        if slice_results:
            # 5. 分析孔深（复用函数）
            # 根据主轴向创建相应的数据结构
            # 使用与原XYZ轴切片相同的格式，这样可以复用分析函数
            triple_axis_like_result = {}
            if primary_axis == 'x':
                triple_axis_like_result['x'] = inclined_slice_data
            elif primary_axis == 'y':
                triple_axis_like_result['y'] = inclined_slice_data
            elif primary_axis == 'z':
                triple_axis_like_result['z'] = inclined_slice_data
            
            # 调用现有的孔洞分析函数
            analysis_result = analyze_holes_from_slice_data(
                triple_axis_like_result,
                project_name=f"inclined_region_{region['id']}_axis_{primary_axis}",
                xy_tolerance=xy_tolerance,
                area_tolerance=area_tolerance,
                min_depth_mm=min_depth_mm
            )
            
            # 为倾斜面结果添加额外信息
            analysis_result['inclined_region_info'] = region
            
            inclined_holes_results[region['id']] = {
                'region_info': region,
                'slice_results': slice_results,
                'normal': region_normal,
                'center': plane_origin,
                'analysis_result': analysis_result  # 添加分析结果
            }
            
            hole_count = analysis_result['summary']['total_holes']
            print(f"  -> 倾斜面区域 {region['id']} ({primary_axis.upper()}轴向) 发现 {hole_count} 个孔洞")
        else:
            print(f"  -> 倾斜面区域 {region['id']} 未发现孔洞")
    
    print(f"[斜面孔识别] 完成。总共在 {len(inclined_holes_results)} 个倾斜面区域中发现孔洞。")
    return inclined_holes_results

def check_if_region_has_holes(original_mesh_o3d, region_normal, plane_origin, boundary_lines_3d, area_threshold):
    """
    快速检查倾斜面区域是否包含孔洞
    """
    # 在区域中心执行一次切片
    slice_lines_3d, _ = slice_mesh_with_plane(
        original_mesh_o3d, 
        region_normal, 
        plane_origin, 
        faces_to_check=None
    )
    
    if not slice_lines_3d:
        return False
    
    # 将3D切片线投影到2D
    projected_lines_2d, _, _, _ = project_lines_to_2d_with_basis(
        slice_lines_3d + boundary_lines_3d, 
        region_normal, 
        plane_origin, 
        return_basis=True
    )
    
    # 分离边界线和切片线
    boundary_count = len(boundary_lines_3d)
    boundary_lines_2d = projected_lines_2d[:boundary_count]
    slice_lines_2d = projected_lines_2d[boundary_count:]
    
    # 构建边界多边形以过滤切片线
    boundary_polygons = []
    for line_2d in boundary_lines_2d:
        if len(line_2d.coords) >= 3:
            try:
                coords = list(line_2d.coords)
                if coords[0] != coords[-1]:
                    coords.append(coords[0])
                if len(coords) >= 3:
                    polygon = Polygon(coords)
                    if polygon.is_valid and polygon.area > 1e-8:
                        buffered_polygon = polygon.buffer(1e-6, join_style=2)
                        if buffered_polygon.is_valid:
                            boundary_polygons.append(buffered_polygon)
                        else:
                            boundary_polygons.append(polygon)
            except Exception as e:
                print(f"  -> 构建边界多边形时出错: {e}")
                continue
    
    if boundary_polygons:
        try:
            if len(boundary_polygons) == 1:
                combined_boundary = boundary_polygons[0]
            else:
                combined_boundary = unary_union(boundary_polygons)
            
            # 过滤切片线：只保留边界内的线
            filtered_slice_lines_2d = []
            for line_2d in slice_lines_2d:
                coords = list(line_2d.coords)
                points_inside = 0
                total_points = len(coords)
                for coord in coords:
                    point = Point(coord)
                    if combined_boundary.contains(point) or combined_boundary.touches(point):
                        points_inside += 1
                
                if points_inside / total_points > 0.5:
                    filtered_slice_lines_2d.append(line_2d)
        except Exception as e:
            print(f"  -> 边界过滤出错，使用原始切片线: {e}")
            filtered_slice_lines_2d = slice_lines_2d
    else:
        filtered_slice_lines_2d = slice_lines_2d
    
    # 处理线条：边界线用大容差，切片线用小容差
    processed_lines_2d = []
    for idx, line in enumerate(boundary_lines_2d + filtered_slice_lines_2d):
        if idx < len(boundary_lines_2d):  # 边界线
            closed_line = force_close_line(line, tolerance=1e-3)
            processed_lines_2d.append(closed_line)
        else:  # 切片线
            processed_lines_2d.append(force_close_line(line, tolerance=1e-6))

    # 轮廓重建
    resolution = 0.01
    contour_result = reconstruct_2d_contours(processed_lines_2d, tolerance=resolution, min_area=resolution**2)
    
    # 检查是否有孔洞
    polygons = contour_result['polygons']
    for poly in polygons:
        if len(poly.interiors) > 0:
            # 检查孔洞面积是否超过阈值
            for interior_ring in poly.interiors:
                hole_area = Polygon(interior_ring.coords).area
                if hole_area > area_threshold:
                    return True
    
    return False
if __name__ == "__main__":
    STL_path = r"D:\Code\Test_SAMPLE\hole_on_slope.STL" # 请替换为您的STL文件路径
    # # visualize_hole_candidate_regions(STL_path, slice_offset=0.1, show_boundary=False,use_boundary_filtering=True)
    # original_mesh_o3d,stl_mesh_for_analysis = load_mesh(STL_path)
    
    # identify_holes_on_inclined_surfaces(
    # stl_mesh_for_analysis=stl_mesh_for_analysis,
    # original_mesh_o3d=original_mesh_o3d,
    # output_dir="D:/Code/svg/",
    # stl_name="model",
    # angle_threshold_deg=1.0,  # 与坐标轴夹角大于此值的面被视为斜面
    # area_threshold=1.0,       # 面积阈值，过滤小面积面
    # slice_density=0.5,         # 切片密度（mm），越小越密集
    # xy_tolerance=0.1,          # 平面坐标容差
    # area_tolerance=0.1,        # 面积容差
    # min_depth_mm=0.5,          # 最小深度阈值
    # target_axis='any'
    # )
    
    see_all_region(STL_path)
    # visualize_all_region_boundaries()
    # visualize_all_region_slices(STL_path,slice_offset=0.5,show_boundary=False)
    # debug_visualize_single_region_slice(STL_path, region_id=9, slice_offset=1.1)
    # analyze_holes_in_all_region_slices(stl_file_path=r"D:\Code\Test_SAMPLE\Slope.STL", slice_offset=0.5)
    # analyze_holes(stl_file_path=r"D:\Code\Test_SAMPLE\Slope.STL", slice_offset=0.1,estimate_depths=True)
    # analyze_holes(stl_file_path=STL_path, slice_offset=0.1,estimate_depths=True,use_boundary_filtering=True)
    # analyze_hole_depth_by_region_stacking(STL_path, slice_offset=0.1, log_file_path=None, visualize_on=False)