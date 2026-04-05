from collections import defaultdict
import time

import numpy as np
from stl import mesh
import open3d as o3d
import os
import random
import heapq
from shapely.geometry import Polygon, LineString

from shapely.ops import linemerge, polygonize, unary_union, snap
import svgwrite

from shapely.ops import unary_union
# from numba import cuda, jit
# import cupy as cp
from scipy.spatial import cKDTree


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

# def get_region_boundary_as_lines_3d_optimized(stl_mesh, region_face_indices, original_mesh_o3d, tolerance=1e-6):
#     """
#     优化版：获取连通域的边界线段 (3D)。
#     通过预处理顶点映射和优化数据结构来加速。
    
#     Args:
#         stl_mesh (stl.mesh.Mesh): 原始STL网格对象。
#         region_face_indices (set or list): 连通域包含的面的索引集合。
#         original_mesh_o3d (open3d.geometry.TriangleMesh): 用于获取3D顶点坐标的Open3D网格。
#         tolerance (float): 顶点匹配容差
    
#     Returns:
#         list: 一个包含 LineString 对象的列表，代表连通域的3D外边界。
#     """
#     print("  [边界提取] 开始提取连通域外边界 (精确版)...")
    
#     # 预处理：获取顶点数组
#     vertices = np.asarray(original_mesh_o3d.vertices)  # shape: (V, 3)
    
#     # 预处理：获取 STL 网格面数据
#     vectors = stl_mesh.vectors  # shape: (F, 3, 3)
#     region_face_set = set(region_face_indices)  # 转换为集合以加快查找速度
    
#     # 1. 构建边到面的映射：使用浮点坐标，但优化存储和查找
#     # 使用 frozenset 作为边的键，避免 (v1,v2) 和 (v2,v1) 重复
#     edge_to_faces = {}
    
#     for face_idx in region_face_set:
#         tri_vectors = vectors[face_idx]  # shape: (3, 3)
#         for i in range(3):
#             # 获取边的两个顶点
#             v1 = tuple(tri_vectors[i])
#             v2 = tuple(tri_vectors[(i + 1) % 3])
#             # 使用 frozenset 确保顺序无关
#             edge_key = frozenset([v1, v2])
            
#             if edge_key not in edge_to_faces:
#                 edge_to_faces[edge_key] = []
#             edge_to_faces[edge_key].append(face_idx)

#     # 2. 找出只属于连通域内一个面的边（即边界边）
#     boundary_edges = []
#     for edge_key, faces in edge_to_faces.items():
#         # 如果一条边只属于连通域内的一个面，那它一定是边界边
#         faces_in_region = [f for f in faces if f in region_face_set]
#         if len(faces_in_region) == 1:
#             # 这条边只属于连通域内的一个面，是外边界
#             # edge_key 是 frozenset([(v1_tuple), (v2_tuple)])
#             v1_tuple, v2_tuple = tuple(edge_key)
#             boundary_edges.append((v1_tuple, v2_tuple))

#     # 3. 批量查找顶点索引（关键优化）
#     # 先收集所有需要查找的顶点
#     vertices_to_find = set()
#     for v1_tuple, v2_tuple in boundary_edges:
#         vertices_to_find.add(v1_tuple)
#         vertices_to_find.add(v2_tuple)
    
#     # 一次性构建顶点到索引的精确映射
#     vertex_to_idx = {}
#     vertices_rounded = np.round(vertices / tolerance)  # 避免重复计算
#     for i, (x, y, z) in enumerate(vertices_rounded):
#         vertex_to_idx[(round(x), round(y), round(z))] = i
    
#     # 然后进行精确匹配
#     boundary_lines_3d = []
#     for v1_tuple, v2_tuple in boundary_edges:
#         # 查找对应的 O3D 顶点索引
#         v1_rounded = (round(v1_tuple[0]/tolerance), round(v1_tuple[1]/tolerance), round(v1_tuple[2]/tolerance))
#         v2_rounded = (round(v2_tuple[0]/tolerance), round(v2_tuple[1]/tolerance), round(v2_tuple[2]/tolerance))
        
#         idx1 = vertex_to_idx.get(v1_rounded, -1)
#         idx2 = vertex_to_idx.get(v2_rounded, -1)
        
#         if idx1 == -1 or idx2 == -1:
#             # 如果哈希查找失败，进行精确的 allclose 搜索
#             # 这是最后的保险措施，只对少数几个找不到的顶点执行
#             found_idx1, found_idx2 = -1, -1
#             for i, vert in enumerate(vertices):
#                 if found_idx1 == -1 and np.allclose(vert, v1_tuple, atol=tolerance):
#                     found_idx1 = i
#                 if found_idx2 == -1 and np.allclose(vert, v2_tuple, atol=tolerance):
#                     found_idx2 = i
#                 if found_idx1 != -1 and found_idx2 != -1:
#                     break
#             idx1, idx2 = found_idx1, found_idx2
        
#         if idx1 == -1 or idx2 == -1:
#             print(f"    警告: 在 Open3D mesh 中未找到边界边的一个或多个顶点: {v1_tuple} -> {v2_tuple}")
#             continue

#         # 获取实际的3D坐标
#         p1 = vertices[idx1]
#         p2 = vertices[idx2]
        
#         # 添加边作为 LineString
#         boundary_lines_3d.append(LineString([p1, p2]))
    
#     print(f"  [边界提取] 提取了 {len(boundary_lines_3d)} 条外边界线段。")
#     return boundary_lines_3d

def get_region_boundary_as_lines_3d_kdtree(stl_mesh, region_face_indices, original_mesh_o3d, tolerance=1e-6):
    """
    使用 KDTree 进行快速最近邻查找的优化版本。
    预计在几秒到几十秒内完成，保持精确性。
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

# def get_region_boundary_as_lines_3d_gpu(stl_mesh, region_face_indices, original_mesh_o3d, tolerance=1e-6):
#     """
#     GPU加速版：获取连通域的边界线段 (3D)。
#     使用 CuPy 在 GPU 上进行并行计算。
#     """
#     print("  [边界提取] 开始提取连通域外边界 (GPU版)...")
    
#     # 将数据移到 GPU
#     vertices_cpu = np.asarray(original_mesh_o3d.vertices)  # CPU 上的顶点
#     vectors_cpu = stl_mesh.vectors  # CPU 上的 STL 面数据
    
#     # 转换为 CuPy 数组
#     region_face_set = set(region_face_indices)
#     region_faces_list = list(region_face_set)
    
#     # 只将需要的面数据移到 GPU
#     selected_vectors = vectors_cpu[region_faces_list]  # shape: (N_selected, 3, 3)
#     cp_vectors = cp.asarray(selected_vectors, dtype=cp.float32)  # GPU 上的面数据
#     cp_vertices = cp.asarray(vertices_cpu, dtype=cp.float32)  # GPU 上的顶点数据
    
#     # 在 GPU 上执行核心计算
#     # 1. 构建边到面的映射（这步仍需 CPU 处理，因为需要哈希表）
#     edge_to_faces = {}
#     vectors_on_cpu = cp.asnumpy(cp_vectors)  # 需要转回 CPU 进行哈希操作
    
#     for i, face_idx in enumerate(region_faces_list):
#         tri_vectors = vectors_on_cpu[i]  # 当前面的顶点
#         for j in range(3):
#             v1 = tuple(tri_vectors[j])
#             v2 = tuple(tri_vectors[(j + 1) % 3])
#             edge_key = tuple(sorted([v1, v2]))
            
#             if edge_key not in edge_to_faces:
#                 edge_to_faces[edge_key] = []
#             edge_to_faces[edge_key].append(face_idx)

#     # 2. 找出边界边（CPU）
#     boundary_edges = []
#     for edge_key, faces in edge_to_faces.items():
#         faces_in_region = [f for f in faces if f in region_face_set]
#         if len(faces_in_region) == 1:
#             boundary_edges.append(edge_key)

#     # 3. 批量查找顶点索引并创建 LineString（这步可以用 GPU 优化）
#     if not boundary_edges:
#         print("  [边界提取] 未找到任何边界边。")
#         return []
    
#     # 准备顶点查找数据
#     search_vertices_1 = np.array([v1 for v1, v2 in boundary_edges])
#     search_vertices_2 = np.array([v2 for v1, v2 in boundary_edges])
    
#     # 在 GPU 上并行查找顶点索引
#     cp_search_1 = cp.asarray(search_vertices_1, dtype=cp.float32)
#     cp_search_2 = cp.asarray(search_vertices_2, dtype=cp.float32)
#     cp_vertices_gpu = cp.asarray(vertices_cpu, dtype=cp.float32)
    
#     # 并行计算最近邻（简化版，实际应用中可能需要 KDTree）
#     def find_closest_vertex_gpu(search_points, all_vertices, tol=tolerance):
#         # search_points: (N, 3), all_vertices: (M, 3)
#         # 计算距离矩阵 (N, M)
#         dist_sq = cp.sum((search_points[:, None, :] - all_vertices[None, :, :]) ** 2, axis=2)  # (N, M)
#         closest_idx = cp.argmin(dist_sq, axis=1)  # (N,)
        
#         # 检查距离是否在容差范围内
#         min_dists_sq = dist_sq[cp.arange(len(search_points)), closest_idx]
#         valid_mask = cp.sqrt(min_dists_sq) <= tol
        
#         return cp.asnumpy(closest_idx), cp.asnumpy(valid_mask)
    
#     idxs_1, mask_1 = find_closest_vertex_gpu(cp_search_1, cp_vertices_gpu, tolerance)
#     idxs_2, mask_2 = find_closest_vertex_gpu(cp_search_2, cp_vertices_gpu, tolerance)
    
#     # CPU 后处理
#     boundary_lines_3d = []
#     for i, (v1_tuple, v2_tuple) in enumerate(boundary_edges):
#         if mask_1[i] and mask_2[i]:
#             p1 = vertices_cpu[idxs_1[i]]
#             p2 = vertices_cpu[idxs_2[i]]
#             boundary_lines_3d.append(LineString([p1, p2]))
#         else:
#             print(f"    警告: 未找到顶点: {v1_tuple} -> {v2_tuple}")
    
#     print(f"  [边界提取] 提取了 {len(boundary_lines_3d)} 条外边界线段。")
#     return boundary_lines_3d

def slice_mesh_with_plane(original_mesh_o3d, plane_normal, plane_origin, faces_to_check=None):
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
def reconstruct_2d_contours(lines_2d, tolerance=1e-6, min_area=1e-6):
    """
    将一组2D线段（LineString列表）重建为闭合轮廓（Polygon列表），
    包含外边界和内部孔洞（interiors）。

    Args:
        lines_2d (List[LineString]): 所有切片产生的2D线段
        tolerance (float): 线段端点合并容差（单位：模型坐标系）
        min_area (float): 过滤掉面积小于该值的微小轮廓（防止伪影）

    Returns:
        dict: 包含 'polygons' 和 'lines' 键的字典。
              - 'polygons' (list): 成功闭合的多边形列表 (Shapely Polygon)。
              - 'lines' (list): 未能闭合的原始线段列表 (Shapely LineString)。
    """
    if not lines_2d:
        return {'polygons': [], 'lines': []}


    # 1. 合并所有线段（处理共线、重叠、端点接近的情况）
    merged = unary_union([line for line in lines_2d if not line.is_empty])

    # 2. 尝试从合并后的线网络中提取闭合环
    polygons = list(polygonize(merged))

    # 3. 过滤掉太小的伪影
    polygons = [poly for poly in polygons if poly.area > min_area]

    # 4. （可选）按面积降序排序，便于后续分析
    polygons.sort(key=lambda p: p.area, reverse=True)

    # 5. 检查合并后的结果类型，提取未闭合的线段
    remaining_lines = []
    if hasattr(merged, 'geoms'):  # MultiLineString 或 GeometryCollection
        for geom in merged.geoms:
            if isinstance(geom, LineString) and not geom.is_closed:
                remaining_lines.append(geom)
    elif isinstance(merged, LineString) and not merged.is_closed:
        remaining_lines.append(merged)

    # 如果polygonize失败，所有原始线段都归入remaining_lines
    if not polygons:
        remaining_lines = [line for line in lines_2d if not line.is_empty]

    return {'polygons': polygons, 'lines': remaining_lines}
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
        boundary_lines_3d = get_region_boundary_as_lines_3d_kdtree(stl_mesh, region_face_indices, original_mesh_o3d, tolerance=1e-6)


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
        contour_result = reconstruct_2d_contours(projected_lines_2d, tolerance=resolution, min_area=resolution**2) # 使用 resolution 作为容差和最小面积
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
            save_slice_to_svg(
                contour_result, # <--- 传入 {'polygons': [...], 'lines': [...]}
                U, V, current_origin, offset, region_normal,
                svg_output_dir, stl_base_name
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
    coords = list(line.coords)
    if len(coords) < 2:
        return line
    p0 = np.array(coords[0])
    p_last = np.array(coords[-1])
    if np.linalg.norm(p0 - p_last) < tolerance:
        # 首尾已足够接近，强制闭合
        coords.append(coords[0])  # 重复首点
        return LineString(coords)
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

    original_mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
    print("[颜色分配] 完成。")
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




def analyze_hole_details_adaptive(stl_mesh, original_mesh_o3d, candidate_regions, global_hole_locations, 
                                 slice_resolution=0.5, overlap_tolerance=0.1):
    """
    对已识别的孔洞候选区域进行自适应深度分析。
    不依赖初始切片，而是根据模型在法线方向的投影长度动态确定切片范围。
    
    Args:
        stl_mesh: numpy-stl mesh对象
        original_mesh_o3d: open3d mesh对象
        candidate_regions: dict, {region_id: region_info}
        global_hole_locations: list, 来自切片分析的结果
        slice_resolution: float, 切片步长 (mm)
        overlap_tolerance: float, 孔洞在相邻切片间重叠比例阈值，低于此值认为孔洞结束
    
    Returns:
        detailed_holes: list, 详细孔洞信息
    """
    print(f"\n[自适应孔洞深度分析] 开始分析 {len(global_hole_locations)} 个候选区域...")
    
    detailed_holes = []
    
    # 按区域ID去重处理
    processed_regions = set()
    
    for loc in global_hole_locations:
        region_id = loc['region_id']
        if region_id in processed_regions:
            continue
        processed_regions.add(region_id)
        
        print(f"\n  [区域 #{region_id}] 开始深度分析...")
        
        region_info = candidate_regions[region_id]
        region_face_indices = region_info['face_indices']
        region_normal = region_info['normal']
        
        # 1. 计算模型在法线方向的投影长度（确定切片范围）
        model_vertices = np.asarray(original_mesh_o3d.vertices)
        projections = np.dot(model_vertices, region_normal)  # 投影到法线方向
        min_proj = projections.min()
        max_proj = projections.max()
        total_length = max_proj - min_proj
        
        print(f"    模型在法线方向投影长度: {total_length:.3f} mm")
        
        # 2. 获取连通域的中心位置作为基准
        region_vectors = stl_mesh.vectors[list(region_face_indices)]
        region_vertices_3d = region_vectors.reshape(-1, 3)
        base_origin = np.mean(region_vertices_3d, axis=0)
        
        # 3. 构建局部坐标系
        world_up = np.array([0, 0, 1])
        if abs(np.dot(region_normal, world_up)) > 0.999:
            world_up = np.array([1, 0, 0])
        U = np.cross(region_normal, world_up)
        U = U / np.linalg.norm(U)
        V = np.cross(region_normal, U)
        V = V / np.linalg.norm(V)
        
        # 4. 在整个投影范围内进行密集切片
        slice_positions = np.arange(min_proj, max_proj + slice_resolution, slice_resolution)
        print(f"    将进行 {len(slice_positions)} 次切片...")
        
        # 5. 收集所有切片结果
        slice_results = []
        for i, proj_pos in enumerate(slice_positions):
            if i % 10 == 0:  # 每10次打印一次进度
                print(f"      切片进度: {i+1}/{len(slice_positions)}")
            
            # 计算当前切片平面的位置
            current_origin = base_origin + (proj_pos - np.dot(base_origin, region_normal)) * region_normal
            
            # 对整个模型进行切片
            slice_lines_3d, _ = slice_mesh_with_plane(original_mesh_o3d, region_normal, current_origin, 
                                                    set(range(len(stl_mesh.vectors))))
            
            # 投影到2D并重建轮廓
            projected_lines_2d = []
            for line_3d in slice_lines_3d:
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
            contour_result = reconstruct_2d_contours(projected_lines_2d, tolerance=1e-3, min_area=1e-6)
            
            # 提取孔洞
            holes_2d = []
            for j, poly in enumerate(contour_result['polygons']):
                if poly.interiors:
                    for k, interior in enumerate(poly.interiors):
                        hole_2d = Polygon(list(interior.coords))
                        holes_2d.append({
                            'polygon': hole_2d,
                            'area': hole_2d.area,
                            'centroid': hole_2d.centroid
                        })
            
            slice_results.append({
                'position': proj_pos,
                'holes': holes_2d
            })
        
        # 6. 追踪孔洞轨迹（匹配相邻切片中的相同孔洞）
        tracked_holes = track_holes_across_slices(slice_results, overlap_tolerance)
        
        # 7. 为每个追踪到的孔洞计算详细信息
        for hole_track in tracked_holes:
            if len(hole_track) < 2:  # 至少需要2个切片点才能确定深度
                continue
            
            # 计算深度
            positions = [s['position'] for s in hole_track]
            depth_mm = abs(max(positions) - min(positions))
            
            # 计算平均参数
            avg_area = np.mean([s['hole_info']['area'] for s in hole_track])
            avg_centroid_2d = np.mean([
                [s['hole_info']['centroid'].x, s['hole_info']['centroid'].y] 
                for s in hole_track
            ], axis=0)
            
            # 将2D中心转换为3D
            avg_position = np.mean(positions)
            avg_centroid_3d = base_origin + (avg_position - np.dot(base_origin, region_normal)) * region_normal + \
                             avg_centroid_2d[0] * U + avg_centroid_2d[1] * V
            
            # 计算3D边界框
            all_contours_3d = []
            for slice_data in hole_track:
                pos = slice_data['position']
                hole_2d = slice_data['hole_info']['polygon']
                current_origin = base_origin + (pos - np.dot(base_origin, region_normal)) * region_normal
                
                for point_2d in list(hole_2d.exterior.coords):
                    point_3d = current_origin + point_2d[0] * U + point_2d[1] * V
                    all_contours_3d.append(point_3d)
            
            if all_contours_3d:
                all_contours_3d = np.array(all_contours_3d)
                bbox_3d = [
                    (all_contours_3d[:, 0].min(), all_contours_3d[:, 1].min(), all_contours_3d[:, 2].min()),
                    (all_contours_3d[:, 0].max(), all_contours_3d[:, 1].max(), all_contours_3d[:, 2].max())
                ]
            else:
                bbox_3d = [(0, 0, 0), (0, 0, 0)]
            
            # 分析形状特征
            first_hole = hole_track[0]['hole_info']['polygon']
            shape_type, equiv_diameter, aspect_ratio = analyze_shape_characteristics(first_hole, avg_area)
            
            detailed_holes.append({
                'region_id': region_id,
                'hole_id': len([h for h in detailed_holes if h['region_id'] == region_id]),
                'center_3d': tuple(avg_centroid_3d),
                'bbox_3d': bbox_3d,
                'contour_3d': all_contours_3d.tolist() if len(all_contours_3d) > 0 else [],
                'depth_mm': depth_mm,
                'area_mm2': avg_area,
                'shape_type': shape_type,
                'equivalent_diameter': equiv_diameter,
                'aspect_ratio': aspect_ratio,
                'offset_range': (min(positions), max(positions)),
                'slice_count': len(hole_track),
                'track_confidence': len(hole_track) / len(positions)  # 孔洞在切片序列中的完整性
            })
    
    print(f"[自适应孔洞深度分析] 完成，共识别 {len(detailed_holes)} 个详细孔洞信息。")
    return detailed_holes

def track_holes_across_slices(slice_results, overlap_threshold=0.1):
    """
    在连续切片中追踪相同的孔洞轨迹
    """
    if len(slice_results) < 2:
        return []
    
    tracked_holes = []
    unassigned_holes = {}  # {slice_index: [{'polygon': ..., 'area': ..., 'centroid': ...}, ...]}
    
    # 初始化第一个切片的所有孔洞为独立轨迹
    for i, slice_data in enumerate(slice_results):
        unassigned_holes[i] = slice_data['holes'].copy()
    
    for i in range(len(slice_results) - 1):
        current_slice_holes = unassigned_holes[i]
        next_slice_holes = unassigned_holes[i + 1]
        
        matched_pairs = []
        
        for j, curr_hole in enumerate(current_slice_holes):
            best_match = None
            best_overlap = 0
            
            for k, next_hole in enumerate(next_slice_holes):
                # 计算两个孔洞的重叠面积
                intersection_area = curr_hole['polygon'].intersection(next_hole['polygon']).area
                overlap_ratio = intersection_area / min(curr_hole['area'], next_hole['area'])
                
                if overlap_ratio > overlap_threshold and overlap_ratio > best_overlap:
                    best_overlap = overlap_ratio
                    best_match = (j, k)
            
            if best_match:
                matched_pairs.append(best_match)
        
        # 更新轨迹
        new_tracked = []
        for match_j, match_k in matched_pairs:
            # 检查当前孔洞是否已在轨迹中
            found_in_existing = False
            for track in tracked_holes:
                if track[-1]['slice_idx'] == i and track[-1]['hole_idx'] == match_j:
                    # 添加到现有轨迹
                    track.append({
                        'slice_idx': i + 1,
                        'hole_idx': match_k,
                        'position': slice_results[i + 1]['position'],
                        'hole_info': next_slice_holes[match_k]
                    })
                    found_in_existing = True
                    break
            
            if not found_in_existing:
                # 创建新轨迹
                new_track = [{
                    'slice_idx': i,
                    'hole_idx': match_j,
                    'position': slice_results[i]['position'],
                    'hole_info': current_slice_holes[match_j]
                }, {
                    'slice_idx': i + 1,
                    'hole_idx': match_k,
                    'position': slice_results[i + 1]['position'],
                    'hole_info': next_slice_holes[match_k]
                }]
                new_tracked.append(new_track)
        
        # 移除已匹配的孔洞
        matched_current = {j for j, _ in matched_pairs}
        matched_next = {k for _, k in matched_pairs}
        
        unassigned_holes[i] = [h for idx, h in enumerate(current_slice_holes) if idx not in matched_current]
        unassigned_holes[i + 1] = [h for idx, h in enumerate(next_slice_holes) if idx not in matched_next]
    
    # 添加剩余的轨迹
    tracked_holes.extend(new_tracked)
    
    # 处理孤立的孔洞（没有形成轨迹的）
    for slice_idx, holes in unassigned_holes.items():
        for hole in holes:
            tracked_holes.append([{
                'slice_idx': slice_idx,
                'hole_idx': -1,  # 表示孤立孔洞
                'position': slice_results[slice_idx]['position'],
                'hole_info': hole
            }])
    
    return tracked_holes

def analyze_shape_characteristics(hole_polygon, area):
    """
    分析孔洞的形状特征
    """
    # 计算等效直径（基于面积）
    equiv_diameter = 2 * np.sqrt(area / np.pi)
    
    # 计算边界框以估算长宽比
    bounds = hole_polygon.bounds  # (minx, miny, maxx, maxy)
    width = bounds[2] - bounds[0]
    height = bounds[3] - bounds[1]
    aspect_ratio = max(width, height) / min(width, height) if min(width, height) > 0 else 1.0
    
    # 判断形状类型
    if aspect_ratio < 1.5:  # 近似圆形
        shape_type = 'circle'
    elif aspect_ratio > 5:  # 狭缝
        shape_type = 'slit'
    elif 1.5 <= aspect_ratio <= 3:  # 椭圆
        shape_type = 'ellipse'
    else:  # 不规则
        shape_type = 'irregular'
    
    return shape_type, equiv_diameter, aspect_ratio

def save_hole_analysis_report(detailed_holes, output_dir="D:/Code/reports"):
    """
    保存孔洞分析报告
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    report_path = os.path.join(output_dir, "hole_analysis_report.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("孔洞分析报告\n")
        f.write("=" * 80 + "\n\n")
        
        for i, hole in enumerate(detailed_holes):
            f.write(f"孔洞 #{i+1}:\n")
            f.write(f"  区域 ID: {hole['region_id']}\n")
            f.write(f"  孔洞 ID: {hole['hole_id']}\n")
            f.write(f"  3D 中心: {hole['center_3d']}\n")
            f.write(f"  3D 边界框: {hole['bbox_3d']}\n")
            f.write(f"  深度: {hole['depth_mm']:.3f} mm\n")
            f.write(f"  面积: {hole['area_mm2']:.3f} mm²\n")
            f.write(f"  等效直径: {hole['equivalent_diameter']:.3f} mm\n")
            f.write(f"  形状类型: {hole['shape_type']}\n")
            f.write(f"  长宽比: {hole['aspect_ratio']:.2f}\n")
            f.write(f"  偏移范围: {hole['offset_range']}\n")
            f.write(f"  切片数量: {hole['slice_count']}\n")
            f.write(f"  轨迹置信度: {hole['track_confidence']:.2f}\n")
            f.write("-" * 40 + "\n")
    
    print(f"[报告生成] 孔洞分析报告已保存至: {report_path}")


# --- 主程序入口 ---
if __name__ == "__main__":
    STL_path = r"D:\Code\TEST_SAMPLE\hole_on_slope.STL" # 请替换为您的STL文件路径
    start_time = time.time()
    global_hole_locations = []
    original_mesh = None
    all_regions = None
    hole_region_ids = set()
    
    # 1. 加载原始STL模型 (兼容处理)
    if os.path.exists(STL_path):
        try:
            # 尝试用 Open3D 直接加载
            original_mesh = o3d.io.read_triangle_mesh(STL_path)
            print("成功使用 Open3D 直接加载 STL。")
            if not original_mesh.has_triangle_normals():
                original_mesh.compute_triangle_normals()
            
        except Exception as e:
            print(f"Open3D 直接加载失败，原因: {e}")
            print("尝试使用 numpy-stl 作为备选方案...")
            try:
                stl_mesh = mesh.Mesh.from_file(STL_path)

                # 从 numpy-stl mesh 提取顶点和三角形索引
                # 顶点: (N*3, 3) -> (M, 3)，需要去重
                # 三角形索引: (N, 3) -> 指向去重后顶点列表的索引
                vertices_stl = stl_mesh.vectors.reshape(-1, 3) # 形状: (N*3, 3)
                
                # 寻找唯一的顶点及其索引映射
                unique_vertices, indices = np.unique(vertices_stl, axis=0, return_inverse=True)
                
                # 三角形索引: reshape indices 为 (N, 3)
                triangles_indices = indices.reshape(-1, 3) # 形状: (N, 3)

                # 创建 Open3D mesh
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
        exit(1)

    if original_mesh is not None:
        # 2. 对原始STL格式进行连通域生长分析
        stl_mesh_for_analysis = mesh.Mesh.from_file(STL_path)
        all_regions = region_growing_find_all_surfaces(stl_mesh_for_analysis, angle_threshold_deg=10.0)

        # 3. 输出分析结果
        print("\n--- 所有找到的连通区域 ---")
        for region in all_regions[:10]:
            print(f"区域 #{region['id']}: 面数={region['face_count']}, 总面积={region['total_area']:.2f}, 法线=({region['normal'][0]:.3f}, {region['normal'][1]:.3f}, {region['normal'][2]:.3f})")

        # --- 新增逻辑：遍历所有连通域 ---
        overall_any_holes_found = False
        print("\n--- 开始遍历所有连通域进行切片分析 ---")
        
        for current_region in all_regions[:100]:
            print(f"\n--- 正在处理区域 #{current_region['id']} ---")
            
            # 你可以在这里添加筛选条件，比如只处理斜面
            # 计算法线向量各分量的绝对值
            abs_normal = np.abs(current_region['normal'])
            max_abs_component = np.max(abs_normal)
            
            # 定义一个阈值，当法线的最大分量小于该值时，认为该面不是坐标平面的平行面
            # 例如，cos(45度) ≈ 0.707。如果最大分量小于 0.707，说明该面与所有坐标轴夹角都大于45度。
            # 也可以用更小的角度，比如 cos(30度) ≈ 0.866
            # 角度阈值可以根据需要调整，角度越小（越接近90度），筛选越严格
            angle_from_axis_deg = 45.0 # 例如，如果面与最近的坐标平面夹角小于45度，则认为是平行面
            cos_angle_threshold = np.cos(np.radians(90.0 - angle_from_axis_deg)) # 计算余弦值
            # 注意：np.cos(np.radians(90.0 - angle)) 就是 sin(np.radians(angle))
            # 当 angle_from_axis_deg = 45 时, cos_angle_threshold = sin(45 deg) ≈ 0.707
            # 当 angle_from_axis_deg = 30 时, cos_angle_threshold = sin(30 deg) = 0.5
            # 当 angle_from_axis_deg = 60 时, cos_angle_threshold = sin(60 deg) ≈ 0.866
            
            if max_abs_component > cos_angle_threshold:
                # 如果法线的最大分量大于阈值，说明它很接近某个坐标轴，
                # 即该面很接近某个坐标平面 (XY, YZ, 或 XZ)，因此不是斜面，跳过。
                print(f"  区域 #{current_region['id']} 接近坐标平面 (法线: ({current_region['normal'][0]:.3f}, {current_region['normal'][1]:.3f}, {current_region['normal'][2]:.3f}), 最大分量: {max_abs_component:.3f})，跳过。")
                continue
            else:
                # 如果法线的最大分量小于阈值，说明它远离任何一个坐标轴，
                # 即该面是一个斜面，进行后续分析。
                print(f"  区域 #{current_region['id']} 判定为斜面 (法线: ({current_region['normal'][0]:.3f}, {current_region['normal'][1]:.3f}, {current_region['normal'][2]:.3f}), 最大分量: {max_abs_component:.3f})，进行分析。")

            # 对当前区域执行多次切片并检测孔洞 (并保存SVG)
            slice_results = perform_multiple_slices_and_check_holes(
                stl_mesh_for_analysis, current_region, original_mesh,
                num_slices=3, step_size=0.1, save_svg=True # 例如，7次切片，步长0.02mm
            )
            
            # 汇总当前区域的切片结果
            region_any_holes_found = False
            
            for offset, holes_found, details in slice_results:
                if holes_found:
                    region_any_holes_found = True
                    overall_any_holes_found = True # 更新总体标志
                    global_hole_locations.append({
                        'region_id': current_region['id'],
                        'region_normal': current_region['normal'].copy(), # 使用 copy 避免引用问题
                        'offset_mm': offset,
                        'num_holes': len(details),
                        'hole_details': details # 可选，如果 details 信息很重要
                    })
                    print(f"    -> 在区域 #{current_region['id']} (法线: ({current_region['normal'][0]:.3f}, {current_region['normal'][1]:.3f}, {current_region['normal'][2]:.3f})) 的偏移 {offset:.3f} mm 处发现孔洞 ({len(details)} 个)!")

            if not region_any_holes_found:
                print(f"    -> 区域 #{current_region['id']} 的所有切片中均未发现孔洞。")
            else:
                hole_region_ids.add(current_region['id']) # 将检测到孔洞的区域ID添加到集合中
           
        print(f"\n*** 总体结论: {'在整个模型中检测到了孔洞!' if overall_any_holes_found else '在整个模型中未检测到孔洞。'} ***")
        # --- 结束新增逻辑 ---
        if overall_any_holes_found:
            print("在整个模型中检测到了孔洞!")
            print("  详细位置如下:")
        for entry in global_hole_locations:
                 # 可以根据需要格式化输出
                print(f"    - 区域 #{entry['region_id']}, "
                       f"法线 ({entry['region_normal'][0]:.3f}, {entry['region_normal'][1]:.3f}, {entry['region_normal'][2]:.3f}), "
                       f"偏移 {entry['offset_mm']:.3f} mm, "
                       f"发现 {entry['num_holes']} 个孔洞")

        if global_hole_locations:
            print("\n" + "="*80)
            print("[开始自适应孔洞深度分析]")
            
            # 创建区域ID到区域信息的映射
            candidate_regions = {region['id']: region for region in all_regions}
            
            # 执行自适应深度分析
            detailed_holes = analyze_hole_details_adaptive(
                stl_mesh_for_analysis, 
                original_mesh, 
                candidate_regions, 
                global_hole_locations,
                slice_resolution=0.5,  # 0.05mm步长，可根据精度需求调整
                overlap_tolerance=0.1   # 10%重叠阈值
            )
            
            # 保存分析报告
            save_hole_analysis_report(detailed_holes)
            
            # 输出分析结果摘要
            print(f"\n[孔洞分析摘要]")
            print(f"总识别孔洞数量: {len(detailed_holes)}")
            
            for hole in detailed_holes:
                print(f"  孔洞 #{hole['region_id']}-{hole['hole_id']}: "
                      f"深度={hole['depth_mm']:.2f}mm, "
                      f"面积={hole['area_mm2']:.2f}mm², "
                      f"类型={hole['shape_type']}, "
                      f"中心={hole['center_3d']}, "
                      f"置信度={hole['track_confidence']:.2f}")
        else:
            print("\n[孔洞分析] 未发现任何候选孔洞，跳过深度分析。")
        
    else:
        print("\n*** 最终结果: 无法加载STL文件，无法进行分析。 ***")
    

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"\n总耗时: {elapsed_time:.2f} 秒")
    # 最后可视化整个网格并根据连通域着色（如果需要）
    colored_mesh = assign_colors_to_mesh(original_mesh, all_regions)
    o3d.visualization.draw_geometries([colored_mesh], mesh_show_wireframe=True, mesh_show_back_face=False)
    # 如果你想使用 assign_colors_to_region 来突出显示检测到孔洞的区域，可以这样做：
    # colored_mesh = assign_colors_to_region(original_mesh, all_regions, hole_region_ids)
    
    # vis = o3d.visualization.Visualizer()
    # vis.create_window()
    # vis.add_geometry(colored_mesh)
    # render_option = vis.get_render_option()
    # render_option.mesh_show_wireframe = True  # 显示线框
    # render_option.mesh_show_back_face = False # 不显示背面
    # vis.run()
    # vis.destroy_window()