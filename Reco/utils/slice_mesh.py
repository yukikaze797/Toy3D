from collections import defaultdict

import numpy as np
from shapely import LineString, Polygon
from scipy.spatial import cKDTree
import logging
import os
import open3d as o3d
import matplotlib.pyplot as plt
import shapely
from stl import mesh
import svgwrite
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

def slice_mesh_with_region_boundary(stl_mesh, region_face_indices, original_mesh_o3d, 
                                   plane_normal, plane_origin, faces_to_check=None):
    """
    使用连通域边界作为有限切割窗口进行切片
    """
    print(f"  [区域边界切片] 对 {len(faces_to_check) if faces_to_check is not None else '所有'} 个面进行基于边界的切片...")
    
    # 1. 获取连通域边界（这应该是一个封闭的多边形）
    boundary_lines_3d = get_region_boundary_as_lines_3d_direct(
        stl_mesh, region_face_indices,
    )
    
    if not boundary_lines_3d:
        print("    [区域边界切片] 未找到边界线，返回空结果。")
        return [], []
    
    # 2. 将边界线段连接成封闭多边形
    boundary_polygon_3d = connect_boundary_lines_to_polygon(boundary_lines_3d)
    
    if boundary_polygon_3d is None:
        print("    [区域边界切片] 无法构成封闭边界多边形。")
        return boundary_lines_3d, project_lines_to_2d(boundary_lines_3d, plane_normal, plane_origin)
    
    # 3. 对指定面集进行标准平面切片
    slice_lines_3d, slice_lines_2d = slice_mesh_with_connected_contours(
        original_mesh_o3d, plane_normal, plane_origin, faces_to_check
    )
    
    # 4. 过滤切片线段：只保留位于边界多边形内部的部分
    filtered_slice_lines_3d = filter_lines_by_boundary(
        slice_lines_3d, boundary_polygon_3d, tolerance=1e-6
    )
    
    # 5. 合并边界线和过滤后的切片线
    all_lines_3d = boundary_lines_3d + filtered_slice_lines_3d
    
    # 6. 投影到2D
    all_lines_2d = project_lines_to_2d(all_lines_3d, plane_normal, plane_origin)
    
    print(f"  [区域边界切片] 原始边界线 {len(boundary_lines_3d)}, "
          f"切片线 {len(slice_lines_3d)} -> 过滤后 {len(filtered_slice_lines_3d)}, "
          f"总计 {len(all_lines_3d)} 条线段。")
    
    return all_lines_3d, all_lines_2d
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

    print(f"  [切片] 生成 {len(chains_3d)} 条连续3D线段，{len(chains_2d)} 条2D线段。")
    return chains_3d, chains_2d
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


