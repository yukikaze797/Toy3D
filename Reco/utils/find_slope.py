import random

import numpy as np
from stl import mesh

import os # 假设 prettify_svg 在同一文件或已导入
import heapq # 用于高效地维护按面积排序的面索引
import open3d as o3d
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import unary_union
import svgwrite
def save_slice_to_svg(projected_lines_2d, U, V, plane_origin, offset_mm, normal_vector, output_dir, stl_filename):
    """
    将2D切片结果保存为SVG文件。
    
    Args:
        projected_lines_2d (list): 投影后的2D线段列表 (LineString)。
        U (np.array): 投影基向量1。
        V (np.array): 投影基向量2。
        plane_origin (np.array): 切片平面原点。
        offset_mm (float): 切片相对于基准平面的偏移量 (mm)。
        normal_vector (np.array): 切片平面法向量。
        output_dir (str): 输出目录。
        stl_filename (str): STL文件名（不含扩展名）。
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 格式化法向量为字符串，用于文件名
    norm_str = f"[{normal_vector[0]:.3f},{normal_vector[1]:.3f},{normal_vector[2]:.3f}]"
    # 清理文件名中的非法字符
    norm_str_clean = norm_str.replace('.', '_').replace('-', 'm').replace(',', '_')
    filename = f"{norm_str_clean}_step_{offset_mm:.2f}mm.svg"
    filepath = os.path.join(output_dir, filename)
    
    print(f"  [SVG保存] 正在保存: {filepath}")
    
    # 计算所有点的范围，用于设置SVG画布大小
    all_points = []
    for line in projected_lines_2d:
        all_points.extend(line.coords)
    
    if not all_points:
        print("    [SVG保存] 无点可绘制，跳过。")
        return
    
    xs = [p[0] for p in all_points]
    ys = [p[1] for p in all_points]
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
    dwg = svgwrite.Drawing(filepath, size=(f"{canvas_width}px", f"{canvas_height}px"), profile='full')
    
    # 添加元数据注释
    metadata = (
        f"<!-- Slice Data -->\n"
        f"<!-- Plane Normal: [{normal_vector[0]:.6f}, {normal_vector[1]:.6f}, {normal_vector[2]:.6f}] -->\n"
        f"<!-- Offset from Base: {offset_mm:.6f} mm -->\n"
        f"<!-- Projection Basis U: [{U[0]:.6f}, {U[1]:.6f}, {U[2]:.6f}] -->\n"
        f"<!-- Projection Basis V: [{V[0]:.6f}, {V[1]:.6f}, {V[2]:.6f}] -->\n"
        f"<!-- Plane Origin: [{plane_origin[0]:.6f}, {plane_origin[1]:.6f}, {plane_origin[2]:.6f}] -->\n"
        f"<!-- Scale: 1 unit = 1 mm -->\n"
    )
    dwg.add(dwg.comment(metadata))
    
    # 绘制所有线段
    for line in projected_lines_2d:
        points_svg = [to_svg_coords(p[0], p[1]) for p in line.coords]
        path_data = "M " + " L ".join([f"{x},{y}" for x, y in points_svg])
        dwg.add(dwg.path(d=path_data, fill="none", stroke="black", stroke_width=1))
    
    # 保存SVG文件
    dwg.save()
    print(f"  [SVG保存] 成功保存至: {filepath}")

def prettify_svg(svg_path): # Placeholder for prettify_svg, implement if needed
    """Placeholder for SVG prettification."""
    pass

def slice_mesh_along_arbitrary_plane(your_mesh, plane_point, plane_normal):
    """
    对网格进行任意方向的切片，获取交线。

    Args:
        your_mesh (numpy-stl.mesh.Mesh): 要切片的网格。
        plane_point (tuple or list or np.ndarray): 平面上的一个点 (x, y, z)。
        plane_normal (tuple or list or np.ndarray): 平面的法线向量 (a, b, c)。

    Returns:
        list of shapely.geometry.LineString: 表示切片交线的LineString列表。
    """
    # 将输入转换为 numpy 数组
    p0 = np.array(plane_point)
    n = np.array(plane_normal)
    # 归一化法线向量，虽然在计算距离时不是必需的，但有助于数值稳定性
    n = n / np.linalg.norm(n) if np.linalg.norm(n) > 0 else n

    # 平面方程: n . (p - p0) = 0  =>  n.x * (x - p0.x) + n.y * (y - p0.y) + n.z * (z - p0.z) = 0
    # 即: n.x * x + n.y * y + n.z * z = n . p0
    d = np.dot(n, p0)

    lines = []

    for triangle in your_mesh.vectors:
        p1, p2, p3 = np.array(triangle[0]), np.array(triangle[1]), np.array(triangle[2])
        points = [p1, p2, p3]

        # 计算每个顶点到平面的距离 (带符号)
        # 距离公式: (n . p - d) / ||n||, 因为我们已经归一化了n，所以距离就是 n . p - d
        distances = [np.dot(n, p) - d for p in points]

        # 如果所有顶点都在平面的同一侧，则没有交点
        all_positive = all(dist > 0 for dist in distances)
        all_negative = all(dist < 0 for dist in distances)
        if all_positive or all_negative:
            continue

        # 找到与平面相交的边
        intersecting_points = []
        edges = [(points[0], points[1]), (points[1], points[2]), (points[2], points[0])]
        edge_distances = [(distances[0], distances[1]), (distances[1], distances[2]), (distances[2], distances[0])]

        for (v1, v2), (dist1, dist2) in zip(edges, edge_distances):
            # 检查边是否跨越了切片平面 (即两端点在平面两侧)
            if (dist1 >= 0 and dist2 <= 0) or (dist1 <= 0 and dist2 >= 0):
                
                # 避免除以零 (理论上不会发生，因为dist1和dist2异号)
                if dist1 == dist2:
                    continue
                
                # 计算交点参数 t (v1 + t*(v2-v1))
                # 交点在平面上意味着 n . (v1 + t*(v2-v1) - p0) = 0
                # 展开: n.v1 + t*n.(v2-v1) - n.p0 = 0
                # 解得: t = (n.p0 - n.v1) / (n.(v2-v1)) = (d - n.v1) / (n.(v2-v1)) = (d - n.v1) / (dist2 - dist1)
                t = (d - np.dot(n, v1)) / (dist2 - dist1)
                t = max(0, min(1, t)) # 确保 t 在 [0, 1] 范围内

                intersection_point_3d = v1 + t * (v2 - v1)
                
                # 将3D交点投影到一个2D平面上
                # 为了在2D中表示，我们需要定义一个局部坐标系 (u, v) 在切片平面上
                # 这通常需要定义两个正交于法线 n 的基向量 u_axis 和 v_axis
                # 一个常见的方法是使用 Gram-Schmidt 正交化
                # 1. 找一个不与 n 平行的向量 w
                # 2. 计算 u = w x n (叉积)，然后归一化
                # 3. 计算 v = n x u，然后归一化
                
                # 为了简化，我们选择一个与 n 不平行的轴向向量作为 w
                # 例如，如果 n 的 z 分量最小，则用 (0, 0, 1) 作 w
                abs_n = np.abs(n)
                if abs_n[0] <= abs_n[1] and abs_n[0] <= abs_n[2]:
                    w = np.array([1, 0, 0])
                elif abs_n[1] <= abs_n[0] and abs_n[1] <= abs_n[2]:
                    w = np.array([0, 1, 0])
                else:
                    w = np.array([0, 0, 1])

                # 计算 u 轴 (第一个基向量)
                u_axis = np.cross(w, n)
                u_axis = u_axis / np.linalg.norm(u_axis) if np.linalg.norm(u_axis) > 0 else u_axis
                # 计算 v 轴 (第二个基向量)
                v_axis = np.cross(n, u_axis)
                v_axis = v_axis / np.linalg.norm(v_axis) if np.linalg.norm(v_axis) > 0 else v_axis

                # 将3D点投影到局部2D坐标系
                relative_point = intersection_point_3d - p0
                x_2d = np.dot(relative_point, u_axis)
                y_2d = np.dot(relative_point, v_axis)

                intersecting_points.append((x_2d, y_2d))
        
        if len(intersecting_points) == 2:
            p1_2d, p2_2d = intersecting_points
            # Shapely LineString 不能处理完全相同的点
            if not np.allclose(p1_2d, p2_2d):
                lines.append(LineString([p1_2d, p2_2d]))

    return lines

# --- 以下函数保持不变，可以直接复用 ---

def merge_lines_into_polygons(lines: list):
    """
    尝试将切片得到的线段连接成闭合的多边形。如果无法形成多边形，
    则返回原始的线段列表。

    Args:
        lines (list): Shapely LineString 对象的列表。

    Returns:
        dict: 包含 'polygons' 和 'lines' 键的字典。
              - 'polygons' (list): 成功闭合的多边形列表。
              - 'lines' (list): 未能闭合的原始线段列表。
    """
    if not lines:
        return {'polygons': [], 'lines': []}

    from shapely.ops import linemerge, polygonize
    
    # 尝试合并线段
    merged_line = linemerge(lines)
    
    # 尝试从合并后的线串中生成多边形
    polygons = list(polygonize(merged_line))
    
    # 检查合并后的结果类型，以提取未闭合的线段
    remaining_lines = []
    
    if hasattr(merged_line, 'geoms'): # MultiLineString 或 GeometryCollection
        for geom in merged_line.geoms:
            if isinstance(geom, LineString) and not geom.is_closed:
                remaining_lines.append(geom)
    elif isinstance(merged_line, LineString) and not merged_line.is_closed:
        remaining_lines.append(merged_line)
    
    if not polygons:
        remaining_lines = lines

    return {'polygons': polygons, 'lines': remaining_lines}


def save_slice_result_as_svg(result_dict: dict, full_output_path: str, slice_height: float, 
                             global_min_x, global_max_x, global_min_y, global_max_y,
                             canvas_width, canvas_height, margin, scale,
                             view_width=800, view_height=800):
    """
    将切片结果（多边形和线段）保存为SVG文件，使用全局统一的比例尺。

    Args:
        result_dict (dict): merge_lines_into_polygons 的返回结果，包含 'polygons' 和 'lines'。
        full_output_path (str): 完整的输出SVG文件路径。
        slice_height (float): 当前切片的高度，用于信息提示。
        global_min_x, global_max_x, global_min_y, global_max_y: 整个模型在XY平面上的全局边界。
        canvas_width, canvas_height, margin: 画布参数。
        scale: 全局缩放比例。
        view_width (int): SVG画布宽度。
        view_height (int): SVG画布高度。
    """
    # 确保输出目录存在
    os.makedirs(os.path.dirname(full_output_path), exist_ok=True)

    polygons = result_dict['polygons']
    lines = result_dict['lines']

    if not polygons and not lines:
        print(f"在切片平面上未找到任何交线或轮廓，创建一个空白的SVG文件。")
        import svgwrite
        dwg = svgwrite.Drawing(full_output_path, size=(view_width, view_height), profile='tiny')
        dwg.save()
        return

    import svgwrite
    # --- 修改：使用局部坐标系的边界来计算变换 ---
    # 计算当前切片结果的边界
    all_coords = []
    for poly in polygons:
        if hasattr(poly.exterior, 'coords'):
            all_coords.extend(list(poly.exterior.coords))
    for line in lines:
        if len(line.coords) >= 2:
            all_coords.extend(list(line.coords))
    
    if not all_coords:
         print(f"当前切片无有效坐标，创建空白SVG。")
         dwg = svgwrite.Drawing(full_output_path, size=(view_width, view_height), profile='tiny')
         dwg.save()
         return

    coords_array = np.array(all_coords)
    local_min_x, local_min_y = coords_array.min(axis=0)
    local_max_x, local_max_y = coords_array.max(axis=0)

    # 计算画布可用空间
    usable_width = view_width - 2 * margin
    usable_height = view_height - 2 * margin

    # 计算局部内容的范围
    local_range_x = local_max_x - local_min_x
    local_range_y = local_max_y - local_min_y

    # 计算缩放比例，以适应画布（取较小的比例以确保内容完整放入）
    if local_range_x > 0:
        scale_x = usable_width / local_range_x
    else:
        scale_x = 1e6 # 避免除以零，给一个很大的值

    if local_range_y > 0:
        scale_y = usable_height / local_range_y
    else:
        scale_y = 1e6 # 避免除以零，给一个很大的值

    scale_local = min(scale_x, scale_y)

    # 确定最终的变换参数
    # 1. 缩放
    # 2. 平移到画布中心
    final_scale = scale_local
    center_offset_x = view_width / 2
    center_offset_y = view_height / 2

    # SVG的Y轴向下，需要翻转Y轴
    # 先平移使局部原点(局部最小值)到画布中心，再缩放，再翻转Y轴
    # 原始点 (x, y)
    # 1. 平移: (x - local_min_x, y - local_min_y)
    # 2. 缩放: (x - local_min_x) * scale, (y - local_min_y) * scale
    # 3. 翻转Y并居中: (x - local_min_x) * scale, -( (y - local_min_y) * scale ) + offset_y_center
    # 最终变换: scale*S, 0, 0, -scale*S, -local_min_x*scale*S + offset_x_center, local_max_y*scale*S + offset_y_center
    # 注意：matrix(a, b, c, d, e, f) 对应 SVG transform matrix(a, c, b, d, e, f)
    transform_string = f"matrix({final_scale},0,0,{-final_scale},{-local_min_x*final_scale + center_offset_x},{local_max_y*final_scale + center_offset_y})"

    # 创建SVG文档
    dwg = svgwrite.Drawing(full_output_path, size=(view_width, view_height), profile='tiny')
    
    # 绘制多边形
    for poly in polygons:
        if not poly.is_empty and hasattr(poly.exterior, 'coords'):
            # 外环
            path_data = f"M {' '.join([f'{x},{y}' for x, y in poly.exterior.coords])} Z"
            
            # 内环 (如果有的话，用于表示孔洞)
            for interior in poly.interiors:
                 hole_path = f" M {' '.join([f'{x},{y}' for x, y in interior.coords])} Z"
                 path_data += hole_path
            
            # 创建路径对象并应用局部变换
            path = dwg.path(
                d=path_data,
                fill='none',  # 透明填充
                stroke='black',     # 多边形轮廓用黑色
                stroke_width=0.5,
                stroke_opacity=0.7
            )
            path['transform'] = transform_string
            dwg.add(path)
    
    # 绘制未闭合的线段
    for line in lines:
        if not line.is_empty and len(line.coords) >= 2:
            path_data = f"M {' '.join([f'{x},{y}' for x, y in line.coords])}"
            
            # 创建路径对象并应用局部变换
            path = dwg.path(
                d=path_data,
                fill='none',
                stroke='black',    # 开放线段用黑色
                stroke_width=0.5,
                stroke_opacity=0.7
            )
            path['transform'] = transform_string
            dwg.add(path)

    dwg.save()
    print(f"SVG文件已保存至: {full_output_path}")
    prettify_svg(full_output_path) # 如果需要美化再调用


def calculate_face_properties(stl_mesh):
    """
    计算STL网格中每个三角形面的面积和法线。
    """
    face_normals = stl_mesh.normals # numpy-stl 已经提供了法线计算
    face_areas = stl_mesh.areas     # numpy-stl 也提供了面积计算
    
    # 确保法线是单位向量（尽管通常已经是）
    face_normals_unit = face_normals / np.linalg.norm(face_normals, axis=1, keepdims=True)
    
    return face_normals_unit, face_areas

def build_adjacency_list(stl_mesh):
    """
    构建面与面之间的邻接列表。使用边作为键来查找相邻面。
    """
    # 使用字典存储边 -> 面索引列表
    edge_to_faces = {}
    triangles = stl_mesh.vectors # shape: (num_triangles, 3, 3)
    
    for i, tri in enumerate(triangles):
        # 遍历三角形的三条边
        for j in range(3):
            # 获取边的两个顶点
            v1 = tuple(tri[j])
            v2 = tuple(tri[(j + 1) % 3])
            # 对顶点进行排序，确保边的方向无关性 (v1, v2) 和 (v2, v1) 是同一条边
            edge_key = tuple(sorted([v1, v2]))
            
            if edge_key not in edge_to_faces:
                edge_to_faces[edge_key] = []
            edge_to_faces[edge_key].append(i)
    
    # 构建邻接列表
    adjacency_list = [[] for _ in range(len(triangles))]
    for face_indices in edge_to_faces.values():
        if len(face_indices) == 2: # 只有当一条边被两个面共享时才是内部边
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

    area_index_heap = [(-float(area), i) for i, area in enumerate(face_areas)] # 转换为 float
    heapq.heapify(area_index_heap)

    processed_faces = set()
    all_found_regions = []
    region_counter = 0

    angle_threshold_rad = np.radians(angle_threshold_deg)
    cos_angle_threshold = np.cos(angle_threshold_rad)

    while area_index_heap:
        neg_area, seed_idx = heapq.heappop(area_index_heap)
        seed_area = -neg_area # 这里 neg_area 已经是 float 了

        if seed_idx in processed_faces:
            continue

        print(f"[连通域生长] 开始处理种子面 {seed_idx} (面积: {seed_area:.2f})") # seed_area 现在是 float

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
        total_area = float(sum(face_areas[idx] for idx in current_region_indices)) # 转换为 float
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

        print(f"  -> 区域 #{region_counter} 生长完成，包含 {face_count} 个面，总面积: {total_area:.2f}，法线: ({avg_normal[0]:.3f}, {avg_normal[1]:.3f}, {avg_normal[2]:.3f})") # total_area 现在是 float

        processed_faces.update(current_region_indices)
        region_counter += 1

    print(f"[连通域生长] 完成。总共找到 {len(all_found_regions)} 个连通区域。")
    return all_found_regions
def assign_colors_to_mesh(original_mesh, all_regions):
    """
    为原始网格分配顶点颜色，基于连通域。
    """
    print("[颜色分配] 开始为网格顶点分配颜色...")
    
    # 获取网格的顶点和三角形索引
    vertices = np.asarray(original_mesh.vertices)
    triangles = np.asarray(original_mesh.triangles) # shape: (num_triangles, 3)
    num_vertices = len(vertices)
    num_triangles = len(triangles)
    
    # 初始化顶点颜色数组 (num_vertices, 3)
    vertex_colors = np.zeros((num_vertices, 3))

    # 生成随机颜色
    def generate_random_color():
        return [random.random(), random.random(), random.random()]

    color_map = {} # 存储区域ID -> 颜色 的映射

    # 遍历每个连通域
    for region in all_regions:
        region_id = region['id']
        face_indices = region['face_indices']
        
        # 为当前区域生成一个随机颜色
        if region_id not in color_map:
            color_map[region_id] = generate_random_color()
        
        color = color_map[region_id]
        
        # 将该区域所有面的顶点颜色设为该颜色
        # 每个面包含3个顶点索引
        faces_vertex_indices = triangles[face_indices].flatten() # flatten to get all vertex indices for this region
        vertex_colors[faces_vertex_indices] = color

    # 将颜色赋给Open3D网格
    original_mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
    print("[颜色分配] 完成。")
def get_region_boundary_vertices_and_faces(stl_mesh, region_face_indices):
    """
    获取连通域的边界顶点和与边界顶点相连的相邻面索引。
    边界顶点是只属于当前连通域内部面的顶点。
    相邻面是至少有一个顶点在边界上的面，它们不属于当前连通域。
    
    Args:
        stl_mesh (stl.mesh.Mesh): 原始STL网格对象。
        region_face_indices (list): 当前连通域包含的面的索引列表。
    
    Returns:
        tuple: (boundary_vertex_set, adjacent_face_set)
               boundary_vertex_set: 属于当前连通域边界的一维顶点索引集合。
               adjacent_face_set: 与边界顶点相连的相邻面的索引集合。
    """
    # 获取当前连通域所有面的顶点索引
    all_region_vertices = set()
    for face_idx in region_face_indices:
        face_vertices = stl_mesh.get_face_as_array(face_idx).ravel() # (3, 3) -> (9,)
        all_region_vertices.update(face_vertices)

    # 构建一个面索引到其顶点索引集合的映射，方便查找
    face_to_vertices = {}
    for face_idx in region_face_indices:
        face_vertices = set(stl_mesh.get_face_as_array(face_idx).ravel())
        face_to_vertices[face_idx] = face_vertices

    # 找到边界顶点：一个顶点如果只被当前连通域内的面使用，则它是内部顶点。
    # 如果一个顶点被当前连通域外的面使用，则它是边界顶点。
    # 我们可以通过查找与当前连通域面共享顶点但不在连通域内的面来找到边界。
    # 先找出当前连通域面的所有顶点
    region_vertex_set = set(all_region_vertices)

    # 遍历当前连通域的面，检查其邻接面
    adjacency_list = build_adjacency_list(stl_mesh)
    boundary_vertex_set = set()
    adjacent_face_set = set()

    for face_idx in region_face_indices:
        # 检查当前面的所有邻接面
        for neighbor_idx in adjacency_list[face_idx]:
            # 如果邻接面不在当前连通域内，则当前面是边界面
            # 那么当前面和邻接面共享的边上的顶点就是边界顶点
            if neighbor_idx not in region_face_indices:
                adjacent_face_set.add(neighbor_idx)
                # 找到共享的顶点
                shared_edge_vertices = set(stl_mesh.get_face_as_array(face_idx).ravel()) & set(stl_mesh.get_face_as_array(neighbor_idx).ravel())
                boundary_vertex_set.update(shared_edge_vertices)
    
    # 另一种理解：边界顶点是当前连通域面的顶点，但它也属于某个非当前连通域的面
    # 我们可以通过全局遍历所有面来找到这些顶点
    # 但上面的方法通过邻接关系更快
    # 如果上面的方法找不到，可能是模型拓扑特殊（例如有悬边），可以用下面的全局方法补充
    # for face_idx, face_verts in enumerate(stl_mesh.vectors.reshape(-1, 3)):
    #     if face_idx not in region_face_indices:
    #         face_vertex_indices = set(stl_mesh.get_face_as_array(face_idx).ravel())
    #         shared_boundary = region_vertex_set & face_vertex_indices
    #         if shared_boundary:
    #             boundary_vertex_set.update(shared_boundary)
    #             adjacent_face_set.add(face_idx)

    return boundary_vertex_set, adjacent_face_set
def get_region_boundary_as_lines_3d(stl_mesh, region_face_indices, original_mesh_o3d):
    """
    获取连通域的边界线段 (3D)。
    
    Args:
        stl_mesh (stl.mesh.Mesh): 原始STL网格对象。
        region_face_indices (list): 连通域包含的面的索引列表。
        original_mesh_o3d (open3d.geometry.TriangleMesh): 用于获取3D顶点坐标的Open3D网格。
    
    Returns:
        list: 一个包含 LineString 对象的列表，代表连通域的3D边界。
    """
    print("  [边界提取] 开始提取连通域边界...")
    vertices = np.asarray(original_mesh_o3d.vertices)
    
    boundary_lines_3d = []
    for face_idx in region_face_indices:
        tri_indices = stl_mesh.get_face_as_array(face_idx).ravel().reshape(-1, 3)[0]
        v0 = vertices[tri_indices[0]]
        v1 = vertices[tri_indices[1]]
        v2 = vertices[tri_indices[2]]
        # 添加面的三条边作为 LineString
        boundary_lines_3d.append(LineString([v0, v1]))
        boundary_lines_3d.append(LineString([v1, v2]))
        boundary_lines_3d.append(LineString([v2, v0]))
    
    print(f"  [边界提取] 提取了 {len(boundary_lines_3d)} 条边界线段。")
    return boundary_lines_3d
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
    
    Args:
        stl_mesh (stl.mesh.Mesh): 原始STL网格对象。
        region_face_indices (list): 连通域包含的面的索引列表。
        original_mesh_o3d (open3d.geometry.TriangleMesh): 用于获取3D顶点坐标的Open3D网格。
    
    Returns:
        list: 一个包含 LineString 对象的列表，代表连通域的3D边界。
    """
    print("  [边界提取] 开始提取连通域边界...")
    vertices = np.asarray(original_mesh_o3d.vertices)
    
    boundary_lines_3d = []
    for face_idx in region_face_indices:
        tri_indices = stl_mesh.get_face_as_array(face_idx).ravel().reshape(-1, 3)[0]
        v0 = vertices[tri_indices[0]]
        v1 = vertices[tri_indices[1]]
        v2 = vertices[tri_indices[2]]
        # 添加面的三条边作为 LineString
        boundary_lines_3d.append(LineString([v0, v1]))
        boundary_lines_3d.append(LineString([v1, v2]))
        boundary_lines_3d.append(LineString([v2, v0]))
    
    print(f"  [边界提取] 提取了 {len(boundary_lines_3d)} 条边界线段。")
    return boundary_lines_3d
def slice_mesh_with_plane(original_mesh_o3d, plane_normal, plane_origin, faces_to_check=None):
    """
    对网格进行一次切片，返回与平面相交的线段 (3D)。
    
    Args:
        original_mesh_o3d (open3d.geometry.TriangleMesh): 要切片的网格。
        plane_normal (np.array): 切片平面法线 (单位向量)。
        plane_origin (np.array): 切片平面上一点。
        faces_to_check (set or list, optional): 要检查的面的索引集合。如果为 None，则检查所有面。
    
    Returns:
        list: 一个包含 LineString 对象的列表，代表切片产生的3D交线。
    """
    print(f"  [切片] 对 {len(faces_to_check) if faces_to_check is not None else '所有'} 个面进行切片...")
    vertices = np.asarray(original_mesh_o3d.vertices)
    triangles = np.asarray(original_mesh_o3d.triangles)
    
    if faces_to_check is None:
        faces_to_check = range(len(triangles))
    
    intersection_lines_3d = []
    
    for face_idx in faces_to_check:
        tri_indices = triangles[face_idx]
        v0 = vertices[tri_indices[0]]
        v1 = vertices[tri_indices[1]]
        v2 = vertices[tri_indices[2]]

        edges = [(v0, v1), (v1, v2), (v2, v0)]
        for edge_start, edge_end in edges:
            d1 = np.dot(edge_start - plane_origin, plane_normal)
            d2 = np.dot(edge_end - plane_origin, plane_normal)

            if d1 * d2 < 0: # 两点在平面两侧
                t = d1 / (d1 - d2)
                intersection_point = edge_start + t * (edge_end - edge_start)
                # 由于是单次交点，我们创建一个很短的线段或直接跳过，这里创建一个极短的线段
                # 更好的方式是将所有交点收集起来，然后连接
                # 但为了与现有流程一致，我们先收集交点
                pass # 暂时跳过，改用下面的收集方式
                # 或者，直接添加一个 LineString 片段
                # 如果 d1 和 d2 的符号不同，说明边穿过平面，交点就是 intersection_point
                # 我们需要将所有交点收集起来，然后根据距离连接成线段
                # 为了简化，我们在这里收集所有交点
                # 实际上，对于单个面，最多有两个边与平面相交，形成一个线段
                # 我们需要一个更复杂的结构来存储交点并连接它们
                # 简单起见，我们还是收集所有穿过平面的边的交点
                # 为了形成线段，我们需要将这些点配对
                # 我们将所有交点存储在一个列表中，稍后统一处理连接
                # 这里我们先存储交点，然后在函数外部统一连接
                # 改为收集交点
                intersection_lines_3d.append(intersection_point)
    
    # 重新组织逻辑以收集线段
    # 我们需要一个字典来存储每个交点，以及它所属的边
    # 然后基于边的连接性来重组线段
    # 这个过程比较复杂，我们简化一下：收集所有交点，然后使用一个简单的最近邻算法连接它们
    # 这里我们先返回点，然后在外面连接
    # 或者，我们重构上面的逻辑，直接寻找成对的交点
    # 遍历面，对每个面，检查三条边，看哪两条边与平面相交（一个面最多两条边与平面相交，形成一条交线段）
    
    all_intersections = []
    tolerance = 1e-6 # 浮点误差容限

    for face_idx in faces_to_check:
        tri_indices = triangles[face_idx]
        v0 = vertices[tri_indices[0]]
        v1 = vertices[tri_indices[1]]
        v2 = vertices[tri_indices[2]]
        
        face_vertices = [v0, v1, v2]
        face_edges = [
            (face_vertices[i], face_vertices[(i+1)%3], i) 
            for i in range(3)
        ]
        
        intersecting_edge_points = []
        
        for edge_start, edge_end, edge_idx in face_edges:
            d1 = np.dot(edge_start - plane_origin, plane_normal)
            d2 = np.dot(edge_end - plane_origin, plane_normal)

            if d1 * d2 < 0: # 边与平面相交
                t = d1 / (d1 - d2)
                intersection_point = edge_start + t * (edge_end - edge_start)
                intersecting_edge_points.append((intersection_point, edge_idx))
        
        # 一个三角形面最多与平面产生一条交线段，即两个交点
        if len(intersecting_edge_points) == 2:
            p1, e1_idx = intersecting_edge_points[0]
            p2, e2_idx = intersecting_edge_points[1]
            all_intersections.append((p1, p2))
    
    # 将交线段转换为 LineString
    final_lines_3d = [LineString([p1, p2]) for p1, p2 in all_intersections]
    
    print(f"  [切片] 找到 {len(final_lines_3d)} 条交线段。")
    return final_lines_3d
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
        resolution (float): 用于Shapely操作的分辨率/容差。
        save_svg (bool): 是否保存SVG文件。
    
    Returns:
        list: 一个包含每次切片结果的列表，每个元素是 (offset_distance, holes_found, hole_details)。
    """
    print(f"[多次切片与孔洞检测] 开始沿法线方向进行 {num_slices} 次切片...")

    region_face_indices = largest_inclined_region['face_indices']
    region_normal = largest_inclined_region['normal']

    # 获取连通域所有顶点，计算中心点作为基准
    all_region_vertex_indices = set()
    for face_idx in region_face_indices:
        face_vertices = stl_mesh.get_face_as_array(face_idx).ravel()
        all_region_vertex_indices.update(face_vertices)
    
    region_vertices_3d = np.asarray(original_mesh_o3d.vertices)[list(all_region_vertex_indices)]
    base_origin = np.mean(region_vertices_3d, axis=0)
    slice_results = []

    # 构建邻接面集合
    adjacency_list = build_adjacency_list(stl_mesh)
    faces_to_check = set(region_face_indices)
    for face_idx in region_face_indices:
        faces_to_check.update(adjacency_list[face_idx])
    faces_to_check = faces_to_check - set(region_face_indices)
    print(f"  [多次切片] 将检查连通域自身({len(region_face_indices)}个面) 和 {len(faces_to_check)} 个外部邻接面。")

    # 准备SVG输出目录
    stl_base_name = os.path.splitext(os.path.basename(STL_path))[0]
    svg_output_dir = os.path.join(r"D:\Code\svg", stl_base_name, "slope")
    
    # 确定偏移范围
    offsets = np.linspace(- (num_slices // 2) * step_size, (num_slices // 2) * step_size, num_slices)

    for offset in offsets:
        print(f"  [切片 #{list(offsets).index(offset)+1}/{num_slices}] 偏移量: {offset:.3f} mm")
        
        current_origin = base_origin + region_normal * offset
        
        # 1. 获取连通域边界
        boundary_lines_3d = get_region_boundary_as_lines_3d(stl_mesh, region_face_indices, original_mesh_o3d)
        
        # 2. 对邻接面进行切片
        slice_lines_3d = slice_mesh_with_plane(original_mesh_o3d, region_normal, current_origin, faces_to_check)
        
        # 3. 合并边界线和切片线
        all_lines_3d = boundary_lines_3d + slice_lines_3d
        
        # 4. 投影到2D (为了保存SVG，我们需要U, V)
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

        # 5. 检查孔洞
        holes_found, hole_details = check_holes_in_slice_result(all_lines_3d, region_normal, current_origin, resolution)
        
        # 6. 保存SVG
        if save_svg:
            save_slice_to_svg(
                projected_lines_2d, U, V, current_origin, offset, region_normal,
                svg_output_dir, stl_base_name
            )
        
        slice_results.append((offset, holes_found, hole_details))
        
        if holes_found:
            print(f"    -> 在偏移 {offset:.3f} mm 处检测到孔洞！")
        else:
            print(f"    -> 在偏移 {offset:.3f} mm 处未检测到孔洞。")

    print(f"[多次切片与孔洞检测] 完成。")
    return slice_results


def main():
    STL_path = r"D:\Code\Test_SAMPLE\中继器（底座上半）（47cm）.stl" # 请替换为您的STL文件路径

    original_mesh = None
    
    # 1. 加载原始STL模型 (兼容处理)
    if os.path.exists(STL_path):
        try:
            # 尝试用 Open3D 直接加载
            original_mesh = o3d.io.read_triangle_mesh(STL_path)
            print("成功使用 Open3D 直接加载 STL。")
            # 确保网格有三角形索引
            if not original_mesh.has_triangle_normals():
                original_mesh.compute_triangle_normals()
            
        except UnicodeDecodeError as e:
            print(f"Open3D 直接加载失败，原因: {e}")
            print("尝试使用 numpy-stl 作为备选方案...")
            try:
                # 如果失败，则使用 numpy-stl 加载
                stl_mesh = mesh.Mesh.from_file(STL_path)
                
                # 将 numpy-stl mesh 转换为 Open3D mesh
                vertices = o3d.utility.Vector3dVector(stl_mesh.vectors.reshape(-1, 3))
                # 注意：numpy-stl的vectors是 (N, 3, 3)，每个三角形的3个顶点
                # Open3D需要 (N*3, 3) 的顶点列表和 (N, 3) 的三角形索引列表
                num_triangles = stl_mesh.vectors.shape[0]
                faces_indices = np.arange(num_triangles * 3).reshape(-1, 3)
                triangles = o3d.utility.Vector3iVector(faces_indices)
                
                original_mesh = o3d.geometry.TriangleMesh(vertices, triangles)
                original_mesh.compute_triangle_normals() # 计算法线，这对于可视化很重要
                print("成功使用 numpy-stl 加载并转换为 Open3D mesh。")
            except Exception as e2:
                print(f"使用 numpy-stl 加载也失败: {e2}")
                original_mesh = None
    else:
        print(f"警告: 未找到 STL 文件: {STL_path}")
        return

    if original_mesh is not None:
        # 2. 对原始STL格式进行连通域生长分析
        stl_mesh_for_analysis = mesh.Mesh.from_file(STL_path) # 再次加载用于分析
        all_regions = region_growing_find_all_surfaces(stl_mesh_for_analysis, angle_threshold_deg=10.0)

        # 3. 输出分析结果
        print("\n--- 所有找到的连通区域 ---")
        for region in all_regions:
            print(f"区域 #{region['id']}: 面数={region['face_count']}, 总面积={region['total_area']:.2f}, 法线=({region['normal'][0]:.3f}, {region['normal'][1]:.3f}, {region['normal'][2]:.3f})")

        # 4. 为Open3D网格分配颜色
        assign_colors_to_mesh(original_mesh, all_regions)
         # 4. 寻找面积最大的斜面
        largest_inclined_region = find_largest_inclined_surface(all_regions, vertical_threshold_deg=10.0)
        
        if largest_inclined_region:
            # 5. 执行多次切片并检测孔洞
            slice_results = perform_multiple_slices_and_check_holes(
                stl_mesh_for_analysis, largest_inclined_region, original_mesh,
                num_slices=5, step_size=0.05 # 例如，进行5次切片，步长0.05mm
            )
            
            print(f"\n*** 多次切片最终结果汇总: ***")
            any_holes_found = False
            for offset, holes_found, details in slice_results:
                if holes_found:
                    any_holes_found = True
                    print(f"  - 在偏移 {offset:.3f} 处发现孔洞 ({len(details)} 个)!")
            
            if not any_holes_found:
                print("  - 在所有切片中均未发现孔洞。")
            
            print(f"\n*** 总体结论: {'检测到孔洞!' if any_holes_found else '未检测到孔洞。'} ***")
            
        else:
            print("\n*** 最终结果: 未找到符合条件的斜面，无法进行切片孔洞检测。 ***")
    #     # 5. 渲染彩色网格
    #     print("\n[渲染] 正在打开窗口显示彩色模型...")
    #     o3d.visualization.draw_geometries([original_mesh], window_name="Colored Connected Regions", width=800, height=600)
    #     print("[渲染] 窗口已关闭。")

    # else:
    #     print(f"错误：无法加载或加载的网格为空: {STL_path}")


if __name__ == "__main__":
    main()