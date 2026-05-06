import os
import time
import numpy as np
from stl import mesh
from shapely.geometry import Polygon, LineString
from shapely import intersection, union
import svgwrite
import xml.etree.ElementTree as ET

from prettyfy_svg import prettify_svg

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

def log_transformation_info(slice_axis, global_min_x, global_max_x, global_min_y, global_max_y, 
                           canvas_width, canvas_height, margin, global_scale, bbox_info,log_dir, stl_base_name):
    """
    将当前切片设置下的坐标转换关系记录到一个日志文件中。
    文件名包含STL基础名称。
    """
    os.makedirs(log_dir, exist_ok=True)
    
    log_file_path = os.path.join(log_dir, f"{stl_base_name}_transformation_log.txt")

    # 计算SVG画布上模型区域的边界（像素坐标）
    model_area_min_x_px = margin
    model_area_max_x_px = canvas_width + margin
    model_area_min_y_px = margin
    model_area_max_y_px = canvas_height + margin

    # 计算物理坐标系原点 (global_min_x, global_min_y) 对应的SVG像素坐标
    # SVG的Y轴向下，所以Y坐标需要特殊处理
    origin_svg_x = -global_min_x * global_scale + margin
    origin_svg_y = global_max_y * global_scale + margin

    # 追加模式写入日志
    with open(log_file_path, 'a', encoding='utf-8') as f:
        f.write(f"--- Transformation Log Entry (Axis: {slice_axis.upper()}) ---\n")
        f.write(f"STL Base Name: {stl_base_name}\n")
        f.write(f"Slice Axis: {slice_axis.upper()}\n")
        f.write(f"Projection Plane (for scaling): Min({global_min_x:.4f}, {global_min_y:.4f}), Max({global_max_x:.4f}, {global_max_y:.4f})\n")
        f.write(f"Global Physical Dimensions (on projection plane): Width={global_max_x - global_min_x:.4f} mm, Height={global_max_y - global_min_y:.4f} mm\n")
        f.write(f"Canvas Size: {canvas_width + 2 * margin} px (with {margin}px margin)\n")
        f.write(f"Model Area on Canvas: X[{model_area_min_x_px}, {model_area_max_x_px}], Y[{model_area_min_y_px}, {model_area_max_y_px}] px\n")
        f.write(f"Global Scale Factor: {global_scale:.6f} px/mm\n")
        f.write(f"Physical Origin (Min X, Min Y) -> SVG Pixel Coord: ({global_min_x:.4f}, {global_min_y:.4f}) mm -> ({origin_svg_x:.2f}, {origin_svg_y:.2f}) px\n")
        # 记录BBox信息也很有用
        f.write(f"Full 3D Bounding Box: Min({bbox_info['min_x']:.4f}, {bbox_info['min_y']:.4f}, {bbox_info['min_z']:.4f}) mm, "
                f"Max({bbox_info['max_x']:.4f}, {bbox_info['max_y']:.4f}, {bbox_info['max_z']:.4f}) mm\n")
        f.write(f"Slice Range ({slice_axis.upper()}): {bbox_info['min_h']:.4f} mm -> {bbox_info['max_h']:.4f} mm\n")
        f.write("-" * 20 + "\n") # 分隔符
        f.write("\n") # 空行，便于阅读

def overlay_svgs(svg_contents, output_path='output.svg', size=(800, 800)):
    """
    将多个SVG内容叠加成一个新的SVG文件
    
    :param svg_contents: 包含多个SVG字符串的列表
    :param output_path: 输出SVG文件路径
    :param size: 输出SVG的尺寸（宽度，高度）
    """
    # 创建根<svg>元素
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(size[0]), height=str(size[1]),
                      viewBox="0 0 {} {}".format(size[0], size[1]))
    
    for content in svg_contents:
        # 解析每个SVG内容
        svg_tree = ET.ElementTree(ET.fromstring(content))
        svg_root = svg_tree.getroot()
        
        # 提取并复制子元素
        for child in svg_root:
            root.append(child)

    # 创建新的SVG文件树
    new_svg_tree = ET.ElementTree(root)
    
    # 写入文件
    new_svg_tree.write(output_path, encoding='utf-8', xml_declaration=True)

def calculate_bounding_box_generic(stl_mesh, axis='z'):
    """
    计算STL网格模型在指定轴向上的边界框。

    Args:
        stl_mesh (numpy-stl.mesh.Mesh): 输入的STL网格对象。
        axis (str): 切片轴 ('x', 'y', 'z')。

    Returns:
        tuple: (length_mm, width_mm, height_mm, bbox_info_dict)
               - length_mm: X轴方向的长度 (mm)
               - width_mm: Y轴方向的宽度 (mm) 
               - height_mm: 指定切片轴向的高度 (mm)
               - bbox_info_dict: 包含详细边界信息的字典 {min_x, max_x, min_y, max_y, min_z, max_z}
    """
    vertices = stl_mesh.vectors.reshape(-1, 3)
    
    min_x, min_y, min_z = vertices.min(axis=0)
    max_x, max_y, max_z = vertices.max(axis=0)

    # 根据切片轴动态确定长、宽、高
    if axis.lower() == 'x':
        length = max_y - min_y
        width = max_z - min_z
        height = max_x - min_x
        min_h = min_x
        max_h = max_x
    elif axis.lower() == 'y':
        length = max_x - min_x
        width = max_z - min_z
        height = max_y - min_y
        min_h = min_y
        max_h = max_y
    else: # default to 'z'
        length = max_x - min_x
        width = max_y - min_y
        height = max_z - min_z
        min_h = min_z
        max_h = max_z

    bbox_info = {
        'min_x': min_x,
        'max_x': max_x,
        'min_y': min_y,
        'max_y': max_y,
        'min_z': min_z,
        'max_z': max_z,
        'min_h': min_h, # 切片轴的最小值
        'max_h': max_h  # 切片轴的最大值
    }

    return length, width, height, bbox_info


def load_and_transform_stl(stl_file_path: str, dx_mm: float = 0, dy_mm: float = 0, dz_mm: float = 0):
    """
    加载STL文件并将其顶点按毫米单位沿坐标轴移动。

    Args:
        stl_file_path (str): 输入STL文件的路径。
        dx_mm (float): 沿X轴移动的距离（毫米）。
        dy_mm (float): 沿Y轴移动的距离（毫米）。
        dz_mm (float): 沿Z轴移动的距离（毫米）。

    Returns:
        numpy-stl.mesh.Mesh: 移动后的网格对象。
    """
    print(f"正在加载 {stl_file_path} ...")
    your_mesh = mesh.Mesh.from_file(stl_file_path)

    # 将偏移量添加到所有顶点上
    your_mesh.x += dx_mm
    your_mesh.y += dy_mm
    your_mesh.z += dz_mm
    
    print(f"模型已沿 ({dx_mm}, {dy_mm}, {dz_mm}) mm 移动。")
    return your_mesh


def slice_mesh_generic(vectors, height_val: float, axis='z'):
    """
    在指定的轴向上对网格进行切片，获取交线。
    
    **原始逐三角形版本**（精度正确）+ 预提取 vectors 优化。
    
    Args:
        vectors (np.ndarray): 预先提取的三角形顶点数组，shape (N, 3, 3)。
        height_val (float): 切片的轴向高度。
        axis (str): 切片轴 ('x', 'y', 'z')。

    Returns:
        list of shapely.geometry.LineString: 表示切片交线的LineString列表。
    """
    axis_idx_map = {'x': 0, 'y': 1, 'z': 2}
    axis_idx = axis_idx_map.get(axis.lower(), 2)
    
    h = height_val
    lines = []

    # 逐三角形遍历（每层 ~32k 迭代 × 3 轴 × ~60 层 ≈ 576 万次，纯 Python 约 0.5-2s）
    for i in range(len(vectors)):
        p1, p2, p3 = vectors[i]
        
        # 三角形在切片轴上的坐标
        a1, a2, a3 = p1[axis_idx], p2[axis_idx], p3[axis_idx]
        
        # 完全在一侧则跳过（注意：顶点恰好在平面上不跳过）
        if a1 > h and a2 > h and a3 > h:
            continue
        if a1 < h and a2 < h and a3 < h:
            continue
        
        # 三条边
        edges = [(p1, p2), (p2, p3), (p3, p1)]
        pts = []
        
        for v1, v2 in edges:
            va = v1[axis_idx]
            vb = v2[axis_idx]
            
            # 检查边是否跨越平面（含端点恰好在平面上的情况）
            if (va >= h and vb <= h) or (va <= h and vb >= h):
                if va == vb:
                    continue
                t = (h - va) / (vb - va)
                t = max(0.0, min(1.0, t))
                
                # 计算另外两轴的交点
                other = [i for i in range(3) if i != axis_idx]
                x = v1[other[0]] + t * (v2[other[0]] - v1[other[0]])
                y = v1[other[1]] + t * (v2[other[1]] - v1[other[1]])
                pts.append((x, y))
        
        if len(pts) >= 2:
            # 去重（取前两个不同的点）
            p_a = pts[0]
            p_b = None
            for p in pts[1:]:
                if abs(p[0] - p_a[0]) > 1e-8 or abs(p[1] - p_a[1]) > 1e-8:
                    p_b = p
                    break
            if p_b is not None:
                lines.append(LineString([p_a, p_b]))
    
    return lines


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
        dwg = svgwrite.Drawing(full_output_path, size=(view_width, view_height), profile='tiny')
        dwg.save()
        return

    # 自适应线宽：保证视觉上 ~2.5 像素宽
    adaptive_stroke_width = max(0.05, min(2.0, 2.5 / scale))

    # 使用全局边界和全局缩放比例
    # SVG的Y轴向下，需要翻转Y轴，然后平移
    transform_string = f"matrix({scale},0,0,{-scale},{-global_min_x*scale+margin},{global_max_y*scale+margin})"
    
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
            
            # 创建路径对象并应用全局变换
            path = dwg.path(
                d=path_data,
                fill='none',  # 透明填充
                stroke='black',     # 多边形轮廓用黑色
                stroke_width=adaptive_stroke_width,
                stroke_opacity=0.7
            )
            path['transform'] = transform_string
            dwg.add(path)
    
    # 绘制未闭合的线段
    for line in lines:
        if not line.is_empty and len(line.coords) >= 2:
            path_data = f"M {' '.join([f'{x},{y}' for x, y in line.coords])}"
            
            # 创建路径对象并应用全局变换
            path = dwg.path(
                d=path_data,
                fill='none',
                stroke='black',    # 开放线段用黑色
                stroke_width=adaptive_stroke_width,
                stroke_opacity=0.7
            )
            path['transform'] = transform_string
            dwg.add(path)

    dwg.save()
    print(f"SVG文件已保存至: {full_output_path}")
    prettify_svg(full_output_path)

def process_single_axis(stl_file, target_dir, axis, move_x, move_y, move_z, slice_step_mm, margin, view_width, view_height):
    """
    处理单个轴向的切片逻辑
    参数增加了 target_dir (即以 stl 文件名命名的根目录)
    """
    # --- 设置画布参数 ---
    canvas_width = view_width - 2 * margin
    canvas_height = view_height - 2 * margin

    # 1. 加载并移动STL模型
    my_mesh = load_and_transform_stl(stl_file, move_x, move_y, move_z)

    # 2. 计算边界框
    length, width, height, bbox_info = calculate_bounding_box_generic(my_mesh, axis=axis)
    
    # --- 计算全局缩放比例 ---
    if axis.lower() == 'x':
        global_min_x = bbox_info['min_y']
        global_max_x = bbox_info['max_y']
        global_min_y = bbox_info['min_z']
        global_max_y = bbox_info['max_z']
    elif axis.lower() == 'y':
        global_min_x = bbox_info['min_x']
        global_max_x = bbox_info['max_x']
        global_min_y = bbox_info['min_z']
        global_max_y = bbox_info['max_z']
    else: # z
        global_min_x = bbox_info['min_x']
        global_max_x = bbox_info['max_x']
        global_min_y = bbox_info['min_y']
        global_max_y = bbox_info['max_y']

    global_model_width = global_max_x - global_min_x
    global_model_height = global_max_y - global_min_y

    scale_x = canvas_width / global_model_width if global_model_width > 0 else 1
    scale_y = canvas_height / global_model_height if global_model_height > 0 else 1
    global_scale = min(scale_x, scale_y)

    # --- ⭐ 核心改动 1: 构建输出路径 ---
    # output_dir 变为: target_dir/Axis-label (例如: ./spiral_tube/X-axis)
    output_dir = os.path.join(target_dir, f"{axis.upper()}-axis")
    os.makedirs(output_dir, exist_ok=True)

    # --- ⭐ 核心改动 2: 记录日志 ---
    # 获取文件名（不含扩展名）
    stl_base_name = os.path.splitext(os.path.basename(stl_file))[0]
    # log_file_path 变为: target_dir/filename_log.txt (例如: ./spiral_tube/spiral_tube_log.txt)
    log_file_path = os.path.join(target_dir, f"{stl_base_name}_transformation_log.txt")
    
    # 使用 'w' 模式（写入）而不是 'a'（追加），或者在 main 中统一处理
    # 这里改为追加模式，方便记录所有轴的信息
    with open(log_file_path, 'a', encoding='utf-8') as f:
        f.write(f"--- [Axis: {axis.upper()}] ---\n")
        f.write(f"Scale: {global_scale:.6f}\n")
        f.write(f"Slice Range: {bbox_info['min_h']:.2f} -> {bbox_info['max_h']:.2f}\n\n")

    # --- 切片循环 ---
    start_h = bbox_info['min_h']
    end_h = bbox_info['max_h']
    current_height = start_h
    slice_count = 0

    # ⚡ 一次性提取 vectors
    vecs = my_mesh.vectors
    
    while current_height <= end_h:
        slice_lines = slice_mesh_generic(vecs, current_height, axis=axis)
        slice_result = merge_lines_into_polygons(slice_lines)

        # 构建文件名: filename_axis_height.svg
        svg_filename = f"{stl_base_name}_{axis}_{current_height:.2f}mm.svg"
        full_output_path = os.path.join(output_dir, svg_filename)

        save_slice_result_as_svg(
            slice_result, full_output_path, current_height,
            global_min_x, global_max_x, global_min_y, global_max_y,
            canvas_width, canvas_height, margin, global_scale,
            view_width, view_height
        )
        
        current_height += slice_step_mm
        slice_count += 1

    print(f"✅ {axis.upper()} 轴处理完成，生成 {slice_count} 张切片。")
    log_transformation_info(axis, global_min_x, global_max_x, global_min_y, global_max_y,
                            canvas_width, canvas_height, margin, global_scale, bbox_info,log_dir=target_dir,       # ⭐ 传入根目录
        stl_base_name=stl_base_name )

def main():
    global input_stl_file
    # 你的文件路径
    input_stl_file = r"D:\Code\Test_SAMPLE\哨戒塔白.stl"
    
    move_x, move_y, move_z = 0.0, 0.0, 0.0
    slice_step_mm = 1.0
    
    # --- ⭐ 核心改动 3: 自动生成文件夹名 ---
    # 1. 获取文件名（不含路径）
    stl_filename_with_ext = os.path.basename(input_stl_file) 
    # 2. 去掉 .stl 后缀
    stl_base_name = os.path.splitext(stl_filename_with_ext)[0] 
    # 3. 定义目标根目录（例如：当前目录下的 stl_base_name 文件夹）
    target_root_dir = os.path.join("D:\Code\svg", stl_base_name) # 也可以写绝对路径，如 r"D:\Output\" + stl_base_name
    
    # 创建根目录
    os.makedirs(target_root_dir, exist_ok=True)
    
    # 画布参数
    margin = 10
    view_width = 800
    view_height = 800

    if not os.path.exists(input_stl_file):
        print(f"错误: 找不到文件 {input_stl_file}")
        return

    print(f"🚀 开始全自动切片")
    print(f"📁 输出根目录: {target_root_dir}")

    # --- ⭐ 核心改动 4: 自动循环所有轴 ---
    # 无需手动修改，自动处理 X, Y, Z
    for axis in ['x', 'y', 'z']: 
        process_single_axis(
            input_stl_file, 
            target_root_dir, # 传入生成的根文件夹
            axis, 
            move_x, move_y, move_z, 
            slice_step_mm, 
            margin, 
            view_width, 
            view_height
        )

    print("🎉 全部任务完成！")


def auto_generate_triple_axis_slices(mesh_obj, base_filename=None, slice_step_mm=1.0, canvas_params=None):
    """
    自动为网格对象生成3个轴（X、Y、Z）的切片，并将SVG内容保留在变量中
    
    Args:
        mesh_obj: numpy-stl.mesh.Mesh 对象
        base_filename: 基础文件名（如果为None则自动生成）
        slice_step_mm: 切片步长（毫米）
        canvas_params: 画布参数，如果为None则自动计算
    
    Returns:
        dict: 包含3个轴的切片数据
    """
    if base_filename is None:
        timestamp = int(time.time())
        base_filename = f"mesh_{timestamp}"
    
    # 计算边界框信息（只需要一次）
    _, _, _, bbox_info = calculate_bounding_box_generic(mesh_obj, axis='z')
    
    # ⚡ 一次性提取 vectors，消除每层切片重复访问 your_mesh.vectors 的拷贝开销
    vectors = mesh_obj.vectors  # (N, 3, 3) - 视图，不是副本
    
    # ⭐ 预计算 3 个轴的 canvas_params（避免每层重复计算）
    precomputed_canvas = {}
    for axis in ['x', 'y', 'z']:
        cp, gs = calculate_canvas_params_for_axis(mesh_obj, axis)
        precomputed_canvas[axis] = cp
    
    # 初始化结果字典
    result = {
        'x': {'slices': []},
        'y': {'slices': []},
        'z': {'slices': []},
        'base_filename': base_filename,
        'bbox_info': bbox_info,
        'canvas_params': precomputed_canvas,
    }
    
    # 为每个轴生成切片
    for axis in ['x', 'y', 'z']:
        # 根据轴确定范围
        if axis == 'x':
            min_h, max_h = bbox_info['min_x'], bbox_info['max_x']
        elif axis == 'y':
            min_h, max_h = bbox_info['min_y'], bbox_info['max_y']
        else:  # z
            min_h, max_h = bbox_info['min_z'], bbox_info['max_z']
        
        canvas_params_for_axis = precomputed_canvas[axis]
        
        # 生成该轴的所有切片
        current_height = min_h
        slice_count = 0
        
        while current_height <= max_h:
            # 执行单次切片（传入预计算的 canvas_params + 预提取的 vectors）
            single_slice_result = slice_single_axis_at_height(
                mesh_obj, 
                vectors=vectors,
                axis=axis, 
                slice_height=current_height,
                base_filename=base_filename,
                axis_index=slice_count,
                canvas_params={'axis': canvas_params_for_axis}
            )
            
            # 添加到结果中
            result[axis]['slices'].append(single_slice_result)
            
            current_height += slice_step_mm
            slice_count += 1
    
    print(f"✅ 3轴切片完成！X轴: {len(result['x']['slices'])} 片, Y轴: {len(result['y']['slices'])} 片, Z轴: {len(result['z']['slices'])} 片")
    return result

def slice_single_axis_at_height(mesh_obj, axis, slice_height, base_filename, axis_index, canvas_params=None, vectors=None):
    """
    对单个轴在指定高度进行一次切片
    
    Args:
        mesh_obj: 网格对象
        axis: 轴 ('x', 'y', 'z')
        slice_height: 切片高度
        base_filename: 基础文件名
        axis_index: 轴内切片序号
        canvas_params: 画布参数
        vectors: 预提取的三角形顶点数组（如 None 则从 mesh_obj.vectors 提取）
    
    Returns:
        dict: 单个切片的数据
    """
    # 执行切片（使用预提取的 vectors 避免 per-slice 拷贝）
    if vectors is None:
        vectors = mesh_obj.vectors
    slice_lines = slice_mesh_generic(vectors, slice_height, axis=axis)
    result_dict = merge_lines_into_polygons(slice_lines)
    
    # 计算或使用提供的画布参数
    if canvas_params is None:
        canvas_params_calc, global_scale = calculate_canvas_params_for_axis(mesh_obj, axis)
    else:
        # canvas_params 格式: { 'axis': {...}, ... }
        canvas_params_calc = canvas_params.get('axis', canvas_params)
        global_scale = canvas_params_calc.get('global_scale', 1.0)
    
    # 生成SVG内容
    svg_content = generate_svg_content_from_result(
        result_dict,
        canvas_params_calc['global_min_x'], 
        canvas_params_calc['global_max_x'], 
        canvas_params_calc['global_min_y'], 
        canvas_params_calc['global_max_y'],
        canvas_params_calc['canvas_width'], 
        canvas_params_calc['canvas_height'], 
        canvas_params_calc['margin'], 
        global_scale
    )
    
    # 生成文件名
    filename = f"{base_filename}_{axis}_{slice_height:.2f}mm.svg"
    
    return {
        'height': slice_height,
        'svg_content': svg_content,
        'filename': filename,
        'result_dict': result_dict,
        'canvas_params': canvas_params_calc,
        'global_scale': global_scale
    }

def calculate_canvas_params_for_axis(mesh_obj, axis):
    """
    为指定轴计算画布参数
    """
    _, _, _, bbox_info = calculate_bounding_box_generic(mesh_obj, axis=axis)
    
    if axis.lower() == 'x':
        global_min_x = bbox_info['min_y']
        global_max_x = bbox_info['max_y']
        global_min_y = bbox_info['min_z']
        global_max_y = bbox_info['max_z']
    elif axis.lower() == 'y':
        global_min_x = bbox_info['min_x']
        global_max_x = bbox_info['max_x']
        global_min_y = bbox_info['min_z']
        global_max_y = bbox_info['max_z']
    else:  # z
        global_min_x = bbox_info['min_x']
        global_max_x = bbox_info['max_x']
        global_min_y = bbox_info['min_y']
        global_max_y = bbox_info['max_y']

    canvas_width = 780  # 800 - 2*10 (假设margin=10)
    canvas_height = 780
    margin = 10
    
    global_model_width = global_max_x - global_min_x
    global_model_height = global_max_y - global_min_y

    scale_x = canvas_width / global_model_width if global_model_width > 0 else 1
    scale_y = canvas_height / global_model_height if global_model_height > 0 else 1
    global_scale = min(scale_x, scale_y)
    
    canvas_params = {
        'global_min_x': global_min_x,
        'global_max_x': global_max_x,
        'global_min_y': global_min_y,
        'global_max_y': global_max_y,
        'canvas_width': canvas_width,
        'canvas_height': canvas_height,
        'margin': margin,
        'global_scale': global_scale
    }
    
    return canvas_params, global_scale

def generate_svg_content_from_result(result_dict: dict,
                                   global_min_x, global_max_x, global_min_y, global_max_y,
                                   canvas_width, canvas_height, margin, scale,
                                   view_width=800, view_height=800):
    """
    从切片结果生成SVG内容字符串（不写入文件）
    
    stroke_width 根据 scale 反比调整，确保视觉线宽一致。
    目标视觉线宽 ~2.5 像素 (参考：scale≈4.81 时 stroke_width=0.5 → 2.4px)
    """
    polygons = result_dict['polygons']
    lines = result_dict['lines']

    if not polygons and not lines:
        print(f"未找到任何交线或轮廓，创建一个空白的SVG内容。")
        dwg = svgwrite.Drawing(size=(view_width, view_height), profile='tiny')
        return dwg.tostring()

    # 固定线宽（画布大小固定，无需自适应）
    STROKE_WIDTH = 0.5

    # 使用全局边界和全局缩放比例
    # SVG的Y轴向下，需要翻转Y轴，然后平移
    transform_string = f"matrix({scale},0,0,{-scale},{-global_min_x*scale+margin},{global_max_y*scale+margin})"
    
    # 创建SVG文档
    dwg = svgwrite.Drawing(size=(view_width, view_height), profile='tiny')
    
    # 绘制多边形
    for poly in polygons:
        if not poly.is_empty and hasattr(poly.exterior, 'coords'):
            # 外环
            path_data = f"M {' '.join([f'{x},{y}' for x, y in poly.exterior.coords])} Z"
            
            # 内环 (如果有的话，用于表示孔洞)
            for interior in poly.interiors:
                 hole_path = f" M {' '.join([f'{x},{y}' for x, y in interior.coords])} Z"
                 path_data += hole_path
            
            # 创建路径对象并应用全局变换
            path = dwg.path(
                d=path_data,
                fill='none',  # 透明填充
                stroke='black',     # 多边形轮廓用黑色
                stroke_width=STROKE_WIDTH,
                stroke_opacity=0.7
            )
            path['transform'] = transform_string
            dwg.add(path)
    
    # 绘制未闭合的线段
    for line in lines:
        if not line.is_empty and len(line.coords) >= 2:
            path_data = f"M {' '.join([f'{x},{y}' for x, y in line.coords])}"
            
            # 创建路径对象并应用全局变换
            path = dwg.path(
                d=path_data,
                fill='none',
                stroke='black',    # 开放线段用黑色
                stroke_width=STROKE_WIDTH,
                stroke_opacity=0.7
            )
            path['transform'] = transform_string
            dwg.add(path)

    return dwg.tostring()

def save_svg_content_to_file(svg_content, file_path):
    """
    将SVG内容字符串保存到文件
    """
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(svg_content)
    print(f"SVG文件已保存至: {file_path}")
    prettify_svg(file_path)

def save_all_triple_axis_slices(triple_axis_result, output_dir="./output"):
    """
    保存所有3轴的切片到指定目录
    """
    import os
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    for axis in ['x', 'y', 'z']:
        # 为每个轴创建子目录
        axis_dir = os.path.join(output_dir, f"{axis.upper()}-axis")
        os.makedirs(axis_dir, exist_ok=True)
        
        # 保存该轴的所有切片
        for slice_data in triple_axis_result[axis]['slices']:
            file_path = os.path.join(axis_dir, slice_data['filename'])
            save_svg_content_to_file(slice_data['svg_content'], file_path)

def main_auto_slice():
    """
    自动化切片主函数
    """
    # 您的文件路径
    input_stl_file = r"D:\Code\Test_SAMPLE\Body.stl"
    
    move_x, move_y, move_z = 0.0, 0.0, 0.0
    slice_step_mm = 0.5
    
    if not os.path.exists(input_stl_file):
        print(f"错误: 找不到文件 {input_stl_file}")
        return

    # 加载并移动STL模型
    my_mesh = load_and_transform_stl(input_stl_file, move_x, move_y, move_z)
    
    # 获取文件名（不含扩展名）
    stl_base_name = os.path.splitext(os.path.basename(input_stl_file))[0]
    
    # 生成3轴切片数据（保留在变量中）
    triple_result = auto_generate_triple_axis_slices(
        my_mesh,
        base_filename=stl_base_name,
        slice_step_mm=slice_step_mm
    )
    
    # 可选择性地保存到文件
    output_dir = os.path.join("D:\Code\svg", stl_base_name)
    save_all_triple_axis_slices(triple_result, output_dir)
    
    print("🎉 全部任务完成！")
    return triple_result
if __name__ == "__main__":
#    main_auto_slice()
    main()
