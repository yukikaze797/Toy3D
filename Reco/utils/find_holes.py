from typing import Any, Dict, List

import numpy as np
import xml.etree.ElementTree as ET
from svgpathtools import parse_path
import os
import re
import math
import glob
import open3d as o3d
from stl import mesh
import json

# --- 尝试导入自定义模块 ---
try:
    from loops_from_layer import extract_slice_info_from_filename, extract_loop_shapes_and_positions
    CUSTOM_MODULE_AVAILABLE = True
    print("成功加载自定义模块 find_loops_from_one_layer")
except ImportError as e:
    print(f"警告: 无法加载自定义模块 {e}，将使用模拟数据逻辑。请确保文件存在。")
    CUSTOM_MODULE_AVAILABLE = False

def get_loops(svg_folder, folder_name_hint):
    svg_files = glob.glob(os.path.join(svg_folder, "*.svg"))
    if not svg_files:
        print(f"在文件夹 '{svg_folder}' 中未找到任何SVG文件。")
        return []
    
    all_loops_info = []

    # --- 根据文件夹名称自动推断切片轴 ---
    slice_axis = 'z' # 默认值
    folder_lower = folder_name_hint.lower()
    if 'x-axis' in folder_lower or 'x' == folder_lower:
        slice_axis = 'x'
    elif 'y-axis' in folder_lower or 'y' == folder_lower:
        slice_axis = 'y'
    # print(f"自动推断文件夹 '{os.path.basename(folder_name_hint)}' 的切片轴为: {slice_axis.upper()}")

    for svg_file in svg_files:
        # print(f"  正在处理文件: {svg_file}")
        try:
            if CUSTOM_MODULE_AVAILABLE:
                try:
                    slice_axis_from_file, slice_coord = extract_slice_info_from_filename(svg_file)
                except Exception as e:
                    slice_coord = 0.0 

                loops_from_single_file = extract_loop_shapes_and_positions(svg_file, tolerance=0.001)
                
                for loop_info in loops_from_single_file:
                    loop_info['source_file'] = os.path.basename(svg_file)
                    loop_info['slice_axis'] = slice_axis 
                    loop_info['slice_coord'] = slice_coord

                    base_pos = loop_info['position']
                    if len(base_pos) == 2:
                        x, y = base_pos
                        if slice_axis.lower() == 'x':
                            position = (slice_coord, x, y)
                        elif slice_axis.lower() == 'y':
                            position = (x, slice_coord, y)
                        else: # 'z'
                            position = (x, y, slice_coord)
                        loop_info['position'] = position
                    all_loops_info.append(loop_info)
            else:
                # 模拟逻辑
                base_name = os.path.basename(svg_file)
                match = re.search(r'(\d+\.?\d*)', base_name)
                slice_coord = float(match.group(1)) if match else 0.0

                tree = ET.parse(svg_file)
                root = tree.getroot()
                ns = {'svg': 'http://www.w3.org/2000/svg'}
                path_elems = root.findall('.//svg:path', ns)
                
                for path_elem in path_elems:
                    d = path_elem.get('d', '')
                    if d:
                        try:
                            path_obj = parse_path(d)
                            xmin, xmax, ymin, ymax = path_obj.bbox()
                            pos_x, pos_y = (xmin+xmax)/2, (ymin+ymax)/2
                        except:
                            pos_x, pos_y = 0, 0

                        if slice_axis.lower() == 'x':
                            position = (slice_coord, pos_x, pos_y)
                        elif slice_axis.lower() == 'y':
                            position = (pos_x, slice_coord, pos_y)
                        else: # z
                            position = (pos_x, pos_y, slice_coord)

                        loop_info = {
                            'source_file': base_name,
                            'slice_axis': slice_axis,
                            'slice_coord': slice_coord,
                            'position': position,
                            'shape': d,
                            'reference_area': abs(path_obj.area()) if hasattr(path_obj, 'area') else 0
                        }
                        all_loops_info.append(loop_info)

        except Exception as e:
            pass # 忽略单个文件错误
    
    return all_loops_info

def infer_holes_from_loops_advanced(all_my_loops, xy_tolerance=0.1, area_tolerance=0.1):
    holes = []
    for loop in all_my_loops:
        loop_pos = loop['position']
        if len(loop_pos) == 3:
            loop_x, loop_y, loop_z = loop_pos
        else:
            loop_x, loop_y, loop_z = loop_pos[0], loop_pos[1], 0
            
        loop_shape_d = loop['shape']
        slice_axis = loop.get('slice_axis', 'z').lower()
        path_obj = parse_path(loop_shape_d)
        try:
            
            if  callable(path_obj.area):
                loop_area = abs(path_obj.area())
            else:
                loop_area = abs(path_obj.area)
                
        except:
            loop_area = 0

        matched_hole = None
        for hole in holes:
            # --- 核心修复：动态定义“平面坐标” ---

            if hole.get('slice_axis', 'z') != slice_axis:
                continue
            if slice_axis == 'x':
                # X轴孔：平面是 YZ。Loop 的 Y 和 Z 代表截面位置。
                current_plane = (loop_y, loop_z)
                hole_plane = (hole['bbox_center_2d'][0], hole['bbox_center_2d'][1])
                # hole_plane = (hole['center_y'], hole['center_z'])
            elif slice_axis == 'y':
                # Y轴孔：平面是 XZ。Loop 的 X 和 Z 代表截面位置。
                current_plane = (loop_x, loop_z)
                hole_plane = (hole['bbox_center_2d'][0], hole['bbox_center_2d'][1])
                # hole_plane = (hole['center_x'], hole['center_z'])
            else: # 'z'
                # Z轴孔：平面是 XY。Loop 的 X 和 Y 代表截面位置。
                current_plane = (loop_x, loop_y)
                hole_plane = (hole['bbox_center_2d'][0], hole['bbox_center_2d'][1])
                # hole_plane = (hole['center_x'], hole['center_y'])

            # 计算平面距离
            dist_xy = math.sqrt(sum((a - b) ** 2 for a, b in zip(current_plane, hole_plane)))
            
            area_diff = abs(loop_area - hole['reference_area'])
            
            if dist_xy <= xy_tolerance and area_diff <= area_tolerance:
                matched_hole = hole
                break

        if matched_hole:
            if slice_axis == 'x':
                matched_hole['depth_min'] = min(matched_hole['depth_min'], loop_x)
                matched_hole['depth_max'] = max(matched_hole['depth_max'], loop_x)
            elif slice_axis == 'y':
                matched_hole['depth_min'] = min(matched_hole['depth_min'], loop_y)
                matched_hole['depth_max'] = max(matched_hole['depth_max'], loop_y)
            else: # 'z'
                matched_hole['depth_min'] = min(matched_hole['depth_min'], loop_z)
                matched_hole['depth_max'] = max(matched_hole['depth_max'], loop_z)
        else:
            # if slice_axis == 'x':
            #     new_hole = {
            #         'center_x': loop_y,
            #         'center_y': loop_z,
            #         'center_z': loop_x,
            #         'reference_area': loop_area,
            #         'depth_min': loop_x,
            #         'depth_max': loop_x,
            #         'reference_shape': loop_shape_d,
            #         'slice_axis': slice_axis
            #     }
            # elif slice_axis == 'y':
            #     new_hole = {
            #         'center_x': loop_x,
            #         'center_y': loop_z,
            #         'center_z': loop_y,
            #         'reference_area': loop_area,
            #         'depth_min': loop_y,
            #         'depth_max': loop_y,
            #         'reference_shape': loop_shape_d,
            #         'slice_axis': slice_axis
            #     }
            # else: # 'z'
            #     new_hole = {
            #         'center_x': loop_x,
            #         'center_y': loop_y,
            #         'center_z': loop_z,
            #         'reference_area': loop_area,
            #         'depth_min': loop_z,
            #         'depth_max': loop_z,
            #         'reference_shape': loop_shape_d,
            #         'slice_axis': slice_axis
            #     }
            xmin, xmax, ymin, ymax = path_obj.bbox()
            bbox_center_2d = [(xmin + xmax) / 2, (ymin + ymax) / 2]
            if slice_axis == 'x':
                new_hole = {
                    # 'center_x': loop_y, ... # 不再存储具体的 x/y/z，存储 bbox_center_2d
                    'slice_axis': slice_axis,
                    'bbox_center_2d': bbox_center_2d, # 用于匹配的中心点
                    'reference_area': loop_area,
                    'depth_min': loop_x,
                    'depth_max': loop_x,
                    'reference_shape': loop_shape_d,
                    'slice_axis': slice_axis,
                    # --- 新增：存储原始 BBox (像素) ---
                    'raw_bbox': (xmin, xmax, ymin, ymax)
                }
            elif slice_axis == 'y':
                new_hole = {
                    'slice_axis': slice_axis,
                    'bbox_center_2d': bbox_center_2d,
                    'reference_area': loop_area,
                    'depth_min': loop_y,
                    'depth_max': loop_y,
                    'reference_shape': loop_shape_d,
                    'slice_axis': slice_axis,
                    'raw_bbox': (xmin, xmax, ymin, ymax)
                }
            else: # 'z'
                new_hole = {
                    'slice_axis': slice_axis,
                    'bbox_center_2d': bbox_center_2d,
                    'reference_area': loop_area,
                    'depth_min': loop_z,
                    'depth_max': loop_z,
                    'reference_shape': loop_shape_d,
                    'slice_axis': slice_axis,
                    'raw_bbox': (xmin, xmax, ymin, ymax)
                }
            holes.append(new_hole)
    return holes

def calculate_bounding_boxes_for_holes_with_physical_scale(holes, svg_folder_path):
    svg_files = glob.glob(os.path.join(svg_folder_path, "*.svg"))
    if not svg_files:
        raise FileNotFoundError(f"在 '{svg_folder_path}' 中找不到SVG文件。")
    first_svg_file = svg_files[0]
    
    def get_scale_from_svg(svg_file_path):
        tree = ET.parse(svg_file_path)
        root = tree.getroot()
        ns = {'svg': 'http://www.w3.org/2000/svg'}
        path_elem = root.find('.//svg:path', ns)
        if path_elem is None:
            raise ValueError("SVG文件中未找到<path>元素")
        transform_attr = path_elem.get('transform')
        if not transform_attr:
            raise ValueError("第一个<path>元素没有transform属性")
        matrix_match = re.match(r'matrix\(([-\d.,\s]+)\)', transform_attr)
        if matrix_match:
            values = [float(x.strip()) for x in matrix_match.group(1).split(',')]
            a, _, _, d, _, _ = values
            scale_factor = abs(a)
            return scale_factor
        else:
            raise ValueError(f"无法解析transform属性: {transform_attr}")
    
    try:
        pixels_per_mm = get_scale_from_svg(first_svg_file)
        mm_per_pixel = 1.0 / pixels_per_mm
    except Exception as e:
        mm_per_pixel = 1.0

    bounding_boxes = []
    for hole in holes:
        try:
            path_obj = parse_path(hole['reference_shape'])
            xmin, xmax, ymin, ymax = path_obj.bbox()
            
            # 转换为毫米
            # xmin_mm, xmax_mm = xmin * mm_per_pixel, xmax * mm_per_pixel
            # ymin_mm, ymax_mm = ymin * mm_per_pixel, ymax * mm_per_pixel
            xmin_mm, xmax_mm = xmin, xmax 
            ymin_mm, ymax_mm = ymin, ymax 

            slice_axis = hole['slice_axis'].lower()
            if slice_axis == 'x':
                physical_xmin = hole['depth_min']
                physical_xmax = hole['depth_max']
                physical_ymin = xmin_mm
                physical_ymax = xmax_mm
                physical_zmin = ymin_mm
                physical_zmax = ymax_mm
            elif slice_axis == 'y':
                physical_xmin = xmin_mm
                physical_xmax = xmax_mm
                physical_ymin = hole['depth_min']
                physical_ymax = hole['depth_max']
                physical_zmin = ymin_mm
                physical_zmax = ymax_mm
            else: # 'z'
                physical_xmin = xmin_mm
                physical_xmax = xmax_mm
                physical_ymin = ymin_mm
                physical_ymax = ymax_mm
                physical_zmin = hole['depth_min']
                physical_zmax = hole['depth_max']

            bbox_3d = {
                'min_point_mm': [physical_xmin, physical_ymin, physical_zmin],
                'max_point_mm': [physical_xmax, physical_ymax, physical_zmax],
                'center_mm': [
                    (physical_xmin + physical_xmax) / 2, 
                    (physical_ymin + physical_ymax) / 2, 
                    (physical_zmin + physical_zmax) / 2
                ],
                'dimensions_mm': [
                    physical_xmax - physical_xmin, 
                    physical_ymax - physical_ymin, 
                    physical_zmax - physical_zmin
                ],
                'source_hole_info': hole
            }
            bounding_boxes.append(bbox_3d)
        except Exception as e:
            pass
            
    return bounding_boxes

def create_open3d_bbox(bbox_3d, color=[1, 0, 0]):
    min_pt = bbox_3d['min_point_mm']
    max_pt = bbox_3d['max_point_mm']
    points = [
        [min_pt[0], min_pt[1], min_pt[2]],
        [max_pt[0], min_pt[1], min_pt[2]],
        [max_pt[0], max_pt[1], min_pt[2]],
        [min_pt[0], max_pt[1], min_pt[2]],
        [min_pt[0], min_pt[1], max_pt[2]],
        [max_pt[0], min_pt[1], max_pt[2]],
        [max_pt[0], max_pt[1], max_pt[2]],
        [min_pt[0], max_pt[1], max_pt[2]],
    ]
    lines = [[0,1], [1,2], [2,3], [3,0], [4,5], [5,6], [6,7], [7,4], [0,4], [1,5], [2,6], [3,7]]
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(points),
        lines=o3d.utility.Vector2iVector(lines),
    )
    line_set.paint_uniform_color(color)
    return line_set

def run_hole_analysis(project_name, base_dir=r"D:\Code"):
    print(f"\n{'='*50}")
    print(f"开始处理项目: {project_name}")
    print(f"{'='*50}")

    # --- 1. 路径配置 ---
    stl_filename = f"{project_name}.stl"
    stl_path = os.path.join(base_dir, "Test_SAMPLE", stl_filename)
    svg_project_dir = os.path.join(base_dir, "svg", project_name)
    report_path = os.path.join(svg_project_dir, "report.txt")

    if not os.path.exists(svg_project_dir):
        print(f"错误: 未找到SVG项目目录: {svg_project_dir}")
        return

    print(f"扫描目录: {svg_project_dir}")
    
    # --- 2. 初始化报告文件 ---
    report_file = None
    try:
        report_file = open(report_path, 'a', encoding='utf-8')
        report_file.write(f"=== 孔洞检测报告 ===\n")
        report_file.write(f"项目: {project_name}\n")
        report_file.write(f"====================\n\n")
    except Exception as e:
        print(f"错误: 无法创建报告文件 {report_path}. 错误: {e}")

    # --- 3. 扫描与处理 ---
    search_patterns = ["*X-axis*", "*Y-axis*", "*Z-axis*"]
    all_bboxes = []
    color_map = {'x': [1, 0, 0], 'y': [0, 1, 0], 'z': [0, 0, 1]}

    for pattern in search_patterns:
        search_path = os.path.join(svg_project_dir, pattern)
        matching_dirs = glob.glob(search_path)
        
        for dir_path in matching_dirs:
            if os.path.isdir(dir_path):
                axis_name = os.path.basename(dir_path)
                print(f"\n--- 发现文件夹: {axis_name} ---")
                
                # 获取 Loops
                loops = get_loops(dir_path, axis_name)
                if not loops: continue
                
                # 推断 Holes
                holes = infer_holes_from_loops_advanced(loops)
                
                # 深度过滤
                holes = [h for h in holes if (h['depth_max'] - h['depth_min']) >= 0.5]
                
                if not holes:
                    print(f"  (跳过) 该轴向未找到有效孔洞。")
                    continue

                print(f"  推断出 {len(holes)} 个有效孔特征。")
                
                # 计算物理边界框
                bboxes = calculate_bounding_boxes_for_holes_with_physical_scale(holes, dir_path)
                
                # 打印并写入报告
                msg = f"  --- 孔洞详细信息 ---"
                print(msg)
                if report_file: report_file.write(msg + "\n")
                
                for i, bbox in enumerate(bboxes):
                    center = bbox['center_mm']
                    dims = bbox['dimensions_mm']
                    axis = holes[i]['slice_axis'].upper()
                    hole_depth = 0
                    if axis == 'X': hole_depth = dims[0]
                    elif axis == 'Y': hole_depth = dims[1]
                    elif axis == 'Z': hole_depth = dims[2]
                    
                    info_str = f"  [{i+1}] {axis}轴孔 | 中心: ({center[0]:.1f}, {center[1]:.1f}, {center[2]:.1f}) | 截面: {dims[0]:.1f}x{dims[1]:.1f} | 深度: {hole_depth:.1f} mm"
                    print(info_str)
                    if report_file: report_file.write(info_str + "\n")

                # 颜色映射
                axis_key = axis_name.lower()
                color_key = 'z'
                if 'x' in axis_key: color_key = 'x'
                elif 'y' in axis_key: color_key = 'y'
                
                all_bboxes.extend([{'bbox': bb, 'color': color_map[color_key]} for bb in bboxes])

    # --- 4. 结束报告 ---
    print(f"\n--- 处理汇总 ---")
    print(f"总共处理并合并了 {len(all_bboxes)} 个边界框。")
    if report_file:
        report_file.write(f"\n总共处理并合并了 {len(all_bboxes)} 个边界框。\n")
        report_file.close()
        print(f"报告已保存至: {report_path}")

    # --- 5. 可视化 ---
    print("\n正在加载STL模型并创建可视化场景...")
    
    original_mesh = None
    if os.path.exists(stl_path):
        try:
            original_mesh = o3d.io.read_triangle_mesh(stl_path)
            print("成功使用 Open3D 直接加载 STL。")
        except UnicodeDecodeError:
            print("Open3D 直接加载失败，尝试使用 numpy-stl...")
            stl_mesh = mesh.Mesh.from_file(stl_path)
            vertices = o3d.utility.Vector3dVector(stl_mesh.vectors.reshape(-1, 3))
            faces_indices = np.arange(len(stl_mesh.vectors) * 3).reshape(-1, 3)
            original_mesh = o3d.geometry.TriangleMesh(vertices, faces_indices)
            print("成功使用 numpy-stl 加载。")
    else:
        print(f"警告: 未找到 STL 文件: {stl_path}")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"Analysis: {project_name}")
    
    render_opt = vis.get_render_option()
    render_opt.background_color = np.array([0.1, 0.1, 0.15])
    render_opt.line_width = 8
    
    if original_mesh is not None:
        original_mesh.compute_vertex_normals()
        model_lines = o3d.geometry.LineSet.create_from_triangle_mesh(original_mesh)
        model_lines.paint_uniform_color([0.5, 0.5, 0.5])
        vis.add_geometry(model_lines)
    
    for item in all_bboxes:
        vis.add_geometry(create_open3d_bbox(item['bbox'], color=item['color']))
        
    vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=30, origin=[0, 0, 0]))
    
    vis.run()
    vis.destroy_window()
    print("可视化窗口已关闭。")

    # --- 1. 配置路径 ---

def truncate_svg_path_precision(path_d_str, decimal_places=2):
    """
    将 SVG Path 的 d 属性字符串中的所有浮点数截断到指定的小数位。
    
    Args:
        path_d_str (str): 原始的 path d 属性，例如 "M10.123456,20.654321 L30.987654,40.111111"
        decimal_places (int): 保留的小数位数，默认 3 位。
    
    Returns:
        str: 处理后的字符串，例如 "M10.123,20.654 L30.987,40.111"
    """
    if not path_d_str or path_d_str == 'N/A':
        return path_d_str
    print(f"🔍 正在处理路径: {path_d_str[:50]}...") 
    # --- 核心修改：更通用的正则 ---
    # 这个正则会匹配：数字 + 小数点 + 后面的所有数字
    # 比如：1.920055... 会被匹配到
    clean_str = path_d_str.replace(',', ' ')
    clean_str = re.sub(r'\s+', ' ', clean_str).strip()
    
    # 2. 按空格拆分
    parts = clean_str.split(' ')
    
    result_parts = []
    
    for part in parts:
        # 尝试把每一段转换成浮点数
        try:
            val = float(part)
            # 如果是数字，就截断
            # 格式化为字符串，例如 1.234
            formatted_val = f"{val:.{decimal_places}f}"
            result_parts.append(formatted_val)
        except ValueError:
            # 如果不是数字（比如 'M', 'L', 'Z'），就原样保留
            result_parts.append(part)
            
    # 3. 重新用空格拼起来
    # 注意：这会把 "M1,2" 变成 "M 1 2"，但在 SVG 中这是完全合法的
    return ' '.join(result_parts)
# --- 自动化主程序 ---

def main():
    # target_project = "中继器（底座上半）（47cm）"
    # run_hole_analysis(target_project)
    # --- 1. 配置路径 ---
    BASE_CODE_DIR = r"D:\Code"
    
    # --- 2. STL 路径 ---
    STL_filename = "Body.stl"
    STL_path = os.path.join(BASE_CODE_DIR, "Test_SAMPLE", STL_filename)
    
    # --- 3. SVG 路径 ---
    PROJECT_NAME = "Body"
    SVG_PROJECT_DIR = os.path.join(BASE_CODE_DIR, "svg", PROJECT_NAME)
    
    REPORT_PATH = os.path.join(SVG_PROJECT_DIR, "report.txt")

    if not os.path.exists(SVG_PROJECT_DIR):
        print(f"错误: 未找到SVG项目目录: {SVG_PROJECT_DIR}")
        exit()

    print(f"开始自动化扫描项目目录: {SVG_PROJECT_DIR}")

    try:
        report_file = open(REPORT_PATH, 'a', encoding='utf-8')
        report_file.write(f"=== 孔洞检测报告 ===\n")
        report_file.write(f"项目: {PROJECT_NAME}\n")
        report_file.write(f"====================\n\n")
    except Exception as e:
        print(f"错误: 无法创建报告文件 {REPORT_PATH}. 错误: {e}")
        report_file = None
    
    # --- 4. 自动发现并处理所有轴向文件夹 ---
    SEARCH_PATTERNS = ["*X-axis*", "*Y-axis*", "*Z-axis*"]
    all_bboxes = []
    color_map = {'x': [1, 0, 0], 'y': [0, 1, 0], 'z': [0, 0, 1]} # X=红, Y=绿, Z=蓝
   
    json_data = []
    for pattern in SEARCH_PATTERNS:
        search_path = os.path.join(SVG_PROJECT_DIR, pattern)
        matching_dirs = glob.glob(search_path)
        
        for dir_path in matching_dirs:
            if os.path.isdir(dir_path):
                axis_name = os.path.basename(dir_path)
                print(f"\n--- 发现文件夹: {axis_name} ---")
                
                # 获取 Loops
                loops = get_loops(dir_path, axis_name)
                if not loops:
                    continue
                    
                # 推断 Holes
                holes = infer_holes_from_loops_advanced(loops)
                
                # --- 关键修改 1: 深度过滤 ---
                # 过滤掉深度小于 0.5mm 的孔（去除噪点和极薄层）
                holes = [h for h in holes if (h['depth_max'] - h['depth_min']) >= 0.2]
                
                if not holes:
                    print(f"  (跳过) 该轴向未找到有效孔洞。")
                    continue

                print(f"  推断出 {len(holes)} 个有效孔特征（已过滤）。")
                
                # 计算物理边界框
                bboxes = calculate_bounding_boxes_for_holes_with_physical_scale(holes, dir_path)
                
                

                # --- 关键修改 2: 打印孔信息 ---
                msg = f"  --- 孔洞详细信息 ---"
                print(msg)
                if report_file: report_file.write(msg + "\n")

                print(f"🔍 调试：holes 列表长度: {len(holes)}, bboxes 列表长度: {len(bboxes)}")

                for i, bbox in enumerate(bboxes):
                    center = bbox['center_mm']
                    dims = bbox['dimensions_mm']
                    axis = holes[i]['slice_axis'].upper()
                    hole_depth = 0
                    raw_shape = holes[i].get('reference_shape', 'N/A')
                    raw_shape = truncate_svg_path_precision(raw_shape, decimal_places=2)
                    if not isinstance(raw_shape, str):

                        print(f"⚠️ 警告：reference_shape 不是字符串，而是: {type(raw_shape)}")
                    
                    if axis == 'X': hole_depth = dims[0]
                    elif axis == 'Y': hole_depth = dims[1]
                    elif axis == 'Z': hole_depth = dims[2]
                    # info_str = f"  [{i+1}] {axis}轴孔 | 中心: ({center[0]:.1f}, {center[1]:.1f}, {center[2]:.1f}) | 截面: {dims[0]:.1f}x{dims[1]:.1f} | 深度: {hole_depth:.1f} mm"
                    detailed_info = (f"\n--- 孔特征 {i+1} 详细数据 ---\n"
                         f"轴向: {axis} | "
                         f"中心点: {center} | "
                         f"深度: {hole_depth:.1f}mm\n"
                         f"原始SVG路径数据 (D属性):\n"
                         f"{raw_shape}\n"  # 这里写入完整的路径数据
                         f"------------------------------\n")
        
                    # print(info_str)
                    if report_file: report_file.write(detailed_info + "\n")
                    json_data.append({
                        "temp_id": i+1, 
                        "source_folder": axis_name, # 记录来源
                        "axis": holes[i]['slice_axis'].upper(),
                        "center_mm": bbox['center_mm'],
                        "dimensions_mm": bbox['dimensions_mm'],
                        "depth_mm": bbox['dimensions_mm'][{'x':0, 'y':1, 'z':2}[holes[i]['slice_axis']]],
                        "svg_path_d": raw_shape,
                        "raw_bbox_pixels": holes[i].get('raw_bbox', [])
                    })

                
                # 获取该文件夹对应的轴向颜色
                axis_key = axis_name.lower()
                color_key = 'z' # 默认
                if 'x' in axis_key: color_key = 'x'
                elif 'y' in axis_key: color_key = 'y'
                
                # 添加到总列表
                all_bboxes.extend([{'bbox': bb, 'color': color_map[color_key]} for bb in bboxes])

    output_json_path = os.path.join(SVG_PROJECT_DIR, "holes_data.json")
    final_json_data = []

    for idx, item in enumerate(json_data):
        item['id'] = idx + 1 # 重新分配全局唯一 ID
        del item['temp_id']  # 删除临时 ID
        final_json_data.append(item)

    try:
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(final_json_data, f, indent=2, ensure_ascii=False)
        print(f"\n✅ 所有数据已合并并保存至: {output_json_path} (共 {len(final_json_data)} 个孔)")
    except Exception as e:
        print(f"❌ 保存JSON失败: {e}")


    print(f"\n--- 处理汇总 ---")
    print(f"总共处理并合并了 {len(all_bboxes)} 个边界框。")
    if report_file:
        report_file.close()
        print(f"📝 报告文件已保存并关闭: {REPORT_PATH}")

    # --- 5. 可视化 (包含兼容处理) ---
    print("\n正在加载STL模型并创建可视化场景...")
    
    original_mesh = None
    
    # 1. 加载原始STL模型 (兼容处理)
    if os.path.exists(STL_path):
        try:
            # 尝试用 Open3D 直接加载
            original_mesh = o3d.io.read_triangle_mesh(STL_path)
            print("成功使用 Open3D 直接加载 STL。")
        except UnicodeDecodeError as e:
            print(f"Open3D 直接加载失败，原因: {e}")
            print("尝试使用 numpy-stl 作为备选方案...")
            # 如果失败，则使用 numpy-stl 加载
            stl_mesh = mesh.Mesh.from_file(STL_path)
            
            # 将 numpy-stl mesh 转换为 Open3D mesh
            vertices = o3d.utility.Vector3dVector(stl_mesh.vectors.reshape(-1, 3))
            num_triangles = stl_mesh.vectors.shape[0]
            faces_indices = np.arange(num_triangles * 3).reshape(-1, 3)
            triangles = o3d.utility.Vector3iVector(faces_indices)
            
            original_mesh = o3d.geometry.TriangleMesh(vertices, triangles)
            print("成功使用 numpy-stl 加载并转换为 Open3D mesh。")
    else:
        print(f"警告: 未找到 STL 文件: {STL_path}")

    # 2. 为所有孔创建边界框网格
    bbox_geometries = []
    for item in all_bboxes:
        bbox_line_set = create_open3d_bbox(item['bbox'], color=item['color'])
        bbox_geometries.append(bbox_line_set)

    # 3. 创建可视化窗口并添加所有几何体
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="STL with Hole Bounding Boxes")

    render_opt = vis.get_render_option()
    render_opt.background_color = np.array([0.1, 0.1, 0.15]) # 深色背景
    render_opt.line_width = 8  # 加粗孔洞线框，使其在透明模型下更明显
    
    # 添加原始网格 (如果加载成功)
    if original_mesh is not None:
        original_mesh.compute_vertex_normals()
        # original_mesh.paint_uniform_color([0.7, 0.7, 0.7])
        model_lines = o3d.geometry.LineSet.create_from_triangle_mesh(original_mesh)
        model_lines.paint_uniform_color([0.5, 0.5, 0.5]) # 模型线框设为灰色
        vis.add_geometry(model_lines)
        # vis.add_geometry(original_mesh)
        # render_opt.mesh_show_back_face = True 
    
    # 添加所有边界框
    for geom in bbox_geometries:
        vis.add_geometry(geom)

    # 设置背景颜色 (浅灰色)
    vis.get_render_option().background_color = np.array([0.9, 0.9, 0.9])

    mesh_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=30, origin=[0, 0, 0])
    vis.add_geometry(mesh_frame)
    
    print("\n可视化窗口已打开。您可以旋转、缩放和平移来查看模型。")
    print("关闭窗口以结束程序。")
    
    # 4. 运行可视化
    vis.run()
    vis.destroy_window()
    print("可视化窗口已关闭。")


# --- 读取内存中的变量数据进行分析 ---
def analyze_holes_from_slice_data(triple_axis_result, project_name="analysis", 
                                  xy_tolerance=0.1, area_tolerance=0.1, min_depth_mm=0.5):
    """
    从3轴切片数据中分析孔洞（与文件分析版本完全一致）
    
    Args:
        triple_axis_result: auto_generate_triple_axis_slices 的返回结果
        project_name: 项目名称
        xy_tolerance: 平面坐标的容差
        area_tolerance: 面积容差
        min_depth_mm: 最小深度阈值，用于过滤噪声
    
    Returns:
        dict: 包含孔洞分析结果的字典
    """
    # 提取所有切片的loop信息（与文件分析版本一致的逻辑）
    all_loops_info = extract_loops_from_slice_data_fixed(triple_axis_result)
    
    # 推断孔洞（使用与文件分析版本完全相同的函数）
    holes = infer_holes_from_loops_advanced(all_loops_info, xy_tolerance, area_tolerance)
    
    # 过滤深度
    holes = [h for h in holes if (h['depth_max'] - h['depth_min']) >= min_depth_mm]
    
    # 计算边界框（使用修正后的函数）
    bounding_boxes = calculate_bounding_boxes_for_holes_with_physical_scale_virtual_fixed(holes)
    
    # 生成JSON数据
    json_data = generate_json_data_from_analysis_fixed(holes, bounding_boxes)
    
    return {
        'all_loops': all_loops_info,
        'holes': holes,
        'bounding_boxes': bounding_boxes,
        'json_data': json_data,
        'summary': {
            'total_holes': len(holes),
            'x_axis_holes': len([h for h in holes if h.get('slice_axis', '').lower() == 'x']),
            'y_axis_holes': len([h for h in holes if h.get('slice_axis', '').lower() == 'y']),
            'z_axis_holes': len([h for h in holes if h.get('slice_axis', '').lower() == 'z']),
            'project_name': project_name
        }
    }

def extract_loops_from_slice_data_fixed(triple_axis_result):
    """
    从3轴切片数据中提取loop信息（修正版）
    
    Args:
        triple_axis_result: auto_generate_triple_axis_slices 的返回结果
    
    Returns:
        list: 包含所有loop信息的列表
    """
    all_loops_info = []
    
    # 直接遍历triple_axis_result中的轴向
    for axis_key in triple_axis_result.keys():
        if axis_key not in ['x', 'y', 'z']:
            continue
            
        slice_axis = axis_key.lower()  # x, y, z
        axis_slices = triple_axis_result[axis_key]['slices']
        
        for slice_data in axis_slices:
            svg_content = slice_data['svg_content']
            slice_coord = slice_data['height']
            source_filename = slice_data['filename']
            
            # 解析SVG内容 - 使用与文件分析版本一致的逻辑
            try:
                # 创建临时SVG文件用于解析
                import tempfile
                with tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=False) as temp_file:
                    temp_file.write(svg_content)
                    temp_svg_path = temp_file.name
                
                # 使用与文件分析版本相同的解析逻辑
                tree = ET.parse(temp_svg_path)
                root = tree.getroot()
                ns = {'svg': 'http://www.w3.org/2000/svg'}
                path_elems = root.findall('.//svg:path', ns)
                
                for path_elem in path_elems:
                    d = path_elem.get('d', '')
                    if d:
                        try:
                            path_obj = parse_path(d)
                            xmin, xmax, ymin, ymax = path_obj.bbox()
                            pos_x, pos_y = (xmin + xmax) / 2, (ymin + ymax) / 2
                        except:
                            pos_x, pos_y = 0, 0

                        # 根据轴向构建3D位置 - 与文件分析版本完全一致
                        if slice_axis == 'x':
                            position = (slice_coord, pos_x, pos_y)
                        elif slice_axis == 'y':
                            position = (pos_x, slice_coord, pos_y)
                        else:  # 'z'
                            position = (pos_x, pos_y, slice_coord)

                        loop_info = {
                            'source_file': source_filename,
                            'slice_axis': slice_axis,
                            'slice_coord': float(slice_coord),
                            'position': tuple(float(p) for p in position),
                            'shape': d,
                            'reference_area': abs(path_obj.area()) if hasattr(path_obj, 'area') else 0
                        }
                        all_loops_info.append(loop_info)
                        
                        # 添加bbox_center_2d字段，与文件分析版本保持一致
                        loop_info['bbox_center_2d'] = [float(pos_x), float(pos_y)]
                        
                # 清理临时文件
                os.unlink(temp_svg_path)
                
            except Exception as e:
                print(f"解析SVG内容时出错: {e}")
                continue
    
    return all_loops_info

def infer_holes_from_loops_advanced_from_data_improved(all_my_loops, xy_tolerance=0.1, area_tolerance=0.1):
    """
    改进版的孔洞推断函数，与文件分析版本保持一致
    """
    holes = []
    for loop in all_my_loops:
        loop_pos = loop['position']
        if len(loop_pos) == 3:
            loop_x, loop_y, loop_z = loop_pos
        else:
            loop_x, loop_y, loop_z = loop_pos[0], loop_pos[1], 0
            
        loop_shape_d = loop['shape']
        slice_axis = loop.get('slice_axis', 'z').lower()
        path_obj = parse_path(loop_shape_d)
        
        try:
            if callable(path_obj.area):
                loop_area = abs(path_obj.area())
            else:
                loop_area = abs(path_obj.area)
        except:
            loop_area = 0

        matched_hole = None
        for hole in holes:
            # 核心匹配逻辑：检查轴向是否一致
            if hole.get('slice_axis', 'z').lower() != slice_axis:
                continue
            
            # 动态定义平面坐标
            if slice_axis == 'x':
                # X轴孔：平面是 YZ。Loop 的 Y 和 Z 代表截面位置。
                current_plane = (float(loop_y), float(loop_z))
                hole_plane = (float(hole['bbox_center_2d'][0]), float(hole['bbox_center_2d'][1]))
            elif slice_axis == 'y':
                # Y轴孔：平面是 XZ。Loop 的 X 和 Z 代表截面位置。
                current_plane = (float(loop_x), float(loop_z))
                hole_plane = (float(hole['bbox_center_2d'][0]), float(hole['bbox_center_2d'][1]))
            else:  # 'z'
                # Z轴孔：平面是 XY。Loop 的 X 和 Y 代表截面位置。
                current_plane = (float(loop_x), float(loop_y))
                hole_plane = (float(hole['bbox_center_2d'][0]), float(hole['bbox_center_2d'][1]))

            # 计算平面距离
            dist_xy = math.sqrt(sum((a - b) ** 2 for a, b in zip(current_plane, hole_plane)))
            
            area_diff = abs(float(loop_area) - float(hole['reference_area']))
            
            if dist_xy <= xy_tolerance and area_diff <= area_tolerance:
                matched_hole = hole
                break

        if matched_hole:
            # 更新深度范围
            if slice_axis == 'x':
                matched_hole['depth_min'] = min(float(matched_hole['depth_min']), float(loop_x))
                matched_hole['depth_max'] = max(float(matched_hole['depth_max']), float(loop_x))
            elif slice_axis == 'y':
                matched_hole['depth_min'] = min(float(matched_hole['depth_min']), float(loop_y))
                matched_hole['depth_max'] = max(float(matched_hole['depth_max']), float(loop_y))
            else:  # 'z'
                matched_hole['depth_min'] = min(float(matched_hole['depth_min']), float(loop_z))
                matched_hole['depth_max'] = max(float(matched_hole['depth_max']), float(loop_z))
        else:
            # 创建新孔
            xmin, xmax, ymin, ymax = path_obj.bbox()
            bbox_center_2d = [float((xmin + xmax) / 2), float((ymin + ymax) / 2)]
            
            new_hole = {
                'slice_axis': slice_axis,
                'bbox_center_2d': bbox_center_2d,
                'reference_area': float(loop_area),
                'depth_min': float(loop_x) if slice_axis == 'x' else float(loop_y) if slice_axis == 'y' else float(loop_z),
                'depth_max': float(loop_x) if slice_axis == 'x' else float(loop_y) if slice_axis == 'y' else float(loop_z),
                'reference_shape': loop_shape_d,
                'raw_bbox': (float(xmin), float(xmax), float(ymin), float(ymax))
            }
            holes.append(new_hole)
    
    return holes

def calculate_bounding_boxes_for_holes_with_physical_scale_virtual_fixed(holes):
    """
    修正版的虚拟物理尺度边界框计算函数
    """
    # 由于我们没有真实的SVG文件，我们使用默认的1:1比例
    mm_per_pixel = 1.0  # 默认1:1比例
    
    bounding_boxes = []
    for hole in holes:
        try:
            path_obj = parse_path(hole['reference_shape'])
            xmin, xmax, ymin, ymax = path_obj.bbox()
            
            # 应用物理尺度转换
            xmin_mm, xmax_mm = xmin * mm_per_pixel, xmax * mm_per_pixel
            ymin_mm, ymax_mm = ymin * mm_per_pixel, ymax * mm_per_pixel

            slice_axis = hole['slice_axis'].lower()
            if slice_axis == 'x':
                physical_xmin = hole['depth_min']
                physical_xmax = hole['depth_max']
                physical_ymin = xmin_mm
                physical_ymax = xmax_mm
                physical_zmin = ymin_mm
                physical_zmax = ymax_mm
            elif slice_axis == 'y':
                physical_xmin = xmin_mm
                physical_xmax = xmax_mm
                physical_ymin = hole['depth_min']
                physical_ymax = hole['depth_max']
                physical_zmin = ymin_mm
                physical_zmax = ymax_mm
            else:  # 'z'
                physical_xmin = xmin_mm
                physical_xmax = xmax_mm
                physical_ymin = ymin_mm
                physical_ymax = ymax_mm
                physical_zmin = hole['depth_min']
                physical_zmax = hole['depth_max']

            bbox_3d = {
                'min_point_mm': [physical_xmin, physical_ymin, physical_zmin],
                'max_point_mm': [physical_xmax, physical_ymax, physical_zmax],
                'center_mm': [
                    (physical_xmin + physical_xmax) / 2, 
                    (physical_ymin + physical_ymax) / 2, 
                    (physical_zmin + physical_zmax) / 2
                ],
                'dimensions_mm': [
                    physical_xmax - physical_xmin, 
                    physical_ymax - physical_ymin, 
                    physical_zmax - physical_zmin
                ],
                'source_hole_info': hole
            }
            
            # 修改数据结构，使其与可视化函数期望的格式一致
            bounding_box_entry = {
                'bbox': bbox_3d,
                'color': get_axis_color(slice_axis),
                'axis': slice_axis
            }
            bounding_boxes.append(bounding_box_entry)
        except Exception as e:
            print(f"计算边界框时出错: {e}")
            continue
            
    return bounding_boxes

def get_axis_color(axis):
    """
    获取轴向对应的颜色
    """
    color_map = {'x': [1, 0, 0], 'y': [0, 1, 0], 'z': [0, 0, 1]}
    return color_map.get(axis.lower(), [0.5, 0.5, 0.5])  # 默认灰色

def generate_json_data_from_analysis_fixed(holes, bounding_boxes):
    """
    修正版的JSON数据生成函数
    """
    json_data = []
    for i, hole in enumerate(holes):
        # 在bounding_boxes中查找对应的边界框
        bbox_info = None
        for bb in bounding_boxes:
            if bb['bbox']['source_hole_info'] == hole:
                bbox_info = bb['bbox']
                break
                
        if bbox_info:
            center = bbox_info['center_mm']
            dims = bbox_info['dimensions_mm']
            axis = hole['slice_axis'].upper()
            hole_depth = 0
            if axis == 'X': 
                hole_depth = float(dims[0])
            elif axis == 'Y': 
                hole_depth = float(dims[1])
            elif axis == 'Z': 
                hole_depth = float(dims[2])
            
            raw_shape = hole.get('reference_shape', 'N/A')
            raw_shape = truncate_svg_path_precision(raw_shape, decimal_places=2)
            
            json_item = {
                "id": i + 1,
                "axis": axis,
                "center_mm": [float(c) for c in center],  
                "dimensions_mm": [float(d) for d in dims],  
                "depth_mm": float(hole_depth),
                "svg_path_d": raw_shape,
                "raw_bbox_pixels": [float(b) for b in hole.get('raw_bbox', [])]  
            }
            json_data.append(json_item)
    
    return json_data

def visualize_holes_from_data(triple_axis_result, analysis_result, mesh_obj=None):
    """
    从切片数据和分析结果可视化孔洞
    
    Args:
        triple_axis_result: 3轴切片数据
        analysis_result: analyze_holes_from_slice_data 的返回结果
        mesh_obj: 原始网格对象（可选）
    """
    # 创建可视化器
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Hole Analysis from Slice Data")
    
    render_opt = vis.get_render_option()
    render_opt.background_color = np.array([0.1, 0.1, 0.15])
    render_opt.line_width = 8
    
    # 添加原始网格（如果提供）
    if mesh_obj is not None:
        try:
            # 将numpy-stl mesh转换为Open3D mesh
            vertices = o3d.utility.Vector3dVector(mesh_obj.vectors.reshape(-1, 3))
            num_triangles = mesh_obj.vectors.shape[0]
            faces_indices = np.arange(num_triangles * 3).reshape(-1, 3)
            triangles = o3d.utility.Vector3iVector(faces_indices)
            
            original_mesh = o3d.geometry.TriangleMesh(vertices, triangles)
            original_mesh.compute_vertex_normals()
            model_lines = o3d.geometry.LineSet.create_from_triangle_mesh(original_mesh)
            model_lines.paint_uniform_color([0.5, 0.5, 0.5])
            vis.add_geometry(model_lines)
        except Exception as e:
            print(f"添加原始网格时出错: {e}")
    
    # 添加孔洞边界框
    for item in analysis_result['bounding_boxes']:
        bbox_line_set = create_open3d_bbox(item['bbox'], color=item['color'])
        vis.add_geometry(bbox_line_set)
    
    # 添加坐标系
    mesh_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=30, origin=[0, 0, 0])
    vis.add_geometry(mesh_frame)
    
    print("\n可视化窗口已打开。您可以旋转、缩放和平移来查看模型。")
    print("关闭窗口以结束程序。")
    
    vis.run()
    vis.destroy_window()
    print("可视化窗口已关闭。")

def save_analysis_report(analysis_result, project_name='project', output_dir="./output"):
    """
    保存分析报告
    """
    import os
    import json
    import numpy as np

    # 创建主输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建项目特定的子目录
    project_dir = os.path.join(output_dir, project_name)
    os.makedirs(project_dir, exist_ok=True)
    
    # 保存JSON数据 - 使用自定义编码器处理numpy类型
    json_path = os.path.join(project_dir, "holes_analysis.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(analysis_result['json_data'], f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    
    # 保存文本报告 - 也在项目目录中
    report_path = os.path.join(project_dir, "holes_analysis_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=== 孔洞分析报告 ===\n")
        f.write(f"项目: {analysis_result['summary']['project_name']}\n")
        f.write(f"====================\n\n")
        
        summary = analysis_result['summary']
        f.write(f"发现孔洞数: {summary['total_holes']}\n")
        f.write(f"X轴孔洞数: {summary['x_axis_holes']}\n")
        f.write(f"Y轴孔洞数: {summary['y_axis_holes']}\n")
        f.write(f"Z轴孔洞数: {summary['z_axis_holes']}\n\n")
        
        # 详细孔洞信息
        for i, hole in enumerate(analysis_result['json_data']):
            center = hole['center_mm']
            dims = hole['dimensions_mm']
            f.write(f"[{hole['id']}] {hole['axis']}轴孔 | "
                   f"中心: ({center[0]:.1f}, {center[1]:.1f}, {center[2]:.1f}) | "
                   f"截面: {dims[0]:.1f}x{dims[1]:.1f} | "
                   f"深度: {hole['depth_mm']:.1f} mm\n")
    
    print(f"分析报告已保存至: {project_dir}")
    print(f"- JSON数据: {json_path}")
    print(f"- 文本报告: {report_path}")
class NumpyEncoder(json.JSONEncoder):
    """
    自定义JSON编码器，用于处理numpy数据类型
    """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


if __name__ == "__main__":
    main()




