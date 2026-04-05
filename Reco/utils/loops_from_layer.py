import xml.etree.ElementTree as ET
from svgpathtools import parse_path
import os
import re

def find_closed_loops_elements(svg_file_path, tolerance=0.001):
    """
    从SVG中查找所有闭合路径的元素，正确处理命名空间。
    """
    print(f"正在分析SVG文件: {svg_file_path}\n")
    
    # 解析SVG文件
    tree = ET.parse(svg_file_path)
    root = tree.getroot()

    # 定义命名空间字典。这里的 'svg' 是我们给命名空间起的别名。
    # 它必须对应于原始SVG文件中定义的命名空间URI。
    namespaces = {'svg': 'http://www.w3.org/2000/svg'}

    # 使用命名空间别名来查找元素
    # 注意：标签名必须是 'svg:path'，其中 'svg' 是上面定义的别名
    path_elements = root.findall(".//svg:path", namespaces)
    print(f"找到 {len(path_elements)} 个<path>元素。开始分析...\n")
    
    closed_path_elements = []
    loop_count = 0
    
    for i, path_elem in enumerate(path_elements):
        path_data = path_elem.get('d', '')
        if not path_data or 'Z' not in path_data.upper(): # 快速过滤非闭合路径
            continue
        
        try:
            path_object = parse_path(path_data)
            
            # 计算起点和终点的距离
            start_point = path_object.start
            end_point = path_object.end
            
            distance = abs(end_point - start_point)
            
            if distance <= tolerance:
                loop_count += 1
                closed_path_elements.append(path_elem)
                
                print(f"--- 发现第 {loop_count} 个准闭合Loop (来自第 {i+1} 个<path>) ---")
                print(f"  起点: ({start_point.real:.6f}, {start_point.imag:.6f})")
                print(f"  终点: ({end_point.real:.6f}, {end_point.imag:.6f})")
                print(f"  距离: {distance:.8f}")
                print("-" * 50)
    
        except Exception as e:
            print(f"解析第 {i+1} 个<path>时出错: {e}")
            continue

    print(f"\n分析完成！总共找到 {loop_count} 个准闭合Loop。")
    return tree, closed_path_elements

def modify_element_color(element, color='red'):
    """
    修改SVG路径元素的颜色。
    """
    element.set('stroke', color)
    print(f"  -> 已将该元素的stroke修改为 {color}")

def highlight_loops_in_svg(svg_input_path, svg_output_path, target_color='red', tolerance=0.001):
    tree, closed_path_elements = find_closed_loops_elements(svg_input_path, tolerance)

    if not closed_path_elements:
        print("未找到任何准闭合路径，将保存原SVG文件。")
        tree.write(svg_output_path, encoding="utf-8", xml_declaration=True)
        print(f"已将原文件保存到 {svg_output_path}")
        return

    modified_count = 0
    for path_elem in closed_path_elements:
        modify_element_color(path_elem, target_color)
        modified_count += 1

    # 写入文件时保留原有的命名空间，确保输出文件有效
    tree.write(svg_output_path, encoding="utf-8", xml_declaration=True)
    print(f"\n高亮完成！已将 {modified_count} 个准闭合路径的颜色修改为 {target_color}，并保存到 {svg_output_path}")
def extract_slice_info_from_filename(filepath):
    """
    从文件名中提取切片的轴向和坐标。
    假设文件名格式为: ..._x_120.00mm.svg, ..._y_50.50mm.svg, ..._z_120.00mm.svg
    """
    filename = os.path.basename(filepath)
    # 使用正则表达式匹配 _x_, _y_, _z_ 后跟数字的模式
    match = re.search(r'_([xyz])_([+-]?\d+\.?\d*)mm\.svg$', filename.lower())
    
    if match:
        axis = match.group(1).upper()  # 'X', 'Y', 'Z'
        coordinate = float(match.group(2))
        return axis, coordinate
    else:
        raise ValueError(f"无法从文件名 '{filename}' 中解析出轴向和坐标。期望格式如: slice_x_10.00mm.svg")

def extract_loop_shapes_and_positions(svg_file_path, tolerance=0.001):
    """
    提取SVG文件中所有闭合Loops的中心位置和形状。
    能够根据文件名自动判断切片所在的轴向和坐标。

    Args:
        svg_file_path (str): 输入SVG文件的路径。
        tolerance (float): 判断路径是否闭合的容差。

    Returns:
        list: 一个包含多个字典的列表，每个字典代表一个loop，包含 'position' 和 'shape' 两个键。
              'position' 是一个 (x, y, z) 元组。
              'shape' 是一个包含路径数据和类型的元组列表，例如 [('M', (0, 0)), ('L', (1, 1)), ...]。
    """
    # 从文件名中解析轴向和坐标
    slicing_axis, slicing_coordinate = extract_slice_info_from_filename(svg_file_path)
    print(f"检测到切片方向: {slicing_axis}轴, 坐标: {slicing_coordinate}mm\n")
    
    _, path_elements = find_closed_loops_elements(svg_file_path, tolerance)
    
    loops_info = []
    for i, path_elem in enumerate(path_elements):
        path_data = path_elem.get('d', '')
        
        try:
            path_object = parse_path(path_data)
            
            # 计算路径的质心作为其在X-Y平面上的位置
            # centroid_complex =  path_object.bbox()
            # x_pos = centroid_complex.real
            # y_pos = centroid_complex.imag
            xmin, xmax, ymin, ymax = path_object.bbox()
            x_pos = (xmin + xmax) / 2.0
            y_pos = (ymin + ymax) / 2.0
            # 根据切片轴设置三维坐标
            if slicing_axis == 'X':
                # 切片在 X 轴上，所有点的 X 坐标相同
                position_3d = (slicing_coordinate, x_pos, y_pos) 
            elif slicing_axis == 'Y':
                # 切片在 Y 轴上，所有点的 Y 坐标相同
                position_3d = (x_pos, slicing_coordinate, y_pos) 
            elif slicing_axis == 'Z':
                # 切片在 Z 轴上，所有点的 Z 坐标相同
                position_3d = (x_pos, y_pos, slicing_coordinate) 
            else:
                # 理论上不会发生，因为 extract_slice_info_from_filename 会先验证
                raise ValueError(f"未知的切片轴: {slicing_axis}")

            shape_data = path_data 

            loop_info = {
                'position': position_3d,
                'shape': shape_data
            }
            loops_info.append(loop_info)
            
            print(f"Loop {i+1}: 位置 (X:{position_3d[0]:.2f}, Y:{position_3d[1]:.2f}, Z:{position_3d[2]:.2f}), 形状: '{shape_data[:30]}...'")

        except Exception as e:
            print(f"处理第 {i+1} 个闭合路径时出错 (计算中心或提取形状): {e}")
            continue
            
    return loops_info

def main():
    # 请将此处的路径替换为您自己的文件路径
    input_svg_file = r"D:\Code\svg\MutilHoles\Z-axis\MutilHoles_z_120.00mm.svg"
    output_svg_file = r"D:\Code\svg\MutilHoles\Z-axis\MutilHoles_z_120.00mm_xx.svg"
    color_to_apply = 'red'
    tolerance = 0.001

    highlight_loops_in_svg(input_svg_file, output_svg_file, color_to_apply, tolerance)

if __name__ == "__main__":
    main()