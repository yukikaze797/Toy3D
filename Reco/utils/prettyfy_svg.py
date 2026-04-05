import xml.etree.ElementTree as ET
import os
import glob

def prettify_svg(svg_file_path):
    """
    读取单个SVG文件，美化其内容并覆盖原文件。
    """
    try:
        # 解析XML
        tree = ET.parse(svg_file_path)
        root = tree.getroot()

        # 添加缩进
        _indent_xml(root)

        # 将美化后的内容写回文件
        # xml_declaration=True 会确保文件顶部有 <?xml version='1.0' encoding='utf-8'?>
        tree.write(svg_file_path, encoding='utf-8', xml_declaration=True)
        print(f"已美化: {svg_file_path}")
    except ET.ParseError as e:
        print(f"解析错误，跳过文件: {svg_file_path}. 错误: {e}")
    except Exception as e:
        print(f"处理文件时出错: {svg_file_path}. 错误: {e}")

def _indent_xml(elem, level=0):
    """
    递归地为XML元素添加缩进，以美化格式。
    这是一个辅助函数，不直接调用。
    """
    i = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
        for elem_child in elem:
            _indent_xml(elem_child, level + 1)
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
    else:
        if level and (not elem.tail or not elem.tail.strip()):
            elem.tail = i

def prettify_all_svgs_in_folder(folder_path):
    """
    扫描文件夹中的所有SVG文件并美化它们。
    """
    svg_files = glob.glob(os.path.join(folder_path, "*.svg"))
    
    if not svg_files:
        print(f"在文件夹 '{folder_path}' 中未找到任何SVG文件。")
        return

    print(f"找到 {len(svg_files)} 个SVG文件，开始美化...")
    for svg_file in svg_files:
        prettify_svg(svg_file)
    
    print("美化完成！")

if __name__ == "__main__":
    # --- 用户配置 ---
    # 请将此路径替换为您存放SVG文件的文件夹路径
    svg_folder_path = r"D:\Code\svg\obj_3_01-0042\Y-axis"
    # --- 配置结束 ---

    prettify_all_svgs_in_folder(svg_folder_path)