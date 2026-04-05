import os
import re
import xml.etree.ElementTree as ET
from typing import Optional

# 尝试导入 cairosvg，如果未安装则给出提示
try:
    from cairosvg import svg2png
    CAIRO_INSTALLED = True
except ImportError:
    CAIRO_INSTALLED = False
    print("警告: 未安装 cairosvg。图片转换功能将不可用。请运行: pip install cairosvg")

def clean_svg_namespaces(element):
    """
    递归清理 SVG 中的无用命名空间 (如 sodipodi, inkscape) 和 metadata 标签。
    这有助于减小文件体积并去除 AI 不需要的编辑信息。
    """
    # 定义需要移除的关键词
    unwanted_keywords = ['metadata', 'sodipodi', 'inkscape']
    
    # 1. 检查当前标签是否需要移除
    tag_str = str(element.tag)
    if any(keyword in tag_str for keyword in unwanted_keywords):
        # 注意：这个函数通常由父节点调用，
        # 所以实际的移除操作应该在父节点的循环中进行。
        # 这里返回 True 标记该节点应被移除
        return True

    # 2. 清理当前元素的属性（移除带命名空间的属性）
    attribs_to_remove = []
    for key in element.attrib:
        if any(keyword in key for keyword in unwanted_keywords):
            attribs_to_remove.append(key)
    
    for key in attribs_to_remove:
        del element.attrib[key]

    # 3. 递归处理子元素
    # 注意：我们需要倒序遍历或者使用 list() 拷贝，以便在遍历时安全删除
    for child in list(element):
        if clean_svg_namespaces(child):
            element.remove(child)
            
    return False

# ==========================================
# 2. 数值精度截断
# ==========================================

def truncate_svg_precision(element, decimal_places=2):
    """
    递归遍历 SVG 元素，将所有数值属性的精度截断到指定小数位。
    这对于减少 Token 数量非常有效。
    """
    # 处理属性值
    for key, value in element.attrib.items():
        # 如果属性值包含数字
        if re.search(r'-?\d+(\.\d+)?', value):
            # 使用正则替换所有数字
            def round_match(match):
                try:
                    num = float(match.group(0))
                    return f"{num:.{decimal_places}f}"
                except ValueError:
                    return match.group(0)
            
            element.attrib[key] = re.sub(r'-?\d+(\.\d+)?', round_match, value)

    # 递归处理子元素
    for child in element:
        truncate_svg_precision(child, decimal_places)

# ==========================================
# 3. 综合处理工具
# ==========================================

def process_svg(input_path: str, output_path: Optional[str] = None, 
                do_clean: bool = True, do_truncate: bool = True, 
                decimal_places: int = 2) -> str:
    """
    综合处理 SVG：清理命名空间 + 截断精度。
    
    参数:
        input_path: 输入文件路径
        output_path: 输出文件路径 (如果为None则覆盖原文件)
        do_clean: 是否执行清理命名空间
        do_truncate: 是否执行精度截断
        decimal_places: 保留的小数位数
    """
    if output_path is None:
        output_path = input_path
        
    try:
        # 1. 解析 XML
        tree = ET.parse(input_path)
        root = tree.getroot()
        
        # 2. 执行清理
        if do_clean:
            # 从根节点开始清理，根节点本身不会被删，但其子节点会被检查
            clean_svg_namespaces(root)
            
        # 3. 执行截断
        if do_truncate:
            truncate_svg_precision(root, decimal_places)
            
        # 4. 写入文件
        tree.write(output_path, encoding='utf-8', xml_declaration=True)
        return output_path
        
    except Exception as e:
        print(f"SVG 处理失败: {e}")
        return input_path

# ==========================================
# 4. 图片转换工具
# ==========================================

def svg_to_png(svg_file_path: str, png_output_path: str, dpi: int = 96) -> bool:
    """
    将 SVG 文件转换为 PNG 图片
    """
    if not CAIRO_INSTALLED:
        print("错误: 未安装 cairosvg 库。请运行: pip install cairosvg")
        return False

    try:
        svg2png(url=svg_file_path, write_to=png_output_path, dpi=dpi)
        return True
    except Exception as e:
        print(f"图片转换失败: {e}")
        return False
