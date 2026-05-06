import os
import glob
import xml.etree.ElementTree as ET
import colorsys
from typing import List, Optional

# --- SVG → PNG 转换 ---

def svg_to_png(svg_path: str, png_path: str, scale: float = 2.0):
    """将 SVG 文件转换为 PNG 文件（使用 cairosvg）"""
    try:
        import cairosvg
        cairosvg.svg2png(
            url=svg_path,
            write_to=png_path,
            scale=scale,
        )
        print(f"✅ PNG 已保存: {png_path}")
        return True
    except ImportError:
        print("⚠️ 需要 cairosvg 库才能导出 PNG: pip install cairosvg")
        return False
    except Exception as e:
        print(f"❌ SVG→PNG 转换失败: {e}")
        return False

# --- 工具函数：SVG 处理核心 ---

def overlay_svgs_from_folder(folder_path, 
                            output_path='output.svg', 
                            size=(800, 800),
                            color_mode='none',
                            monochrome_color='#000000'):
    """
    从指定文件夹中读取所有SVG文件，并将它们的内容叠加成一个新的SVG文件。
    """
    svg_files = sorted(glob.glob(os.path.join(folder_path, "*.svg")))
    
    if not svg_files:
        print(f"⚠️ 在文件夹 '{folder_path}' 中未找到任何SVG文件。")
        return False

    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", 
                      width=str(size[0]), height=str(size[1]),
                      viewBox=f"0 0 {size[0]} {size[1]}")

    total_files = len(svg_files)

    for idx, svg_file_path in enumerate(svg_files):
        try:
            tree = ET.parse(svg_file_path)
            svg_root = tree.getroot()

            # --- 颜色处理逻辑 ---
            layer_color = None
            if color_mode == 'depth':
                ratio = idx / max(total_files - 1, 1)
                h = 0.66 * (1 - ratio) # 蓝(0.66) -> 红(0)
                s = 0.9
                v = 0.8
                r, g, b = colorsys.hsv_to_rgb(h, s, v)
                layer_color = f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
                
            elif color_mode == 'monochrome':
                layer_color = monochrome_color

            # --- 元素处理 ---
            for child in svg_root:
                if layer_color:
                    # 强制修改描边颜色，并去除填充（保留轮廓）
                    child.set('stroke', layer_color)
                    if child.get('fill') and child.get('fill') != 'none':
                        child.set('fill', 'none')
                root.append(child)
                
        except Exception as e:
            print(f"❌ 处理文件 '{svg_file_path}' 时出错: {e}")

    try:
        tree = ET.ElementTree(root)
        tree.write(output_path, encoding='utf-8', xml_declaration=True)
        print(f"✅ 成功生成: {output_path}")
        return True
    except Exception as e:
        print(f"❌ 写入文件 '{output_path}' 时出错: {e}")
        return False

# --- 主程序：自动化批量处理 ---

def batch_process_object(base_folder: str, export_png: bool = True):
    """
    自动扫描 base_folder 下的 X-axis, Y-axis, Z-axis 文件夹，
    并为每个轴生成彩色和单色的叠加图。
    
    Args:
        base_folder: 模型输出根目录（包含 X-axis, Y-axis, Z-axis 子目录）
        export_png: 是否同时导出 PNG 文件（默认 True）
    """
    # 定义需要处理的轴向文件夹名称
    axes_folders = ['X-axis', 'Y-axis', 'Z-axis']
    
    # 遍历每个轴向
    for axis in axes_folders:
        axis_path = os.path.join(base_folder, axis)
        
        if not os.path.exists(axis_path):
            print(f"ℹ️ 跳过 {axis}：未找到文件夹。")
            continue
            
        print(f"\n🚀 正在处理 {axis} 文件夹...")
        
        # --- 策略 A: 生成彩色深度图 (用于 AI 理解深度) ---
        output_depth_svg = os.path.join(base_folder, f"combined_{axis}_depth.svg")
        success_depth = overlay_svgs_from_folder(
            axis_path, 
            output_path=output_depth_svg, 
            color_mode='depth',
            size=(800, 800)
        )

        # --- 策略 B: 生成单色图 (用于 AI 识别形状) ---
        output_mono_svg = os.path.join(base_folder, f"combined_{axis}_mono.svg")
        success_mono = overlay_svgs_from_folder(
            axis_path, 
            output_path=output_mono_svg, 
            color_mode='monochrome',
            monochrome_color='#000000',
            size=(800, 800)
        )

        if success_depth and success_mono:
            print(f"🎉 {axis} 处理完成！")
            print(f"   彩色图: {output_depth_svg}")
            print(f"   单色图: {output_mono_svg}")
            
            # --- SVG → PNG 导出（可选）---
            if export_png:
                output_depth_png = output_depth_svg.replace('.svg', '.png')
                output_mono_png = output_mono_svg.replace('.svg', '.png')
                svg_to_png(output_depth_svg, output_depth_png, scale=2.0)
                svg_to_png(output_mono_svg, output_mono_png, scale=2.0)
        else:
            print(f"⚠️ {axis} 处理出现警告。")

if __name__ == "__main__":
    # --- 用户配置区 ---
    # 修改这里为你实际的文件夹路径
    TARGET_FOLDER = r"D:\Code\svg\哨戒塔白"  # 例如：D:\Code\svg\obj_3_01-0042
    # --- 配置结束 ---

    if os.path.exists(TARGET_FOLDER):
        batch_process_object(TARGET_FOLDER)
    else:
        print(f"错误：未找到目标文件夹 {TARGET_FOLDER}")
