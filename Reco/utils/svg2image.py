import os
from cairosvg import svg2png
import glob

def convert_svgs_in_folder(folder_path, dpi=300, overwrite=False):
    """
    扫描文件夹，将所有符合 'combined_*.svg' 模式的文件转换为 PNG。
    
    Args:
        folder_path (str): 目标文件夹路径
        dpi (int): 输出 PNG 的分辨率
        overwrite (bool): 如果同名 PNG 存在，是否覆盖
    """
    if not os.path.exists(folder_path):
        print(f"❌ 错误：找不到文件夹 {folder_path}")
        return

    # 使用 glob 查找所有符合 combined_*.svg 的文件
    # 这样可以精准定位到上一步生成的堆叠图，跳过原始切片
    search_pattern = os.path.join(folder_path, "combined_*.svg")
    svg_files = glob.glob(search_pattern)
    
    if not svg_files:
        print(f"ℹ️ 提示：在 {folder_path} 中未找到 'combined_*.svg' 文件。")
        return

    print(f"🚀 开始转换，共发现 {len(svg_files)} 个 SVG 文件...")
    print(f"💡 分辨率设置: {dpi} DPI")

    success_count = 0
    for svg_path in svg_files:
        # 构建输出的 PNG 路径（同名，同目录）
        png_filename = os.path.splitext(os.path.basename(svg_path))[0] + ".png"
        png_path = os.path.join(folder_path, png_filename)

        # 如果文件存在且不覆盖，则跳过
        if os.path.exists(png_path) and not overwrite:
            print(f"⏭️ 跳过: {png_filename} (已存在)")
            continue

        try:
            # 读取 SVG 内容
            with open(svg_path, 'r', encoding='utf-8') as f:
                svg_content = f.read()

            # 使用 CairoSVG 转换为 PNG
            # background_color=None 保持透明背景（如果需要白底，设为 'white'）
            svg2png(
                bytestring=svg_content.encode('utf-8'),
                write_to=png_path,
                dpi=dpi,
                background_color=None # 保持透明
            )
            print(f"✅ 成功: {png_filename}")
            success_count += 1

        except Exception as e:
            print(f"❌ 失败: {png_filename} | 错误: {str(e)}")

    print(f"\n🎉 转换完成！成功 {success_count}/{len(svg_files)} 个文件。")

if __name__ == "__main__":
    # --- 用户配置区 ---
    TARGET_FOLDER = r"D:\Code\svg\中继器（底座上半）（47cm）" # 修改为你的实际文件夹路径
    DPI_SETTING = 300 # 输出分辨率，300适合高清打印/AI训练，若需快速预览可设为 96
    # -----------------

    convert_svgs_in_folder(TARGET_FOLDER, DPI_SETTING)