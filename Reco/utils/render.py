import open3d as o3d
import numpy as np
import os
import matplotlib.pyplot as plt
from PIL import Image  # 用于处理透明度

def get_view_params(direction_name):
    """
    定义相机的朝向(front)和向上方向(up)
    已对调 Front/Back
    """
    params = {
        "front":  ([0, 0, -1], [0, 1, 0]), 
        "back":   ([0, 0, 1], [0, 1, 0]),  
        "left":   ([1, 0, 0], [0, 1, 0]),  
        "right":  ([-1, 0, 0], [0, 1, 0]), 
        "top":    ([0, 1, 0], [0, 0, -1]),
        "bottom": ([0, -1, 0], [0, 0, 1]),
    }
    return params[direction_name]

def capture_high_quality_image(mesh, direction_name, output_path):
    """
    渲染 #00A6FF 颜色并处理背景为透明
    """
    # 1. 颜色设置：#00A6FF 转换为 RGB 0-1 范围
    # R=0, G=166/255=0.6509, B=255/255=1.0
    target_blue = [0.0, 166/255.0, 1.0]
    
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(target_blue) 

    # 2. 创建窗口
    width, height = 2000, 1500 
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=width, height=height, visible=False)
    vis.add_geometry(mesh)

    # 3. 渲染选项
    opt = vis.get_render_option()
    opt.background_color = np.array([1, 1, 1])  # 先设为纯白背景，便于后期抠图
    opt.light_on = True                         
    
    try:
        opt.mesh_shade_option = o3d.visualization.MeshShadeOption.SmoothShading
    except:
        pass

    # 4. 相机控制
    ctr = vis.get_view_control()
    front, up = get_view_params(direction_name)
    ctr.set_front(front)
    ctr.set_up(up)
    ctr.set_lookat(mesh.get_center())
    ctr.set_zoom(0.8) 

    vis.poll_events()
    vis.update_renderer()

    # 5. 捕获图像缓冲区
    image = vis.capture_screen_float_buffer(do_render=True)
    vis.destroy_window()
    
    # 6. 后处理：将白色背景转为透明
    image_array = (np.asarray(image) * 255).astype(np.uint8)
    img_pil = Image.fromarray(image_array).convert("RGBA")
    
    # 获取像素数据
    datas = img_pil.getdata()
    new_data = []
    for item in datas:
        # 如果像素是纯白或非常接近白色（处理抗锯齿边缘），则设为透明
        # 阈值 250 可以根据实际情况微调
        if item[0] > 250 and item[1] > 250 and item[2] > 250:
            new_data.append((255, 255, 255, 0)) # 透明
        else:
            new_data.append(item) # 保留原色
            
    img_pil.putdata(new_data)
    img_pil.save(output_path, "PNG")

def save_individual_model_views(stl_path, output_dir):
    model_name = os.path.splitext(os.path.basename(stl_path))[0]
    model_output_dir = os.path.join(output_dir, model_name)
    os.makedirs(model_output_dir, exist_ok=True)
    
    mesh = o3d.io.read_triangle_mesh(stl_path)
    if not mesh.has_vertices():
        return None

    directions = ["front", "back", "left", "right", "top", "bottom"]
    for d in directions:
        out = os.path.join(model_output_dir, f"{d}.png")
        capture_high_quality_image(mesh, d, out)
    
    return model_output_dir

def create_comparison_images(stl_file1, stl_file2, output_dir=r"D:\Code\images"):
    """创建对比图，最终结果也支持透明背景"""
    os.makedirs(output_dir, exist_ok=True)
    
    dir1 = save_individual_model_views(stl_file1, output_dir)
    dir2 = save_individual_model_views(stl_file2, output_dir)
    
    if not dir1 or not dir2: return

    directions = ["front", "back", "left", "right", "top", "bottom"]
    
    # 建立 Matplotlib 对比画布
    fig, axes = plt.subplots(2, 6, figsize=(24, 10))
    # 设置 Figure 背景透明
    fig.patch.set_alpha(0.0)

    for i, d in enumerate(directions):
        # 注意：使用 Image.open 保留 Alpha 通道
        img1 = Image.open(os.path.join(dir1, f"{d}.png"))
        img2 = Image.open(os.path.join(dir2, f"{d}.png"))
        
        axes[0, i].imshow(img1)
        axes[0, i].axis('off')
        
        axes[1, i].imshow(img2)
        axes[1, i].axis('off')
        
    plt.subplots_adjust(wspace=0.05, hspace=0.05)
    
    comp_filename = f"Blue_Transparent_Comparison.png"
    save_path = os.path.join(output_dir, comp_filename)
    
    # 保存时开启 transparent=True
    plt.savefig(save_path, dpi=200, bbox_inches='tight', transparent=True)
    print(f"\n⭐ 渲染完成！")
    print(f"模型颜色: #00A6FF (Blue)")
    print(f"背景状态: 透明 (Transparent PNG)")
    print(f"文件保存至: {save_path}")
    plt.show()

if __name__ == "__main__":
    file1 = r"D:\Code\Test_SAMPLE\Body.stl"
    file2 = r"D:\Code\Test_SAMPLE\rebuild.stl"
    
    if os.path.exists(file1) and os.path.exists(file2):
        create_comparison_images(file1, file2)
    else:
        print("路径无效，请检查 STL 文件位置。")