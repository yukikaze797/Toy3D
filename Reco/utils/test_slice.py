import numpy as np
import open3d as o3d
from shapely.geometry import LineString
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from slice_mesh import slice_mesh_with_connected_contours_fixed as slice_mesh_with_connected_contours

def test_slice_function_with_hollow_cube_from_stl(stl_file_path):
    """
    从 STL 文件加载带中心孔的立方体模型，测试切片函数，并可视化结果。
    切片平面将切过孔边缘，理论上应得到内外两个矩形轮廓。
    """
    print("--- 开始带孔立方体切片函数测试 (来自STL文件) ---")

    # 1. 加载 STL 文件
    print("1. 从STL文件加载带孔立方体...")
    try:
        hollow_cube = o3d.io.read_triangle_mesh(stl_file_path)
    except Exception as e:
        print(f"   ❌ 加载STL文件失败: {e}")
        return False

    # 检查网格是否有效
    if not hollow_cube.has_vertices() or not hollow_cube.has_triangles():
        print("   ❌ STL文件为空或无效。")
        return False

    print(f"   带孔立方体顶点数量: {len(hollow_cube.vertices)}")
    print(f"   带孔立方体面数量: {len(hollow_cube.triangles)}")
    print(f"   带孔立方体边界框: {hollow_cube.get_axis_aligned_bounding_box()}")
    # print(f"   带孔立方体是否流形 (watertight): {hollow_cube.is_watertight()}")
    # print(f"   带孔立方体是否定向 (orientable): {hollow_cube.is_orientable()}")

    # 2. 定义切片平面
    # 选择一个水平面，穿过孔的中心，例如 z = 0.5
    plane_normal = np.array([1.0, 1.0, 0.0])
    # 获取边界框中心作为切片平面原点
    bbox = hollow_cube.get_axis_aligned_bounding_box()
    plane_origin = bbox.get_center()
    print(f"2. 定义切片平面: 法向量={plane_normal}, 原点={plane_origin} (Z={plane_origin[2]})")

    # 3. 调用切片函数
    print("3. 执行切片函数...")
    try:
        chains_3d, chains_2d = slice_mesh_with_connected_contours(
            hollow_cube, plane_normal, plane_origin
        )
    except Exception as e:
        print(f"   ❌ 切片函数执行失败: {e}")
        return False

    # 4. 检查结果
    print(f"4. 切片结果:")
    print(f"   - 生成的3D链数量: {len(chains_3d)}")
    print(f"   - 生成的2D链数量: {len(chains_2d)}")

    success = True

    if chains_3d and chains_2d:
        print("   - 示例3D链坐标 (前几条):")
        for i, chain in enumerate(chains_3d[:2]):
            coords = list(chain.coords)
            print(f"     Chain {i} (Length: {len(coords)}): Start {tuple(coords[0])}, End {tuple(coords[-1])}")

        # 对于一个中心带孔的立方体，水平切片应该产生两个矩形轮廓
        expected_chains_for_hollow = 2 # 一个外矩形，一个内矩形（孔）
        if len(chains_3d) >= expected_chains_for_hollow and len(chains_2d) >= expected_chains_for_hollow:
            print(f"   - **初步成功**: 生成的链数量 ({len(chains_3d)}) >= 预期最小值 ({expected_chains_for_hollow})。")

            all_chains_closed = True
            all_chains_correct_z = True
            all_chains_valid_shape = True
            
            for i, chain_3d in enumerate(chains_3d):
                coords_3d_list = list(chain_3d.coords)
                is_closed = np.allclose(coords_3d_list[0], coords_3d_list[-1], atol=1e-5)
                if not is_closed:
                    print(f"     - **失败**: 第 {i} 条3D链未闭合。")
                    all_chains_closed = False
                    success = False
                
                z_values = [p[2] for p in coords_3d_list]
                z_consistent = all(abs(z - plane_origin[2]) < 1e-5 for z in z_values)
                if not z_consistent:
                    print(f"     - **失败**: 第 {i} 条3D链的Z坐标不一致。")
                    all_chains_correct_z = False
                    success = False

                unique_points_3d = []
                for p in coords_3d_list[:-1]: # Exclude last point as it's the same as first for closed chains
                    if not any(np.allclose(p, up, atol=1e-5) for up in unique_points_3d):
                        unique_points_3d.append(p)
                
                if len(unique_points_3d) < 4:
                    print(f"     - **失败**: 第 {i} 条3D链的独特点数量少于4。")
                    all_chains_valid_shape = False
                    success = False

            if all_chains_closed and all_chains_correct_z and all_chains_valid_shape:
                print("   - **成功**: 所有找到的3D链均闭合、Z坐标正确、形状有效。")
                print("   - **可能成功**: 切片函数识别出了带孔结构的轮廓。")
            else:
                print("   - **失败**: 部分3D链不符合要求。")
                success = False
        else:
            print(f"   - **失败**: 生成的链数量 ({len(chains_3d)}, {len(chains_2d)}) 少于预期最小值 ({expected_chains_for_hollow})。")
            success = False
        
        # 5. 可视化结果
        print("5. 开始可视化...")
        fig, ax = plt.subplots(figsize=(8, 8))
        
        all_segments = []
        all_colors = []
        
        for i, chain_2d in enumerate(chains_2d):
            coords_2d = list(chain_2d.coords)
            if len(coords_2d) >= 2:
                segment = np.array(coords_2d)
                all_segments.append(segment)
                # 为不同的链分配不同颜色
                color = 'blue' if i % 2 == 0 else 'orange'
                all_colors.append(color)

        if all_segments:
            lc = LineCollection(all_segments, colors=all_colors, linewidths=2, alpha=0.8)
            ax.add_collection(lc)
            
            ax.set_aspect('equal')
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.set_title(f'Cut through Hollow Cube (STL) (Z={plane_origin[2]:.2f})\n'
                         f'Chains: {len(chains_2d)}, Success: {success}')
            
            all_x = [p[0] for seg in all_segments for p in seg]
            all_y = [p[1] for seg in all_segments for p in seg]
            if all_x and all_y:
                margin = max(max(all_x) - min(all_x), max(all_y) - min(all_y)) * 0.1
                ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
                ax.set_ylim(min(all_y) - margin, max(all_y) + margin)
        else:
            ax.text(0.5, 0.5, "No Chains Found", horizontalalignment='center', verticalalignment='center',
                    transform=ax.transAxes, fontsize=14)
            ax.set_title(f'Cut through Hollow Cube (STL) (Z={plane_origin[2]:.2f}) - No Result')
            ax.set_xlim(-0.6, 0.6)
            ax.set_ylim(-0.6, 0.6)

        plt.tight_layout()
        plt.show()

    else:
        print("   - **失败**: 切片函数未返回有效的3D或2D链。")
        success = False

    print(f"\n--- 带孔立方体切片函数测试 (来自STL文件) {'通过' if success else '失败'} ---")
    return success


def test_scene_widget():
    app = o3d.visualization.gui.Application.instance
    app.initialize()

    # Create a simple mesh
    mesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
    # Or load your own mesh: mesh = o3d.io.read_triangle_mesh("path/to/your/mesh.stl")

    w = app.create_window("Test SceneWidget", 1024, 768)
    widget = o3d.visualization.gui.SceneWidget()
    w.add_child(widget)

    print(f"Widget scene type: {type(widget.scene)}") # Should print something like <class 'open3d.visualization.rendering.Open3DScene'>
    print(f"Widget scene is None: {widget.scene is None}") # Should print False

    if widget.scene is not None:
        # Create a transparent material
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultLitTransparency"
        mat.base_color = [0.5, 0.5, 0.5, 0.5] # Gray with 50% alpha
        mat.alpha_mode = o3d.visualization.rendering.MaterialRecord.ALPHA_MODE_BLEND

        # Add geometry with transparency
        widget.scene.add_geometry("transparent_mesh", mesh, mat)
        widget.setup_camera(60, mesh.get_axis_aligned_bounding_box(), mesh.get_center())

        print("Running app...")
        app.run()
    else:
        print("ERROR: SceneWidget's scene is still None!")

# test_scene_widget() # Uncomment this line to run the test
# --- 使用示例 ---
# 请将 'path_to_your_hollow_cube.stl' 替换为你实际的 STL 文件路径
# stl_file_path = 'D:\Code\Test_SAMPLE\Slope.STL'

# test_success = test_slice_function_with_hollow_cube_from_stl(stl_file_path)

# if test_success:
#     print("\n>>> 带孔立方体 (STL) 测试通过！切片函数能处理具有内部结构的几何体。 <<<")
# else:
#     print("\n>>> 带孔立方体 (STL) 测试失败。可能的原因：\n"
#           "    - STL文件格式错误或内容不符合预期。\n"
#           "    - 切片函数无法处理由此产生的网格（例如，非流形边、复杂拓扑）。")
test_scene_widget()