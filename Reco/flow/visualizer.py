"""
3D 可视化器
使用 Open3D 渲染半透明 STL 模型 + 孔洞包围盒（彩色标注）
"""
import os
import numpy as np
import open3d as o3d
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

# 孔洞类型颜色映射
HOLE_COLORS = {
    'through': [0.0, 0.8, 0.0],      # 绿色 - 通孔
    'blind':   [0.8, 0.2, 0.0],      # 橙红 - 盲孔
    'dual':    [0.2, 0.5, 0.9],      # 蓝色 - 对称盲孔对
}

# 斜孔配色（鲜明）
OBLIQUE_COLORS = [
    [1.0, 0.2, 0.2],   # 红
    [0.2, 0.6, 1.0],   # 蓝
    [0.2, 1.0, 0.2],   # 绿
    [1.0, 0.8, 0.0],   # 黄
    [1.0, 0.0, 1.0],   # 紫
    [0.0, 1.0, 1.0],   # 青
    [1.0, 0.5, 0.0],   # 橙
    [0.5, 0.0, 1.0],   # 靛
]


@dataclass
class HoleBoundingBox:
    """孔洞的 3D 包围盒信息"""
    id: int
    hole_type: str               # 'through', 'blind', 'dual'
    center: np.ndarray           # (x, y, z) 包围盒中心
    size: np.ndarray             # (width, depth, height) 各方向尺寸
    color: List[float]           # [R, G, B]
    start_z: float
    end_z: float
    centroid_2d: tuple           # (x, y)
    area: float
    pair_id: Optional[int] = None  # 对称盲孔对的配对 ID


def build_hole_bboxes(classification: dict, axis: str = 'z') -> List[HoleBoundingBox]:
    """
    从孔洞分类结果构建 3D 包围盒列表

    Args:
        classification: classify_holes() 返回的结果字典
        axis: 切片轴

    Returns:
        list[HoleBoundingBox]
    """
    bboxes = []

    # 通孔
    for h in classification.get('through_holes', []):
        bbox = _hole_to_bbox(h, 'through', HOLE_COLORS['through'])
        bboxes.append(bbox)

    # 盲孔
    for h in classification.get('blind_holes', []):
        bbox = _hole_to_bbox(h, 'blind', HOLE_COLORS['blind'])
        bboxes.append(bbox)

    # 对称盲孔对
    for pair_idx, (a, b) in enumerate(classification.get('dual_blind_holes', [])):
        bbox_a = _hole_to_bbox(a, 'dual', HOLE_COLORS['dual'], pair_id=pair_idx)
        bbox_b = _hole_to_bbox(b, 'dual', HOLE_COLORS['dual'], pair_id=pair_idx)
        bboxes.append(bbox_a)
        bboxes.append(bbox_b)

    return bboxes


def _hole_to_bbox(hole, hole_type: str, color: List[float],
                  pair_id: Optional[int] = None) -> HoleBoundingBox:
    """
    将 HoleTrack 转换为 3D 包围盒（轴感知）
    """
    axis = getattr(hole, 'axis', 'z')
    c0, c1 = hole.centroid_2d
    mid_span = (hole.start_z + hole.end_z) / 2.0

    radius = np.sqrt(hole.area / np.pi) if hole.area > 0 else 0.5
    size_lateral = radius * 2.0
    size_span = abs(hole.end_z - hole.start_z)
    if size_span < 0.1:
        size_span = 0.1

    if axis == 'z':
        center = np.array([c0, c1, mid_span])
        size = np.array([size_lateral, size_lateral, size_span])
    elif axis == 'y':
        center = np.array([c0, mid_span, c1])
        size = np.array([size_lateral, size_span, size_lateral])
    else:
        center = np.array([mid_span, c0, c1])
        size = np.array([size_span, size_lateral, size_lateral])

    return HoleBoundingBox(
        id=hole.id,
        hole_type=hole_type,
        center=center,
        size=size,
        color=color,
        start_z=hole.start_z,
        end_z=hole.end_z,
        centroid_2d=hole.centroid_2d,
        area=hole.area,
        pair_id=pair_id,
    )


def create_mesh_geometry(o3d_mesh, alpha: float = 0.3) -> o3d.geometry.TriangleMesh:
    """
    创建半透明的模型几何体
    """
    mesh = o3d_mesh
    if not mesh.has_triangle_normals():
        mesh.compute_triangle_normals()
    mesh.paint_uniform_color([0.6, 0.6, 0.7])
    return mesh


def create_sphere_at(point: np.ndarray, radius: float,
                     color: List[float]) -> o3d.geometry.TriangleMesh:
    """在指定位置创建一个小球体"""
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sphere.translate(point)
    sphere.paint_uniform_color(color)
    sphere.compute_vertex_normals()
    return sphere


def create_oriented_bbox_solid(
    center: np.ndarray,
    axes: np.ndarray,    # (3, 3) 三个主轴方向（单位向量）
    extents: np.ndarray, # (3,) 各轴方向的半长
    color: List[float],
) -> o3d.geometry.TriangleMesh:
    """
    创建沿任意方向的平行六面体包围盒（实体）

    Args:
        center: 中心点 (3,)
        axes: 三个正交主轴 (3, 3)，如 PCA 的主成分
        extents: 各轴方向的半径 (3,)
        color: [R, G, B]

    Returns:
        TriangleMesh: 半透明平行六面体
    """
    # 在局部坐标系中创建单位立方体 [-1, 1]^3
    box = o3d.geometry.TriangleMesh.create_box(width=2, height=2, depth=2)
    box.translate(-np.ones(3))  # 移到原点居中

    # 提取顶点
    vertices = np.asarray(box.vertices)  # (8, 3)

    # 缩放 + 旋转 + 平移
    # 缩放到半长 extent
    scaled = vertices * extents.reshape(1, 3)  # (8, 3)
    # 旋转到主轴方向
    rotated = scaled @ axes.T  # (8, 3)
    # 平移到中心
    transformed = rotated + center.reshape(1, 3)

    box.vertices = o3d.utility.Vector3dVector(transformed)
    box.paint_uniform_color(color)
    box.compute_vertex_normals()
    return box


def create_oriented_bbox_wireframe(
    center: np.ndarray,
    axes: np.ndarray,    # (3, 3) 三个主轴方向
    extents: np.ndarray, # (3,) 各轴方向的半长
    color: List[float],
) -> o3d.geometry.LineSet:
    """
    创建沿任意方向的平行六面体线框
    """
    # 局部坐标的 8 个角点 (立方体 [-1,1]^3)
    local_corners = np.array([
        [-1, -1, -1], [ 1, -1, -1], [ 1,  1, -1], [-1,  1, -1],
        [-1, -1,  1], [ 1, -1,  1], [ 1,  1,  1], [-1,  1,  1],
    ], dtype=float)
    # 缩放
    scaled = local_corners * extents.reshape(1, 3)
    # 旋转
    rotated = scaled @ axes.T
    # 平移
    corners = rotated + center.reshape(1, 3)

    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ]
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(corners),
        lines=o3d.utility.Vector2iVector(edges),
    )
    line_set.paint_uniform_color(color)
    return line_set


def show_hole_visualization(
    o3d_mesh,
    classification: dict,
    title: str = "孔洞检测结果可视化",
    window_size: tuple = (1280, 720),
    show_axis: bool = True,
):
    """
    显示 3D 可视化主函数

    渲染内容：
    - 半透明 STL 模型（浅灰色）
    - 孔洞包围盒（半透明彩色立方体 + 线框）
      - 绿色 = 通孔
      - 橙红 = 盲孔
      - 蓝色 = 对称盲孔
    - 坐标轴指示
    """
    bboxes = build_hole_bboxes(classification)
    geometries = []

    mesh = create_mesh_geometry(o3d_mesh)
    geometries.append(mesh)

    for bbox in bboxes:
        solid = _create_bbox_solid_from_center(bbox.center, bbox.size, bbox.color)
        geometries.append(solid)
        wireframe = create_bbox_wireframe_from_bbox(bbox)
        geometries.append(wireframe)

    if show_axis:
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=max(mesh.get_max_bound() - mesh.get_min_bound()) * 0.15,
        )
        geometries.append(axis)

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=window_size[0], height=window_size[1])

    for geom in geometries:
        vis.add_geometry(geom)

    opt = vis.get_render_option()
    opt.background_color = np.array([0.95, 0.95, 0.95])
    opt.mesh_show_back_face = True
    opt.line_width = 2.0

    ctr = vis.get_view_control()
    bounds = mesh.get_axis_aligned_bounding_box()
    ctr.set_constant_z_far(1000.0)
    ctr.set_front([0.5, -0.8, 0.3])
    ctr.set_up([0.0, 0.0, 1.0])
    ctr.set_lookat(bounds.get_center())
    ctr.set_zoom(bounds.get_max_extent() * 0.4)

    print(f"\n{'='*50}")
    print(f"  3D 可视化 - {title}")
    print(f"{'='*50}")
    print(f"  模型三角形: {len(o3d_mesh.triangles)}")
    print(f"  孔洞包围盒: {len(bboxes)} 个")
    print(f"    ■ 绿色: 通孔 ({sum(1 for b in bboxes if b.hole_type == 'through')} 个)")
    print(f"    ■ 橙红: 盲孔 ({sum(1 for b in bboxes if b.hole_type == 'blind')} 个)")
    print(f"    ■ 蓝色: 对称盲孔 ({sum(1 for b in bboxes if b.hole_type == 'dual')} 个)")
    print(f"{'='*50}")
    print("  操作提示: 左键旋转 | 滚轮缩放 | Ctrl+左键平移 | Q 关闭")
    print(f"{'='*50}\n")

    vis.run()
    vis.destroy_window()


def _create_bbox_solid_from_center(center: np.ndarray, size: np.ndarray,
                                    color: List[float]) -> o3d.geometry.TriangleMesh:
    """根据中心和尺寸创建轴对齐实体包围盒"""
    box = o3d.geometry.TriangleMesh.create_box(
        width=size[0], height=size[1], depth=size[2],
    )
    box.translate(center - size / 2.0)
    box.paint_uniform_color(color)
    box.compute_vertex_normals()
    return box


def create_bbox_wireframe_from_bbox(bbox: HoleBoundingBox) -> o3d.geometry.LineSet:
    """从 HoleBoundingBox 创建轴对齐线框"""
    half = bbox.size / 2.0
    cx, cy, cz = bbox.center
    corners = np.array([
        [cx - half[0], cy - half[1], cz - half[2]],
        [cx + half[0], cy - half[1], cz - half[2]],
        [cx + half[0], cy + half[1], cz - half[2]],
        [cx - half[0], cy + half[1], cz - half[2]],
        [cx - half[0], cy - half[1], cz + half[2]],
        [cx + half[0], cy - half[1], cz + half[2]],
        [cx + half[0], cy + half[1], cz + half[2]],
        [cx - half[0], cy + half[1], cz + half[2]],
    ])
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ]
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(corners),
        lines=o3d.utility.Vector2iVector(edges),
    )
    line_set.paint_uniform_color(bbox.color)
    return line_set


def show_oblique_visualization(
    o3d_mesh,
    oblique_result: Dict[str, Any],
    title: str = "斜孔检测可视化",
    window_size: tuple = (1280, 720),
    show_shape_plot: bool = True,
    output_dir: str = None,
):
    """
    3D 可视化斜孔检测结果

    渲染内容：
    - 半透明 STL 模型（浅灰色）
    - 斜孔源点云（彩色小球体，每个斜孔一种颜色）
    - 斜孔平行六面体包围盒（OBB，基于精炼结果 shape_3d，完全包围孔洞）
    - 斜孔轴线（白色粗线，从入口到出口，即真正的孔轴方向）

    Args:
        o3d_mesh: Open3D TriangleMesh
        oblique_result: detect_oblique_holes_v5() 返回的结果（可含 refined 字段）
        title: 窗口标题
        window_size: 窗口大小
        show_shape_plot: 是否显示 matplotlib 截面形状图
        output_dir: 若指定，保存截面形状图像到此目录
    """
    geometries = []

    # 1. 模型半透明
    mesh = o3d_mesh
    if not mesh.has_triangle_normals():
        mesh.compute_triangle_normals()
    mesh.paint_uniform_color([0.6, 0.6, 0.7])
    geometries.append(mesh)

    # 2. 斜孔绘制
    oholes = oblique_result.get('oblique_holes', [])
    model_extent = max(mesh.get_max_bound() - mesh.get_min_bound())
    sphere_radius = model_extent * 0.008  # 小球体

    # 收集截面形状用于 matplotlib 输出
    shape_plots_data = []

    for idx, oh in enumerate(oholes):
        color = OBLIQUE_COLORS[idx % len(OBLIQUE_COLORS)]

        # 优先使用精炼结果中的 shape_3d
        refined = oh.get('refined', None)
        if refined and refined.get('success') and refined.get('shape_3d'):
            refined_shape_3d = np.array(refined['shape_3d'])
            entry_pt = refined['entry_centroid_3d']
            exit_pt = refined['exit_centroid_3d']
            center = (entry_pt + exit_pt) / 2.0

            # 直接用检测阶段的 axis（正确方向：垂直于孔底截面）
            hole_axis = np.array(oh['axis'], dtype=float)
            hole_axis = hole_axis / (np.linalg.norm(hole_axis) + 1e-10)

            # 用 shape_3d + entry/exit + 所有源点构建点云
            src_pts = np.array(oh.get('source_points', []))
            if len(src_pts) > 0:
                all_obb_pts = np.vstack([refined_shape_3d, entry_pt.reshape(1, 3), exit_pt.reshape(1, 3), src_pts])
            else:
                all_obb_pts = np.vstack([refined_shape_3d, entry_pt.reshape(1, 3), exit_pt.reshape(1, 3)])

            # 强制对齐包围盒方向：用 hole_axis 作为轴向主轴
            # 两个横向主轴用任意正交基
            ref = np.array([1, 0, 0])
            if abs(np.dot(hole_axis, ref)) > 0.9:
                ref = np.array([0, 1, 0])
            lat0 = np.cross(hole_axis, ref)
            lat0 = lat0 / (np.linalg.norm(lat0) + 1e-10)
            lat1 = np.cross(hole_axis, lat0)
            lat1 = lat1 / (np.linalg.norm(lat1) + 1e-10)

            # 三轴方向：lat0, lat1 = 横向，hole_axis = 轴向
            axes_obb = np.array([lat0, lat1, hole_axis])

            # 横向轴 (lat0, lat1) 用所有点投影求范围
            proj_lat = all_obb_pts @ axes_obb[:2].T  # (N, 2)
            center_lat = (proj_lat.min(axis=0) + proj_lat.max(axis=0)) / 2.0
            half_lat = (proj_lat.max(axis=0) - proj_lat.min(axis=0)) / 2.0 + 1.0

            # 轴向 (hole_axis) 只使用 entry/exit 定中心，确保从孔口到孔底
            entry_proj = entry_pt @ hole_axis  # 标量
            exit_proj = exit_pt @ hole_axis   # 标量
            center_axial = (entry_proj + exit_proj) / 2.0
            half_axial = abs(exit_proj - entry_proj) / 2.0 + 1.5  # 各方向 +1.5mm padding

            center_proj = np.array([center_lat[0], center_lat[1], center_axial])
            half_extents = np.array([half_lat[0], half_lat[1], half_axial])

            # 中心从投影坐标转回世界坐标
            center_obb = center_proj @ axes_obb  # 世界坐标中心

            # ── 手动构造包围盒 ──
            # 在 [lat0, lat1, hole_axis] 基下，8 个顶点坐标为 (±hx, ±hy, ±hz)
            hx, hy, hz = half_extents
            local_corners = np.array([
                [-1, -1, -1], [ 1, -1, -1], [ 1,  1, -1], [-1,  1, -1],
                [-1, -1,  1], [ 1, -1,  1], [ 1,  1,  1], [-1,  1,  1],
            ], dtype=float)  # (8, 3)
            # 缩放
            scaled = local_corners * half_extents.reshape(1, 3)  # (8, 3)
            # 旋转到世界坐标：x*lat0 + y*lat1 + z*hole_axis
            corners = scaled @ axes_obb  # (8, 3)
            # 平移到中心
            corners = corners + center_obb.reshape(1, 3)

            # 实体包围盒（12个三角形）
            tri_idx = np.array([
                [0, 1, 2], [0, 2, 3],
                [4, 6, 5], [4, 7, 6],
                [0, 4, 5], [0, 5, 1],
                [3, 2, 6], [3, 6, 7],
                [0, 3, 7], [0, 7, 4],
                [1, 5, 6], [1, 6, 2],
            ])
            solid = o3d.geometry.TriangleMesh(
                vertices=o3d.utility.Vector3dVector(corners),
                triangles=o3d.utility.Vector3iVector(tri_idx),
            )
            solid.paint_uniform_color(color)
            solid.compute_vertex_normals()
            geometries.append(solid)

            # 线框
            edge_idx = np.array([
                [0, 1], [1, 2], [2, 3], [3, 0],
                [4, 5], [5, 6], [6, 7], [7, 4],
                [0, 4], [1, 5], [2, 6], [3, 7],
            ])
            wireframe = o3d.geometry.LineSet(
                points=o3d.utility.Vector3dVector(corners),
                lines=o3d.utility.Vector2iVector(edge_idx),
            )
            wireframe.paint_uniform_color(color)
            geometries.append(wireframe)

            # 白色轴线：沿 hole_axis 方向延伸
            half_len = half_extents[2] + 2.0  # 沿轴向（第三轴）延伸
            start_pt = center_obb - hole_axis * half_len
            end_pt = center_obb + hole_axis * half_len
            line_pts = np.array([start_pt, end_pt])
            line = o3d.geometry.LineSet(
                points=o3d.utility.Vector3dVector(line_pts),
                lines=o3d.utility.Vector2iVector([[0, 1]]),
            )
            line.paint_uniform_color([1.0, 1.0, 1.0])
            geometries.append(line)

            # 入口/出口标记（绿色/红色小球）
            entry_sphere = create_sphere_at(entry_pt, sphere_radius * 1.5, [0.0, 1.0, 0.0])
            exit_sphere = create_sphere_at(exit_pt, sphere_radius * 1.5, [1.0, 0.0, 0.0])
            geometries.append(entry_sphere)
            geometries.append(exit_sphere)

            # 收集 shape 数据用于 matplotlib 输出
            shape_plots_data.append({
                'idx': idx,
                'shape_3d': refined_shape_3d,
                'shape_2d': refined.get('shape_2d', []),
                'entry': entry_pt,
                'exit': exit_pt,
                'axis': hole_axis,
                'area': refined.get('max_area', 0),
                'depth': refined.get('depth', 0),
            })

        else:
            # 没有精炼结果：直接使用检测阶段的 oh['axis'] 作为孔轴
            # 注意：不重新做 PCA！因为源点云可能呈平面散布，
            # PCA 的第一主成分 Vt[0] 会沿斜面方向（平行于孔壁❌），
            # 而 oh['axis'] 已在检测阶段通过 pca_fit_line 正确确定。
            center = np.array(oh['center_3d'])
            hole_axis = np.array(oh['axis'], dtype=float)
            hole_axis = hole_axis / (np.linalg.norm(hole_axis) + 1e-10)

            # 用 oh['axis'] 和源点云构建横向基
            src_pts = np.array(oh['source_points'])
            if len(src_pts) < 3:
                continue

            # 计算源点沿 hole_axis 的投影范围
            proj_axial = src_pts @ hole_axis
            center_axial = (proj_axial.min() + proj_axial.max()) / 2.0
            half_axial = (proj_axial.max() - proj_axial.min()) / 2.0 + 1.5

            # 横向基：找两个正交于 hole_axis 的方向
            ref = np.array([1, 0, 0])
            if abs(np.dot(hole_axis, ref)) > 0.9:
                ref = np.array([0, 1, 0])
            lat0 = np.cross(hole_axis, ref)
            lat0 = lat0 / (np.linalg.norm(lat0) + 1e-10)
            lat1 = np.cross(hole_axis, lat0)
            lat1 = lat1 / (np.linalg.norm(lat1) + 1e-10)

            # 源点在横向上的投影范围
            proj_lat = src_pts @ np.array([lat0, lat1]).T
            half_lat = (proj_lat.max(axis=0) - proj_lat.min(axis=0)) / 2.0 + 1.5

            axes_src = np.array([lat0, lat1, hole_axis])
            center_3d = center  # 用检测阶段的 center_3d
            hx, hy, hz = half_lat[0], half_lat[1], half_axial

            # ── 手动构造包围盒（与精炼分支一致，不用 Open3D 的 create_box） ──
            local_corners = np.array([
                [-1, -1, -1], [ 1, -1, -1], [ 1,  1, -1], [-1,  1, -1],
                [-1, -1,  1], [ 1, -1,  1], [ 1,  1,  1], [-1,  1,  1],
            ], dtype=float)
            scaled = local_corners * np.array([hx, hy, hz]).reshape(1, 3)
            corners = scaled @ axes_src  # 旋转：沿 lat0, lat1, hole_axis
            corners = corners + center_3d.reshape(1, 3)

            tri_idx = np.array([
                [0, 1, 2], [0, 2, 3],
                [4, 6, 5], [4, 7, 6],
                [0, 4, 5], [0, 5, 1],
                [3, 2, 6], [3, 6, 7],
                [0, 3, 7], [0, 7, 4],
                [1, 5, 6], [1, 6, 2],
            ])
            solid = o3d.geometry.TriangleMesh(
                vertices=o3d.utility.Vector3dVector(corners),
                triangles=o3d.utility.Vector3iVector(tri_idx),
            )
            solid.paint_uniform_color(color)
            solid.compute_vertex_normals()
            geometries.append(solid)

            edge_idx = np.array([
                [0, 1], [1, 2], [2, 3], [3, 0],
                [4, 5], [5, 6], [6, 7], [7, 4],
                [0, 4], [1, 5], [2, 6], [3, 7],
            ])
            wireframe = o3d.geometry.LineSet(
                points=o3d.utility.Vector3dVector(corners),
                lines=o3d.utility.Vector2iVector(edge_idx),
            )
            wireframe.paint_uniform_color(color)
            geometries.append(wireframe)

            for pt in src_pts:
                sphere = create_sphere_at(pt, sphere_radius, color)
                geometries.append(sphere)

            # 白色轴线：沿 hole_axis（即 oh['axis']）方向，确保垂直于斜面
            half_len = hz + 2.0
            start_pt = center_3d - hole_axis * half_len
            end_pt = center_3d + hole_axis * half_len
            line_pts = np.array([start_pt, end_pt])
            line = o3d.geometry.LineSet(
                points=o3d.utility.Vector3dVector(line_pts),
                lines=o3d.utility.Vector2iVector([[0, 1]]),
            )
            line.paint_uniform_color([1.0, 1.0, 1.0])
            geometries.append(line)

    # 3. 坐标轴
    bbox_mesh = o3d_mesh.get_axis_aligned_bounding_box()
    extent = bbox_mesh.get_max_extent()
    axis_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=extent * 0.15)
    geometries.append(axis_frame)

    # 4. 渲染
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=window_size[0], height=window_size[1])

    for geom in geometries:
        vis.add_geometry(geom)

    opt = vis.get_render_option()
    opt.background_color = np.array([0.95, 0.95, 0.95])
    opt.mesh_show_back_face = True
    opt.line_width = 3.0

    ctr = vis.get_view_control()
    bounds = mesh.get_axis_aligned_bounding_box()
    ctr.set_front([0.5, -0.8, 0.3])
    ctr.set_up([0.0, 0.0, 1.0])
    ctr.set_lookat(bounds.get_center())
    ctr.set_zoom(bounds.get_max_extent() * 0.4)

    print(f"\n{'='*50}")
    print(f"  斜孔 3D 可视化 - {title}")
    print(f"{'='*50}")
    print(f"  斜孔数: {oblique_result['count']}")

    for idx, oh in enumerate(oholes):
        angles = oh.get('angles', {})
        angle_str = (f"X={angles.get('x',0):.1f}° "
                     f"Y={angles.get('y',0):.1f}° "
                     f"Z={angles.get('z',0):.1f}°")
        print(f"    {idx+1}. 斜孔: 方向=({oh['axis'][0]:.2f},{oh['axis'][1]:.2f},{oh['axis'][2]:.2f}) | {angle_str}")
        print(f"        源点: {oh['n_points']} 个")
    print(f"{'='*50}")
    print("  操作: 左键旋转 | 滚轮缩放 | Q 关闭")
    print(f"{'='*50}")

    vis.run()
    vis.destroy_window()

    # 5. 显示 matplotlib 截面形状图
    if show_shape_plot and shape_plots_data:
        plot_oblique_shapes(shape_plots_data, output_dir=output_dir)


def plot_oblique_shapes(
    shape_plots_data: List[Dict[str, Any]],
    output_dir: str = None,
):
    """
    用 matplotlib 绘制斜孔截面形状（2D 和 3D 两种视图）

    Args:
        shape_plots_data: show_oblique_visualization 收集的截面数据
        output_dir: 若指定，保存图像到文件
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    for data in shape_plots_data:
        idx = data['idx']
        shape_2d = data['shape_2d']
        shape_3d = data['shape_3d']
        entry = data['entry']
        exit_pt = data['exit']
        axis = data['axis']
        area = data['area']
        depth = data['depth']

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

        # ── 左图：2D 截面形状 ──
        if shape_2d:
            x2d = [p[0] for p in shape_2d]
            y2d = [p[1] for p in shape_2d]
            ax1.fill(x2d, y2d, alpha=0.3, color='C0', label='孔截面')
            ax1.plot(x2d + [x2d[0]], y2d + [y2d[0]], 'C0-', linewidth=2)
            ax1.plot(x2d[0], y2d[0], 'C0o', markersize=6, label='起点')
        cx, cy = 0.0, 0.0
        ax1.plot(cx, cy, 'r+', markersize=10, mew=2, label='孔轴')
        ax1.set_aspect('equal')
        ax1.set_title(f'斜孔 {idx+1}: 2D 截面形状 (area={area:.2f}mm²)')
        ax1.set_xlabel('U (mm)')
        ax1.set_ylabel('V (mm)')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # ── 右图：3D 形状 + 轴线 ──
        ax2 = fig.add_subplot(1, 2, 2, projection='3d')
        if shape_3d is not None and len(shape_3d) >= 3:
            xs = [p[0] for p in shape_3d] + [shape_3d[0][0]]
            ys = [p[1] for p in shape_3d] + [shape_3d[0][1]]
            zs = [p[2] for p in shape_3d] + [shape_3d[0][2]]
            ax2.plot(xs, ys, zs, 'C0-', linewidth=2, label='孔截面(3D)')
            ax2.plot(xs[:-1], ys[:-1], zs[:-1], 'C0o', markersize=3)

        # 入口→出口轴线
        ax2.plot([entry[0], exit_pt[0]],
                 [entry[1], exit_pt[1]],
                 [entry[2], exit_pt[2]],
                 'r--', linewidth=2.5, label=f'孔轴 (depth={depth:.1f}mm)')
        ax2.plot(entry[0], entry[1], entry[2], 'go', markersize=8, label='入口')
        ax2.plot(exit_pt[0], exit_pt[1], exit_pt[2], 'ro', markersize=8, label='出口')

        ax2.set_title(f'斜孔 {idx+1}: 3D 视图')
        ax2.set_xlabel('X (mm)')
        ax2.set_ylabel('Y (mm)')
        ax2.set_zlabel('Z (mm)')
        ax2.legend()

        plt.tight_layout()

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            save_path = os.path.join(output_dir, f'oblique_hole_{idx+1}_shape.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  [保存] 截面形状图 → {save_path}")

        plt.show()


# ── 兼容 ────────────────────────────────
def show_hole_visualization_legacy(
    o3d_mesh,
    classification: dict,
    title: str = "孔洞检测结果可视化",
):
    """
    使用 Open3D 传统 draw_geometries 的简化版本
    """
    bboxes = build_hole_bboxes(classification)
    geometries = []

    mesh = create_mesh_geometry(o3d_mesh)
    geometries.append(mesh)

    for bbox in bboxes:
        solid = _create_bbox_solid_from_center(bbox.center, bbox.size, bbox.color)
        geometries.append(solid)
        wireframe = create_bbox_wireframe_from_bbox(bbox)
        geometries.append(wireframe)

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=max(mesh.get_max_bound() - mesh.get_min_bound()) * 0.15,
    )
    geometries.append(axis)

    print(f"\n{'='*50}")
    print(f"  3D 可视化 - {title}")
    print(f"{'='*50}")
    print(f"  模型三角形: {len(o3d_mesh.triangles)}")
    print(f"  孔洞包围盒: {len(bboxes)} 个")
    print(f"    ■ 绿色: 通孔")
    print(f"    ■ 橙红: 盲孔")
    print(f"    ■ 蓝色: 对称盲孔")
    print(f"{'='*50}")

    o3d.visualization.draw_geometries(
        geometries,
        window_name=title,
        width=1280,
        height=720,
        point_show_normal=False,
        mesh_show_back_face=True,
    )


# ── 测试入口 ────────────────────────────────
if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from stl_loader import load_stl
    from slicer import slice_along_axis, generate_slice_heights, slice_range
    from contour_builder import merge_lines_to_polygons
    from axial_hole_detector import detect_axial_holes, classify_holes, print_hole_report

    numpy_mesh, o3d_mesh = load_stl(r'D:\Code\Test_SAMPLE\blind_hole.STL')
    bbox_dict = {
        'min_x': float(np.min(numpy_mesh.vectors[:, :, 0])),
        'max_x': float(np.max(numpy_mesh.vectors[:, :, 0])),
        'min_y': float(np.min(numpy_mesh.vectors[:, :, 1])),
        'max_y': float(np.max(numpy_mesh.vectors[:, :, 1])),
        'min_z': float(np.min(numpy_mesh.vectors[:, :, 2])),
        'max_z': float(np.max(numpy_mesh.vectors[:, :, 2])),
    }

    vectors = numpy_mesh.vectors
    min_h, max_h = bbox_dict['min_z'], bbox_dict['max_z']
    heights = generate_slice_heights(min_h, max_h, 0.5)

    layer_polygons = {}
    for h in heights:
        lines = slice_along_axis(vectors, h, 'z')
        result = merge_lines_to_polygons(lines)
        layer_polygons[h] = result['polygons']

    tracks = detect_axial_holes(layer_polygons, pos_tolerance=0.5)
    classification = classify_holes(tracks, model_z_range=(min_h, max_h))
    print_hole_report(classification)
    show_hole_visualization(o3d_mesh, classification)
