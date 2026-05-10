"""
主入口
演示从 STL 加载到切片完成再到孔洞检测的完整流程
所有输出在最后统一展示
"""
import os
import sys
import numpy as np
from typing import Dict, List, Any, Optional

# 确保能找到 flow 包中的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stl_loader import load_stl, summarize_mesh
from slicer import slice_along_axis, slice_range, generate_slice_heights
from slicer import slice_along_arbitrary_plane
from contour_builder import merge_lines_to_polygons, has_holes, count_holes
from axial_hole_detector import detect_axial_holes, classify_holes, print_hole_report
from oblique_hole_detector import detect_oblique_holes_v5, print_oblique_report_v5
from visualizer import show_hole_visualization, show_oblique_visualization
from oblique_hole_refiner import refine_all_oblique_holes, visualize_refined_hole_profile


def collect_axis_data(
    numpy_mesh,
    axis: str,
    step_mm: float,
    detect_holes: bool,
) -> Dict[str, Any]:
    """
    对单个轴执行切片，返回数据（不打印输出）

    Returns:
        dict with keys:
          'axis', 'heights', 'layer_polygons', 'bbox'
          if detect_holes: 'tracks', 'classification'
    """
    bbox = summarize_mesh(numpy_mesh)
    min_h, max_h = slice_range(bbox, axis)
    heights = generate_slice_heights(min_h, max_h, step_mm)
    vectors = numpy_mesh.vectors

    layer_polygons = {}
    from shapely.geometry import Polygon

    for h in heights:
        lines = slice_along_axis(vectors, h, axis)
        result = merge_lines_to_polygons(lines)
        layer_polygons[h] = result['polygons']

    data = {
        'axis': axis,
        'heights': heights,
        'layer_polygons': layer_polygons,
        'min_h': min_h,
        'max_h': max_h,
        'bbox': bbox,
    }

    if detect_holes:
        pos_tolerance = step_mm * 1.0
        min_depth = step_mm * 0.5

        tracks = detect_axial_holes(
            layer_polygons,
            pos_tolerance=pos_tolerance,
            area_tolerance=0.5,
            min_depth=min_depth,
            axis=axis,
        )

        if axis == 'z':
            model_z_range = (bbox['min_z'], bbox['max_z'])
        elif axis == 'y':
            model_z_range = (bbox['min_y'], bbox['max_y'])
        else:
            model_z_range = (bbox['min_x'], bbox['max_x'])

        classification = classify_holes(
            tracks, model_z_range=model_z_range, symmetry_tolerance=pos_tolerance,
        )

        data['tracks'] = tracks
        data['classification'] = classification

    return data


def build_report(
    axis_data_list: List[Dict[str, Any]],
    oblique_result: Optional[Dict[str, Any]],
    stl_path: str,
    step_mm: float,
) -> str:
    """
    构建最终报告文本
    """
    lines = []
    sep = "=" * 60

    lines.append(sep)
    lines.append(f"  STL 切片流水线 — 最终报告")
    lines.append(f"  文件: {stl_path}")
    lines.append(f"  步长: {step_mm}mm")
    lines.append(sep)

    # ── 1. 模型信息 ──
    if axis_data_list:
        bbox = axis_data_list[0]['bbox']
        lines.append(f"\n[模型信息]")
        lines.append(f"  尺寸: X={bbox['max_x'] - bbox['min_x']:.2f}mm "
                     f"Y={bbox['max_y'] - bbox['min_y']:.2f}mm "
                     f"Z={bbox['max_z'] - bbox['min_z']:.2f}mm")
        lines.append(f"  数据: {len(axis_data_list[0]['heights'])} 层切片")

    # ── 2. 各轴切片与孔洞 ──
    for data in axis_data_list:
        ax = data['axis'].upper()
        n_layers = len(data['layer_polygons'])
        lines.append(f"\n[{ax} 轴] {n_layers} 层切片")

        # 统计总孔洞数
        total_holes = 0
        for poly_list in data['layer_polygons'].values():
            for poly in poly_list:
                total_holes += len(poly.interiors)
        lines.append(f"  各层孔洞总数: {total_holes}")

        if 'classification' in data:
            clf = data['classification']
            s = clf.get('summary', {})
            lines.append(f"  孔洞轨迹: {s.get('total', 0)} 个")
            lines.append(f"    ├─ 通孔: {s.get('through', 0)}")
            lines.append(f"    ├─ 盲孔: {s.get('blind', 0)}")
            lines.append(f"    └─ 对称盲孔对: {s.get('dual_blind', 0)}")

            # 详细
            for t in clf.get('through_holes', []):
                lines.append(f"    ● 通孔 ID={t.id}: "
                             f"[{t.start_z:.2f}→{t.end_z:.2f}mm] "
                             f"深度={t.depth:.2f}mm 面积={t.area:.2f}mm²")
            for t in clf.get('blind_holes', []):
                lines.append(f"    ○ 盲孔 ID={t.id}: "
                             f"[{t.start_z:.2f}→{t.end_z:.2f}mm] "
                             f"深度={t.depth:.2f}mm 面积={t.area:.2f}mm²")
            for i, (a, b) in enumerate(clf.get('dual_blind_holes', [])):
                lines.append(f"    ◇ 对称盲孔对 {i+1}: "
                             f"A=[{a.start_z:.2f}→{a.end_z:.2f}] "
                             f"B=[{b.start_z:.2f}→{b.end_z:.2f}]")

    # ── 3. 斜孔检测（v5 格式）──
    if oblique_result and oblique_result['count'] > 0:
        lines.append(f"\n[斜孔检测] 共 {oblique_result['count']} 个")
        for i, oh in enumerate(oblique_result['oblique_holes']):
            direction = oh['axis']
            angles = oh['angles']

            lines.append(f"\n  ── 斜孔 {i+1} ──")
            lines.append(f"  方向: ({direction[0]:.3f}, {direction[1]:.3f}, {direction[2]:.3f})")
            lines.append(f"  与 X 轴夹角: {angles['x']:.1f}° | "
                         f"与 Y 轴夹角: {angles['y']:.1f}° | "
                         f"与 Z 轴夹角: {angles['z']:.1f}°")
            lines.append(f"  置信度: {oh['confidence']:.2f}")
            lines.append(f"  点数: {oh['n_points']} 个原始内环 | 覆盖 {oh['n_layers']} 层")
            lines.append(f"  来源轴分布: {oh['source_axes']}")
    elif oblique_result is not None:
        lines.append(f"\n[斜孔检测] 未发现斜孔")

    lines.append(f"\n{sep}")
    lines.append(f"  流水线完成!")
    lines.append(f"{sep}")

    return "\n".join(lines)


def run_pipeline(
    stl_path: str,
    axis: str = 'z',
    step_mm: float = 1.0,
    max_slices: int = 5,
    demo_arbitrary: bool = False,
    detect_holes: bool = False,
    visualize: bool = False,
    all_axes: bool = False,
    detect_oblique: bool = False,
    visualize_oblique: bool = False,
    oblique_min_angle: float = 5.0,
    oblique_min_confidence: float = 0.3,
    debug_oblique: bool = False,
    refine_oblique: bool = False,
):
    """
    运行完整切片流水线，最后统一输出报告
    """
    # Step 1: 加载
    numpy_mesh, o3d_mesh = load_stl(stl_path)

    axes_to_process = ['x', 'y', 'z'] if all_axes else [axis]

    # ── 2. 各轴切片 + 孔洞检测 ──
    axis_data_list = []
    silent = True  # 静默模式，不打印中间信息

    for current_axis in axes_to_process:
        data = collect_axis_data(numpy_mesh, current_axis, step_mm, detect_holes)
        axis_data_list.append(data)

    # ── 3. 斜孔检测（v5：全局 3D 原始内环质心聚类 + PCA）──
    oblique_result = None
    if detect_holes and detect_oblique and o3d_mesh is not None:
        # 构建 layer_polygons_by_axis
        layer_polygons_by_axis = {}
        for data in axis_data_list:
            ax = data['axis']
            layer_polygons_by_axis[ax] = data['layer_polygons']

        # 如果缺少某个轴，补全
        for missing_ax in ['x', 'y', 'z']:
            if missing_ax not in layer_polygons_by_axis:
                data = collect_axis_data(numpy_mesh, missing_ax, step_mm, detect_holes=True)
                layer_polygons_by_axis[missing_ax] = data['layer_polygons']

        oblique_result = detect_oblique_holes_v5(
            layer_polygons_by_axis=layer_polygons_by_axis,
            bbox=axis_data_list[0]['bbox'],
            min_angle=oblique_min_angle,
            min_confidence=oblique_min_confidence,
            cluster_eps=step_mm * 3.0,
            min_cluster_points=3,
            verbose=debug_oblique,
        )

    # ── 4a. 斜孔精确深度分析（沿法线连续切片追踪内环面积） ──
    if refine_oblique and oblique_result and oblique_result['count'] > 0 and o3d_mesh is not None:
        bbox = axis_data_list[0]['bbox']
        oblique_result = refine_all_oblique_holes(
            o3d_mesh, oblique_result, bbox,
            step_mm=step_mm * 0.3,  # 用更精细的步长做精炼切片
            padding=step_mm * 3.0,
            verbose=debug_oblique or True,
        )

    # ── 4b. 斜孔 3D 可视化（可选） ──
    if oblique_result and oblique_result['count'] > 0 and visualize_oblique:
        show_oblique_visualization(
            o3d_mesh, oblique_result,
            title=f"斜孔检测 - {os.path.basename(stl_path)}",
        )

    # ── 4c. 轴向孔洞 3D 可视化（可选） ──
    if detect_holes and visualize:
        all_classifications = [
            {'axis': d['axis'], 'classification': d['classification']}
            for d in axis_data_list if 'classification' in d
        ]
        if all_classifications:
            merged = {
                'through_holes': [],
                'blind_holes': [],
                'dual_blind_holes': [],
                'classified': True,
                'axes_detected': [c['axis'] for c in all_classifications],
            }
            for c in all_classifications:
                clf = c['classification']
                for h in clf.get('through_holes', []):
                    h.axis = c['axis']
                    merged['through_holes'].append(h)
                for h in clf.get('blind_holes', []):
                    h.axis = c['axis']
                    merged['blind_holes'].append(h)
                for a, b in clf.get('dual_blind_holes', []):
                    a.axis = c['axis']
                    b.axis = c['axis']
                    merged['dual_blind_holes'].append((a, b))
            merged['summary'] = {
                'total': (len(merged['through_holes']) + len(merged['blind_holes'])
                          + len(merged['dual_blind_holes']) * 2),
                'through': len(merged['through_holes']),
                'blind': len(merged['blind_holes']),
                'dual_blind': len(merged['dual_blind_holes']),
            }
            show_hole_visualization(o3d_mesh, merged,
                                    title=f"三轴孔洞检测 - {os.path.basename(stl_path)}")

    # ── 5. 任意方向切片（可选） ──
    if demo_arbitrary and o3d_mesh is not None:
        demo_arbitrary_slicing(o3d_mesh, normal=[1.0, 1.0, 0.0], slice_count=3)

    # ── 6. 最终统一报告 ──
    report = build_report(axis_data_list, oblique_result, stl_path, step_mm)
    print(report)


def demo_arbitrary_slicing(o3d_mesh, normal: list = None, slice_count: int = 3):
    """
    演示沿任意方向切片的流程
    """
    if normal is None:
        normal = np.array([1.0, 1.0, 0.0])
    normal = np.array(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)

    bbox = o3d_mesh.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = bbox.get_max_extent()

    print(f"\n{'='*50}")
    print(f"[任意方向切片] 法向量: ({normal[0]:.3f}, {normal[1]:.3f}, {normal[2]:.3f})")
    print(f"  中心: ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})")
    print(f"  范围: {extent:.2f}mm")
    print(f"{'='*50}")

    offsets = np.linspace(-extent * 0.3, extent * 0.3, slice_count)
    for i, offset in enumerate(offsets):
        plane_origin = center + normal * offset
        chains_3d, chains_2d = slice_along_arbitrary_plane(o3d_mesh, plane_origin, normal)
        result = merge_lines_to_polygons(chains_2d)
        polygons = result['polygons']
        hole_count = count_holes(polygons)
        print(f"  切片 {i+1} @ offset={offset:6.2f}mm | "
              f"多边形={len(polygons):2d} | 孔洞={hole_count:2d}")

    print(f"\n[任意方向切片] 完成")


# ── 命令行入口 ──────────────────────────────────
if __name__ == '__main__':
    import argparse

    TEST_MODELS = {
        "base": r"D:\Code\Test_SAMPLE\base.stl",
        "body": r"D:\Code\Test_SAMPLE\Body.stl",
        "cone": r"D:\Code\Test_SAMPLE\Cone.stl",
        "mask": r"D:\Code\Test_SAMPLE\Mask.stl",
        "哨戒塔": r"D:\Code\Test_SAMPLE\哨戒塔白.stl",
        "前红罩": r"D:\Code\Test_SAMPLE\前红罩.stl",
        "座椅": r"D:\Code\Test_SAMPLE\座椅.stl",
        "MutilHoles": r"D:\Code\Test_SAMPLE\MutilHoles.STL",
        "hole_on_slope": r"D:\Code\Test_SAMPLE\hole_on_slope.STL",
        "multi_hole": r"D:\Code\Test_SAMPLE\multi-hole_on_slope.STL",
        "spiral_tube": r"D:\Code\Test_SAMPLE\spiral_tube.STL",
        "rebuild": r"D:\Code\Test_SAMPLE\rebuild.STL",
        "pipe": r"D:\Code\Test_SAMPLE\3-way_pipe_y_connector(bambu).stl",
        "truck": r"D:\Code\Test_SAMPLE\truck-bin.stl",
        "cylinder": r"D:\Code\Test_SAMPLE\blind_hole.STL",
        "U_Tube": r"D:\Code\Test_SAMPLE\U-Tube.STL",
        "机械腿": r"D:\Code\Test_SAMPLE\机械腿合件试样4.stl",
        "中继器底": r"D:\Code\Test_SAMPLE\中继器（底座上半）（47cm）.stl",
        "中继器上": r"D:\Code\Test_SAMPLE\中继器（上段2下半）.stl",
        "blind_hole": r"D:\Code\Test_SAMPLE\blind_hole.STL",
    }

    parser = argparse.ArgumentParser(description="STL 切片流水线 — 最后统一输出")
    parser.add_argument("stl_path", nargs="?", default=None,
                        help="STL 文件路径（或使用 --model 选择预置模型）")
    parser.add_argument("--model", choices=list(TEST_MODELS.keys()),
                        default="body",
                        help="预置测试模型名称 (默认: body)")
    parser.add_argument("--axis", default="z", choices=['x', 'y', 'z'],
                        help="切片轴 (默认: z)")
    parser.add_argument("--step", type=float, default=1.0,
                        help="切片步长 mm (默认: 1.0)")
    parser.add_argument("--slices", type=int, default=10,
                        help="显示层数 (默认: 10, 仅 --arbitrary 有效)")
    parser.add_argument("--arbitrary", action="store_true",
                        help="是否同时展示任意方向切片")
    parser.add_argument("--holes", action="store_true",
                        help="执行轴向孔洞检测与分类")
    parser.add_argument("--visualize", action="store_true",
                        help="打开 3D 可视化窗口（需 --holes）")
    parser.add_argument("--all-axes", action="store_true",
                        help="对 X/Y/Z 三个轴都执行切片 + 孔洞检测（替代 --axis）")
    parser.add_argument("--oblique", action="store_true",
                        help="从 X/Y/Z 三轴盲孔中 PCA 推断斜孔（需 --holes 和 --all-axes）")
    parser.add_argument("--oblique-min-angle", type=float, default=5.0,
                        help="斜孔 PCA 与源轴最小夹角，小于此值忽略 (默认: 5°)")
    parser.add_argument("--oblique-min-confidence", type=float, default=0.3,
                        help="PCA 置信度阈值 (默认: 0.3)")
    parser.add_argument("--visualize-oblique", action="store_true",
                        help="打开 3D 窗口可视化斜孔（需 --oblique）")
    parser.add_argument("--debug-oblique", action="store_true",
                        help="打印斜孔推断的中间步骤（用于调试）")
    parser.add_argument("--refine-oblique", action="store_true",
                        help="沿斜孔法线做连续切片分析，精炼斜孔的深度和截面形状（需 --oblique）")

    args = parser.parse_args()

    if args.stl_path:
        stl_path = args.stl_path
    else:
        stl_path = TEST_MODELS.get(args.model)
        if not stl_path:
            print(f"错误: 未知模型 '{args.model}'")
            sys.exit(1)

    if not os.path.exists(stl_path):
        print(f"错误: 找不到文件 {stl_path}")
        print(f"可用的预置模型: {', '.join(TEST_MODELS.keys())}")
        print("或直接指定 STL 文件路径作为参数")
        sys.exit(1)

    run_pipeline(
        stl_path=stl_path,
        axis=args.axis,
        step_mm=args.step,
        max_slices=args.slices if hasattr(args, 'slices') else 10,
        demo_arbitrary=args.arbitrary,
        detect_holes=args.holes,
        visualize=args.visualize,
        all_axes=args.all_axes,
        detect_oblique=args.oblique,
        visualize_oblique=args.visualize_oblique,
        oblique_min_angle=args.oblique_min_angle,
        oblique_min_confidence=args.oblique_min_confidence,
        debug_oblique=args.debug_oblique,
        refine_oblique=args.refine_oblique,
    )
