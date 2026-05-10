"""
斜孔精确深度与形状分析器
沿斜孔法线方向做连续切片，追踪内环面积变化，精确确定深度和截面形状

核心思路（取自 utils/find_hole_on_slope.py 的方案A）：
  1. 已有斜孔的 3D 质心 (center_3d) 和轴线方向 (axis)
  2. 沿轴线方向在质心两侧做一系列平行切片
  3. 对每个切片重建轮廓，寻找与质心匹配的内环
  4. 追踪内环面积变化 → 从出现到消失 = 孔洞深度
  5. 内环形状 = 孔洞在法向截面上的真实形状
"""
import numpy as np
from shapely.geometry import Polygon, Point, LineString
from shapely.ops import unary_union
from typing import Dict, List, Any, Optional, Tuple
import os
import io
import sys

# 修复 Windows GBK 编码问题
if sys.stdout.encoding and sys.stdout.encoding.upper() != 'UTF-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from slicer import slice_along_arbitrary_plane


def chains_to_polygons(chains_2d, close_tolerance=1e-3):
    """
    将 slice_along_arbitrary_plane 返回的已连接链 LineString 直接构建为多边形。
    不经过 merge_lines_to_polygons 的重连接过程，避免不同链端点被错误合并。

    Args:
        chains_2d: list[LineString]，来自 slice_along_arbitrary_plane 的 2D 链
        close_tolerance: 闭合判断容差

    Returns:
        list[Polygon]: 闭合的多边形列表
    """
    from shapely.geometry import Polygon
    polygons = []
    for chain in chains_2d:
        coords = list(chain.coords)
        if len(coords) < 3:
            continue
        first, last = coords[0], coords[-1]
        gap = ((first[0] - last[0])**2 + (first[1] - last[1])**2)**0.5
        if gap > close_tolerance:
            # 未闭合链：尝试强制闭合
            coords = coords + [coords[0]]
        try:
            poly = Polygon(coords)
            if poly.is_valid and poly.area > 1e-8:
                polygons.append(poly)
            else:
                fixed = poly.buffer(0)
                if fixed.geom_type == 'Polygon' and fixed.area > 1e-8:
                    polygons.append(fixed)
        except Exception:
            pass
    return polygons


def _build_hole_nesting(polygons):
    """
    对平面多边形列表构建嵌套关系（外环+内环）。
    面积最大的作为外环，完全在其内部的多边形作为内环。

    Args:
        polygons: list[Polygon] 平面多边形

    Returns:
        list[Polygon]: 带内环的多边形列表
    """
    if len(polygons) <= 1:
        return polygons

    sorted_polys = sorted(polygons, key=lambda p: p.area, reverse=True)
    used = [False] * len(sorted_polys)
    result = []

    for i, outer in enumerate(sorted_polys):
        if used[i]:
            continue
        interiors = []
        used[i] = True
        for j, inner in enumerate(sorted_polys):
            if used[j] or i == j:
                continue
            if outer.contains(inner) and not outer.equals(inner):
                interiors.append(inner.exterior)
                used[j] = True
        try:
            poly = Polygon(outer.exterior, interiors)
            if poly.is_valid:
                result.append(poly)
            else:
                fixed = poly.buffer(0)
                if fixed.geom_type == 'Polygon':
                    result.append(fixed)
                else:
                    result.append(outer)
                    for ring in interiors:
                        result.append(Polygon(ring))
        except Exception:
            result.append(outer)
            for ring in interiors:
                result.append(Polygon(ring))

    for i, poly in enumerate(sorted_polys):
        if not used[i]:
            result.append(poly)

    return result


def match_interior_ring(
    polygons: List[Polygon],
    query_x: float,
    query_y: float,
    max_distance: float = 2.0,
) -> Optional[Tuple[Polygon, List]]:
    """
    在重建的多边形列表中，找到与查询点最匹配的孔截面

    策略（优先级）：
      1. 内环：找包含查询点的多边形中的内环，或最近的内环
      2. 直接包含：如果查询点落在某个外环多边形内部（非内环），该多边形本身就是孔截面
      3. 最近多边形形心：找距离查询点最近的多边形（面积排序，取小者）

    Args:
        polygons: 轮廓重建结果的多边形列表
        query_x, query_y: 查询点在切平面上的 2D 坐标
        max_distance: 最大匹配距离

    Returns:
        (匹配的 Polygon, 坐标列表) or None
    """
    query = Point(query_x, query_y)
    query_buf = query.buffer(max_distance * 0.5)

    # ── 策略 1：内环匹配 ──
    best_interior = None
    best_interior_dist = float('inf')
    for poly in polygons:
        for interior in poly.interiors:
            hole_coords = list(interior.coords)
            if len(hole_coords) < 3:
                continue
            hole_poly = Polygon(hole_coords)
            # 检查查询点是否在内环内部
            if hole_poly.contains(query):
                return (hole_poly, hole_coords)
            centroid = hole_poly.centroid
            dist = centroid.distance(query)
            if dist < best_interior_dist and dist < max_distance:
                best_interior_dist = dist
                best_interior = (hole_poly, hole_coords)

    if best_interior is not None:
        return best_interior

    # ── 策略 2：查询点直接落在某个多边形外环内部 ──
    # 优先检查该多边形是否存在内环：如果有内环，说明查询点在"外环-内环"的环状区域中，
    # 此时取最靠近查询点的**内环**作为孔截面（外环是模型外轮廓，内环才是孔）
    for poly in polygons:
        if poly.contains(query) and poly.interiors:
            # 有内环 → 查询点落在外环与内环之间的环状区域
            # 找该外环中离查询点最近的内环
            best_interior = None
            best_dist = float('inf')
            for ring in poly.interiors:
                hp = Polygon(ring.coords)
                cent = hp.centroid
                dist = cent.distance(query)
                if dist < best_dist and dist < max_distance:
                    best_dist = dist
                    best_interior = (hp, list(ring.coords))
            if best_interior is not None:
                return best_interior
            # 所有内环都太远：退回到外环本身（可能是厚壁孔的孔壁截面）
            return (poly, list(poly.exterior.coords))

    # （盲孔截面与模型外表面打通时，孔截面可能以无内环的多边形形式出现）
    candidates = []
    for poly in polygons:
        if poly.contains(query):
            # 孔截面应是有一定面积的
            if poly.area > 0.01:
                candidates.append(poly)
    if candidates:
        # 多个多边形包含查询点时，取面积最小的（最可能是孔腔，不是模型外轮廓）
        candidates.sort(key=lambda p: p.area)
        best = candidates[0]
        return (best, list(best.exterior.coords))

    # ── 策略 3：找所有多边形中离查询点最近的形心 ──
    # 排除面积过大的（很可能是模型外轮廓）
    all_polys = []
    for poly in polygons:
        centroid = poly.centroid
        dist = centroid.distance(query)
        if dist < max_distance and poly.area < 50.0 and poly.area > 0.01:
            all_polys.append((dist, poly.area, poly))
    if all_polys:
        all_polys.sort(key=lambda x: (x[0], x[1]))  # 近→远，小面积优先
        best = all_polys[0][2]
        return (best, list(best.exterior.coords))

    return None


def refine_oblique_hole(
    o3d_mesh,
    hole_info: Dict[str, Any],
    model_bbox: Dict[str, float],
    step_mm: float = 0.2,
    padding: float = 2.0,
    max_distance: float = 3.0,
    min_slice_thickness: float = 0.1,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    对单个斜孔进行沿法向的连续切片分析，获得精确深度和截面形状

    Args:
        o3d_mesh: Open3D TriangleMesh
        hole_info: 斜孔信息字典，需包含 'center_3d', 'axis', 'n_points'
        model_bbox: 模型包围盒 {min_x, max_x, min_y, max_y, min_z, max_z}
        step_mm: 切片步长 (mm)
        padding: 沿轴线在中心两侧的扩展范围 (mm)
        max_distance: 内环匹配的最大距离
        min_slice_thickness: 最小切片厚度（用于判定切片是否有效）
        verbose: 是否打印详细信息

    Returns:
        dict: {
            'success': bool,
            'depth': float,          # 孔洞深度 (mm)
            'start_offset': float,   # 起始偏移
            'end_offset': float,     # 结束偏移
            'max_area': float,       # 最大截面积
            'slices': list,          # 每一层切片数据
            'shape_2d': list,        # 最大截面的 2D 轮廓坐标
            'entry_centroid_3d': np.ndarray,  # 孔口 3D 质心
            'exit_centroid_3d': Optional[np.ndarray],  # 孔底 3D 质心（通孔时是孔出口）
            'is_through': bool,      # 是否贯穿
        }
    """
    center = np.array(hole_info['center_3d'], dtype=float)
    axis = np.array(hole_info['axis'], dtype=float)
    axis = axis / np.linalg.norm(axis)

    if verbose:
        print(f"    [斜孔精炼] 中心=({center[0]:.2f},{center[1]:.2f},{center[2]:.2f}) "
              f"轴=({axis[0]:.3f},{axis[1]:.3f},{axis[2]:.3f})")

    # ── 计算搜索范围 ──
    # 沿轴线方向两端各扩展 padding mm
    # padding 如果 <= 2 则视为相对值（占最大尺寸的比例），否则视为绝对值
    max_extent = max(
        model_bbox['max_x'] - model_bbox['min_x'],
        model_bbox['max_y'] - model_bbox['min_y'],
        model_bbox['max_z'] - model_bbox['min_z'],
    )
    if padding <= 2.0:
        # 相对比例模式：padding 解释为占最大尺寸的比例
        search_radius = max_extent * padding * 0.5
    else:
        # 绝对值模式：取 padding 和模型尺寸 1.5 倍中的较小值
        search_radius = min(padding, max_extent * 1.5)

    # 生成切片偏移序列：从 -search_radius 到 +search_radius
    offsets = np.arange(-search_radius, search_radius + step_mm * 0.5, step_mm)

    # ── 建立切平面的局部 2D 基 (U, V) ──
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(axis, world_up)) > 0.99:
        world_up = np.array([1.0, 0.0, 0.0])
    u_basis = np.cross(axis, world_up)
    u_basis = u_basis / np.linalg.norm(u_basis)
    v_basis = np.cross(axis, u_basis)
    v_basis = v_basis / np.linalg.norm(v_basis)

    # 将斜孔质心投影到切平面原点
    proj_x = 0.0  # 质心在 U-V 平面上的投影为原点 (0,0)
    proj_y = 0.0

    # ── 逐层切片 ──
    slice_results = []
    valid_slices = []  # 成功匹配到内环的切片

    for offset in offsets:
        plane_origin = center + axis * offset
        chains_3d, chains_2d = slice_along_arbitrary_plane(o3d_mesh, plane_origin, axis)

        if not chains_2d:
            continue

        # 重建轮廓：直接用 chains_to_polygons 处理已连接的链，避免 merge_lines_to_polygons 的端点错误合并
        flat_polys = chains_to_polygons(chains_2d)
        polygons = _build_hole_nesting(flat_polys)

        # 匹配内环：始终在 UV 原点 (0,0) 搜索
        # 盲孔截面质心始终位于原点附近（因为中心点就是孔的 3D 质心），
        # 使用前一层质心做连续性追踪反而会被外轮廓污染（大面积外环在原点附近也有质心）
        search_x = proj_x
        search_y = proj_y
        match = match_interior_ring(polygons, search_x, search_y, max_distance=max_distance)
        
        # 后备方案：如果闭合多边形无内环，用 chains_2d 中离 (0,0) 最近的点集估算孔洞截面
        if match is None and len(chains_2d) > 0:
            all_pts = []
            for cl in chains_2d:
                all_pts.extend(cl.coords)
            if all_pts and len(all_pts) >= 4:
                pts_arr = np.array(all_pts)
                from sklearn.cluster import DBSCAN
                # 用小 eps 分离外轮廓和孔洞细节
                cluster = DBSCAN(eps=1.5, min_samples=3).fit(pts_arr)
                labels = set(cluster.labels_)
                labels.discard(-1)
                candidates = []
                for lbl in labels:
                    mask = cluster.labels_ == lbl
                    cluster_pts = pts_arr[mask]
                    centroid = cluster_pts.mean(axis=0)
                    dist = np.linalg.norm(centroid)
                    if dist < max_distance * 1.5 and len(cluster_pts) >= 3:
                        from scipy.spatial import ConvexHull
                        try:
                            hull = ConvexHull(cluster_pts)
                            hole_coords = cluster_pts[hull.vertices].tolist()
                            hole_poly = Polygon(hole_coords)
                            if hole_poly.is_valid and hole_poly.area > 0.01:
                                # 孔洞候选：距离 (0,0) 近且面积适中
                                # 外轮廓（面积最大的）即使经过 (0,0) 附近也是因为斜切截面大，不选
                                candidates.append({
                                    'dist': dist, 'area': hole_poly.area,
                                    'poly': hole_poly, 'coords': hole_coords,
                                    'n_pts': len(cluster_pts),
                                })
                        except Exception:
                            continue
                if candidates:
                    # 优先级：距离 (0,0) 最近 → 面积最小（孔洞通常比外轮廓小）
                    candidates.sort(key=lambda c: (c['dist'], c['area']))
                    # 排除面积过大的候选（很可能是外轮廓）
                    best = candidates[0]
                    if best['area'] < 30.0:  # 硬限制 < 30mm² 才视为孔洞
                        match = (best['poly'], best['coords'])
                        if verbose:
                            print(f"      [后备] DBSCAN→凸包: {best['n_pts']} pt, "
                                  f"dist={best['dist']:.2f}, area={best['area']:.2f}")

        slice_data = {
            'offset': float(offset),
            'has_match': match is not None,
            'hole_poly': None,
            'hole_coords': None,
            'area': 0.0,
            'n_polygons': len(polygons),
        }

        if match is not None:
            hole_poly, hole_coords = match
            slice_data['hole_poly'] = hole_poly
            slice_data['hole_coords'] = hole_coords
            slice_data['area'] = hole_poly.area
            valid_slices.append(slice_data)

        slice_results.append(slice_data)

    # ── 过滤：只保留面积符合孔洞量级的切片（排除外壳截面） ──
    hole_slices = [s for s in valid_slices if s['area'] < 30.0]

    if not hole_slices:
        # 回退：如果没有切片满足面积约束，接受全部 valid_slices
        hole_slices = valid_slices

    if not hole_slices:
        if verbose:
            print(f"    [斜孔精炼] FAIL: 未在任何切片中匹配到内环")
        return {
            'success': False,
            'depth': 0.0,
            'start_offset': 0.0,
            'end_offset': 0.0,
            'max_area': 0.0,
            'slices': slice_results,
            'shape_2d': [],
            'entry_centroid_3d': center,
            'exit_centroid_3d': None,
            'is_through': False,
        }

    # ── 分析内环面积变化序列 ──
    # 找面积最大的切片（孔洞中部）
    hole_slices.sort(key=lambda s: s['offset'])
    areas = [s['area'] for s in hole_slices]
    offsets_s = [s['offset'] for s in hole_slices]

    max_area_idx = int(np.argmax(areas))
    max_area = areas[max_area_idx]
    max_offset = offsets_s[max_area_idx]

    # 从最大面积处向两侧追踪，找到面积开始显著减小的边界
    area_threshold = max_area * 0.15  # 面积小于最大面积的15%视为边界

    start_idx = max_area_idx
    while start_idx > 0 and areas[start_idx - 1] > area_threshold:
        start_idx -= 1

    end_idx = max_area_idx
    while end_idx < len(areas) - 1 and areas[end_idx + 1] > area_threshold:
        end_idx += 1

    start_offset = offsets_s[start_idx]
    end_offset = offsets_s[end_idx]
    depth = end_offset - start_offset

    # 判断是否为通孔：如果深度接近模型尺寸，视为通孔
    is_through = depth > max_extent * 0.8

    # ── 取最大面积层的形状作为孔洞截面 ──
    max_slice = hole_slices[max_area_idx]
    shape_2d = max_slice['hole_coords']
    centroid_2d = max_slice['hole_poly'].centroid if max_slice['hole_poly'] else Point(0, 0)

    # 将 2D 形状重投影到 3D
    shape_3d = []
    for x, y in shape_2d:
        pt_3d = center + axis * max_offset + x * u_basis + y * v_basis
        shape_3d.append(tuple(pt_3d))

    # 孔口/孔底 3D 质心
    entry_offset = offsets_s[start_idx]
    exit_offset = offsets_s[end_idx]
    entry_centroid_3d = center + axis * entry_offset
    exit_centroid_3d = center + axis * exit_offset

    if verbose:
        print(f"    [斜孔精炼] OK: 成功")
        print(f"      深度: {depth:.2f}mm [{start_offset:.2f} -> {end_offset:.2f}]")
        print(f"      最大截面积: {max_area:.2f}mm2")
        print(f"      有效切片数: {len(valid_slices)}/{len(slice_results)}")
        print(f"      贯穿孔: {'YES' if is_through else 'NO'}")

    return {
        'success': True,
        'depth': float(depth),
        'start_offset': float(start_offset),
        'end_offset': float(end_offset),
        'max_area': float(max_area),
        'slices': slice_results,
        'shape_2d': shape_2d,
        'shape_3d': shape_3d,
        'entry_centroid_3d': entry_centroid_3d,
        'exit_centroid_3d': exit_centroid_3d,
        'is_through': is_through,
    }


def refine_all_oblique_holes(
    o3d_mesh,
    oblique_result: Dict[str, Any],
    model_bbox: Dict[str, float],
    step_mm: float = 0.2,
    padding: float = 2.0,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    对所有斜孔执行精确深度分析

    Args:
        o3d_mesh: Open3D TriangleMesh
        oblique_result: detect_oblique_holes_v5() 的结果
        model_bbox: 模型包围盒
        step_mm: 切片步长
        padding: 搜索范围扩展
        verbose: 是否打印信息

    Returns:
        dict: 更新后的 oblique_result（每个斜孔添加 'refined' 字段）
    """
    oholes = oblique_result.get('oblique_holes', [])

    if verbose:
        print(f"\n{'='*50}")
        print(f"  斜孔精确深度分析")
        print(f"  共 {len(oholes)} 个斜孔 | 步长={step_mm}mm | 扩展={padding}mm")
        print(f"{'='*50}")

    refined_count = 0
    for idx, oh in enumerate(oholes):
        if verbose:
            print(f"\n  ── 斜孔 {idx+1}/{len(oholes)} ──")

        refined = refine_oblique_hole(
            o3d_mesh, oh, model_bbox,
            step_mm=step_mm,
            padding=padding,
            verbose=verbose,
        )
        oh['refined'] = refined
        if refined['success']:
            refined_count += 1

    oblique_result['refined_count'] = refined_count

    if verbose:
        print(f"\n{'='*50}")
        print(f"  斜孔精炼完成: {refined_count}/{len(oholes)} 个成功")
        print(f"{'='*50}")

    return oblique_result


def visualize_refined_hole_profile(
    refined_result: Dict[str, Any],
    ax=None,
):
    """
    绘制斜孔精炼结果的面积-深度曲线

    Args:
        refined_result: refine_oblique_hole() 的返回结果
        ax: matplotlib Axes，None 则创建新图
    """
    import matplotlib.pyplot as plt

    if not refined_result['success']:
        print("  无有效数据可绘制")
        return

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    # 提取有效切片的面积-偏移数据
    offsets = []
    areas = []
    for s in refined_result['slices']:
        if s['has_match']:
            offsets.append(s['offset'])
            areas.append(s['area'])

    if not offsets:
        return

    ax.plot(offsets, areas, 'b-o', markersize=4, linewidth=1.5)
    ax.axvline(refined_result['start_offset'], color='g', linestyle='--',
               label=f"入口: {refined_result['start_offset']:.2f}mm")
    ax.axvline(refined_result['end_offset'], color='r', linestyle='--',
               label=f"出口: {refined_result['end_offset']:.2f}mm")
    ax.axhline(refined_result['max_area'] * 0.15, color='gray', linestyle=':',
               label="15% 阈值")

    ax.set_xlabel("沿法线偏移 (mm)")
    ax.set_ylabel("孔洞截面积 (mm²)")
    ax.set_title(f"斜孔截面面积变化 | 深度={refined_result['depth']:.2f}mm")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
