"""
斜孔检测器（v5：全局 3D 原始内环质心聚类 + 最小二乘直线拟合）
============================================================
核心思想：
  1. 从三轴切片中收集**所有原始内环（interior rings）的质心**，映射到全局 3D 坐标
  2. 在 3D 空间中做密度聚类（DBSCAN），将属于同一物理孔的点聚合在一起
  3. 对每个聚类的点做最小二乘 3D 直线拟合（PCA: 始终取 Vt[0]）
  4. 如果拟合方向与任意全局坐标轴的最大夹角 > threshold → 斜孔

修正历史：
  v5.1（2026-05-10）:
    - 移除 linearity_threshold / planarity / coord_aligned / cross_axes 分支逻辑
    - 始终使用 Vt[0]（最小二乘方向）
    - 对小簇（n≤6）和大簇统一处理，不再按 S0/S1 做分支判断
    - 添加详细的 3D 坐标 debug 输出，方便对照 3D 视图验证

用法：
    from oblique_hole_detector import detect_oblique_holes_v5
    result = detect_oblique_holes_v5(layer_polygons_by_axis, bbox)
"""
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from shapely.geometry import Polygon
from collections import defaultdict


# ── 3D 坐标映射表 ─────────────────────────────────
_AXIS_MAP = {
    'z': {'dim0': 0, 'dim1': 1, 'height_dim': 2},
    'x': {'dim0': 1, 'dim1': 2, 'height_dim': 0},
    'y': {'dim0': 0, 'dim1': 2, 'height_dim': 1},
}


def _to_3d(poly_x: float, poly_y: float, height: float, source_axis: str) -> Tuple[float, float, float]:
    """将切片平面的 2D 坐标 + 层高 → 全局 3D 坐标"""
    m = _AXIS_MAP[source_axis]
    pt = [0.0, 0.0, 0.0]
    pt[m['dim0']] = poly_x
    pt[m['dim1']] = poly_y
    pt[m['height_dim']] = height
    return tuple(pt)


def _track_to_3d_points(track: Any, source_axis: str) -> np.ndarray:
    """
    将 HoleTrack 的形心轨迹转换为 3D 点云

    Args:
        track: HoleTrack 实例（有 trace_centroids, trace_heights）
        source_axis: 切片源轴

    Returns:
        (N, 3) ndarray, 全局 3D 坐标
    """
    pts = []
    for (cx, cy), h in zip(track.trace_centroids, track.trace_heights):
        pt = _to_3d(cx, cy, h, source_axis)
        pts.append(pt)
    return np.array(pts)


def fit_line_least_squares(
    points: np.ndarray,
    obj_center: Optional[np.ndarray] = None,
    source_axes: Optional[List[str]] = None,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    对 3D 点云做最小二乘直线拟合（PCA，根据点云形态智能选择主成分方向）
    
    数学原理：
      - 对于**线形点云**（所有点沿一条直线散布）→ 取 Vt[0]（最大方差方向 = 直线方向）
      - 对于**V形点云**（两个臂从根部向不同方向延伸）→ 取 Vt[1]（V的对称轴方向）
    
    判断依据：
      - 如果簇来自多个切片轴（跨轴）且 S0/S1 < 4 → 判定为V形，取 Vt[1]
      - 否则 → 取 Vt[0]
    
    参数：
        points: (N, 3) 点云
        obj_center: (3,) 模型中心，用于朝向矫正
        source_axes: [str], 每个点对应的来源轴列表（如 ['x','x','y','y',...]）
                     用于判断是否为跨轴V形
    
    返回：
        axis: (3,) 单位方向向量
        confidence: 0~1 置信度（基于均方残差）
        center: (3,) 质心
    """
    n = len(points)
    if n < 2:
        return np.array([0, 0, 1]), 0.0, np.zeros(3)
    
    center = points.mean(axis=0)
    
    if n == 2:
        axis = points[1] - points[0]
        norm = np.linalg.norm(axis)
        if norm < 1e-10:
            return np.array([0, 0, 1]), 0.0, center
        axis = axis / norm
        confidence = 0.5
        if obj_center is not None:
            vec_from_center = center - obj_center
            if np.dot(axis, vec_from_center) < 0:
                axis = -axis
        return axis, confidence, center
    
    # ── SVD 求主成分 ──
    centered = points - center
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    
    # ── 判断点云形态：线形 vs V形 ──
    # V形特征：跨轴（点来自多个切片轴）且 S0/S1 < 4
    is_v_shape = False
    if source_axes is not None and len(source_axes) >= 4:
        unique_axes = set(source_axes)
        if len(unique_axes) >= 2:  # 跨轴
            s0 = S[0] if len(S) > 0 else 1
            s1 = S[1] if len(S) > 1 else 0
            s0_s1_ratio = s0 / (s1 + 1e-10)
            if s0_s1_ratio < 4.0:  # V形：两个奇异值相近
                is_v_shape = True
    
    if is_v_shape:
        # V形点云 → 取 Vt[1]（对称轴方向）
        axis = Vt[1].copy()
    else:
        # 线形点云 → 取 Vt[0]（最大方差方向）
        axis = Vt[0].copy()
    
    norm = np.linalg.norm(axis)
    if norm < 1e-10:
        axis = np.array([0, 0, 1])
    else:
        axis = axis / norm
    
    # ── 置信度 ──
    # 对线形点云：基于点到直线的残差（越小越可信）
    # 对V形点云：基于S0/S1比值（接近2~4表示对称性好）
    total_spread = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    
    if is_v_shape:
        # V形：对称轴不期望点在直线上，而是期望两个臂在Vt[0]上对称分开
        # 用 S1/(S0+S1) 衡量"对称性"——越接近0.5→越接近正方形S0=S1(不好)
        # 实际V形：S0≈2.9, S1≈1.0 → S0/S1≈2~3 表示两个臂清晰
        s0_s1 = s0 / (s1 + 1e-10)
        # 最佳V形区间 2.0~3.5 (两个臂清晰分开)
        if s0_s1 < 2.0:
            # 太接近圆形 → 低置信
            v_conf = s0_s1 / 2.0
        elif s0_s1 > 3.5:
            # 已经接近线形 → 低置信(V形特征不明显)
            v_conf = 3.5 / s0_s1
        else:
            v_conf = 1.0
        confidence = np.clip(v_conf, 0.0, 1.0)
    else:
        # 线形：残差占比越小越好
        if total_spread < 1e-10 or n < 3:
            confidence = 0.2
        else:
            proj_lens = centered @ axis  # (N,) 投影长度
            proj_pts = np.outer(proj_lens, axis)  # (N, 3) 投影点
            residuals = centered - proj_pts  # (N, 3) 残差向量
            rms_error = np.sqrt(np.mean(np.sum(residuals**2, axis=1)))
            relative_error = rms_error / (total_spread + 1e-10)
            confidence = np.exp(-relative_error * 3.0)
            confidence = np.clip(confidence, 0.0, 1.0)
    
    # ── 朝向矫正：确保孔轴指向模型外部 ──
    if obj_center is not None:
        vec_from_obj_center = center - obj_center
        if np.dot(axis, vec_from_obj_center) < 0:
            axis = -axis
    
    # ── Debug 输出 ──
    s0 = S[0] if len(S) > 0 else 0
    s1 = S[1] if len(S) > 1 else 0
    s2 = S[2] if len(S) > 2 else 0
    suffix = " [V形→取Vt[1]]" if is_v_shape else " [线形→取Vt[0]]"
    if is_v_shape:
        s0_s1 = s0 / (s1 + 1e-10)
        extra = f"S0/S1={s0_s1:.2f} V形对称性_conf={confidence:.3f}"
    else:
        proj_lens_dbg = centered @ axis
        proj_pts_dbg = np.outer(proj_lens_dbg, axis)
        residuals_dbg = centered - proj_pts_dbg
        rms_error_dbg = np.sqrt(np.mean(np.sum(residuals_dbg**2, axis=1)))
        extra = f"rms_err={rms_error_dbg:.4f} 置信={confidence:.3f}"
    print(f"    [DEBUG 最小二乘] n={n} S=({s0:.4f},{s1:.4f},{s2:.4f}) "
          f"Vt[0]=({Vt[0][0]:.4f},{Vt[0][1]:.4f},{Vt[0][2]:.4f}) "
          f"选={axis[0]:.4f},{axis[1]:.4f},{axis[2]:.4f}{suffix} "
          f"{extra}")
    print(f"    [DEBUG 点云] 所有 3D 坐标:")
    for i, p in enumerate(points):
        ax_tag = f" [{source_axes[i]}]" if source_axes and i < len(source_axes) else ""
        print(f"      [{i}] ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}){ax_tag}")
    print(f"    [DEBUG 直线] 中心=({center[0]:.3f},{center[1]:.3f},{center[2]:.3f}) "
          f"方向=({axis[0]:.4f},{axis[1]:.4f},{axis[2]:.4f})"
          f"{' [V形对称轴]' if is_v_shape else ''}")
    
    return axis, confidence, center


def fit_line_through_ends(
    points: np.ndarray,
    direction_hint: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """直接用首尾形心连线作为孔轴方向（不依赖 PCA）"""
    if len(points) < 2:
        return np.array([0, 0, 1]), 0.0, np.zeros(3)
    first = points[0]
    last = points[-1]
    axis = last - first
    norm = np.linalg.norm(axis)
    if norm < 1e-10:
        return np.array([0, 0, 1]), 0.0, first
    axis = axis / norm
    if direction_hint is not None:
        dot = np.dot(axis, direction_hint)
        if dot < 0:
            axis = -axis
    center = (first + last) / 2.0
    if len(points) > 2:
        residuals = []
        for p in points:
            proj_len = np.dot(p - center, axis)
            proj_pt = center + proj_len * axis
            res = np.linalg.norm(p - proj_pt)
            residuals.append(res)
        mean_res = np.mean(residuals)
        confidence = np.exp(-mean_res)
    else:
        confidence = 0.5
    return axis, min(1.0, confidence), center


# ── 兼容旧名称 ──
def pca_fit_line(
    points: np.ndarray,
    obj_center: Optional[np.ndarray] = None,
    linearity_threshold: float = 4.0,
    cluster_eps: float = 3.0,
    cross_axes: bool = False,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    兼容旧接口：直接调用 fit_line_least_squares
    忽略 linearity_threshold, cluster_eps, cross_axes 等参数
    """
    return fit_line_least_squares(points, obj_center)


def _dbscan_cluster(
    points: np.ndarray,
    eps: float = 3.0,
    min_samples: int = 3,
) -> List[np.ndarray]:
    """简单 DBSCAN 聚类（纯 numpy 实现）"""
    n = len(points)
    if n < min_samples:
        return [points] if n > 0 else []
    adjacency = np.zeros((n, n), dtype=bool)
    for i in range(n):
        diffs = points - points[i]
        dists = np.linalg.norm(diffs, axis=1)
        adjacency[i] = dists <= eps
    parent = np.arange(n)
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    for i in range(n):
        neighbors = np.where(adjacency[i])[0]
        for j in neighbors:
            if j > i:
                union(i, j)
    clusters = defaultdict(list)
    for i in range(n):
        root = find(i)
        clusters[root].append(i)
    result = []
    for indices in clusters.values():
        if len(indices) >= min_samples:
            result.append(points[list(indices)])
        elif len(indices) > 0:
            result.append(points[list(indices)])
    return result


# ═══════════════════════════════════════════════
#  v5：全局 3D 原始内环质心聚类 + 最小二乘直线拟合
# ═══════════════════════════════════════════════

def collect_all_raw_centroids(
    layer_polygons_by_axis: Dict[str, Dict[float, List[Polygon]]],
) -> List[Dict[str, Any]]:
    """从三轴切片中收集所有原始内环的质心（映射到全局 3D 坐标）"""
    items = []
    for axis in ['x', 'y', 'z']:
        if axis not in layer_polygons_by_axis:
            continue
        polygons_by_h = layer_polygons_by_axis[axis]
        for height, polys in polygons_by_h.items():
            for poly in polys:
                for ring in poly.interiors:
                    inner = Polygon(ring.coords)
                    if inner.area < 1e-8:
                        continue
                    c = inner.centroid
                    pt_3d = _to_3d(c.x, c.y, height, axis)
                    items.append({
                        'pt_3d': pt_3d,
                        'height': height,
                        'area': inner.area,
                        'pt_2d': (c.x, c.y),
                        'axis': axis,
                    })
    return items


def detect_oblique_holes_v5(
    layer_polygons_by_axis: Dict[str, Dict[float, List[Polygon]]],
    bbox: Optional[Dict[str, float]] = None,
    min_angle: float = 15.0,
    min_confidence: float = 0.3,
    cluster_eps: float = 3.0,
    min_cluster_points: int = 3,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    v5：从三轴切片原始内环的 3D 全局质心做聚类 + 最小二乘直线拟合，发现斜孔

    Args:
        layer_polygons_by_axis: {'x': {height: [Polygon]}, 'y': ..., 'z': ...}
        bbox: 模型包围盒信息
        min_angle: 与任意坐标轴的最小夹角阈值（度）
        min_confidence: 线性置信度阈值
        cluster_eps: 聚类距离半径
        min_cluster_points: 最少点数
        verbose: 打印详细信息

    Returns:
        dict: {
            'oblique_holes': [...],
            'all_clusters': [...],
            'count': int,
        }
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"  [斜孔检测 v5] 全局 3D 原始内环聚类 + 最小二乘直线拟合")
        print(f"{'='*60}")
        print(f"  最小夹角: {min_angle}° | 聚类半径: {cluster_eps}mm | 最少点数: {min_cluster_points}")

    # 收集所有原始内环的 3D 质心
    items = collect_all_raw_centroids(layer_polygons_by_axis)
    if not items:
        return {'oblique_holes': [], 'all_clusters': [], 'count': 0}

    points_3d = np.array([it['pt_3d'] for it in items])

    if verbose:
        print(f"  总计 {len(items)} 个原始内环质心")

    # DBSCAN 聚类
    clusters = _dbscan_cluster(points_3d, eps=cluster_eps, min_samples=min_cluster_points)

    if verbose:
        print(f"  聚类: {len(clusters)} 个簇 (≥{min_cluster_points}点)")

    all_clusters = []
    all_oblique_holes = []

    for ci, cluster_pts in enumerate(clusters):
        # 统计来源轴，并构建每个点对应的 source_axes 列表
        axes_count = defaultdict(int)
        heights_set = set()
        areas = []
        source_axes = []  # 每个点对应的来源轴
        matched_indices = set()
        for pt in cluster_pts:
            matched = False
            for ii, it in enumerate(items):
                if ii in matched_indices:
                    continue
                if np.linalg.norm(np.array(it['pt_3d']) - pt) < 0.01:
                    axes_count[it['axis']] += 1
                    heights_set.add(it['height'])
                    areas.append(it['area'])
                    source_axes.append(it['axis'])
                    matched_indices.add(ii)
                    matched = True
                    break
            if not matched:
                # 如果未匹配，尝试允许更大的容差
                for ii, it in enumerate(items):
                    if ii in matched_indices:
                        continue
                    if np.linalg.norm(np.array(it['pt_3d']) - pt) < 0.1:
                        axes_count[it['axis']] += 1
                        heights_set.add(it['height'])
                        areas.append(it['area'])
                        source_axes.append(it['axis'])
                        matched_indices.add(ii)
                        matched = True
                        break

        # 从 bbox 计算模型中心（用于方向朝向矫正）
        obj_center = None
        if bbox is not None:
            obj_center = np.array([
                (bbox['min_x'] + bbox['max_x']) / 2.0,
                (bbox['min_y'] + bbox['max_y']) / 2.0,
                (bbox['min_z'] + bbox['max_z']) / 2.0,
            ])

        if verbose and len(axes_count) >= 2:
            print(f"\n    ── 簇{ci+1}: 跨轴 [{', '.join(axes_count.keys())}] "
                  f"{len(cluster_pts)}点 → 最小二乘拟合 ──")

        # ── 最小二乘直线拟合（V形→Vt[1]，线形→Vt[0]） ──
        axis, confidence, center = fit_line_least_squares(
            cluster_pts, obj_center=obj_center, source_axes=source_axes,
        )

        # 计算与三轴的最小夹角
        angles = {}
        for ax_name, ax_vec in [('x', [1,0,0]), ('y', [0,1,0]), ('z', [0,0,1])]:
            cos_a = np.abs(np.dot(axis, ax_vec))
            cos_a = np.clip(cos_a, -1.0, 1.0)
            angle = np.degrees(np.arccos(cos_a))
            angles[ax_name] = min(angle, 180 - angle)

        # 最小夹角
        min_angle_to_axis = min(angles.values())
        max_angle_to_axis = max(angles.values())

        # 簇信息
        cluster_info = {
            'cluster_id': ci,
            'axis': axis.tolist(),
            'confidence': confidence,
            'angles': angles,
            'min_angle_to_axis': min_angle_to_axis,
            'max_angle_to_axis': max_angle_to_axis,
            'n_points': len(cluster_pts),
            'n_layers': len(heights_set),
            'center_3d': center.tolist(),
            'source_points': [p.tolist() for p in cluster_pts],
            'source_axes': dict(axes_count),
            'area': np.mean(areas) if areas else 0,
        }
        all_clusters.append(cluster_info)

        # ── 斜孔判断 ──
        # 真正斜孔：轴与所有坐标轴的**最小**夹角 > 阈值
        # 即：不与任何坐标轴平行
        is_oblique = (min_angle_to_axis >= min_angle and
                      confidence >= min_confidence)

        if verbose:
            label = ""
            if is_oblique:
                label = " ★ 斜孔!"
            cross_tag = " [跨轴]" if len(axes_count) >= 2 else ""
            print(f"    簇{ci+1}: {len(cluster_pts)}点 {len(heights_set)}层"
                  f" 来源={dict(axes_count)}{cross_tag}"
                  f" 方向=({axis[0]:.3f},{axis[1]:.3f},{axis[2]:.3f})"
                  f" 最小轴夹角={min_angle_to_axis:.1f}°"
                  f" 置信={confidence:.3f}{label}")

        if is_oblique:
            all_oblique_holes.append(cluster_info)

    # ── 去重：合并物理上同一个斜孔的重复簇 ──
    if len(all_oblique_holes) > 1:
        deduped = []
        used = set()
        sorted_oblique = sorted(
            range(len(all_oblique_holes)),
            key=lambda i: all_oblique_holes[i]['confidence'],
            reverse=True,
        )
        for i in sorted_oblique:
            if i in used:
                continue
            c1 = np.array(all_oblique_holes[i]['center_3d'])
            for j in sorted_oblique:
                if j == i or j in used:
                    continue
                c2 = np.array(all_oblique_holes[j]['center_3d'])
                dist = np.linalg.norm(c1 - c2)
                if dist < cluster_eps * 1.5:
                    used.add(j)
            used.add(i)
            deduped.append(all_oblique_holes[i])
        all_oblique_holes = deduped

    result = {
        'oblique_holes': all_oblique_holes,
        'all_clusters': all_clusters,
        'count': len(all_oblique_holes),
    }

    if verbose:
        print(f"\n  发现 {result['count']} 个斜孔")
        for oh in result['oblique_holes']:
            print(f"    簇{oh['cluster_id']+1}: 方向=({oh['axis'][0]:.2f},{oh['axis'][1]:.2f},{oh['axis'][2]:.2f}) "
                  f"最大轴夹角={oh['max_angle_to_axis']:.1f}° 置信={oh['confidence']:.3f}")
        print(f"{'='*60}\n")

    return result


# ═══════════════════════════════════════════════
#  v4：基于 HoleTrack 形心轨迹的直线拟合（保留兼容）
# ═══════════════════════════════════════════════

def detect_oblique_holes_v4(
    classifications_by_axis: Dict[str, Dict[str, Any]],
    min_angle: float = 10.0,
    min_depth: float = 1.0,
    min_confidence: float = 0.3,
    min_n_layers: int = 3,
    use_pca: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """主入口：从三轴孔洞分类结果的 HoleTrack 形心轨迹拟合直线，发现斜孔"""
    from axial_hole_detector import HoleTrack

    if verbose:
        print(f"\n{'='*60}")
        print(f"  [斜孔检测 v4] HoleTrack 形心轨迹拟合")
        print(f"{'='*60}")
        print(f"  最小夹角: {min_angle}° | 最小深度: {min_depth}mm | 最小层数: {min_n_layers}")
        print(f"  拟合方法: {'最小二乘' if use_pca else '首尾连线'}")

    all_oblique_holes = []
    all_skipped = []

    for source_axis in ['x', 'y', 'z']:
        if source_axis not in classifications_by_axis:
            continue

        clf = classifications_by_axis[source_axis]
        if not clf.get('classified'):
            continue

        source_vec = np.zeros(3)
        source_vec[{'x': 0, 'y': 1, 'z': 2}[source_axis]] = 1.0

        blind_holes = clf.get('blind_holes', [])
        through_holes = clf.get('through_holes', [])

        if verbose:
            print(f"\n  ── 源轴 {source_axis.upper()}（{len(blind_holes)} 盲孔 + {len(through_holes)} 通孔）──")

        all_tracks = (
            [('blind', t) for t in blind_holes] +
            [('through', t) for t in through_holes]
        )

        for hole_type, track in all_tracks:
            if track.depth < min_depth:
                all_skipped.append({
                    'source_axis': source_axis,
                    'track_id': track.id,
                    'reason': f'深度 {track.depth:.2f}mm < {min_depth}mm',
                    'depth': track.depth,
                })
                if verbose:
                    print(f"    跳过 盲孔 ID={track.id}: 深度 {track.depth:.2f}mm < {min_depth}mm")
                continue

            if len(track.trace_heights) < min_n_layers:
                all_skipped.append({
                    'source_axis': source_axis,
                    'track_id': track.id,
                    'reason': f'层数 {len(track.trace_heights)} < {min_n_layers}',
                    'depth': track.depth,
                })
                if verbose:
                    print(f"    跳过 盲孔 ID={track.id}: 仅 {len(track.trace_heights)} 层 < {min_n_layers}")
                continue

            pts_3d = _track_to_3d_points(track, source_axis)

            if use_pca:
                axis, confidence, center = fit_line_least_squares(pts_3d)
            else:
                axis, confidence, center = fit_line_through_ends(pts_3d, direction_hint=source_vec)

            cos_angle = np.abs(np.dot(axis, source_vec))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.degrees(np.arccos(cos_angle))

            if angle < min_angle:
                all_skipped.append({
                    'source_axis': source_axis,
                    'track_id': track.id,
                    'reason': f'夹角 {angle:.1f}° < {min_angle}°',
                    'depth': track.depth,
                    'angle': angle,
                })
                if verbose:
                    print(f"    跳过 盲孔 ID={track.id}: 夹角 {angle:.1f}° < {min_angle}°")
                continue

            if confidence < min_confidence:
                all_skipped.append({
                    'source_axis': source_axis,
                    'track_id': track.id,
                    'reason': f'置信度 {confidence:.3f} < {min_confidence}',
                    'depth': track.depth,
                    'angle': angle,
                })
                if verbose:
                    print(f"    跳过 盲孔 ID={track.id}: 置信度 {confidence:.3f} < {min_confidence}")
                continue

            oh = {
                'source_axis': source_axis,
                'track_id': track.id,
                'axis': axis.tolist(),
                'confidence': confidence,
                'angle_from_source': angle,
                'n_points': len(pts_3d),
                'n_layers': len(track.trace_heights),
                'center_3d': center.tolist(),
                'source_points': [p.tolist() for p in pts_3d],
                'depth': track.depth,
                'area': track.area,
                'start_z': track.start_z,
                'end_z': track.end_z,
                'is_through_hint': False,
            }
            all_oblique_holes.append(oh)

            if verbose:
                print(f"    ★ 斜孔 ID={track.id}: "
                      f"方向=({axis[0]:.3f},{axis[1]:.3f},{axis[2]:.3f}) "
                      f"夹角={angle:.1f}° 深度={track.depth:.2f}mm "
                      f"置信度={confidence:.3f}")

        if verbose:
            found = sum(1 for o in all_oblique_holes if o['source_axis'] == source_axis)
            print(f"    → 发现 {found} 个斜孔, 跳过 {sum(1 for s in all_skipped if s['source_axis'] == source_axis)} 个")

    # 跨轴去重
    if len(all_oblique_holes) > 1:
        deduped = []
        used = set()
        sorted_idx = sorted(range(len(all_oblique_holes)),
                            key=lambda i: all_oblique_holes[i]['confidence'],
                            reverse=True)
        for i in sorted_idx:
            if i in used:
                continue
            c1 = np.array(all_oblique_holes[i]['center_3d'])
            for j in sorted_idx:
                if j == i or j in used:
                    continue
                c2 = np.array(all_oblique_holes[j]['center_3d'])
                dist = np.linalg.norm(c1 - c2)
                if dist < 5.0:
                    used.add(j)
            used.add(i)
            deduped.append(all_oblique_holes[i])
        all_oblique_holes = deduped

    result = {
        'oblique_holes': all_oblique_holes,
        'count': len(all_oblique_holes),
        'skipped_holes': all_skipped,
    }

    if verbose:
        print(f"\n{'='*60}")
        print(f"  斜孔检测完成（总计: {result['count']} 个，已去重）")
        for i, oh in enumerate(result['oblique_holes']):
            print(f"    {i+1}. 源={oh['source_axis'].upper()} ID={oh['track_id']} | "
                  f"方向=({oh['axis'][0]:.2f},{oh['axis'][1]:.2f},{oh['axis'][2]:.2f}) | "
                  f"夹角={oh['angle_from_source']:.1f}° | 深度={oh['depth']:.2f}mm | "
                  f"置信度={oh['confidence']:.3f}")
        print(f"{'='*60}\n")

    return result


# ═══════════════════════════════════════════════
#  v3：按轴分组的内环质心聚类（弃用）
# ═══════════════════════════════════════════════

def collect_all_hole_centroids(
    layer_polygons: Dict[float, List[Polygon]],
    source_axis: str = 'z',
) -> List[Dict[str, Any]]:
    """收集源轴所有切片层的所有孔洞（内环）的 3D 质心"""
    items = []
    for height, polygons in layer_polygons.items():
        for poly in polygons:
            for ring in poly.interiors:
                inner = Polygon(ring.coords)
                if inner.area < 1e-8:
                    continue
                c = inner.centroid
                pt_3d = _to_3d(c.x, c.y, height, source_axis)
                items.append({
                    'pt_3d': pt_3d,
                    'height': height,
                    'area': inner.area,
                    'pt_2d': (c.x, c.y),
                })
    return items


def detect_oblique_holes_v3(
    layer_polygons_by_axis: Dict[str, Dict[float, List[Polygon]]],
    min_angle: float = 10.0,
    min_confidence: float = 0.3,
    cluster_eps: float = 5.0,
    min_cluster_points: int = 3,
    verbose: bool = True,
) -> Dict[str, Any]:
    """v3 方法（弃用，建议使用 v5）"""
    if verbose:
        print(f"\n{'='*60}")
        print(f"  [斜孔检测 v3] 全层孔洞质心聚类 + PCA 直线拟合（弃用）")
        print(f"{'='*60}")

    all_oblique_holes = []
    all_clusters = []

    for source_axis in ['x', 'y', 'z']:
        if source_axis not in layer_polygons_by_axis:
            continue

        source_vec = np.zeros(3)
        source_vec[{'x': 0, 'y': 1, 'z': 2}[source_axis]] = 1.0

        items = collect_all_hole_centroids(
            layer_polygons_by_axis[source_axis], source_axis
        )

        if not items:
            if verbose:
                print(f"\n  [{source_axis.upper()}] 无孔洞数据")
            continue

        points = np.array([it['pt_3d'] for it in items])
        clusters = _dbscan_cluster(points, eps=cluster_eps, min_samples=min_cluster_points)

        if verbose:
            print(f"\n  ── 源轴 {source_axis.upper()}（{len(items)} 个孔洞点 → {len(clusters)} 个聚类）──")

        for ci, cluster_pts in enumerate(clusters):
            axis, confidence, center = fit_line_least_squares(cluster_pts)

            cos_angle = np.abs(np.dot(axis, source_vec))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.degrees(np.arccos(cos_angle))

            heights_in_cluster = set()
            for pt in cluster_pts:
                for it in items:
                    if np.linalg.norm(np.array(it['pt_3d']) - pt) < 0.01:
                        heights_in_cluster.add(it['height'])
                        break

            cluster_info = {
                'source_axis': source_axis,
                'axis': axis.tolist(),
                'confidence': confidence,
                'angle_from_source': angle,
                'n_points': len(cluster_pts),
                'n_layers': len(heights_in_cluster),
                'center_3d': center.tolist(),
                'source_points': [p.tolist() for p in cluster_pts],
                'is_through_hint': angle > 5.0 and len(heights_in_cluster) > 5,
            }
            all_clusters.append(cluster_info)

            if verbose:
                label = ""
                if angle >= min_angle and confidence >= min_confidence:
                    label = " ← 斜孔!"
                elif angle < min_angle:
                    label = " (平行源轴)"
                elif confidence < min_confidence:
                    label = f" (置信度 {confidence:.3f} < {min_confidence})"
                print(f"    聚类{ci+1}: {len(cluster_pts)}点 {len(heights_in_cluster)}层 "
                      f"方向=({axis[0]:.3f},{axis[1]:.3f},{axis[2]:.3f}) "
                      f"置信度={confidence:.3f} 与{source_axis.upper()}轴夹角={angle:.1f}°{label}")

            if angle < min_angle or confidence < min_confidence:
                continue

            all_oblique_holes.append(cluster_info)

        if verbose:
            found = sum(1 for c in all_oblique_holes if c['source_axis'] == source_axis)
            print(f"    → 发现 {found} 个斜孔")

    if len(all_oblique_holes) > 1:
        deduped = []
        used = set()
        sorted_idx = sorted(range(len(all_oblique_holes)),
                            key=lambda i: all_oblique_holes[i]['confidence'],
                            reverse=True)
        for i in sorted_idx:
            if i in used:
                continue
            c1 = np.array(all_oblique_holes[i]['center_3d'])
            for j in sorted_idx:
                if j == i or j in used:
                    continue
                c2 = np.array(all_oblique_holes[j]['center_3d'])
                dist = np.linalg.norm(c1 - c2)
                if dist < cluster_eps:
                    used.add(j)
            used.add(i)
            deduped.append(all_oblique_holes[i])
        all_oblique_holes = deduped

    result = {
        'oblique_holes': all_oblique_holes,
        'count': len(all_oblique_holes),
        'all_clusters': all_clusters,
    }

    if verbose:
        print(f"\n{'='*60}")
        print(f"  斜孔检测完成（总计: {result['count']} 个，已去重）")
        for i, oh in enumerate(result['oblique_holes']):
            label = "通孔?" if oh['is_through_hint'] else "盲孔?"
            print(f"    {i+1}. 源={oh['source_axis'].upper()} | "
                  f"方向=({oh['axis'][0]:.2f},{oh['axis'][1]:.2f},{oh['axis'][2]:.2f}) | "
                  f"夹角={oh['angle_from_source']:.1f}° | {oh['n_points']}点 | {label}")
        print(f"{'='*60}\n")

    return result


# ── 兼容旧接口 ───────────────────────────
def detect_all_oblique_holes(
    o3d_mesh=None,
    layer_polygons_by_axis: Dict[str, Dict[float, List[Polygon]]] = None,
    classifications_by_axis: Dict[str, Dict[str, Any]] = None,
    min_angle: float = 10.0,
    min_confidence: float = 0.3,
    pos_tolerance: float = 1.0,
    min_depth: float = 0.5,
    filter_cross_sections: bool = True,
    use_centroid_trajectory: bool = True,
    verbose: bool = True,
    **kwargs,
) -> Dict[str, Any]:
    """
    兼容旧接口：优先使用 v5（如果有 polygons），回退 v4（如果有 classifications），再回退 v3
    """
    if layer_polygons_by_axis:
        return detect_oblique_holes_v5(
            layer_polygons_by_axis=layer_polygons_by_axis,
            min_angle=min_angle,
            min_confidence=min_confidence,
            verbose=verbose,
        )
    elif classifications_by_axis:
        return detect_oblique_holes_v4(
            classifications_by_axis=classifications_by_axis,
            min_angle=min_angle,
            min_depth=min_depth,
            min_confidence=min_confidence,
            verbose=verbose,
        )
    else:
        return {'oblique_holes': [], 'count': 0, 'skipped_holes': []}


def print_oblique_report_v4(result: Dict[str, Any]) -> None:
    """打印斜孔检测报告（v4）"""
    print(f"\n{'='*60}")
    print(f"  斜孔检测报告（v4）")
    print(f"{'='*60}")
    if result['count'] == 0:
        print(f"  未检测到斜孔")
        skipped = result.get('skipped_holes', [])
        if skipped:
            print(f"\n  被跳过的盲孔:")
            for s in skipped:
                print(f"    源={s['source_axis'].upper()} ID={s['track_id']}: {s['reason']}")
        print(f"{'='*60}")
        return
    print(f"\n  总计斜孔: {result['count']} 个\n")
    for i, oh in enumerate(result['oblique_holes']):
        print(f"  ── 斜孔 {i+1} ──")
        print(f"    源轴: {oh['source_axis'].upper()}")
        print(f"    方向: ({oh['axis'][0]:.3f}, {oh['axis'][1]:.3f}, {oh['axis'][2]:.3f})")
        print(f"    与 {oh['source_axis'].upper()} 轴夹角: {oh['angle_from_source']:.1f}°")
        print(f"    深度: {oh['depth']:.2f}mm | 面积: {oh['area']:.2f}mm²")
        print(f"    范围: [{oh['start_z']:.2f}, {oh['end_z']:.2f}]mm")
        print(f"    置信度: {oh['confidence']:.3f}")
        print(f"    点数: {oh['n_points']} 个轮廓 | 覆盖 {oh['n_layers']} 层")
        print()
    print(f"{'='*60}")


def print_oblique_report_v5(result: Dict[str, Any]) -> None:
    """打印斜孔检测报告（v5）"""
    print(f"\n{'='*60}")
    print(f"  斜孔检测报告（v5 全局3D聚类）")
    print(f"{'='*60}")
    if result['count'] == 0:
        print(f"  未检测到斜孔")
        if result.get('all_clusters'):
            print(f"  所有簇:")
            for c in result['all_clusters']:
                print(f"    簇{c['cluster_id']+1}: {c['n_points']}点 {c['n_layers']}层 "
                      f"方向=({c['axis'][0]:.2f},{c['axis'][1]:.2f},{c['axis'][2]:.2f}) "
                      f"最小轴夹角={c['min_angle_to_axis']:.1f}° "
                      f"最大轴夹角={c['max_angle_to_axis']:.1f}°")
        print(f"{'='*60}")
        return
    print(f"\n  总计斜孔: {result['count']} 个\n")
    for i, oh in enumerate(result['oblique_holes']):
        print(f"  ── 斜孔 {i+1} ──")
        print(f"    方向: ({oh['axis'][0]:.3f}, {oh['axis'][1]:.3f}, {oh['axis'][2]:.3f})")
        print(f"    与 X 轴夹角: {oh['angles']['x']:.1f}°")
        print(f"    与 Y 轴夹角: {oh['angles']['y']:.1f}°")
        print(f"    与 Z 轴夹角: {oh['angles']['z']:.1f}°")
        print(f"    点数: {oh['n_points']} | 层数: {oh['n_layers']}")
        print(f"    来源轴分布: {oh['source_axes']}")
        print(f"    置信度: {oh['confidence']:.3f}")
        print(f"    所有 3D 坐标:")
        for i, sp in enumerate(oh.get('source_points', [])):
            print(f"      [{i}] ({sp[0]:.3f}, {sp[1]:.3f}, {sp[2]:.3f})")
        print()
    print(f"{'='*60}")


# ── 单元测试 ──
if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from stl_loader import load_stl, summarize_mesh
    from slicer import slice_along_axis, generate_slice_heights, slice_range
    from contour_builder import merge_lines_to_polygons
    from axial_hole_detector import detect_axial_holes, classify_holes

    numpy_mesh, o3d_mesh = load_stl(r'D:\Code\Test_SAMPLE\blind_hole.STL')
    bbox = summarize_mesh(numpy_mesh)

    layer_polygons_by_axis = {}
    for axis in ['x', 'y', 'z']:
        min_h, max_h = slice_range(bbox, axis)
        heights = generate_slice_heights(min_h, max_h, 0.5)
        polygons = {}
        for h in heights:
            lines = slice_along_axis(numpy_mesh.vectors, h, axis)
            res = merge_lines_to_polygons(lines)
            polygons[h] = res['polygons']
        layer_polygons_by_axis[axis] = polygons

    result = detect_oblique_holes_v5(layer_polygons_by_axis, bbox, verbose=True)
    print_oblique_report_v5(result)
