"""
轴向孔洞检测器
基于切片多边形轮廓（polygon interiors），识别沿 Z 轴（或任意指定轴）的通孔、盲孔，
以及"对称盲孔"（两个相向的盲孔在中间相遇，形似通孔）

核心思想：
  1. 从每层切片的多边形中提取内环（孔洞）
  2. 在相邻层之间追踪孔洞（基于位置和面积相似性）
  3. 孔洞生命周期分析：起始 Z → 消失 Z → 判断类型
  4. 对称盲孔检测：匹配从两端起始、在中间区域"交接"的盲孔对

用法示例：
    from axial_hole_detector import detect_axial_holes, classify_holes
    holes = detect_axial_holes(layer_polygons, z_heights)
    result = classify_holes(holes)
"""
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from shapely.geometry import Polygon, Point
from dataclasses import dataclass, field


@dataclass
class HoleTrack:
    """单个孔洞的追踪记录"""
    id: int
    axis: str                      # 'z', 'y', 'x'
    start_z: float                 # 起始切片高度
    end_z: float                   # 消失切片高度
    centroid_2d: Tuple[float, float]  # 二维平面上的质心 (x, y) 等
    area: float                    # 面积（取平均或起始面积）
    area_tolerance: float = 0.3    # 面积变化容差
    trace_centroids: List[Tuple[float, float]] = field(default_factory=list)
    trace_areas: List[float] = field(default_factory=list)
    trace_heights: List[float] = field(default_factory=list)

    @property
    def depth(self) -> float:
        return abs(self.end_z - self.start_z)

    @property
    def is_through(self) -> bool:
        """初步判断：是否贯穿整个模型（需外部信息辅助）"""
        return False  # 由分类器决定

    def similarity_to(self, other: 'HoleTrack') -> float:
        """计算与另一个孔洞的相似度（用于合并/匹配）"""
        # 质心距离
        dx = self.centroid_2d[0] - other.centroid_2d[0]
        dy = self.centroid_2d[1] - other.centroid_2d[1]
        dist = np.sqrt(dx*dx + dy*dy)

        # 面积差异比
        area_ratio = min(self.area, other.area) / max(self.area, other.area) if max(self.area, other.area) > 0 else 0

        # 综合评分（距离越小、面积比越大 → 评分越高）
        position_score = np.exp(-dist / 2.0)  # 距离衰减
        area_score = area_ratio
        return 0.6 * position_score + 0.4 * area_score


def extract_holes_from_layer(polygons: List[Polygon], layer_height: float,
                             axis: str = 'z') -> List[Dict[str, Any]]:
    """
    从当前层的多边形列表中提取所有孔洞（内环）信息

    Args:
        polygons: shapely Polygon 列表
        layer_height: 当前层的高度
        axis: 切片轴

    Returns:
        list[dict]: 每个孔洞的信息
    """
    holes = []
    for poly_idx, poly in enumerate(polygons):
        # poly.interiors 是内环列表
        for ring in poly.interiors:
            # 将内环坐标转为 Polygon 以便计算面积和质心
            inner_poly = Polygon(ring.coords)
            if inner_poly.area < 1e-8:
                continue  # 忽略面积过小的孔洞（噪声）

            centroid = inner_poly.centroid
            cx, cy = centroid.x, centroid.y

            holes.append({
                'polygon_index': poly_idx,
                'centroid_2d': (cx, cy),
                'area': inner_poly.area,
                'height': layer_height,
                'coords': list(ring.coords),
                'polygon': inner_poly,
                'matched': False,       # 用于追踪标记
            })
    return holes


def match_holes_across_layers(
    prev_holes: List[Dict[str, Any]],
    curr_holes: List[Dict[str, Any]],
    pos_tolerance: float = 1.0,
    area_tolerance: float = 0.5,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    匹配相邻两层之间的孔洞（匈牙利风格贪心匹配）

    Args:
        prev_holes: 上一层孔洞列表
        curr_holes: 当前层孔洞列表
        pos_tolerance: 位置容差（二维质心最大允许距离）
        area_tolerance: 面积变化容差（比率）

    Returns:
        (matches, unmatched_prev, unmatched_curr)
        - matches: list of (prev_idx, curr_idx) 匹配对
        - unmatched_prev: 未匹配的上一层孔洞索引
        - unmatched_curr: 未匹配的当前层孔洞索引
    """
    matches = []
    used_prev = set()
    used_curr = set()

    # 构建距离矩阵，贪心匹配最近且面积相似的
    candidates = []
    for pi, ph in enumerate(prev_holes):
        if ph['area'] < 1e-8:
            continue
        for ci, ch in enumerate(curr_holes):
            if ch['area'] < 1e-8:
                continue
            # 位置距离
            dx = ph['centroid_2d'][0] - ch['centroid_2d'][0]
            dy = ph['centroid_2d'][1] - ch['centroid_2d'][1]
            dist = np.sqrt(dx*dx + dy*dy)

            # 面积比
            area_ratio = min(ph['area'], ch['area']) / max(ph['area'], ch['area'])

            if dist <= pos_tolerance and area_ratio >= (1 - area_tolerance):
                candidates.append((dist, pi, ci))

    # 按距离升序匹配（确保一个上一层孔只匹配一个当前层孔，反之亦然）
    candidates.sort(key=lambda x: x[0])
    for _, pi, ci in candidates:
        if pi not in used_prev and ci not in used_curr:
            matches.append((pi, ci))
            used_prev.add(pi)
            used_curr.add(ci)

    unmatched_prev = [i for i in range(len(prev_holes)) if i not in used_prev]
    unmatched_curr = [i for i in range(len(curr_holes)) if i not in used_curr]

    return matches, unmatched_prev, unmatched_curr


def detect_axial_holes(
    layer_polygons: Dict[float, List[Polygon]],
    pos_tolerance: float = 1.0,
    area_tolerance: float = 0.5,
    min_depth: float = 0.5,
    axis: str = 'z',
) -> List[HoleTrack]:
    """
    从各层的多边形轮廓中检测轴向孔洞

    Args:
        layer_polygons: {z_height: [Polygon, ...]} 每层的多边形列表
        pos_tolerance: 位置容差（mm）
        area_tolerance: 面积变化容差（比率）
        min_depth: 最小孔深（过滤噪声）
        axis: 切片轴

    Returns:
        list[HoleTrack]: 检测到的所有孔洞追踪记录
    """
    sorted_heights = sorted(layer_polygons.keys())
    if not sorted_heights:
        return []

    # 初始化孔洞轨迹
    active_tracks: List[HoleTrack] = []       # 当前在追踪的孔
    completed_tracks: List[HoleTrack] = []    # 已结束的孔
    next_id = 0

    # 遍历每一层
    for layer_idx, z in enumerate(sorted_heights):
        polygons = layer_polygons[z]
        current_holes = extract_holes_from_layer(polygons, z, axis)

        if layer_idx == 0:
            # 第一层：初始化所有孔
            for h in current_holes:
                track = HoleTrack(
                    id=next_id,
                    axis=axis,
                    start_z=z,
                    end_z=z,
                    centroid_2d=h['centroid_2d'],
                    area=h['area'],
                    trace_centroids=[h['centroid_2d']],
                    trace_areas=[h['area']],
                    trace_heights=[z],
                )
                active_tracks.append(track)
                next_id += 1
        else:
            # 匹配当前层孔洞与活跃追踪
            prev_holes_info = []
            for t in active_tracks:
                # 使用最近一次的质心和面积
                prev_holes_info.append({
                    'centroid_2d': t.trace_centroids[-1],
                    'area': t.trace_areas[-1],
                })

            matches, unmatched_prev, unmatched_curr = match_holes_across_layers(
                [{'centroid_2d': t.trace_centroids[-1], 'area': t.trace_areas[-1]}
                 for t in active_tracks],
                current_holes,
                pos_tolerance=pos_tolerance,
                area_tolerance=area_tolerance,
            )

            # 标记已匹配的当前层孔洞
            for _, ci in matches:
                current_holes[ci]['matched'] = True

            # 更新已匹配的追踪
            new_active = []
            for pi, ci in matches:
                track = active_tracks[pi]
                h = current_holes[ci]
                track.end_z = z
                track.centroid_2d = h['centroid_2d']
                track.area = (track.area * len(track.trace_areas) + h['area']) / (len(track.trace_areas) + 1)
                track.trace_centroids.append(h['centroid_2d'])
                track.trace_areas.append(h['area'])
                track.trace_heights.append(z)
                new_active.append(track)

            # 未匹配的活跃追踪 → 结束
            for pi in unmatched_prev:
                completed_tracks.append(active_tracks[pi])

            # 未匹配的当前层孔洞 → 新追踪
            for ci in unmatched_curr:
                h = current_holes[ci]
                track = HoleTrack(
                    id=next_id,
                    axis=axis,
                    start_z=z,
                    end_z=z,
                    centroid_2d=h['centroid_2d'],
                    area=h['area'],
                    trace_centroids=[h['centroid_2d']],
                    trace_areas=[h['area']],
                    trace_heights=[z],
                )
                new_active.append(track)
                next_id += 1

            active_tracks = new_active

    # 处理还在活跃中的追踪 → 结束
    completed_tracks.extend(active_tracks)

    # 过滤深度过小的孔洞（噪声）
    valid_tracks = [t for t in completed_tracks if t.depth >= min_depth]

    return valid_tracks


def classify_holes(
    tracks: List[HoleTrack],
    model_z_range: Optional[Tuple[float, float]] = None,
    symmetry_tolerance: float = 0.5,
) -> Dict[str, Any]:
    """
    对检测到的孔洞进行分类

    分类：
      - through_hole: 贯穿整个模型的孔（start_z 在底面附近, end_z 在顶面附近）
      - blind_hole: 盲孔（只在一端开口）
      - dual_blind_hole: 对称盲孔（两个从两端内凹、在中间汇合的盲孔）
                        即"凹+凹"拼合，看起来像通孔，但实际是两个盲孔

    对称盲孔检测逻辑：
      1. 找到两个孔 A 和 B
      2. A 从较低 Z 开始（模型底部附近），在中间某 Z 结束
      3. B 从较高 Z 开始（模型顶部附近），在中间某 Z 结束
      4. A 的结束 Z 与 B 的结束 Z 接近（在中间"交接"）
      5. A 和 B 的二维质心与面积相似

    Args:
        tracks: HoleTrack 列表
        model_z_range: (z_min, z_max) 模型在 Z 轴的范围
        symmetry_tolerance: 对称匹配容差

    Returns:
        dict: {
            'through_holes': [...],
            'blind_holes': [...],
            'dual_blind_holes': [(track_a, track_b), ...],
            'classified': bool,
        }
    """
    if not tracks:
        return {
            'through_holes': [],
            'blind_holes': [],
            'dual_blind_holes': [],
            'classified': False,
            'message': '无孔洞数据',
        }

    # 如果没有提供模型范围，从追踪中推断
    if model_z_range is None:
        all_zs = []
        for t in tracks:
            all_zs.extend(t.trace_heights)
        if all_zs:
            model_z_range = (min(all_zs), max(all_zs))
        else:
            model_z_range = (0, 0)

    z_min, z_max = model_z_range
    model_depth = z_max - z_min

    # ── 第一步：粗分类 ──
    # 贯穿孔：start_z 接近 z_min 且 end_z 接近 z_max
    # 盲孔：其他
    through_holes = []
    blind_holes = []

    for t in tracks:
        margin = model_depth * 0.05  # 5% 容差
        near_bottom = abs(t.start_z - z_min) <= margin
        near_top = abs(t.end_z - z_max) <= margin

        if near_bottom and near_top:
            through_holes.append(t)
        else:
            blind_holes.append(t)

    # ── 第二步：对称盲孔检测 ──
    # 从两端查找匹配的盲孔对
    dual_blind_pairs = []
    used_blind = set()

    for i, a in enumerate(blind_holes):
        if i in used_blind:
            continue
        for j, b in enumerate(blind_holes):
            if i == j or j in used_blind:
                continue

            # A 从底部开始 → B 从顶部开始（或相反）
            a_from_bottom = abs(a.start_z - z_min) <= model_depth * 0.1
            b_from_top = abs(b.start_z - z_max) <= model_depth * 0.1
            a_from_top = abs(a.start_z - z_max) <= model_depth * 0.1
            b_from_bottom = abs(b.start_z - z_min) <= model_depth * 0.1

            if not ((a_from_bottom and b_from_top) or (a_from_top and b_from_bottom)):
                continue

            # 两个盲孔在 Z 轴上的投影应该有重叠或接近
            a_range = (a.start_z, a.end_z)
            b_range = (b.start_z, b.end_z)
            overlap = min(a_range[1], b_range[1]) - max(a_range[0], b_range[0])
            if overlap < 0:
                continue  # 没有重叠

            # 二维质心相似
            dx = a.centroid_2d[0] - b.centroid_2d[0]
            dy = a.centroid_2d[1] - b.centroid_2d[1]
            dist = np.sqrt(dx*dx + dy*dy)

            if dist > symmetry_tolerance:
                continue

            # 面积相似
            area_ratio = min(a.area, b.area) / max(a.area, b.area) if max(a.area, b.area) > 0 else 0
            if area_ratio < 0.5:
                continue  # 面积差异过大

            # 找到匹配的对称盲孔对
            dual_blind_pairs.append((a, b))
            used_blind.add(i)
            used_blind.add(j)
            break

    # 从盲孔列表中移除已配对为对称盲孔的
    remaining_blind = [t for i, t in enumerate(blind_holes) if i not in used_blind]

    return {
        'through_holes': through_holes,
        'blind_holes': remaining_blind,
        'dual_blind_holes': dual_blind_pairs,
        'classified': True,
        'model_z_range': model_z_range,
        'summary': {
            'total': len(tracks),
            'through': len(through_holes),
            'blind': len(remaining_blind),
            'dual_blind': len(dual_blind_pairs),
        }
    }


def print_hole_report(classification: Dict[str, Any]) -> None:
    """打印孔洞分类报告"""
    print("\n" + "="*60)
    print("  轴向孔洞检测报告")
    print("="*60)

    if not classification.get('classified'):
        print(f"  {classification.get('message', '无数据')}")
        return

    summary = classification['summary']
    print(f"\n  总计: {summary['total']} 个孔洞")
    print(f"  ├── 通孔: {summary['through']}")
    print(f"  ├── 盲孔: {summary['blind']}")
    print(f"  └── 对称盲孔对: {summary['dual_blind']} (共 {summary['dual_blind']*2} 个孔)")
    print()

    if classification['through_holes']:
        print("  ── 通孔 ──")
        for h in classification['through_holes']:
            print(f"    ID={h.id}: 范围 [{h.start_z:.2f}, {h.end_z:.2f}]mm, "
                  f"深度={h.depth:.2f}mm, 面积={h.area:.2f}, "
                  f"中心=({h.centroid_2d[0]:.2f}, {h.centroid_2d[1]:.2f})")

    if classification['blind_holes']:
        print("\n  ── 盲孔 ──")
        for h in classification['blind_holes']:
            print(f"    ID={h.id}: 范围 [{h.start_z:.2f}, {h.end_z:.2f}]mm, "
                  f"深度={h.depth:.2f}mm, 面积={h.area:.2f}, "
                  f"中心=({h.centroid_2d[0]:.2f}, {h.centroid_2d[1]:.2f})")

    if classification['dual_blind_holes']:
        print("\n  ── 对称盲孔对 ──")
        for i, (a, b) in enumerate(classification['dual_blind_holes']):
            print(f"    对 {i+1}:")
            print(f"      孔A ID={a.id}: 起始={a.start_z:.2f}, 终止={a.end_z:.2f}, "
                  f"面积={a.area:.2f}, 中心=({a.centroid_2d[0]:.2f}, {a.centroid_2d[1]:.2f})")
            print(f"      孔B ID={b.id}: 起始={b.start_z:.2f}, 终止={b.end_z:.2f}, "
                  f"面积={b.area:.2f}, 中心=({b.centroid_2d[0]:.2f}, {b.centroid_2d[1]:.2f})")
            print(f"      交汇约在 z={max(a.start_z, b.start_z):.2f}~{min(a.end_z, b.end_z):.2f}mm 区间")

    print("\n" + "="*60)
