"""
轮廓重建器
将切片线段连接成闭合多边形轮廓，支持孔洞检测
使用增强的邻接连接算法处理浮点精度问题
"""
from shapely.geometry import LineString, Polygon
from shapely.ops import linemerge, polygonize, unary_union
import numpy as np


def _snap_coords(coords, decimals=6):
    """将坐标四舍五入到指定位数，消除浮点误差"""
    return [(round(x, decimals), round(y, decimals)) for x, y in coords]


def _dedup_segments(lines):
    """
    对线段去重（合并端点非常接近的相同线段）
    """
    if not lines:
        return []

    # 舍入坐标
    cleaned = []
    for line in lines:
        coords = list(line.coords)
        if len(coords) < 2:
            continue
        rounded = _snap_coords(coords, decimals=6)
        cleaned.append(LineString(rounded))

    # 按中点哈希去重
    seen = set()
    deduped = []
    for line in cleaned:
        coords = list(line.coords)
        if len(coords) < 2:
            continue
        mid_x = round((coords[0][0] + coords[-1][0]) / 2.0, 6)
        mid_y = round((coords[0][1] + coords[-1][1]) / 2.0, 6)
        key = (mid_x, mid_y)
        if key not in seen:
            seen.add(key)
            deduped.append(line)

    return deduped


def _unify_endpoints(lines, tolerance=1e-5):
    """
    将距离很远的端点统一为相同的点，消除浮点精度问题

    使用分层邻接搜索：
    1. 先对全部端点做 tolerance 内的统一
    2. 对 still unmatched 的点做第二次宽松匹配
    
    Returns: list[(pt1, pt2)] 统一后的线段对
    """
    if not lines:
        return []

    # 提取所有端点
    endpoints = []
    for line in lines:
        coords = list(line.coords)
        if len(coords) >= 2:
            endpoints.append(coords[0])
            endpoints.append(coords[-1])

    if not endpoints:
        return []

    # 统一化
    points = np.array(endpoints)
    unified_map = {}
    unified_points = []

    for i, pt in enumerate(points):
        found = False
        for u_pt in unified_points:
            if np.linalg.norm(pt - np.array(u_pt)) < tolerance:
                unified_map[i] = u_pt
                found = True
                break
        if not found:
            unified_pt = tuple(pt)
            unified_points.append(unified_pt)
            unified_map[i] = unified_pt

    # 重建线段对
    new_pairs = []
    for i, line in enumerate(lines):
        coords = list(line.coords)
        if len(coords) < 2:
            continue
        start = unified_map[i * 2]
        end = unified_map[i * 2 + 1]
        if start != end:
            new_pairs.append((start, end))

    return new_pairs


def _connect_pairs(pairs):
    """
    将边对连接成链

    Returns:
        list[list]: 点链列表
    """
    if not pairs:
        return []

    n = len(pairs)
    used = [False] * n
    chains = []

    for i in range(n):
        if used[i]:
            continue

        s1, s2 = pairs[i]
        chain = [s1, s2]
        used[i] = True
        extended = True

        while extended:
            extended = False
            for j in range(n):
                if used[j]:
                    continue
                js1, js2 = pairs[j]

                if chain[-1] == js1:
                    chain.append(js2)
                    used[j] = True
                    extended = True
                    break
                elif chain[-1] == js2:
                    chain.append(js1)
                    used[j] = True
                    extended = True
                    break
                elif chain[0] == js1:
                    chain.insert(0, js2)
                    used[j] = True
                    extended = True
                    break
                elif chain[0] == js2:
                    chain.insert(0, js1)
                    used[j] = True
                    extended = True
                    break

        if len(chain) >= 2:
            chains.append(chain)

    return chains


def merge_lines_to_polygons(lines: list):
    """
    将切片线段合并为闭合多边形轮廓（含孔洞嵌套检测）

    使用自建的端点统一 + 邻接连接法，能正确处理内环/外环结构。
    shapely 的标准 polygonize 做后备辅助。

    Args:
        lines: list[LineString]，切片产生的交线段

    Returns:
        dict: {
            'polygons': list[Polygon],
            'lines':    list[LineString]  # 未能闭合的残余线段
        }
    """
    if not lines:
        return {'polygons': [], 'lines': []}

    # 过滤无效线段
    valid = [l for l in lines if not l.is_empty and l.length > 1e-10]
    if not valid:
        return {'polygons': [], 'lines': []}

    # 去重
    deduped = _dedup_segments(valid)

    # ── 自建邻接连接法（优先） ──
    pairs = _unify_endpoints(deduped, tolerance=1e-5)
    chains = _connect_pairs(pairs) if pairs else []

    result_polygons = []
    open_chains = []

    for chain in chains:
        if len(chain) < 3:
            open_chains.append(LineString(chain))
            continue

        # 检查是否闭合
        first, last = chain[0], chain[-1]
        dist = ((first[0] - last[0])**2 + (first[1] - last[1])**2)**0.5

        if dist < 1e-3:
            # 闭合 → 构建多边形
            try:
                poly = Polygon(chain)
                if poly.is_valid and poly.area > 1e-8:
                    result_polygons.append(poly)
                else:
                    poly_fixed = poly.buffer(0)
                    if (poly_fixed.is_valid and poly_fixed.area > 1e-8
                            and poly_fixed.geom_type == 'Polygon'):
                        result_polygons.append(poly_fixed)
                    else:
                        open_chains.append(LineString(chain))
            except Exception:
                open_chains.append(LineString(chain))
        else:
            open_chains.append(LineString(chain))

    # ── 备选：如果自建法结果太少，尝试 shapely 标准法 ──
    if len(result_polygons) <= 1 and len(deduped) > 10:
        merged = linemerge(deduped)
        shapely_polys = list(polygonize(merged))
        if len(shapely_polys) > len(result_polygons):
            result_polygons = shapely_polys
            open_chains = []
            if hasattr(merged, 'geoms'):
                for geom in merged.geoms:
                    if isinstance(geom, LineString) and not geom.is_closed:
                        open_chains.append(geom)
            elif isinstance(merged, LineString) and not merged.is_closed:
                open_chains.append(merged)

    # ── 嵌套检测：将包含关系转化为外环+内环 ──
    if len(result_polygons) > 1:
        result_polygons = _merge_nested_polygons(result_polygons)

    return {'polygons': result_polygons, 'lines': open_chains}


def _merge_nested_polygons(polygons):
    """
    检测多边形嵌套关系，将包含关系转化为外环+内环结构

    例如：一个大圆包含一个小圆 → 一个 Polygon(外环, [内环])
    而不是两个独立的 Polygon
    """
    if len(polygons) <= 1:
        return polygons

    # 按面积降序排序（外环面积最大）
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
            # 检查 inner 是否完全在 outer 内部（且不是 outer 自身）
            if outer.contains(inner) and not outer.equals(inner):
                interiors.append(inner.exterior)
                used[j] = True
        try:
            poly = Polygon(outer.exterior, interiors)
            if poly.is_valid:
                result.append(poly)
            else:
                # 尝试 buffer(0) 修复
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

    # 添加未被包含的独立多边形
    for i, poly in enumerate(sorted_polys):
        if not used[i]:
            result.append(poly)

    return result


def has_holes(polygons: list) -> bool:
    """检查多边形列表中是否有包含孔洞（内环）的"""
    return any(len(poly.interiors) > 0 for poly in polygons)


def count_holes(polygons: list) -> int:
    """统计多边形列表中的孔洞总数"""
    return sum(len(poly.interiors) for poly in polygons)


def extract_hole_polygons(polygons: list) -> list:
    """提取所有孔洞的内环作为独立多边形"""
    holes = []
    for poly in polygons:
        for interior in poly.interiors:
            holes.append(Polygon(interior))
    return holes


def simplify_polygon(poly: Polygon, tolerance: float = 0.01) -> Polygon:
    """简化多边形轮廓"""
    simplified = poly.simplify(tolerance, preserve_topology=True)
    if simplified.geom_type == 'Polygon':
        return simplified
    return poly


def close_line(line: LineString, tolerance: float = 1e-3) -> LineString:
    """强制闭合一条线（如果首尾点足够接近）"""
    coords = list(line.coords)
    if len(coords) < 2:
        return line
    first, last = coords[0], coords[-1]
    dist = ((first[0] - last[0])**2 + (first[1] - last[1])**2)**0.5
    if dist < tolerance and first != last:
        coords.append(first)
    return LineString(coords)
