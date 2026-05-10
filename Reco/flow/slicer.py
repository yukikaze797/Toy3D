"""
网格切片器
支持沿坐标轴 (X/Y/Z) 和任意方向对网格进行切片
"""
import numpy as np
from shapely.geometry import LineString


def slice_along_axis(vectors: np.ndarray, height: float, axis: str = 'z'):
    """
    沿指定坐标轴对网格进行切片

    Args:
        vectors: 三角形顶点数组，shape (N, 3, 3)
        height: 切片平面在轴上的坐标值
        axis: 切片轴 ('x', 'y', 'z')

    Returns:
        list[LineString]: 切片交线列表（2D，在切片平面上）
    """
    axis_idx = {'x': 0, 'y': 1, 'z': 2}[axis.lower()]
    h = height
    lines = []

    for i in range(len(vectors)):
        p1, p2, p3 = vectors[i]
        a1, a2, a3 = p1[axis_idx], p2[axis_idx], p3[axis_idx]

        # 完全在平面一侧 -> 跳过
        if (a1 > h and a2 > h and a3 > h) or (a1 < h and a2 < h and a3 < h):
            continue

        # 三条边
        edges = [(p1, p2), (p2, p3), (p3, p1)]
        pts = []

        for v1, v2 in edges:
            va = v1[axis_idx]
            vb = v2[axis_idx]

            # 边跨越平面
            if (va >= h and vb <= h) or (va <= h and vb >= h):
                if abs(va - vb) < 1e-12:
                    continue
                t = (h - va) / (vb - va)
                t = max(0.0, min(1.0, t))

                # 计算另外两个轴的坐标
                other = [i for i in range(3) if i != axis_idx]
                x = v1[other[0]] + t * (v2[other[0]] - v1[other[0]])
                y = v1[other[1]] + t * (v2[other[1]] - v1[other[1]])
                pts.append((float(x), float(y)))

        if len(pts) >= 2:
            # 取两个不同的点
            p_a = pts[0]
            p_b = None
            for p in pts[1:]:
                if abs(p[0] - p_a[0]) > 1e-8 or abs(p[1] - p_a[1]) > 1e-8:
                    p_b = p
                    break
            if p_b is not None:
                lines.append(LineString([p_a, p_b]))

    return lines


def slice_along_arbitrary_plane(
    o3d_mesh,
    plane_point: np.ndarray,
    plane_normal: np.ndarray,
    faces_to_check=None
):
    """
    沿任意平面对 Open3D 网格进行切片

    Args:
        o3d_mesh: Open3D TriangleMesh
        plane_point: 平面上一点，shape (3,)
        plane_normal: 平面法向量，shape (3,)
        faces_to_check: 要检查的面索引列表，None 表示所有面

    Returns:
        tuple: (chains_3d, chains_2d)
            - chains_3d: list[LineString]，3D 交线段（已连接成链）
            - chains_2d: list[LineString]，投影到切平面上的 2D 线段
    """
    vertices = np.asarray(o3d_mesh.vertices, dtype=np.float64)
    triangles = np.asarray(o3d_mesh.triangles)

    if faces_to_check is None:
        faces_to_check = range(len(triangles))

    # 归一化法向量
    normal = plane_normal / np.linalg.norm(plane_normal)

    # 构建切平面局部正交基 (U, V)
    w = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(w, normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    v /= np.linalg.norm(v)

    # Step 1: 计算每个三角形与平面的交线段
    face_intersections = {}
    epsilon = 1e-10

    for face_idx in faces_to_check:
        tri = triangles[face_idx]
        v0 = np.copy(vertices[tri[0]])
        v1 = np.copy(vertices[tri[1]])
        v2 = np.copy(vertices[tri[2]])

        dists = [
            np.dot(v0 - plane_point, normal),
            np.dot(v1 - plane_point, normal),
            np.dot(v2 - plane_point, normal),
        ]

        intersecting_edges = []
        for i in range(3):
            j = (i + 1) % 3
            dist_diff = dists[i] - dists[j]
            if abs(dist_diff) > epsilon and dists[i] * dists[j] < 0:
                t = dists[i] / dist_diff
                t = max(min(t, 1.0 - epsilon), epsilon)
                pt = v0 + t * (v1 - v0) if (i == 0 and j == 1) else \
                     (v1 + t * (v2 - v1) if (i == 1 and j == 2) else \
                      v2 + t * (v0 - v2))
                intersecting_edges.append(pt)

        if len(intersecting_edges) == 2:
            face_intersections[face_idx] = (intersecting_edges[0], intersecting_edges[1])

    # Step 2: 连接线段成连续链
    segments = [(tuple(pt1), tuple(pt2)) for pt1, pt2 in face_intersections.values()]
    connected_chains = _connect_segments(segments)

    # Step 3: 转换为 LineString
    chains_3d = []
    for chain in connected_chains:
        if len(chain) >= 2:
            chains_3d.append(LineString(chain))

    # Step 4: 投影到 2D
    chains_2d = []
    for chain_3d in chains_3d:
        coords_2d = []
        for pt_3d in chain_3d.coords:
            rel = np.array(pt_3d) - plane_point
            u_coord = np.dot(rel, u)
            v_coord = np.dot(rel, v)
            coords_2d.append((u_coord, v_coord))
        if len(coords_2d) >= 2:
            line = LineString(coords_2d)
            if not line.is_empty and line.length > 1e-10:
                chains_2d.append(line)

    return chains_3d, chains_2d


def _connect_segments(segments):
    """
    将零散线段连接成连续链

    Args:
        segments: list of (pt1_tuple, pt2_tuple)

    Returns:
        list[list]: 点链列表
    """
    if not segments:
        return []

    n = len(segments)
    used = [False] * n
    chains = []

    for i in range(n):
        if used[i]:
            continue

        s1, s2 = segments[i]
        chain = [s1, s2]
        used[i] = True
        extended = True

        while extended:
            extended = False
            for j in range(n):
                if used[j]:
                    continue
                js1, js2 = segments[j]

                if np.allclose(chain[-1], js1, atol=1e-6):
                    chain.append(js2)
                    used[j] = True
                    extended = True
                    break
                elif np.allclose(chain[-1], js2, atol=1e-6):
                    chain.append(js1)
                    used[j] = True
                    extended = True
                    break
                elif np.allclose(chain[0], js1, atol=1e-6):
                    chain.insert(0, js2)
                    used[j] = True
                    extended = True
                    break
                elif np.allclose(chain[0], js2, atol=1e-6):
                    chain.insert(0, js1)
                    used[j] = True
                    extended = True
                    break

        if len(chain) >= 2:
            chains.append(chain)

    return chains


def slice_range(bbox: dict, axis: str = 'z'):
    """获取指定轴的切片范围 (min, max)"""
    key_map = {'x': ('min_x', 'max_x'), 'y': ('min_y', 'max_y'), 'z': ('min_z', 'max_z')}
    min_key, max_key = key_map[axis.lower()]
    return bbox[min_key], bbox[max_key]


def generate_slice_heights(min_h: float, max_h: float, step_mm: float = 1.0):
    """生成一系列切片高度"""
    h = min_h
    heights = []
    while h <= max_h:
        heights.append(h)
        h += step_mm
    return heights
