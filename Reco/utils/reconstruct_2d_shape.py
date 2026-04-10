
from shapely import polygonize, unary_union,line_merge
from shapely.geometry import LineString, Polygon
import numpy as np
def merge_lines_into_polygons_safe(lines: list, tolerance=1e-6):
    """
    安全的线段合并：适用于任意切片方向
    ✅ 替代有问题的手动连接逻辑，使用shapely内置智能算法
    """
    if not lines:
        return {'polygons': [], 'lines': []}

    # ✅ 第一步：清理无效线段
    valid_lines = [
        line for line in lines
        if line is not None
        and not line.is_empty
        and line.length > tolerance
        and len(list(line.coords)) >= 2
    ]

    if not valid_lines:
        return {'polygons': [], 'lines': []}

    try:
        # ✅ 使用较小容差的 linemerge（避免过度连接）
        merged = line_merge(valid_lines)
        polygons = list(polygonize(merged))

        # ✅ 提取未闭合的线段
        remaining_lines = []
        def extract_open_lines(geom):
            if isinstance(geom, LineString):
                if not geom.is_closed:
                    remaining_lines.append(geom)
            elif hasattr(geom, 'geoms'):  # Multi-line geometry
                for sub_geom in geom.geoms:
                    extract_open_lines(sub_geom)

        if hasattr(merged, 'geoms'):
            for g in merged.geoms:
                extract_open_lines(g)
        elif not merged.is_empty and isinstance(merged, LineString) and not merged.is_closed:
            remaining_lines.append(merged)

        # ✅ 如果没有生成多边形，保留原始线段（但过滤掉太短的）
        if not polygons and not remaining_lines:
            remaining_lines = [line for line in valid_lines if line.length > tolerance * 10]

        return {'polygons': polygons, 'lines': remaining_lines}

    except Exception as e:
        print(f"[警告] 合并失败: {e}，返回原始线段")
        return {'polygons': [], 'lines': valid_lines}

def connect_nearby_segments(lines, tolerance=1e-5):
    """
    修复后的线段连接函数
    """
    
    
    if len(lines) <= 1:
        return lines
    
    # 将所有线段的端点存储起来
    points_to_lines = {}  # (x,y) -> [(line_index, 'start'/'end')]
    
    for i, line in enumerate(lines):
        coords = list(line.coords)
        if len(coords) < 2:
            continue
            
        start = coords[0]
        end = coords[-1]
        
        # 使用容差范围内的坐标作为键
        start_key = (round(start[0] / tolerance), round(start[1] / tolerance))
        end_key = (round(end[0] / tolerance), round(end[1] / tolerance))
        
        if start_key not in points_to_lines:
            points_to_lines[start_key] = []
        points_to_lines[start_key].append((i, 'start'))
        
        if end_key not in points_to_lines:
            points_to_lines[end_key] = []
        points_to_lines[end_key].append((i, 'end'))
    
    # 创建邻接图
    graph = {i: [] for i in range(len(lines))}
    
    # 连接接近的端点
    for point_key, line_data in points_to_lines.items():
        if len(line_data) > 1:
            # 多个线段共享接近的端点，建立连接
            for i in range(len(line_data)):
                for j in range(i + 1, len(line_data)):
                    idx1, pos1 = line_data[i]
                    idx2, pos2 = line_data[j]
                    if idx1 != idx2:
                        graph[idx1].append(idx2)
                        graph[idx2].append(idx1)
    
    # 使用DFS找到连通分量
    visited = set()
    connected_components = []
    
    for i in range(len(lines)):
        if i not in visited:
            component = []
            stack = [i]
            while stack:
                curr = stack.pop()
                if curr not in visited:
                    visited.add(curr)
                    component.append(curr)
                    for neighbor in graph[curr]:
                        if neighbor not in visited:
                            stack.append(neighbor)
            if component:
                connected_components.append(component)
    
    # 对每个连通分量内的线段进行连接
    result_lines = []
    
    for component in connected_components:
        if len(component) == 1:
            # 单个线段，直接添加
            result_lines.append(lines[component[0]])
        else:
            # 多个线段，尝试连接
            component_lines = [lines[i] for i in component]
            result_lines.extend(attempt_merge_lines(component_lines, tolerance))
    
    return result_lines
def attempt_merge_lines(lines, tolerance):
    """
    尝试合并一组线段
    """
    from shapely.ops import linemerge
    from shapely.geometry import LineString
    
    try:
        merged = linemerge(lines)
        if hasattr(merged, 'geoms'):
            return list(merged.geoms)
        else:
            return [merged]
    except:
        # 如果linemerge失败，返回原始线段
        return lines
def distance(p1, p2):
    """计算两点间距离"""
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**0.5
def force_close_line(line, tolerance=1e-6):
    """如果线段首尾距离小于 tolerance，则将其闭合（重复首点）。"""
    coords = list(line.coords)
    if len(coords) < 2:
        return line
    p0 = np.array(coords[0])
    p_last = np.array(coords[-1])
    if np.linalg.norm(p0 - p_last) < tolerance:
        # 首尾已足够接近，强制闭合
        coords.append(coords[0])  # 重复首点
        return LineString(coords)
    return line

def reconstruct_2d_contours(lines_2d, tolerance=1e-6, min_area=1e-6):
    """
    将一组2D线段（LineString列表）重建为闭合轮廓（Polygon列表），
    包含外边界和内部孔洞（interiors）。

    Args:
        lines_2d (List[LineString]): 所有切片产生的2D线段
        tolerance (float): 线段端点合并容差（单位：模型坐标系）
        min_area (float): 过滤掉面积小于该值的微小轮廓（防止伪影）

    Returns:
        dict: 包含 'polygons' 和 'lines' 键的字典。
              - 'polygons' (list): 成功闭合的多边形列表 (Shapely Polygon)。
              - 'lines' (list): 未能闭合的原始线段列表 (Shapely LineString)。
    """
    if not lines_2d:
        return {'polygons': [], 'lines': []}


    # 1. 合并所有线段（处理共线、重叠、端点接近的情况）
    merged = unary_union([line for line in lines_2d if not line.is_empty])

    # 2. 尝试从合并后的线网络中提取闭合环
    polygons = list(polygonize(merged))

    # 3. 过滤掉太小的伪影
    polygons = [poly for poly in polygons if poly.area > min_area]

    # 4. （可选）按面积降序排序，便于后续分析
    polygons.sort(key=lambda p: p.area, reverse=True)

    # 5. 检查合并后的结果类型，提取未闭合的线段
    remaining_lines = []
    if hasattr(merged, 'geoms'):  # MultiLineString 或 GeometryCollection
        for geom in merged.geoms:
            if isinstance(geom, LineString) and not geom.is_closed:
                remaining_lines.append(geom)
    elif isinstance(merged, LineString) and not merged.is_closed:
        remaining_lines.append(merged)

    # 如果polygonize失败，所有原始线段都归入remaining_lines
    if not polygons:
        remaining_lines = [line for line in lines_2d if not line.is_empty]

    return {'polygons': polygons, 'lines': remaining_lines}
def reconstruct_2d_contours_advanced(lines_2d, tolerance=1e-6, min_area=1e-6):
    """
    高级轮廓重建 - 能够处理断裂的线段
    """
    from shapely.geometry import LineString, Polygon
    from shapely.ops import polygonize, linemerge
    import numpy as np
    
    if not lines_2d:
        return {'polygons': [], 'lines': []}
    
    # 1. 清理线段
    valid_lines = []
    for line in lines_2d:
        if not line.is_empty and line.length > tolerance:
            # 确保线段至少有两个不同的点
            coords = list(line.coords)
            if len(coords) >= 2 and coords[0] != coords[-1]:
                valid_lines.append(line)
            elif len(coords) >= 3:  # 可能是闭合线段
                valid_lines.append(line)
    
    if not valid_lines:
        return {'polygons': [], 'lines': []}
    
    # 2. 使用贪心算法连接接近的端点
    connected_lines = connect_nearby_segments(valid_lines, tolerance * 10)  # 放宽容差用于连接
    
    # 3. 尝试合并为更长的线段
    merged_lines = linemerge(connected_lines)
    
    # 4. 从合并后的线段中提取多边形
    if hasattr(merged_lines, 'geoms'):
        potential_polygons = []
        remaining_lines = []
        
        for geom in merged_lines.geoms:
            if geom.is_closed and geom.length > tolerance:
                try:
                    # 尝试创建多边形
                    if len(list(geom.coords)) >= 4:  # 至少4个点才能形成多边形
                        poly = Polygon(list(geom.coords))
                        if poly.is_valid and poly.area > min_area:
                            potential_polygons.append(poly)
                        else:
                            # 如果多边形无效，尝试buffer修复
                            buffered = geom.buffer(tolerance * 0.5, cap_style=2, join_style=2)
                            if hasattr(buffered, 'area') and buffered.area > min_area:
                                potential_polygons.append(buffered)
                    else:
                        remaining_lines.append(geom)
                except:
                    remaining_lines.append(geom)
            else:
                remaining_lines.append(geom)
        
        return {'polygons': potential_polygons, 'lines': remaining_lines}
    else:
        # 单个几何体
        if merged_lines.is_closed and merged_lines.length > tolerance:
            try:
                if len(list(merged_lines.coords)) >= 4:
                    poly = Polygon(list(merged_lines.coords))
                    if poly.is_valid and poly.area > min_area:
                        return {'polygons': [poly], 'lines': []}
                    else:
                        # 尝试buffer修复
                        buffered = merged_lines.buffer(tolerance * 0.5, cap_style=2, join_style=2)
                        if buffered.area > min_area:
                            return {'polygons': [buffered], 'lines': []}
            except:
                pass
        
        return {'polygons': [], 'lines': [merged_lines] if not merged_lines.is_empty else []}
def reconstruct_2d_contours_improved(lines_2d, tolerance=1e-6, min_area=1e-6):
    """
    改进的轮廓重建 - 平衡了原始方法的稳定性与连接断裂线段的能力
    ✅ 直接使用安全的合并算法
    """
    return merge_lines_into_polygons_safe(lines_2d, tolerance)
def reconstruct_2d_contours_final(lines_2d, tolerance=1e-6, min_area=1e-6):
    """
    最终版本的轮廓重建 - 结合了安全合并和高级连接逻辑
    """
    # 先尝试安全合并
    if not lines_2d:
        return {'polygons': [], 'lines': []}

    # 清理无效线段
    valid_lines = []
    for line in lines_2d:
        if (line is not None and 
            not line.is_empty and 
            hasattr(line, 'length') and
            line.length > tolerance and 
            len(list(line.coords)) >= 2):
            # 额外验证：确保坐标都是数字
            coords = list(line.coords)
            if all(isinstance(x, (int, float)) and isinstance(y, (int, float)) for x, y in coords):
                valid_lines.append(line)

    if not valid_lines:
        return {'polygons': [], 'lines': []}

    try:
        from shapely.ops import linemerge, polygonize
        
        # 安全调用 linemerge
        merged = linemerge(valid_lines)
        
        if merged is None or merged.is_empty:
            return {'polygons': [], 'lines': valid_lines}
        
        # 确保 merged 是有效的几何对象列表
        geometries_for_polygonize = []
        if hasattr(merged, 'geoms'):
            geometries_for_polygonize = [g for g in merged.geoms 
                                       if g is not None and not g.is_empty]
        elif hasattr(merged, 'is_empty') and not merged.is_empty:
            geometries_for_polygonize = [merged]
        else:
            return {'polygons': [], 'lines': valid_lines}
        
        # 安全调用 polygonize
        if geometries_for_polygonize:
            polygons = list(polygonize(geometries_for_polygonize))
            # 过滤无效多边形
            polygons = [p for p in polygons if p.is_valid and p.area > min_area]
        else:
            polygons = []
        
        # 提取剩余线段
        remaining_lines = []
        if hasattr(merged, 'geoms'):
            for geom in merged.geoms:
                if (geom is not None and 
                    not geom.is_empty and 
                    isinstance(geom, LineString) and 
                    not geom.is_closed):
                    remaining_lines.append(geom)
        elif (merged is not None and 
              not merged.is_empty and 
              isinstance(merged, LineString) and 
              not merged.is_closed):
            remaining_lines.append(merged)

        # 排序多边形
        polygons.sort(key=lambda p: p.area, reverse=True)
        
        return {'polygons': polygons, 'lines': remaining_lines}

    except Exception as e:
        print(f"[警告] 重建失败: {e}")
        return {'polygons': [], 'lines': valid_lines}
def project_lines_to_2d_with_basis(lines_3d, plane_normal, plane_origin,return_basis=False):
    """
    将3D线段投影到2D切片平面，使用正确的基底
    """
    # 构建切片平面的正交基
    n = plane_normal / np.linalg.norm(plane_normal)
    if abs(n[2]) < 0.9:
        u = np.cross(n, [0, 0, 1])
    else:
        u = np.cross(n, [1, 0, 0])
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    v = v / np.linalg.norm(v)
    
    projected_lines_2d = []
    for line_3d in lines_3d:
        coords_3d = list(line_3d.coords)
        coords_2d = []
        
        for p3d in coords_3d:
            rel_pos = np.array(p3d) - plane_origin
            u_coord = np.dot(rel_pos, u)
            v_coord = np.dot(rel_pos, v)
            coords_2d.append((u_coord, v_coord))
        
        if len(coords_2d) >= 2:
            try:
                line_2d = LineString(coords_2d)
                if not line_2d.is_empty and line_2d.length > 1e-10:
                    projected_lines_2d.append(line_2d)
            except:
                continue
    if return_basis:
        return projected_lines_2d,u,v,n
    else:
        return projected_lines_2d