import os
import numpy as np
from shapely import LineString
from shapely.geometry import Polygon
from reconstruct_2d_shape import reconstruct_2d_contours, force_close_line


def analyze_hole_details_adaptive(stl_mesh, original_mesh_o3d, candidate_regions, global_hole_locations, 
                                 slice_resolution=0.5, overlap_tolerance=0.1):
    """
    对已识别的孔洞候选区域进行自适应深度分析。
    不依赖初始切片，而是根据模型在法线方向的投影长度动态确定切片范围。
    
    Args:
        stl_mesh: numpy-stl mesh对象
        original_mesh_o3d: open3d mesh对象
        candidate_regions: dict, {region_id: region_info}
        global_hole_locations: list, 来自切片分析的结果
        slice_resolution: float, 切片步长 (mm)
        overlap_tolerance: float, 孔洞在相邻切片间重叠比例阈值，低于此值认为孔洞结束
    
    Returns:
        detailed_holes: list, 详细孔洞信息
    """
    print(f"\n[自适应孔洞深度分析] 开始分析 {len(global_hole_locations)} 个候选区域...")
    
    detailed_holes = []
    
    # 按区域ID去重处理
    processed_regions = set()
    
    for loc in global_hole_locations:
        region_id = loc['region_id']
        if region_id in processed_regions:
            continue
        processed_regions.add(region_id)
        
        print(f"\n  [区域 #{region_id}] 开始深度分析...")
        
        region_info = candidate_regions[region_id]
        region_face_indices = region_info['face_indices']
        region_normal = region_info['normal']
        
        # 1. 计算模型在法线方向的投影长度（确定切片范围）
        model_vertices = np.asarray(original_mesh_o3d.vertices)
        projections = np.dot(model_vertices, region_normal)  # 投影到法线方向
        min_proj = projections.min()
        max_proj = projections.max()
        total_length = max_proj - min_proj
        
        print(f"    模型在法线方向投影长度: {total_length:.3f} mm")
        
        # 2. 获取连通域的中心位置作为基准
        region_vectors = stl_mesh.vectors[list(region_face_indices)]
        region_vertices_3d = region_vectors.reshape(-1, 3)
        base_origin = np.mean(region_vertices_3d, axis=0)
        
        # 3. 构建局部坐标系
        world_up = np.array([0, 0, 1])
        if abs(np.dot(region_normal, world_up)) > 0.999:
            world_up = np.array([1, 0, 0])
        U = np.cross(region_normal, world_up)
        U = U / np.linalg.norm(U)
        V = np.cross(region_normal, U)
        V = V / np.linalg.norm(V)
        
        # 4. 在整个投影范围内进行密集切片
        slice_positions = np.arange(min_proj, max_proj + slice_resolution, slice_resolution)
        print(f"    将进行 {len(slice_positions)} 次切片...")
        
        # 5. 收集所有切片结果
        slice_results = []
        for i, proj_pos in enumerate(slice_positions):
            if i % 10 == 0:  # 每10次打印一次进度
                print(f"      切片进度: {i+1}/{len(slice_positions)}")
            
            # 计算当前切片平面的位置
            current_origin = base_origin + (proj_pos - np.dot(base_origin, region_normal)) * region_normal
            
            # 对整个模型进行切片
            slice_lines_3d, _ = slice_mesh_with_plane(original_mesh_o3d, region_normal, current_origin, 
                                                    set(range(len(stl_mesh.vectors))))
            
            # 投影到2D并重建轮廓
            projected_lines_2d = []
            for line_3d in slice_lines_3d:
                coords_3d = list(line_3d.coords)
                projected_coords_2d = []
                for p3d in coords_3d:
                    p3d_vec = np.array(p3d) - current_origin
                    u_coord = np.dot(p3d_vec, U)
                    v_coord = np.dot(p3d_vec, V)
                    projected_coords_2d.append((u_coord, v_coord))
                if len(projected_coords_2d) >= 2:
                    projected_lines_2d.append(LineString(projected_coords_2d))
            
            projected_lines_2d = [force_close_line(line, tolerance=1e-3) for line in projected_lines_2d]
            contour_result = reconstruct_2d_contours(projected_lines_2d, tolerance=1e-3, min_area=1e-6)
            
            # 提取孔洞
            holes_2d = []
            for j, poly in enumerate(contour_result['polygons']):
                if poly.interiors:
                    for k, interior in enumerate(poly.interiors):
                        hole_2d = Polygon(list(interior.coords))
                        holes_2d.append({
                            'polygon': hole_2d,
                            'area': hole_2d.area,
                            'centroid': hole_2d.centroid
                        })
            
            slice_results.append({
                'position': proj_pos,
                'holes': holes_2d
            })
        
        # 6. 追踪孔洞轨迹（匹配相邻切片中的相同孔洞）
        tracked_holes = track_holes_across_slices(slice_results, overlap_tolerance)
        
        # 7. 为每个追踪到的孔洞计算详细信息
        for hole_track in tracked_holes:
            if len(hole_track) < 2:  # 至少需要2个切片点才能确定深度
                continue
            
            # 计算深度
            positions = [s['position'] for s in hole_track]
            depth_mm = abs(max(positions) - min(positions))
            
            # 计算平均参数
            avg_area = np.mean([s['hole_info']['area'] for s in hole_track])
            avg_centroid_2d = np.mean([
                [s['hole_info']['centroid'].x, s['hole_info']['centroid'].y] 
                for s in hole_track
            ], axis=0)
            
            # 将2D中心转换为3D
            avg_position = np.mean(positions)
            avg_centroid_3d = base_origin + (avg_position - np.dot(base_origin, region_normal)) * region_normal + \
                             avg_centroid_2d[0] * U + avg_centroid_2d[1] * V
            
            # 计算3D边界框
            all_contours_3d = []
            for slice_data in hole_track:
                pos = slice_data['position']
                hole_2d = slice_data['hole_info']['polygon']
                current_origin = base_origin + (pos - np.dot(base_origin, region_normal)) * region_normal
                
                for point_2d in list(hole_2d.exterior.coords):
                    point_3d = current_origin + point_2d[0] * U + point_2d[1] * V
                    all_contours_3d.append(point_3d)
            
            if all_contours_3d:
                all_contours_3d = np.array(all_contours_3d)
                bbox_3d = [
                    (all_contours_3d[:, 0].min(), all_contours_3d[:, 1].min(), all_contours_3d[:, 2].min()),
                    (all_contours_3d[:, 0].max(), all_contours_3d[:, 1].max(), all_contours_3d[:, 2].max())
                ]
            else:
                bbox_3d = [(0, 0, 0), (0, 0, 0)]
            
            # 分析形状特征
            first_hole = hole_track[0]['hole_info']['polygon']
            shape_type, equiv_diameter, aspect_ratio = analyze_shape_characteristics(first_hole, avg_area)
            
            detailed_holes.append({
                'region_id': region_id,
                'hole_id': len([h for h in detailed_holes if h['region_id'] == region_id]),
                'center_3d': tuple(avg_centroid_3d),
                'bbox_3d': bbox_3d,
                'contour_3d': all_contours_3d.tolist() if len(all_contours_3d) > 0 else [],
                'depth_mm': depth_mm,
                'area_mm2': avg_area,
                'shape_type': shape_type,
                'equivalent_diameter': equiv_diameter,
                'aspect_ratio': aspect_ratio,
                'offset_range': (min(positions), max(positions)),
                'slice_count': len(hole_track),
                'track_confidence': len(hole_track) / len(positions)  # 孔洞在切片序列中的完整性
            })
    
    print(f"[自适应孔洞深度分析] 完成，共识别 {len(detailed_holes)} 个详细孔洞信息。")
    return detailed_holes
def slice_mesh_with_plane(original_mesh_o3d, plane_normal, plane_origin, faces_to_check=None):
    """
    对网格进行一次切片，返回与平面相交的线段 (3D) 和 投影后的 2D 线段。
    
    Args:
        original_mesh_o3d (open3d.geometry.TriangleMesh): 要切片的网格。
        plane_normal (np.array): 切片平面法线 (单位向量)。
        plane_origin (np.array): 切片平面上一点。
        faces_to_check (set or list, optional): 要检查的面的索引集合。如果为 None，则检查所有面。
    
    Returns:
        tuple: 
            - List[LineString]: 3D 交线段列表。
            - List[LineString]: 投影到切片平面的 2D 交线段列表。
    """
    print(f"  [切片] 对 {len(faces_to_check) if faces_to_check is not None else '所有'} 个面进行切片...")
    vertices = np.asarray(original_mesh_o3d.vertices)
    triangles = np.asarray(original_mesh_o3d.triangles)
    
    if faces_to_check is None:
        faces_to_check = range(len(triangles))
    
    all_intersections_3d = []
    all_intersections_2d = []

    for face_idx in faces_to_check:
        tri_indices = triangles[face_idx]
        v0 = vertices[tri_indices[0]]
        v1 = vertices[tri_indices[1]]
        v2 = vertices[tri_indices[2]]
        
        face_vertices = [v0, v1, v2]
        intersecting_edge_points_3d = []
        
        for i in range(3):
            edge_start = face_vertices[i]
            edge_end = face_vertices[(i+1)%3]
            
            d1 = np.dot(edge_start - plane_origin, plane_normal)
            d2 = np.dot(edge_end - plane_origin, plane_normal)

            if d1 * d2 < 0: # 边与平面相交
                t = d1 / (d1 - d2)
                intersection_point_3d = edge_start + t * (edge_end - edge_start)
                intersecting_edge_points_3d.append(intersection_point_3d)
        
        if len(intersecting_edge_points_3d) == 2:
            p1_3d, p2_3d = intersecting_edge_points_3d
            all_intersections_3d.append(LineString([p1_3d, p2_3d]))

            # --- 新增：将3D交点投影到2D切片平面坐标系 ---
            # 方法：构建切片平面的局部坐标系 (U, V, N)，然后将点投影到 U-V 平面
            # 这里使用 Gram-Schmidt 过程构造正交基
            n = plane_normal / np.linalg.norm(plane_normal)
            # 找一个不平行于 n 的向量 w
            w = np.array([1., 0., 0.]) if abs(n[0]) < 0.9 else np.array([0., 1., 0.])
            u = w - np.dot(w, n) * n
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            
            # 将3D点投影到切片平面，并转换为2D坐标
            p1_proj = p1_3d - plane_origin
            p2_proj = p2_3d - plane_origin
            
            p1_2d = np.array([np.dot(p1_proj, u), np.dot(p1_proj, v)])
            p2_2d = np.array([np.dot(p2_proj, u), np.dot(p2_proj, v)])
            
            all_intersections_2d.append(LineString([tuple(p1_2d), tuple(p2_2d)]))
    
    print(f"  [切片] 找到 {len(all_intersections_3d)} 条3D交线段，{len(all_intersections_2d)} 条2D投影线段。")
    return all_intersections_3d, all_intersections_2d # <--- 返回 2D 线段
def track_holes_across_slices(slice_results, overlap_threshold=0.1):
    """
    在连续切片中追踪相同的孔洞轨迹
    """
    if len(slice_results) < 2:
        return []
    
    tracked_holes = []
    unassigned_holes = {}  # {slice_index: [{'polygon': ..., 'area': ..., 'centroid': ...}, ...]}
    
    # 初始化第一个切片的所有孔洞为独立轨迹
    for i, slice_data in enumerate(slice_results):
        unassigned_holes[i] = slice_data['holes'].copy()
    
    for i in range(len(slice_results) - 1):
        current_slice_holes = unassigned_holes[i]
        next_slice_holes = unassigned_holes[i + 1]
        
        matched_pairs = []
        
        for j, curr_hole in enumerate(current_slice_holes):
            best_match = None
            best_overlap = 0
            
            for k, next_hole in enumerate(next_slice_holes):
                # 计算两个孔洞的重叠面积
                intersection_area = curr_hole['polygon'].intersection(next_hole['polygon']).area
                overlap_ratio = intersection_area / min(curr_hole['area'], next_hole['area'])
                
                if overlap_ratio > overlap_threshold and overlap_ratio > best_overlap:
                    best_overlap = overlap_ratio
                    best_match = (j, k)
            
            if best_match:
                matched_pairs.append(best_match)
        
        # 更新轨迹
        new_tracked = []
        for match_j, match_k in matched_pairs:
            # 检查当前孔洞是否已在轨迹中
            found_in_existing = False
            for track in tracked_holes:
                if track[-1]['slice_idx'] == i and track[-1]['hole_idx'] == match_j:
                    # 添加到现有轨迹
                    track.append({
                        'slice_idx': i + 1,
                        'hole_idx': match_k,
                        'position': slice_results[i + 1]['position'],
                        'hole_info': next_slice_holes[match_k]
                    })
                    found_in_existing = True
                    break
            
            if not found_in_existing:
                # 创建新轨迹
                new_track = [{
                    'slice_idx': i,
                    'hole_idx': match_j,
                    'position': slice_results[i]['position'],
                    'hole_info': current_slice_holes[match_j]
                }, {
                    'slice_idx': i + 1,
                    'hole_idx': match_k,
                    'position': slice_results[i + 1]['position'],
                    'hole_info': next_slice_holes[match_k]
                }]
                new_tracked.append(new_track)
        
        # 移除已匹配的孔洞
        matched_current = {j for j, _ in matched_pairs}
        matched_next = {k for _, k in matched_pairs}
        
        unassigned_holes[i] = [h for idx, h in enumerate(current_slice_holes) if idx not in matched_current]
        unassigned_holes[i + 1] = [h for idx, h in enumerate(next_slice_holes) if idx not in matched_next]
    
    # 添加剩余的轨迹
    tracked_holes.extend(new_tracked)
    
    # 处理孤立的孔洞（没有形成轨迹的）
    for slice_idx, holes in unassigned_holes.items():
        for hole in holes:
            tracked_holes.append([{
                'slice_idx': slice_idx,
                'hole_idx': -1,  # 表示孤立孔洞
                'position': slice_results[slice_idx]['position'],
                'hole_info': hole
            }])
    
    return tracked_holes

def analyze_shape_characteristics(hole_polygon, area):
    """
    分析孔洞的形状特征
    """
    # 计算等效直径（基于面积）
    equiv_diameter = 2 * np.sqrt(area / np.pi)
    
    # 计算边界框以估算长宽比
    bounds = hole_polygon.bounds  # (minx, miny, maxx, maxy)
    width = bounds[2] - bounds[0]
    height = bounds[3] - bounds[1]
    aspect_ratio = max(width, height) / min(width, height) if min(width, height) > 0 else 1.0
    
    # 判断形状类型
    if aspect_ratio < 1.5:  # 近似圆形
        shape_type = 'circle'
    elif aspect_ratio > 5:  # 狭缝
        shape_type = 'slit'
    elif 1.5 <= aspect_ratio <= 3:  # 椭圆
        shape_type = 'ellipse'
    else:  # 不规则
        shape_type = 'irregular'
    
    return shape_type, equiv_diameter, aspect_ratio

def save_hole_analysis_report(detailed_holes, output_dir="D:/Code/reports"):
    """
    保存孔洞分析报告
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    report_path = os.path.join(output_dir, "hole_analysis_report.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("孔洞分析报告\n")
        f.write("=" * 80 + "\n\n")
        
        for i, hole in enumerate(detailed_holes):
            f.write(f"孔洞 #{i+1}:\n")
            f.write(f"  区域 ID: {hole['region_id']}\n")
            f.write(f"  孔洞 ID: {hole['hole_id']}\n")
            f.write(f"  3D 中心: {hole['center_3d']}\n")
            f.write(f"  3D 边界框: {hole['bbox_3d']}\n")
            f.write(f"  深度: {hole['depth_mm']:.3f} mm\n")
            f.write(f"  面积: {hole['area_mm2']:.3f} mm²\n")
            f.write(f"  等效直径: {hole['equivalent_diameter']:.3f} mm\n")
            f.write(f"  形状类型: {hole['shape_type']}\n")
            f.write(f"  长宽比: {hole['aspect_ratio']:.2f}\n")
            f.write(f"  偏移范围: {hole['offset_range']}\n")
            f.write(f"  切片数量: {hole['slice_count']}\n")
            f.write(f"  轨迹置信度: {hole['track_confidence']:.2f}\n")
            f.write("-" * 40 + "\n")
    
    print(f"[报告生成] 孔洞分析报告已保存至: {report_path}")
