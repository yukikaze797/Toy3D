import trimesh
import numpy as np
import networkx as nx
import open3d as o3d


# =========================
# 1. 读取 STL
# =========================
mesh_trimesh = trimesh.load(r"D:\\Code\\Test_SAMPLE\\hole_on_slope.STL")

# 转成 Open3D mesh（用于可视化）
mesh_o3d = o3d.geometry.TriangleMesh(
    vertices=o3d.utility.Vector3dVector(mesh_trimesh.vertices),
    triangles=o3d.utility.Vector3iVector(mesh_trimesh.faces)
)
mesh_o3d.compute_vertex_normals()


# =========================
# 2. 找 boundary edges
# =========================
edges = mesh_trimesh.edges_sorted
edges_face_count = mesh_trimesh.edges_face

boundary_edges = edges[edges_face_count == 1]

print(f"Boundary edges count: {len(boundary_edges)}")


# =========================
# 3. 构建图 → 找环
# =========================
G = nx.Graph()

for e in boundary_edges:
    G.add_edge(e[0], e[1])

loops = list(nx.connected_components(G))
print(f"Detected loops: {len(loops)}")


# =========================
# 4. 计算每个loop的中心和半径
# =========================
loop_infos = []

for loop in loops:
    pts = mesh_trimesh.vertices[list(loop)]
    center = pts.mean(axis=0)
    radius = np.mean(np.linalg.norm(pts - center, axis=1))

    loop_infos.append({
        "indices": loop,
        "points": pts,
        "center": center,
        "radius": radius
    })

# 按半径排序（区分内外壁）
loop_infos = sorted(loop_infos, key=lambda x: x["radius"])


# =========================
# 5. 合并内外壁 → 得到端口中心
# =========================
ports = []

# 每两个loop为一组（内+外）
for i in range(0, len(loop_infos), 2):
    group = loop_infos[i:i+2]

    centers = [g["center"] for g in group]
    port_center = np.mean(centers, axis=0)

    ports.append(port_center)

print("Detected ports:")
for p in ports:
    print(p)


# =========================
# 6. 可视化 boundary edges（红色）
# =========================
edge_points = []
edge_lines = []

for i, e in enumerate(boundary_edges):
    v0 = mesh_trimesh.vertices[e[0]]
    v1 = mesh_trimesh.vertices[e[1]]

    edge_points.append(v0)
    edge_points.append(v1)
    edge_lines.append([2*i, 2*i+1])

edge_points = np.array(edge_points)

line_set = o3d.geometry.LineSet(
    points=o3d.utility.Vector3dVector(edge_points),
    lines=o3d.utility.Vector2iVector(edge_lines)
)

line_set.paint_uniform_color([1, 0, 0])  # 红色


# =========================
# 7. 可视化端口中心（蓝色球）
# =========================
spheres = []

for p in ports:
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.5)
    sphere.translate(p)
    sphere.paint_uniform_color([0, 0, 1])  # 蓝色
    spheres.append(sphere)


# =========================
# 8. 显示
# =========================
mesh_o3d.paint_uniform_color([0.7, 0.7, 0.7])  # 灰色模型

o3d.visualization.draw_geometries(
    [mesh_o3d, line_set] + spheres,
    window_name="Port Detection"
)