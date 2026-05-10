"""
STL 模型加载器
支持 numpy-stl 和 Open3D 两种方式加载 STL 文件
"""
import os
import numpy as np
import open3d as o3d
from stl import mesh as numpy_stl


def load_stl(filepath: str):
    """
    加载 STL 文件，返回 numpy-stl 和 Open3D 两种格式的网格对象

    Args:
        filepath: STL 文件路径

    Returns:
        (numpy_mesh, o3d_mesh) 元组
        - numpy_mesh: numpy-stl Mesh 对象（用于简单轴向切片）
        - o3d_mesh: Open3D TriangleMesh 对象（用于任意方向切片）
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"STL 文件不存在: {filepath}")

    # 1. 加载 numpy-stl 格式
    numpy_mesh = numpy_stl.Mesh.from_file(filepath)
    print(f"[加载] numpy-stl: {len(numpy_mesh.vectors)} 个三角形")

    # 2. 加载 Open3D 格式
    try:
        o3d_mesh = o3d.io.read_triangle_mesh(filepath)
        if not o3d_mesh.has_triangle_normals():
            o3d_mesh.compute_triangle_normals()
        print(f"[加载] Open3D: {len(o3d_mesh.triangles)} 个三角形")
    except Exception as e:
        print(f"[加载] Open3D 直接加载失败: {e}，尝试从 numpy-stl 构建")
        # 降级：从 numpy-stl 数据构建 Open3D 网格
        vertices = numpy_mesh.vectors.reshape(-1, 3)
        unique_vertices, indices = np.unique(vertices, axis=0, return_inverse=True)
        triangles = indices.reshape(-1, 3)

        o3d_mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(unique_vertices),
            o3d.utility.Vector3iVector(triangles)
        )
        o3d_mesh.compute_triangle_normals()
        print(f"[加载] 从 numpy-stl 构建 Open3D 网格完成")

    return numpy_mesh, o3d_mesh


def get_bounding_box(numpy_mesh) -> dict:
    """
    计算 STL 模型的包围盒

    Args:
        numpy_mesh: numpy-stl Mesh 对象

    Returns:
        dict: {min_x, max_x, min_y, max_y, min_z, max_z}
    """
    vertices = numpy_mesh.vectors.reshape(-1, 3)
    min_xyz = vertices.min(axis=0)
    max_xyz = vertices.max(axis=0)

    return {
        'min_x': min_xyz[0], 'max_x': max_xyz[0],
        'min_y': min_xyz[1], 'max_y': max_xyz[1],
        'min_z': min_xyz[2], 'max_z': max_xyz[2],
    }


def summarize_mesh(numpy_mesh):
    """打印网格摘要信息"""
    bbox = get_bounding_box(numpy_mesh)
    print(f"[网格摘要]")
    print(f"  三角形数量: {len(numpy_mesh.vectors)}")
    print(f"  X 范围: [{bbox['min_x']:.2f}, {bbox['max_x']:.2f}] mm")
    print(f"  Y 范围: [{bbox['min_y']:.2f}, {bbox['max_y']:.2f}] mm")
    print(f"  Z 范围: [{bbox['min_z']:.2f}, {bbox['max_z']:.2f}] mm")
    return bbox
