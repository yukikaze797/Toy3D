import trimesh
import numpy as np
import io
import base64
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)


class STLAdapter:
    """将内存中的 STL 数据转换为 Reco 函数可用的格式"""
    
    @staticmethod
    def load_from_base64(stl_base64: str) -> trimesh.Trimesh:
        """从 base64 编码加载 STL"""
        try:
            stl_data = base64.b64decode(stl_base64)
            mesh = trimesh.load(io.BytesIO(stl_data), file_type='stl')
            
            if isinstance(mesh, trimesh.Scene):
                meshes = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
                if meshes:
                    mesh = meshes[0]
                else:
                    raise ValueError("No valid mesh found in STL file")
            
            logger.info(f"✅ STL loaded: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
            return mesh
            
        except Exception as e:
            logger.error(f"❌ Failed to load STL: {str(e)}")
            raise
    
    @staticmethod
    def load_from_file(filepath: str) -> trimesh.Trimesh:
        """从文件加载 STL"""
        mesh = trimesh.load(filepath, file_type='stl')
        
        if isinstance(mesh, trimesh.Scene):
            meshes = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if meshes:
                mesh = meshes[0]
        
        return mesh
    
    @staticmethod
    def get_mesh_info(mesh: trimesh.Trimesh) -> Dict[str, Any]:
        """获取网格基本信息"""
        bbox = mesh.bounds
        
        return {
            'bounding_box': {
                'min': bbox[0].tolist() if len(bbox) > 0 else [0, 0, 0],
                'max': bbox[1].tolist() if len(bbox) > 1 else [0, 0, 0]
            },
            'volume': float(mesh.volume) if hasattr(mesh, 'volume') and mesh.is_watertight else 0.0,
            'surface_area': float(mesh.area) if hasattr(mesh, 'area') else 0.0,
            'triangle_count': len(mesh.faces),
            'vertex_count': len(mesh.vertices),
            'is_watertight': mesh.is_watertight,
            'is_winding_consistent': mesh.is_winding_consistent
        }
    
    @staticmethod
    def prepare_for_slicing(mesh: trimesh.Trimesh) -> Dict[str, Any]:
        """准备网格用于切片（可能需要修复）"""
        # 如果网格不封闭，尝试修复
        if not mesh.is_watertight:
            logger.warning("⚠️ Mesh is not watertight, attempting to fix...")
            try:
                mesh.fill_holes()
                mesh.remove_degenerate_faces()
                mesh.remove_duplicate_faces()
                mesh.merge_vertices()
                logger.info("✅ Mesh fixed")
            except Exception as e:
                logger.warning(f"⚠️ Failed to fix mesh: {str(e)}")
        
        return {
            'vertices': mesh.vertices,
            'faces': mesh.faces,
            'bounding_box': mesh.bounds.tolist() if len(mesh.bounds) > 0 else None
        }