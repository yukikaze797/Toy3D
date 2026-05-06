import sys
from pathlib import Path
import numpy as np
from typing import Dict, Any, List, Optional
import logging

# 添加 Reco 目录到 Python 路径
RECO_PATH = Path(__file__).parent.parent.parent / 'Reco'
if str(RECO_PATH) not in sys.path:
    sys.path.insert(0, str(RECO_PATH))

from .stl_adapter import STLAdapter
from Reco.utils.slice import slice_mesh
from Reco.utils.find_holes import find_holes
from utils.find_hole_by_region import find_hole_by_region
from utils.find_hole_on_slope import find_hole_on_slope

import trimesh
logger = logging.getLogger(__name__)


class FeatureDetector:
    """集成 Reco 特征识别函数"""
    
    def __init__(self):
        self.supported_features = [
            'hole', 'thread', 'snap_fit', 'flat_surface', 
            'boss', 'rib', 'slot'
        ]
    
    def detect_holes_along_axes(self, mesh: trimesh.Trimesh, 
                                 layer_height: float = 0.2) -> List[Dict[str, Any]]:
        """
        检测沿坐标轴方向的孔
        
        Args:
            mesh: trimesh 网格对象
            layer_height: 切片层高度（mm）
        
        Returns:
            孔特征列表
        """
        try:
            logger.info(f"🔍 Detecting holes along axes (layer_height={layer_height}mm)...")
            
            # 1. 切片
            slices = slice_mesh(mesh, layer_height=layer_height)
            logger.info(f"   Created {len(slices)} slices")
            
            # 2. 检测孔
            holes = find_holes(slices)
            logger.info(f"   Found {len(holes)} holes")
            
            # 3. 转换为统一格式
            features = []
            for i, hole in enumerate(holes):
                feature = {
                    'type': 'hole',
                    'position': {
                        'x': float(hole.get('center_x', 0)),
                        'y': float(hole.get('center_y', 0)),
                        'z': float(hole.get('center_z', 0))
                    },
                    'dimensions': {
                        'diameter': float(hole.get('diameter', 0)),
                        'depth': float(hole.get('depth', 0))
                    },
                    'confidence': float(hole.get('confidence', 0.8)),
                    'description': f"孔 #{i+1}, 直径 {hole.get('diameter', 0):.2f}mm"
                }
                features.append(feature)
            
            return features
            
        except Exception as e:
            logger.error(f"❌ Hole detection failed: {str(e)}", exc_info=True)
            return []
    
    def detect_holes_by_region(self, mesh: trimesh.Trimesh,
                                region: Dict[str, float],
                                layer_height: float = 0.2) -> List[Dict[str, Any]]:
        """
        按区域检测孔
        
        Args:
            mesh: trimesh 网格对象
            region: 区域定义 {min_x, max_x, min_y, max_y, min_z, max_z}
            layer_height: 切片层高度
        
        Returns:
            区域内的孔特征列表
        """
        try:
            logger.info(f"🔍 Detecting holes in region...")
            
            slices = slice_mesh(mesh, layer_height=layer_height)
            holes = find_hole_by_region(slices, region)
            
            features = []
            for i, hole in enumerate(holes):
                feature = {
                    'type': 'hole',
                    'position': {
                        'x': float(hole.get('center_x', 0)),
                        'y': float(hole.get('center_y', 0)),
                        'z': float(hole.get('center_z', 0))
                    },
                    'dimensions': {
                        'diameter': float(hole.get('diameter', 0)),
                        'depth': float(hole.get('depth', 0))
                    },
                    'confidence': float(hole.get('confidence', 0.8)),
                    'description': f"区域孔 #{i+1}, 直径 {hole.get('diameter', 0):.2f}mm"
                }
                features.append(feature)
            
            return features
            
        except Exception as e:
            logger.error(f"❌ Region hole detection failed: {str(e)}", exc_info=True)
            return []
    
    def detect_holes_on_slope(self, mesh: trimesh.Trimesh,
                               slope_angle: float = 45.0,
                               layer_height: float = 0.2) -> List[Dict[str, Any]]:
        """
        检测斜面上的孔
        
        Args:
            mesh: trimesh 网格对象
            slope_angle: 斜面角度（度）
            layer_height: 切片层高度
        
        Returns:
            斜面上的孔特征列表
        """
        try:
            logger.info(f"🔍 Detecting holes on slope (angle={slope_angle}°)...")
            
            slices = slice_mesh(mesh, layer_height=layer_height)
            holes = find_hole_on_slope(slices, slope_angle)
            
            features = []
            for i, hole in enumerate(holes):
                feature = {
                    'type': 'hole',
                    'position': {
                        'x': float(hole.get('center_x', 0)),
                        'y': float(hole.get('center_y', 0)),
                        'z': float(hole.get('center_z', 0))
                    },
                    'dimensions': {
                        'diameter': float(hole.get('diameter', 0)),
                        'depth': float(hole.get('depth', 0))
                    },
                    'confidence': float(hole.get('confidence', 0.8)),
                    'description': f"斜面孔 #{i+1}, 直径 {hole.get('diameter', 0):.2f}mm"
                }
                features.append(feature)
            
            return features
            
        except Exception as e:
            logger.error(f"❌ Slope hole detection failed: {str(e)}", exc_info=True)
            return []
    
    def detect_flat_surfaces(self, mesh: trimesh.Trimesh,
                              normal_tolerance: float = 0.1) -> List[Dict[str, Any]]:
        """
        检测平面特征
        
        Args:
            mesh: trimesh 网格对象
            normal_tolerance: 法线容差
        
        Returns:
            平面特征列表
        """
        try:
            logger.info("🔍 Detecting flat surfaces...")
            
            # 聚类法线方向相似的三角形
            normals = mesh.face_normals
            positions = mesh.vertices
            
            # 简化：检测与坐标轴垂直的大平面
            features = []
            
            for axis in range(3):  # x, y, z
                # 找到法线接近该轴的三角形
                mask = np.abs(normals[:, axis]) > (1 - normal_tolerance)
                if np.sum(mask) > 10:  # 至少 10 个三角形
                    face_indices = np.where(mask)[0]
                    face_vertices = mesh.vertices[mesh.faces[face_indices].flatten()]
                    
                    # 计算平面中心
                    center = np.mean(face_vertices, axis=0)
                    
                    # 计算平面尺寸
                    bbox = np.min(face_vertices, axis=0), np.max(face_vertices, axis=0)
                    size = bbox[1] - bbox[0]
                    
                    feature = {
                        'type': 'flat_surface',
                        'position': {
                            'x': float(center[0]),
                            'y': float(center[1]),
                            'z': float(center[2])
                        },
                        'dimensions': {
                            'width': float(size[0]),
                            'height': float(size[1]),
                            'length': float(size[2])
                        },
                        'confidence': 0.8,
                        'description': f"平面 (轴{axis}), 尺寸 {size[0]:.2f}x{size[1]:.2f}x{size[2]:.2f}mm"
                    }
                    features.append(feature)
            
            logger.info(f"   Found {len(features)} flat surfaces")
            return features
            
        except Exception as e:
            logger.error(f"❌ Flat surface detection failed: {str(e)}", exc_info=True)
            return []
    
    def analyze(self, mesh: trimesh.Trimesh,
                detect_holes: bool = True,
                detect_flat_surfaces: bool = True,
                layer_height: float = 0.2) -> Dict[str, Any]:
        """
        完整分析 STL 文件
        
        Args:
            mesh: trimesh 网格对象
            detect_holes: 是否检测孔
            detect_flat_surfaces: 是否检测平面
            layer_height: 切片层高度
        
        Returns:
            分析结果
        """
        try:
            logger.info("📊 Starting full STL analysis...")
            
            all_features = []
            
            # 1. 检测孔（沿坐标轴）
            if detect_holes:
                holes = self.detect_holes_along_axes(mesh, layer_height)
                all_features.extend(holes)
                logger.info(f"   Holes: {len(holes)}")
            
            # # 2. 检测平面
            # if detect_flat_surfaces:
            #     surfaces = self.detect_flat_surfaces(mesh)
            #     all_features.extend(surfaces)
            #     logger.info(f"   Flat surfaces: {len(surfaces)}")
            
            # 3. 获取网格信息
            mesh_info = STLAdapter.get_mesh_info(mesh)
            
            result = {
                'success': True,
                'mesh_info': mesh_info,
                'features': all_features,
                'feature_count': len(all_features)
            }
            
            logger.info(f"✅ Analysis completed: {len(all_features)} features found")
            return result
            
        except Exception as e:
            logger.error(f"❌ Analysis failed: {str(e)}", exc_info=True)
            return {
                'success': False,
                'error': str(e),
                'mesh_info': {},
                'features': [],
                'feature_count': 0
            }