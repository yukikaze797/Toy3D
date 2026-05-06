# python_worker/main.py
import asyncio
import json
import websockets
import trimesh
import numpy as np
from typing import Dict, List, Any
from pathlib import Path

class AssemblyFeatureDetector:
    """STL 装配特征识别器"""
    
    def __init__(self):
        self.supported_features = [
            'hole', 'thread', 'snap_fit', 'flat_surface', 
            'boss', 'rib', 'slot'
        ]
    
    def load_stl(self, stl_data: bytes) -> trimesh.Scene:
        """加载 STL 文件"""
        mesh = trimesh.load_mesh(stl_data, file_type='stl')
        return mesh
    
    def detect_holes(self, mesh: trimesh.Trimesh) -> List[Dict[str, Any]]:
        """检测孔特征"""
        # 使用你的 Python 函数
        # 这里调用你现有的 find_holes.py
        from utils.find_holes import find_holes
        holes = find_holes(mesh)
        
        features = []
        for hole in holes:
            features.append({
                'type': 'hole',
                'position': hole['center'].tolist(),
                'dimensions': {
                    'diameter': hole['diameter'],
                    'depth': hole['depth']
                },
                'confidence': hole.get('confidence', 0.8),
                'description': f"孔，直径 {hole['diameter']:.2f}mm, 深度 {hole['depth']:.2f}mm"
            })
        return features
    
    def detect_flat_surfaces(self, mesh: trimesh.Trimesh) -> List[Dict[str, Any]]:
        """检测平面特征"""
        # 使用你的 Python 函数
        from utils.svg_processor import detect_flat_surfaces
        surfaces = detect_flat_surfaces(mesh)
        
        features = []
        for surface in surfaces:
            features.append({
                'type': 'flat_surface',
                'position': surface['center'].tolist(),
                'dimensions': {
                    'width': surface['width'],
                    'height': surface['height']
                },
                'confidence': surface.get('confidence', 0.8),
                'description': f"平面，尺寸 {surface['width']:.2f}x{surface['height']:.2f}mm"
            })
        return features
    
    def analyze(self, stl_data: bytes) -> Dict[str, Any]:
        """完整分析 STL 文件"""
        mesh = self.load_stl(stl_data)
        
        # 基本信息
        bbox = mesh.bounds
        volume = mesh.volume
        surface_area = mesh.area
        
        # 特征检测
        all_features = []
        all_features.extend(self.detect_holes(mesh))
        all_features.extend(self.detect_flat_surfaces(mesh))
        # 调用其他特征检测函数
        # all_features.extend(self.detect_threads(mesh))
        # all_features.extend(self.detect_snap_fits(mesh))
        
        return {
            'success': True,
            'mesh_info': {
                'bounding_box': {
                    'min': bbox[0].tolist(),
                    'max': bbox[1].tolist()
                },
                'volume': float(volume),
                'surface_area': float(surface_area),
                'triangle_count': len(mesh.faces),
                'vertex_count': len(mesh.vertices)
            },
            'features': all_features,
            'feature_count': len(all_features)
        }


async def handle_client(websocket, path):
    """处理 WebSocket 客户端连接"""
    print(f"New client connected: {websocket.remote_address}")
    
    try:
        async for message in websocket:
            try:
                data = json.loads(message)
                command = data.get('command')
                
                if command == 'analyze_stl':
                    # 接收 STL 文件（base64 编码）
                    stl_base64 = data.get('stl_data')
                    import base64
                    stl_data = base64.b64decode(stl_base64)
                    
                    # 发送进度更新
                    await websocket.send(json.dumps({
                        'type': 'progress',
                        'status': 'analyzing',
                        'message': '正在分析 STL 文件...'
                    }))
                    
                    # 执行分析
                    detector = AssemblyFeatureDetector()
                    result = detector.analyze(stl_data)
                    
                    # 发送结果
                    await websocket.send(json.dumps({
                        'type': 'result',
                        **result
                    }))
                    
                elif command == 'ping':
                    await websocket.send(json.dumps({
                        'type': 'pong'
                    }))
                    
            except json.JSONDecodeError:
                await websocket.send(json.dumps({
                    'type': 'error',
                    'message': 'Invalid JSON format'
                }))
            except Exception as e:
                await websocket.send(json.dumps({
                    'type': 'error',
                    'message': str(e)
                }))
                
    except websockets.exceptions.ConnectionClosed:
        print(f"Client disconnected: {websocket.remote_address}")
    except Exception as e:
        print(f"Error handling client: {e}")


async def main():
    """启动 WebSocket 服务器"""
    port = int(os.environ.get('PORT', 8765))
    
    async with websockets.serve(handle_client, "0.0.0.0", port):
        print(f"WebSocket server started on port {port}")
        await asyncio.Future()  # run forever


if __name__ == '__main__':
    import os
    asyncio.run(main())