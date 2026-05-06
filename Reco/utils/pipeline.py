"""
Pipeline - 统一的 STL 分析管线

封装完整流程：
  1. 加载 STL 网格
  2. 三轴切片 + 保存 SVG 文件
  3. 每轴 SVG 堆叠（彩色深度图 + 单色轮廓图）
  4. 孔洞检测（仅轴向，不含斜面）
  5. 返回结构化结果

server.py 只调用此模块，不包含业务逻辑。
"""

import os
import base64
import time
import tempfile
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List

import numpy as np

logger = logging.getLogger("reco-pipeline")

# ---- 导入工具模块（同目录下，无需 utils. 前缀）----
from slice import (
    auto_generate_triple_axis_slices,
    save_all_triple_axis_slices,
)
from find_holes import analyze_holes_from_slice_data
from batch_stack_svg import batch_process_object


def base64_to_numpy_stl(stl_base64: str):
    """将 base64 编码的 STL 转换为 numpy-stl mesh 对象"""
    from stl import mesh as stl_mesh
    stl_bytes = base64.b64decode(stl_base64)
    tmp = tempfile.NamedTemporaryFile(suffix='.stl', delete=False)
    try:
        tmp.write(stl_bytes)
        tmp.close()
        mesh_obj = stl_mesh.Mesh.from_file(tmp.name)
    finally:
        os.unlink(tmp.name)
    return mesh_obj


def base64_to_o3d_mesh(stl_base64: str):
    """将 base64 编码的 STL 转换为 Open3D mesh 对象"""
    import open3d as o3d
    stl_bytes = base64.b64decode(stl_base64)
    tmp = tempfile.NamedTemporaryFile(suffix='.stl', delete=False)
    try:
        tmp.write(stl_bytes)
        tmp.close()
        mesh = o3d.io.read_triangle_mesh(tmp.name)
    finally:
        os.unlink(tmp.name)
    if not mesh.has_vertices():
        raise ValueError("Empty mesh loaded")
    if not mesh.has_triangle_normals():
        mesh.compute_triangle_normals()
    return mesh


def _to_python(obj):
    """递归将 numpy 类型转为 Python 原生类型，确保 JSON 可序列化"""
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_to_python(i) for i in obj]
    elif hasattr(obj, 'dtype'):  # numpy scalar
        return obj.item()
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def compute_mesh_info(mesh_obj):
    """从 numpy-stl mesh 计算基本信息"""
    vertices = mesh_obj.vectors.reshape(-1, 3)
    min_coords = vertices.min(axis=0).tolist()
    max_coords = vertices.max(axis=0).tolist()
    result = {
        "bounding_box": {
            "min": min_coords,
            "max": max_coords
        },
        "triangle_count": len(mesh_obj.vectors),
        "vertex_count": len(np.unique(vertices, axis=0)),
        "dimensions_mm": [
            max_coords[0] - min_coords[0],
            max_coords[1] - min_coords[1],
            max_coords[2] - min_coords[2]
        ]
    }
    return _to_python(result)


def run_analysis(
    stl_base64: str,
    mesh_id: Optional[str] = None,
    project_name: Optional[str] = None,
    layer_height: float = 0.5,
    min_hole_depth: float = 0.5,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    完整分析管线：
      1. 加载 STL
      2. 三轴切片（在内存中生成 SVG）
      3. 保存 SVG 切片到文件（按 X/Y/Z-axis 分目录）
      4. 每轴 SVG 堆叠生成 combined_ 文件
      5. 孔洞检测（仅轴向，不含斜面检测）
      6. 返回结构化结果（含 PNG base64）

    命名优先级: project_name > mesh_id > auto
    """
    t_start = time.time()
    base_name = project_name or mesh_id or f"mesh_{int(time.time())}"

    # ---- 自动输出目录 ----
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "..", "output", base_name)
    output_dir = os.path.abspath(output_dir)

    logger.info(f"🔧 Pipeline start: mesh_id={base_name}, layer={layer_height}mm")

    try:
        # ========== Step 1: 加载 STL ==========
        mesh_obj = base64_to_numpy_stl(stl_base64)
        mesh_info = compute_mesh_info(mesh_obj)
        logger.info(f"✅ Mesh loaded: {mesh_info['triangle_count']} triangles")

        # ========== Step 2: 三轴切片（内存中生成 SVG 内容）==========
        logger.info("🔪 Triple-axis slicing...")
        triple_result = auto_generate_triple_axis_slices(
            mesh_obj=mesh_obj,
            base_filename=base_name,
            slice_step_mm=layer_height,
        )

        # ========== Step 2.5: 将单个切片 SVG 写入磁盘（供后续 AI 对话使用）==========
        logger.info("💾 Saving individual slice SVGs...")
        save_all_triple_axis_slices(triple_result, output_dir)

        # ========== Step 3: 在内存中堆叠 SVG（跳过读回文件 + batch_process_object 的开销）==========
        logger.info("📚 Stacking SVGs in memory...")
        stacked_images = _stack_svgs_in_memory(triple_result, output_dir, export_png=True)

        # ========== Step 5: 孔洞检测（仅轴向，不含斜面）==========
        holes_data = []
        summary = {"total_holes": 0, "x_axis_holes": 0, "y_axis_holes": 0, "z_axis_holes": 0}

        logger.info("🔍 Detecting holes from slice data...")
        analysis_result = analyze_holes_from_slice_data(
            triple_result,
            project_name=base_name,
            xy_tolerance=0.1,
            area_tolerance=0.1,
            min_depth_mm=min_hole_depth,
        )
        holes_data = analysis_result.get("json_data", [])
        summary = analysis_result.get("summary", summary)

        # 保存分析报告到文件
        try:
            from find_holes import save_analysis_report
            report_output_dir = os.path.join(os.path.dirname(output_dir), f"{base_name}_analysis")
            save_analysis_report(analysis_result, project_name=base_name, output_dir=report_output_dir)
        except Exception as e:
            logger.warning(f"保存分析报告失败（不影响主流程）: {e}")

        # ========== 完成 ==========
        elapsed_ms = (time.time() - t_start) * 1000
        logger.info(f"✅ Pipeline complete in {elapsed_ms:.0f}ms: {len(holes_data)} holes")

        return _to_python({
            "success": True,
            "project_name": base_name,
            "mesh_id": mesh_id or "",
            "mesh_info": mesh_info,
            "holes": holes_data,
            "hole_count": len(holes_data),
            "summary": summary,
            "output_dir": output_dir,
            "images": stacked_images,
            "execution_time_ms": elapsed_ms,
            "error": None,
        })

    except ValueError as e:
        elapsed_ms = (time.time() - t_start) * 1000
        logger.error(f"❌ Pipeline failed (value error): {e}")
        return {
            "success": False,
            "mesh_id": base_name,
            "error": str(e),
            "holes": [],
            "hole_count": 0,
            "execution_time_ms": elapsed_ms,
        }
    except Exception as e:
        elapsed_ms = (time.time() - t_start) * 1000
        logger.error(f"❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "mesh_id": base_name,
            "error": str(e),
            "holes": [],
            "hole_count": 0,
            "execution_time_ms": elapsed_ms,
        }


def _stack_svgs_in_memory(triple_result, output_dir, export_png=True):
    """
    在内存中堆叠每轴所有切片的 SVG 内容，生成深度彩色 PNG base64。
    跳过写文件 → 读文件 → 解析 XML 的开销。
    
    只生成 depth 类型（不生成 mono），因为前端已去掉 mono 展示。
    """
    import xml.etree.ElementTree as ET
    import colorsys
    import cairosvg
    import io
    
    axis_map = {'x': 'X-axis', 'y': 'Y-axis', 'z': 'Z-axis'}
    images = []
    
    for axis_key, axis_tag in axis_map.items():
        slices = triple_result[axis_key]['slices']
        if not slices:
            continue
        
        total = len(slices)
        
        # 创建根 SVG 元素
        root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                          width="800", height="800",
                          viewBox="0 0 800 800")
        
        for idx, s in enumerate(slices):
            svg_content = s.get('svg_content', '')
            if not svg_content:
                continue
            
            try:
                svg_root = ET.fromstring(svg_content)
            except ET.ParseError:
                continue
            
            # 深度颜色：蓝(0.66) → 红(0)
            ratio = idx / max(total - 1, 1)
            h = 0.66 * (1 - ratio)
            r, g, b = colorsys.hsv_to_rgb(h, 0.9, 0.8)
            layer_color = f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
            
            for child in svg_root:
                child.set('stroke', layer_color)
                if child.get('fill') and child.get('fill') != 'none':
                    child.set('fill', 'none')
                root.append(child)
        
        stacked_svg = ET.tostring(root, encoding='utf-8', xml_declaration=True).decode('utf-8')
        
        # 可选：保存组合 SVG 到文件（便于调试）
        os.makedirs(output_dir, exist_ok=True)
        svg_path = os.path.join(output_dir, f"combined_{axis_tag}_depth.svg")
        with open(svg_path, 'w', encoding='utf-8') as f:
            f.write(stacked_svg)
        
        # 内存中渲染 PNG → base64
        png_base64 = ""
        if export_png:
            try:
                png_data = cairosvg.svg2png(bytestring=stacked_svg.encode('utf-8'), scale=1.0)
                png_base64 = base64.b64encode(png_data).decode('utf-8')
                
                # 也保存 PNG 文件（可选）
                png_path = os.path.join(output_dir, f"combined_{axis_tag}_depth.png")
                with open(png_path, 'wb') as f:
                    f.write(png_data)
            except Exception as e:
                logger.warning(f"cairosvg 渲染 {axis_tag} 失败: {e}")
        
        images.append({
            "axis": axis_tag,
            "type": "depth",
            "svg_filename": f"combined_{axis_tag}_depth.svg",
            "png_base64": png_base64,
        })
    
    return images


def run_slice(
    stl_base64: str,
    mesh_id: Optional[str] = None,
    step_mm: float = 1.0,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    仅执行三轴切片 + 保存 SVG + 堆叠（不执行孔洞检测）
    """
    t_start = time.time()
    base_name = mesh_id or f"mesh_{int(time.time())}"

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "..", "output", base_name)
    output_dir = os.path.abspath(output_dir)

    try:
        mesh_obj = base64_to_numpy_stl(stl_base64)
        mesh_info = compute_mesh_info(mesh_obj)

        triple_result = auto_generate_triple_axis_slices(
            mesh_obj=mesh_obj,
            base_filename=base_name,
            slice_step_mm=step_mm,
        )

        # 保存 SVG 到文件
        save_all_triple_axis_slices(triple_result, output_dir)

        # 堆叠 SVG
        batch_process_object(output_dir)

        # 收集切片信息（包含 SVG 内容，便于客户端立即使用）
        slices_output = []
        for axis_key in ['x', 'y', 'z']:
            axis_data = triple_result.get(axis_key, {})
            for s in axis_data.get('slices', []):
                slices_output.append({
                    "axis": axis_key,
                    "height_mm": s['height'],
                    "filename": s['filename'],
                    "svg_content": s.get('svg_content', ''),
                })

        elapsed_ms = (time.time() - t_start) * 1000
        return _to_python({
            "success": True,
            "mesh_id": base_name,
            "step_mm": step_mm,
            "mesh_info": mesh_info,
            "slice_count": len(slices_output),
            "slices": slices_output,
            "svg_output_dir": output_dir,
            "error": None,
        })

    except Exception as e:
        elapsed_ms = (time.time() - t_start) * 1000
        logger.error(f"❌ Slice pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "mesh_id": base_name,
            "error": str(e),
            "slices": [],
        }


def run_render(
    stl_base64: str,
    mesh_id: Optional[str] = None,
    directions: Optional[List[str]] = None,
    color_hex: str = "#00A6FF",
) -> Dict[str, Any]:
    """
    渲染 STL 模型的六视图（PNG），返回 base64 编码的图片数据。
    （此功能保持独立，不涉及切片/文件系统）
    """
    import open3d as o3d
    from PIL import Image
    import io

    t_start = time.time()
    base_name = mesh_id or f"mesh_{int(time.time())}"
    if directions is None:
        directions = ["front", "back", "left", "right", "top", "bottom"]

    try:
        # 加载 STL（使用本模块的 base64_to_o3d_mesh）
        o3d_mesh = base64_to_o3d_mesh(stl_base64)
        o3d_mesh.compute_vertex_normals()

        # 将模型居中到原点（与 CADAM 前端 MeshPreview 的 geometry.center() 对齐）
        center = o3d_mesh.get_center()
        o3d_mesh.translate(-center)

        # 解析颜色
        hex_color = color_hex.lstrip('#')
        r, g, b = int(hex_color[0:2], 16) / 255.0, int(hex_color[2:4], 16) / 255.0, int(hex_color[4:6], 16) / 255.0
        o3d_mesh.paint_uniform_color([r, g, b])

        # 视图方向
        view_params = {
            "front":  ([0, 0, -1], [0, 1, 0]),
            "back":   ([0, 0, 1],  [0, 1, 0]),
            "left":   ([1, 0, 0],  [0, 1, 0]),
            "right":  ([-1, 0, 0], [0, 1, 0]),
            "top":    ([0, 1, 0],  [0, 0, -1]),
            "bottom": ([0, -1, 0], [0, 0, 1]),
        }

        width, height = 800, 800
        images_output = []

        for direction in directions:
            if direction not in view_params:
                continue

            front, up = view_params[direction]

            vis = o3d.visualization.Visualizer()
            vis.create_window(width=width, height=height, visible=False)
            vis.add_geometry(o3d_mesh)

            opt = vis.get_render_option()
            opt.background_color = np.array([1, 1, 1])

            ctr = vis.get_view_control()
            ctr.set_front(front)
            ctr.set_up(up)
            ctr.set_lookat(o3d_mesh.get_center())
            ctr.set_zoom(0.8)

            vis.poll_events()
            vis.update_renderer()

            image = vis.capture_screen_float_buffer(do_render=True)
            vis.destroy_window()

            # 转 PIL Image，白底变透明
            image_array = (np.asarray(image) * 255).astype(np.uint8)
            img_pil = Image.fromarray(image_array).convert("RGBA")
            datas = img_pil.getdata()
            new_data = []
            for pixel in datas:
                if pixel[0] > 250 and pixel[1] > 250 and pixel[2] > 250:
                    new_data.append((255, 255, 255, 0))
                else:
                    new_data.append(pixel)
            img_pil.putdata(new_data)

            buffer = io.BytesIO()
            img_pil.save(buffer, format="PNG")
            img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

            images_output.append({
                "direction": direction,
                "format": "png",
                "width": width,
                "height": height,
                "base64": img_base64,
            })

        elapsed_ms = (time.time() - t_start) * 1000
        return _to_python({
            "success": True,
            "mesh_id": base_name,
            "images": images_output,
            "error": None,
        })

    except Exception as e:
        elapsed_ms = (time.time() - t_start) * 1000
        logger.error(f"❌ Render pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "mesh_id": base_name,
            "error": str(e),
            "images": [],
        }
