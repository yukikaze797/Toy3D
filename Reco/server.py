"""
Reco Backend - 统一的 STL 切片/孔检测/渲染 API 服务

server.py 是薄调用层，所有业务逻辑委托给 utils/pipeline.py。
"""

import sys
import os
import logging
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# 确保 utils 目录在 Python 路径中
UTILS_PATH = Path(__file__).parent / "utils"
if str(UTILS_PATH) not in sys.path:
    sys.path.insert(0, str(UTILS_PATH))

# 日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("reco-server")

# ---- 引入 Pipeline（所有业务逻辑在 pipeline.py 中）----
from utils.pipeline import run_analysis, run_slice, run_render
from utils.openscad_compile import compile_openscad

# ==================== FastAPI 应用 ====================

app = FastAPI(
    title="Reco Backend",
    description="STL 切片、孔洞检测与模型渲染服务",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== 数据模型 ====================

class AnalysisRequest(BaseModel):
    """完整分析请求 - 切片 + 孔洞检测"""
    stl_base64: str
    mesh_id: Optional[str] = None
    project_name: Optional[str] = None
    conversation_id: Optional[str] = None
    layer_height: float = 0.5
    min_hole_depth: float = 0.5

class SliceRequest(BaseModel):
    """切片请求"""
    stl_base64: str
    axis: str = "z"
    step_mm: float = 1.0
    mesh_id: Optional[str] = None

class RenderRequest(BaseModel):
    """渲染请求"""
    stl_base64: str
    directions: List[str] = ["front", "back", "left", "right", "top", "bottom"]
    color_hex: str = "#00A6FF"
    mesh_id: Optional[str] = None


class OpenSCADCompileRequest(BaseModel):
    """OpenSCAD 编译+验证请求"""
    code: str
    directions: List[str] = ["front", "back", "left", "right", "top", "bottom"]
    color_hex: str = "#00A6FF"
    stl_base64: Optional[str] = None

# ==================== API 端点 ====================

@app.get("/")
async def root():
    return {
        "service": "Reco Backend",
        "version": "2.0.0",
        "endpoints": {
            "/health": "健康检查",
            "/analyze": "POST - 完整 STL 分析（切片 + SVG 保存 + 堆叠 + 孔洞检测）",
            "/slice": "POST - 三轴切片生成 SVG 并保存到文件",
            "/render": "POST - 六视图渲染输出 PNG"
        }
    }

@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "Reco Backend", "version": "2.0.0"}


@app.post("/analyze")
async def analyze_stl(request: AnalysisRequest):
    """
    完整分析 STL 文件：
    1. 三轴切片生成 SVG
    2. 保存 SVG 到文件并按轴堆叠
    3. 从切片中提取孔洞信息
    4. 返回结构化结果
    """
    logger.info(f"📥 Analysis request for mesh {request.mesh_id} (project={request.project_name}, layer={request.layer_height}mm)")
    result = run_analysis(
        stl_base64=request.stl_base64,
        mesh_id=request.mesh_id,
        project_name=request.project_name,
        layer_height=request.layer_height,
        min_hole_depth=request.min_hole_depth,
    )
    return result


@app.post("/slice")
async def slice_stl(request: SliceRequest):
    """
    对 STL 进行三轴切片，保存 SVG 到文件并按轴堆叠。
    返回切片文件列表。
    """
    logger.info(f"📥 Slice request for mesh {request.mesh_id} (step={request.step_mm}mm)")
    result = run_slice(
        stl_base64=request.stl_base64,
        mesh_id=request.mesh_id,
        step_mm=request.step_mm,
    )
    return result


@app.post("/render")
async def render_stl(request: RenderRequest):
    """
    渲染 STL 模型的六视图（PNG），返回 base64 编码的图片数据。
    """
    logger.info(f"📥 Render request for mesh {request.mesh_id}")
    result = run_render(
        stl_base64=request.stl_base64,
        mesh_id=request.mesh_id,
        directions=request.directions,
        color_hex=request.color_hex,
    )
    return result


@app.get("/slices/{project_name}")
async def list_slice_files(project_name: str):
    """
    列出指定项目的切片 SVG 文件列表（供 AI 读取切片数据）
    遍历 output/{project_name}/ 目录，按轴分组返回每个 SVG 的内容。
    """
    output_root = os.path.join(os.path.dirname(__file__), "output", project_name)
    logger.info(f"📂 Listing slices for {project_name} at {output_root}")

    if not os.path.isdir(output_root):
        return {"success": False, "error": f"Project '{project_name}' not found", "groups": {}}

    groups = {}
    for axis in ["X-axis", "Y-axis", "Z-axis"]:
        axis_dir = os.path.join(output_root, axis)
        if not os.path.isdir(axis_dir):
            continue
        svg_files = sorted(
            [f for f in os.listdir(axis_dir) if f.endswith(".svg")],
            key=lambda x: x  # 按文件名排序（内含高度信息）
        )
        slices = []
        for svg_name in svg_files:
            svg_path = os.path.join(axis_dir, svg_name)
            try:
                with open(svg_path, "r", encoding="utf-8") as f:
                    svg_content = f.read()
                # 从文件名提取高度（例如 "base_z_1.00mm.svg" → 1.00）
                height_mm = None
                parts = svg_name.replace(".svg", "").split("_")
                for part in parts:
                    if "mm" in part:
                        try:
                            height_mm = float(part.replace("mm", ""))
                        except:
                            pass
                slices.append({
                    "filename": svg_name,
                    "height_mm": height_mm,
                    "svg_content": svg_content,
                })
            except Exception as e:
                logger.warning(f"⚠️ Failed to read {svg_path}: {e}")

        if slices:
            groups[axis] = slices

    return {"success": True, "project_name": project_name, "groups": groups}


@app.post("/openscad/compile")
async def openscad_compile(request: OpenSCADCompileRequest):
    """
    编译 OpenSCAD 代码 → STL → 六视图渲染，一次完成。
    
    这个端点是 Modify 模式闭环验证的核心：
    LLM 生成 OpenSCAD 代码 → 后端编译 → 六视图 PNG → 返给 LLM 做视觉检查
    """
    logger.info(f"📥 OpenSCAD compile request ({len(request.code)} chars)")

    # Step 1: 编译（如有原始 STL 数据，传入以支持 import 语句）
    compile_result = compile_openscad(
        request.code,
        stl_base64=request.stl_base64,
    )

    if not compile_result["success"]:
        return {
            "success": False,
            "compilation": compile_result,
            "render_images": [],
            "error": compile_result["error"],
        }

    # Step 2: 渲染六视图（复用 run_render）
    render_result = run_render(
        stl_base64=compile_result["stl_base64"],
        mesh_id="openscad_compile",
        directions=request.directions,
        color_hex=request.color_hex,
    )

    return {
        "success": render_result["success"],
        "compilation": {
            "success": True,
            "stl_base64": compile_result["stl_base64"],
            "stderr_log": compile_result["stderr_log"],
            "stdout_log": compile_result["stdout_log"],
        },
        "render_images": render_result.get("images", []),
        "error": render_result.get("error"),
    }


# ==================== 启动入口 ====================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 4545))
    logger.info(f"🚀 Starting Reco Backend on http://0.0.0.0:{port}")
    logger.info(f"📄 API docs: http://localhost:{port}/docs")
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=port,
        reload=True,
        log_level="info"
    )
