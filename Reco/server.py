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
