from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import uvicorn
import logging

from utils.stl_adapter import STLAdapter
from utils.feature_detector import FeatureDetector

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="STL Assembly Feature Detector")

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== 数据模型 ====================

class STLAnalysisRequest(BaseModel):
    stl_base64: str
    conversation_id: Optional[str] = None
    mesh_id: Optional[str] = None
    layer_height: float = 0.2  # 切片层高度
    detect_holes: bool = True
    detect_flat_surfaces: bool = True


class STLAnalysisResponse(BaseModel):
    success: bool
    mesh_info: Dict[str, Any]
    features: List[Dict[str, Any]]
    feature_count: int
    error: Optional[str] = None


# ==================== API 端点 ====================

feature_detector = FeatureDetector()


@app.post("/analyze", response_model=STLAnalysisResponse)
async def analyze_stl(request: STLAnalysisRequest):
    """分析 STL 文件"""
    logger.info(f"📥 Analysis request for mesh {request.mesh_id}")
    
    try:
        # 1. 加载 STL
        mesh = STLAdapter.load_from_base64(request.stl_base64)
        
        # 2. 执行特征检测
        result = feature_detector.analyze(
            mesh,
            detect_holes=request.detect_holes,
            detect_flat_surfaces=request.detect_flat_surfaces,
            layer_height=request.layer_height
        )
        
        return STLAnalysisResponse(**result)
        
    except Exception as e:
        logger.error(f"❌ Analysis failed: {str(e)}", exc_info=True)
        return STLAnalysisResponse(
            success=False,
            error=str(e),
            mesh_info={},
            features=[],
            feature_count=0
        )


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "STL Assembly Feature Detector", "version": "1.0.0"}


if __name__ == '__main__':
    logger.info("🚀 Starting Python Worker...")
    logger.info("🌐 Server: http://localhost:8000")
    
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=4545,
        reload=True,
        log_level="info"
    )