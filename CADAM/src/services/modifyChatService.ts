import { supabase } from '@/lib/supabase';

// Python 后端连接地址
// 优先使用 VITE_PYTHON_WORKER_URL（.env.local 中配置），否则 Fallback 到 4545 端口
// 注意：不能通过 Supabase Edge Function 代理（本地开发时 Edge Function 未部署）
const RECO_ENDPOINT = (() => {
  // 显式配置的 Python Worker URL（开发环境用）
  const pythonUrl = import.meta.env.VITE_PYTHON_WORKER_URL;
  if (pythonUrl) {
    return pythonUrl;
  }
  // 若 .env.local 中未配置，则使用本地默认端口
  return 'http://localhost:4545';
})();

// ==================== 类型定义 ====================

export interface MeshInfo {
  bounding_box: {
    min: [number, number, number];
    max: [number, number, number];
  };
  triangle_count: number;
  vertex_count: number;
  dimensions_mm: [number, number, number];
}

export interface HoleData {
  id: number;
  axis: string;
  center_mm: [number, number, number];
  dimensions_mm: [number, number, number];
  depth_mm: number;
  svg_path_d?: string;
  confidence?: number;
  inclined?: boolean;
  region_id?: number;
}

export interface AnalysisResult {
  success: boolean;
  project_name?: string;
  mesh_id?: string;
  mesh_info?: MeshInfo;
  holes: HoleData[];
  hole_count: number;
  summary?: {
    total_holes: number;
    x_axis_holes: number;
    y_axis_holes: number;
    z_axis_holes: number;
    inclined_holes?: number;
  };
  /** 6 张堆叠 PNG（3轴 × depth/mono）的 base64 */
  images?: Array<{
    axis: string;
    type: 'depth' | 'mono';
    svg_filename: string;
    png_base64: string;
  }>;
  error?: string;
  execution_time_ms?: number;
}

export interface SliceData {
  axis: string;
  height_mm: number;
  filename: string;
  svg_content: string;
}

export interface SliceResult {
  success: boolean;
  mesh_id?: string;
  axis: string;
  step_mm: number;
  slice_count: number;
  slices: SliceData[];
  error?: string;
}

export interface RenderImage {
  direction: string;
  format: string;
  width: number;
  height: number;
  base64: string;
}

export interface RenderResult {
  success: boolean;
  mesh_id?: string;
  images: RenderImage[];
  error?: string;
}

// ==================== 辅助函数 ====================

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  for (let i = 0; i < bytes.byteLength; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

/**
 * 获取当前用户的 Supabase Auth Token
 * 用于 Edge Function 的 Bearer 认证
 */
async function getAuthToken(): Promise<string | null> {
  try {
    const { data } = await supabase.auth.getSession();
    return data?.session?.access_token ?? null;
  } catch {
    return null;
  }
}

/**
 * 通用的 Reco API 请求函数
 */
async function recoFetch<T>(
  path: string,
  body: Record<string, unknown>,
): Promise<T> {
  const token = await getAuthToken();
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
  };
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }

  const url = `${RECO_ENDPOINT}${path}`;
  console.log(`🔵 Reco API: POST ${url}`);

  const response = await fetch(url, {
    method: 'POST',
    headers,
    body: JSON.stringify(body),
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`Reco API HTTP ${response.status}: ${errorText}`);
  }

  const result = await response.json();
  return result as T;
}

// ==================== 公开 API ====================

/**
 * 完整分析 STL 文件：切片 + 孔洞检测
 */
export const analyzeAssemblyFeatures = async ({
  stlFile,
  conversationId,
  meshId,
  layerHeight = 0.5,
  detectInclinedHoles = false,
}: {
  stlFile: File;
  conversationId: string;
  meshId: string;
  layerHeight?: number;
  detectInclinedHoles?: boolean;
}): Promise<AnalysisResult> => {
  try {
    console.log('🔵 Starting STL analysis via Reco Edge Function...');

    const arrayBuffer = await stlFile.arrayBuffer();
    const stlBase64 = arrayBufferToBase64(arrayBuffer);

    // 从文件名提取 project_name（如 "Body.stl" → "Body"）
    const projectName = stlFile.name.replace(/\.stl$/i, '');

    const result = await recoFetch<AnalysisResult>('/analyze', {
      stl_base64: stlBase64,
      project_name: projectName,
      conversation_id: conversationId,
      mesh_id: meshId,
      layer_height: layerHeight,
      detect_holes: true,
      detect_inclined_holes: detectInclinedHoles,
    });

    console.log(`🟢 Analysis complete: ${result.hole_count} holes found`);
    return result;
  } catch (error) {
    console.error('❌ Analysis failed:', error);
    throw error;
  }
};

/**
 * 仅执行三轴切片，不进行孔检测
 */
export const sliceSTL = async ({
  stlFile,
  meshId,
  axis = 'z',
  stepMm = 1.0,
}: {
  stlFile: File;
  meshId?: string;
  axis?: string;
  stepMm?: number;
}): Promise<SliceResult> => {
  try {
    console.log('🔵 Starting STL slicing...');

    const arrayBuffer = await stlFile.arrayBuffer();
    const stlBase64 = arrayBufferToBase64(arrayBuffer);

    const result = await recoFetch<SliceResult>('/slice', {
      stl_base64: stlBase64,
      mesh_id: meshId,
      axis,
      step_mm: stepMm,
    });

    console.log(`🟢 Slicing complete: ${result.slice_count} slices`);
    return result;
  } catch (error) {
    console.error('❌ Slicing failed:', error);
    throw error;
  }
};

/**
 * 渲染 STL 六视图（PNG base64）
 */
export const renderSTL = async ({
  stlFile,
  meshId,
  directions = ['front', 'back', 'left', 'right', 'top', 'bottom'],
  colorHex = '#00A6FF',
}: {
  stlFile: File;
  meshId?: string;
  directions?: string[];
  colorHex?: string;
}): Promise<RenderResult> => {
  try {
    console.log('🔵 Starting STL rendering...');

    const arrayBuffer = await stlFile.arrayBuffer();
    const stlBase64 = arrayBufferToBase64(arrayBuffer);

    const result = await recoFetch<RenderResult>('/render', {
      stl_base64: stlBase64,
      mesh_id: meshId,
      directions,
      color_hex: colorHex,
    });

    console.log(`🟢 Rendering complete: ${result.images.length} views`);
    return result;
  } catch (error) {
    console.error('❌ Rendering failed:', error);
    throw error;
  }
};

/**
 * 健康检查 - 验证 Reco 后端是否可用
 */
export const checkRecoHealth = async (): Promise<boolean> => {
  try {
    const url = `${RECO_ENDPOINT}/health`;
    const response = await fetch(url);
    return response.ok;
  } catch {
    return false;
  }
};

// 保留旧类型以供兼容
export interface AssemblyFeature {
  type: 'hole' | 'thread' | 'snap_fit' | 'flat_surface' | 'boss' | 'rib' | 'slot';
  position: { x: number; y: number; z: number };
  dimensions: {
    diameter?: number;
    depth?: number;
    width?: number;
    height?: number;
    length?: number;
  };
  confidence: number;
  description: string;
}

/** @deprecated Use AnalysisResult instead */
export interface STLAnalysisResponse {
  success: boolean;
  mesh_info: {
    bounding_box: { min: [number, number, number]; max: [number, number, number] };
    volume: number;
    surface_area: number;
    triangle_count: number;
    vertex_count: number;
  };
  features: AssemblyFeature[];
  feature_count: number;
  error?: string;
}
