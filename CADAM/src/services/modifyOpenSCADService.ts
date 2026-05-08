/**
 * Modify 模式 OpenSCAD 编译验证服务
 * 
 * 封装完整的编译+验证流程：
 * 1. 接收 LLM 生成的 OpenSCAD 代码
 * 2. 调用 Reco 后端编译为 STL + 六视图渲染
 * 3. 编译失败时返回错误信息供 LLM 修正
 * 4. 编译成功时返回六视图 PNG 供 LLM 视觉检查
 */

import { supabase } from '@/lib/supabase';

// Reco 后端地址（与 modifyChatService.ts 保持一致）
const RECO_ENDPOINT = (() => {
  const pythonUrl = import.meta.env.VITE_PYTHON_WORKER_URL;
  if (pythonUrl) return pythonUrl;
  return 'http://localhost:4545';
})();

// ==================== 类型定义 ====================

export interface RenderImage {
  direction: string;
  format: string;
  width: number;
  height: number;
  base64: string;
}

export interface CompileResult {
  success: boolean;
  stl_base64?: string;
  stderr_log?: string[];
  stdout_log?: string[];
}

export interface OpenSCADCompileResponse {
  success: boolean;
  compilation: CompileResult;
  render_images: RenderImage[];
  error?: string;
}

export interface SliceEntry {
  filename: string;
  height_mm: number | null;
  svg_content: string;
}

export interface SliceGroups {
  [axis: string]: SliceEntry[];  // "X-axis" | "Y-axis" | "Z-axis"
}

export interface SlicesResponse {
  success: boolean;
  project_name: string;
  groups: SliceGroups;
  error?: string;
}

// ==================== Token 获取 ====================

async function getAuthToken(): Promise<string | null> {
  try {
    const { data } = await supabase.auth.getSession();
    return data?.session?.access_token ?? null;
  } catch {
    return null;
  }
}

// ==================== 通用请求 ====================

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
  console.log(`🔵 ModifyOpenSCAD: POST ${url}`);

  const response = await fetch(url, {
    method: 'POST',
    headers,
    body: JSON.stringify(body),
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`Reco API HTTP ${response.status}: ${errorText}`);
  }

  return (await response.json()) as T;
}

async function recoGet<T>(path: string): Promise<T> {
  const token = await getAuthToken();
  const headers: Record<string, string> = {};
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }

  const url = `${RECO_ENDPOINT}${path}`;
  console.log(`🔵 ModifyOpenSCAD: GET ${url}`);

  const response = await fetch(url, { headers });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`Reco API HTTP ${response.status}: ${errorText}`);
  }

  return (await response.json()) as T;
}

// ==================== API 函数 ====================

/**
 * 编译 OpenSCAD 代码 → STL → 六视图渲染
 * 
 * 这是闭环验证的核心 API。
 * LLM 生成 OpenSCAD → 调用此函数 → 获取六视图 PNG → LLM 做视觉检查
 */
export async function compileOpenSCAD(
  code: string,
  options?: {
    directions?: string[];
    colorHex?: string;
  },
): Promise<OpenSCADCompileResponse> {
  const result = await recoFetch<OpenSCADCompileResponse>('/openscad/compile', {
    code,
    directions: options?.directions ?? ['front', 'back', 'left', 'right', 'top', 'bottom'],
    color_hex: options?.colorHex ?? '#00A6FF',
  });

  if (result.success) {
    console.log(`🟢 OpenSCAD compile SUCCESS: ${result.render_images.length} render views`);
  } else {
    console.warn(`🔴 OpenSCAD compile FAILED: ${result.error?.slice(0, 200)}`);
  }

  return result;
}

/**
 * 获取原始 STL 的三轴切片 SVG
 * 
 * 供 LLM 了解模型的内部结构（孔洞、腔体等需保留的特征）
 */
export async function getSliceSVGs(
  projectName: string,
): Promise<SlicesResponse> {
  const path = `/slices/${encodeURIComponent(projectName)}`;
  const result = await recoGet<SlicesResponse>(path);

  if (result.success) {
    const totalSlices = Object.values(result.groups).reduce(
      (sum, slices) => sum + slices.length, 0,
    );
    console.log(`🟢 Got ${totalSlices} slice SVGs for ${projectName}`);
  }

  return result;
}

/**
 * 从当前消息中提取 OpenSCAD 代码块的辅助函数
 * 
 * 检测 ```openscad 或 ```scad 代码块
 */
export function extractOpenSCADCode(text: string): string | null {
  // 匹配 ```openscad ... ``` 或 ```scad ... ```
  const pattern = /```(?:openscad|scad)\s*\n([\s\S]*?)```/;
  const match = text.match(pattern);
  return match ? match[1].trim() : null;
}

/**
 * 检查文本中是否包含 import("...") 语句
 * 用于判断是否需要把原始 STL 文件写入 OpenSCAD 工作区
 */
export function hasImportStatement(code: string): boolean {
  return /import\s*\(\s*"[^"]+"\s*\)/.test(code);
}

/**
 * 获取文本中所有 import 的文件名列表
 */
export function extractImportFilenames(code: string): string[] {
  const pattern = /import\s*\(\s*"([^"]+)"\s*\)/g;
  const filenames: string[] = [];
  let match;
  while ((match = pattern.exec(code)) !== null) {
    filenames.push(match[1]);
  }
  return filenames;
}
