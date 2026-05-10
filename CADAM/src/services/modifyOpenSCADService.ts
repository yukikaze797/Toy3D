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
 * 
 * @param stlBase64 可选。原始模型的 STL base64 数据。
 *   如果 OpenSCAD 代码中有 import("model.stl") 语句，需要传入此参数，
 *   由后端写入工作区供 OpenSCAD import 使用。
 */
export async function compileOpenSCAD(
  code: string,
  options?: {
    directions?: string[];
    colorHex?: string;
    stlBase64?: string;
  },
): Promise<OpenSCADCompileResponse> {
  const body: Record<string, unknown> = {
    code,
    directions: options?.directions ?? ['front', 'back', 'left', 'right', 'top', 'bottom'],
    color_hex: options?.colorHex ?? '#00A6FF',
  };

  // 如果代码中包含 import("xxx.stl") 语句，同时发送原始 STL
  // 让 Reco 后端写入工作区，OpenSCAD 才能找到 import 的文件
  if (options?.stlBase64) {
    body.stl_base64 = options.stlBase64;
  }

  const result = await recoFetch<OpenSCADCompileResponse>('/openscad/compile', body);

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

/**
 * 从 Supabase Storage 下载原始 STL 文件并转为 base64
 * 
 * 原始 STL 通过 modify/creative-chat 流程上传时存储在
 * `images` bucket 的 `{userId}/{conversationId}/preview-{meshId}` 路径下
 * 
 * @returns base64 编码的 STL 数据，或 null（文件不存在/下载失败）
 */
export async function downloadSTLBase64(
  meshId: string,
  conversationId: string,
): Promise<string | null> {
  try {
    const { data: { user } } = await supabase.auth.getUser();
    if (!user) {
      console.warn('🔴 downloadSTLBase64: No authenticated user');
      return null;
    }

    const path = `${user.id}/${conversationId}/${meshId}.stl`;
    console.log(`🔵 Downloading STL from storage meshes bucket: ${path}`);

    const { data, error } = await supabase.storage
      .from('meshes')
      .download(path);

    if (error || !data) {
      console.warn(`🔴 downloadSTLBase64: Failed to download STL from meshes bucket:`, error);
      return null;
    }

    // Convert ArrayBuffer to base64
    const bytes = new Uint8Array(await data.arrayBuffer());
    let binary = '';
    for (let i = 0; i < bytes.byteLength; i++) {
      binary += String.fromCharCode(bytes[i]);
    }
    const base64 = btoa(binary);
    console.log(`🟢 downloadSTLBase64: Got STL (${(base64.length * 3/4 / 1024).toFixed(1)}KB)`);
    return base64;
  } catch (err) {
    console.error(`🔴 downloadSTLBase64: Error:`, err);
    return null;
  }
}

// ==================== 持久化缓存函数 ====================

export interface CachedCompileResult {
  id: string;
  message_id: string;
  status: 'success' | 'error';
  error: string | null;
  render_storage_paths: string[] | null;    // Storage 中的 PNG 路径
  stl_storage_path: string | null;           // Storage 中的 STL 路径
  render_images_base64: string[] | null;     // 六视图 base64（从 Storage 加载后填充）
  stl_base64: string | null;                 // 编译输出的 STL base64（从 Storage 加载后填充）
}

export interface CachedAnalysisResult {
  id: string;
  mesh_id: string;
  result: Record<string, unknown>;           // 完整分析结果
  slice_svg_paths: string[] | null;          // SVG 在 Storage 的路径
}

/**
 * 将编译结果保存到 DB + Storage，避免下次重复编译
 * 
 * 1. 六视图 PNG → 上传到 image bucket
 * 2. 编译输出 STL → 上传到 meshes bucket
 * 3. 路径和状态 → 写入 compile_results 表
 */
export async function saveCompileResult(
  messageId: string,
  conversationId: string,
  response: OpenSCADCompileResponse,
): Promise<void> {
  try {
    const { data: { user } } = await supabase.auth.getUser();
    if (!user) {
      console.warn('🔴 saveCompileResult: No authenticated user');
      return;
    }

    const userId = user.id;
    const renderPaths: string[] = [];
    let stlPath: string | null = null;

    // 1. 上传六视图 PNG
    for (const img of response.render_images) {
      const path = `${userId}/${conversationId}/compile/${messageId}/${img.direction}.png`;
      const binaryStr = atob(img.base64);
      const bytes = new Uint8Array(binaryStr.length);
      for (let i = 0; i < binaryStr.length; i++) {
        bytes[i] = binaryStr.charCodeAt(i);
      }
      const { error: uploadError } = await supabase.storage
        .from('images')
        .upload(path, bytes, {
          contentType: `image/${img.format}`,
          upsert: true,
        });
      if (uploadError) {
        console.warn(`🔴 saveCompileResult: Failed to upload render ${img.direction}:`, uploadError);
      } else {
        renderPaths.push(path);
      }
    }

    // 2. 上传编译输出的 STL（如果有）
    if (response.compilation?.stl_base64) {
      stlPath = `${userId}/${conversationId}/compile/${messageId}/output.stl`;
      const binaryStr = atob(response.compilation.stl_base64);
      const bytes = new Uint8Array(binaryStr.length);
      for (let i = 0; i < binaryStr.length; i++) {
        bytes[i] = binaryStr.charCodeAt(i);
      }
      const { error: stlUploadError } = await supabase.storage
        .from('meshes')
        .upload(stlPath, bytes, {
          contentType: 'application/sla',
          upsert: true,
        });
      if (stlUploadError) {
        console.warn('🔴 saveCompileResult: Failed to upload compiled STL:', stlUploadError);
        stlPath = null;
      }
    }

    // 3. 写入 compile_results 表
    const { error: dbError } = await supabase
      .from('compile_results')
      .upsert({
        message_id: messageId,
        conversation_id: conversationId,
        user_id: userId,
        status: response.success ? 'success' : 'error',
        error: response.error ?? null,
        render_storage_paths: renderPaths.length > 0 ? renderPaths : null,
        stl_storage_path: stlPath,
      }, {
        onConflict: 'message_id',
        ignoreDuplicates: false,
      });

    if (dbError) {
      console.error('🔴 saveCompileResult: DB insert failed:', dbError);
    } else {
      console.log(`🟢 saveCompileResult: Saved ${renderPaths.length} renders + 1 STL for message ${messageId.slice(0, 8)}`);
    }
  } catch (err) {
    console.error('🔴 saveCompileResult: Error:', err);
  }
}

/**
 * 从 DB + Storage 恢复编译结果，避免重新编译
 */
export async function loadCompileResult(
  messageId: string,
  conversationId: string,
): Promise<CachedCompileResult | null> {
  try {
    // 1. 查询 compile_results 表
    const { data: row, error: dbError } = await supabase
      .from('compile_results')
      .select('*')
      .eq('message_id', messageId)
      .single();

    if (dbError || !row) {
      return null;
    }

    const result: CachedCompileResult = {
      id: row.id,
      message_id: row.message_id,
      status: row.status,
      error: row.error ?? null,
      render_storage_paths: row.render_storage_paths ?? null,
      stl_storage_path: row.stl_storage_path ?? null,
      render_images_base64: null,
      stl_base64: null,
    };

    // 2. 从 Storage 下载六视图 PNG（转为 base64）
    if (result.render_storage_paths?.length) {
      const base64Images = await Promise.all(
        result.render_storage_paths.map(async (path) => {
          const { data, error } = await supabase.storage
            .from('images')
            .download(path);
          if (error || !data) {
            console.warn(`🔴 loadCompileResult: Failed to download render ${path}:`, error);
            return null;
          }
          const bytes = new Uint8Array(await data.arrayBuffer());
          let binary = '';
          for (let i = 0; i < bytes.byteLength; i++) {
            binary += String.fromCharCode(bytes[i]);
          }
          return btoa(binary);
        }),
      );
      result.render_images_base64 = base64Images.filter(Boolean) as string[];
    }

    // 3. 从 Storage 下载编译 STL（如果有）
    if (result.stl_storage_path) {
      const { data, error } = await supabase.storage
        .from('meshes')
        .download(result.stl_storage_path);
      if (!error && data) {
        const bytes = new Uint8Array(await data.arrayBuffer());
        let binary = '';
        for (let i = 0; i < bytes.byteLength; i++) {
          binary += String.fromCharCode(bytes[i]);
        }
        result.stl_base64 = btoa(binary);
      }
    }

    console.log(`🟢 loadCompileResult: Restored cache for message ${messageId.slice(0, 8)} (${result.render_images_base64?.length ?? 0} images)`);
    return result;
  } catch (err) {
    console.error('🔴 loadCompileResult: Error:', err);
    return null;
  }
}

/**
 * 将分析结果保存到 DB，避免下次重复切片
 */
export async function saveAnalysisResult(
  meshId: string,
  conversationId: string,
  analysisResult: Record<string, unknown>,
): Promise<void> {
  try {
    const { data: { user } } = await supabase.auth.getUser();
    if (!user) {
      console.warn('🔴 saveAnalysisResult: No authenticated user');
      return;
    }

    const { error } = await supabase
      .from('analysis_results')
      .upsert({
        mesh_id: meshId,
        conversation_id: conversationId,
        user_id: user.id,
        result: analysisResult,
      }, {
        onConflict: 'mesh_id',
        ignoreDuplicates: false,
      });

    if (error) {
      console.error('🔴 saveAnalysisResult: DB insert failed:', error);
    } else {
      console.log(`🟢 saveAnalysisResult: Saved analysis for mesh ${meshId.slice(0, 8)}`);
    }
  } catch (err) {
    console.error('🔴 saveAnalysisResult: Error:', err);
  }
}

/**
 * 从 DB 恢复分析结果，避免重新切片
 */
export async function loadAnalysisResult(
  meshId: string,
): Promise<CachedAnalysisResult | null> {
  try {
    const { data: row, error } = await supabase
      .from('analysis_results')
      .select('*')
      .eq('mesh_id', meshId)
      .single();

    if (error || !row) {
      return null;
    }

    console.log(`🟢 loadAnalysisResult: Restored analysis for mesh ${meshId.slice(0, 8)}`);
    return {
      id: row.id,
      mesh_id: row.mesh_id,
      result: row.result,
      slice_svg_paths: row.slice_svg_paths ?? null,
    };
  } catch (err) {
    console.error('🔴 loadAnalysisResult: Error:', err);
    return null;
  }
}

/**
 * 从 Compiled STL 数据中恢复 RenderImage 数组（给前端预览用）
 */
export function cachedResultToRenderImages(
  cached: CachedCompileResult,
  directions: string[] = ['front', 'back', 'left', 'right', 'top', 'bottom'],
): RenderImage[] {
  if (!cached.render_images_base64) return [];
  return cached.render_images_base64.map((base64, i) => ({
    direction: directions[i] ?? `view_${i}`,
    format: 'png',
    width: 512,
    height: 512,
    base64,
  }));
}
