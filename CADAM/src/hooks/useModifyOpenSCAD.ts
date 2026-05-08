/**
 * useModifyOpenSCAD - Modify 模式 OpenSCAD 编译验证 Hook
 * 
 * 功能：
 * 1. 监听 LLM 回复消息中的 artifact.code（OpenSCAD 代码）
 * 2. 自动调用 Reco 后端编译为 STL + 六视图渲染
 * 3. 编译失败时提供错误信息
 * 4. 成功时可用 STL base64 进行后续操作
 * 
 * 与前端 useOpenSCAD (WASM 编译) 的关系：
 * - useOpenSCAD: 浏览器内编译，用于 3D 预览（快，但无六视图）
 * - useModifyOpenSCAD: 后端编译 + 六视图渲染，用于 LLM 闭环验证
 */

import { useState, useCallback, useRef, useEffect } from 'react';
import { Message } from '@shared/types';
import {
  compileOpenSCAD,
  getSliceSVGs,
  extractOpenSCADCode,
  OpenSCADCompileResponse,
  RenderImage,
  SlicesResponse,
} from '@/services/modifyOpenSCADService';

export interface VerificationResult {
  /** 消息 ID（用于关联） */
  messageId: string;
  /** 编译状态 */
  status: 'pending' | 'compiling' | 'success' | 'error';
  /** 编译 + 渲染完整响应 */
  response?: OpenSCADCompileResponse;
  /** 原始 STL 的切片 SVG（用于参考） */
  originalSlices?: SlicesResponse;
  /** 六视图图片（方便访问的快捷方式） */
  renderImages: RenderImage[];
  /** 错误信息 */
  error?: string;
}

interface UseModifyOpenSCADReturn {
  /** 当前验证结果（按消息 ID 索引） */
  verifications: Map<string, VerificationResult>;
  /** 手动触发某个消息的编译验证 */
  verifyMessage: (message: Message) => Promise<void>;
  /** 获取某个消息的验证结果 */
  getVerification: (messageId: string) => VerificationResult | undefined;
  /** 清除验证结果 */
  clearVerifications: () => void;
  /** 是否正在编译中 */
  isCompiling: boolean;
}

/**
 * 提取消息中的 OpenSCAD 代码（支持 artifact 和文本中提取两种方式）
 */
function getCodeFromMessage(message: Message): string | null {
  // 优先使用 artifact.code（标准方式）
  if (message.content.artifact?.code) {
    return message.content.artifact.code;
  }
  // 回退：从文本中检测 ```openscad 代码块
  if (message.content.text) {
    return extractOpenSCADCode(message.content.text);
  }
  return null;
}

/**
 * 获取原始 STL 项目名称（用于获取切片 SVG）
 */
function getProjectName(message: Message): string | null {
  // 尝试从消息上下文中找出原始 model 的项目名
  const text = message.content.text || '';
  // 通常 project_name 在消息的 toolCalls 结果中
  // 如果消息内容有 mesh, 尝试从中提取
  if (message.content.mesh?.id) {
    return message.content.mesh.id;
  }
  // 如果 artifact 标题看起来像项目名
  if (message.content.artifact?.title) {
    return message.content.artifact.title;
  }
  return null;
}

export function useModifyOpenSCAD(
  messages: Message[],
  currentMessageId?: string | null,
): UseModifyOpenSCADReturn {
  const [verifications, setVerifications] = useState<
    Map<string, VerificationResult>
  >(new Map());
  const [isCompiling, setIsCompiling] = useState(false);
  const processedMessagesRef = useRef<Set<string>>(new Set());

  const updateVerification = useCallback(
    (messageId: string, update: Partial<VerificationResult>) => {
      setVerifications((prev) => {
        const next = new Map(prev);
        const existing = next.get(messageId) || {
          messageId,
          status: 'pending',
          renderImages: [],
        };
        next.set(messageId, { ...existing, ...update });
        return next;
      });
    },
    [],
  );

  const verifyMessage = useCallback(
    async (message: Message) => {
      const code = getCodeFromMessage(message);
      if (!code) {
        console.warn(
          `⚠️ [ModifyOpenSCAD] No OpenSCAD code found in message ${message.id}`,
        );
        return;
      }

      const messageId = message.id;

      // 避免重复编译同一消息
      if (processedMessagesRef.current.has(messageId)) {
        console.log(`🔁 [ModifyOpenSCAD] Already processed ${messageId}`);
        return;
      }
      processedMessagesRef.current.add(messageId);

      // 标记开始编译
      setIsCompiling(true);
      updateVerification(messageId, {
        messageId,
        status: 'compiling',
        renderImages: [],
      });

      try {
        // Step 1: 编译 OpenSCAD + 六视图渲染
        console.log(
          `🔨 [ModifyOpenSCAD] Compiling code (${code.length} chars)...`,
        );

        const response = await compileOpenSCAD(code, {
          colorHex: '#00A6FF',
        });

        if (response.success) {
          console.log(
            `✅ [ModifyOpenSCAD] Compile + render success: ${response.render_images.length} views`,
          );

          // Step 2: 尝试获取原始模型的切片 SVG（用于参考）
          let originalSlices: SlicesResponse | undefined;
          try {
            const projectName = getProjectName(message);
            if (projectName) {
              originalSlices = await getSliceSVGs(projectName);
            }
          } catch (sliceErr) {
            console.warn(
              `⚠️ [ModifyOpenSCAD] Could not fetch slices: ${sliceErr}`,
            );
          }

          updateVerification(messageId, {
            messageId,
            status: 'success',
            response,
            originalSlices,
            renderImages: response.render_images,
          });
        } else {
          console.warn(
            `🔴 [ModifyOpenSCAD] Compile failed: ${response.error?.slice(0, 200)}`,
          );
          updateVerification(messageId, {
            messageId,
            status: 'error',
            response,
            renderImages: [],
            error: response.error,
          });
        }
      } catch (err) {
        const errorMsg = err instanceof Error ? err.message : String(err);
        console.error(`❌ [ModifyOpenSCAD] Error: ${errorMsg}`);
        updateVerification(messageId, {
          messageId,
          status: 'error',
          renderImages: [],
          error: errorMsg,
        });
      } finally {
        setIsCompiling(false);
      }
    },
    [updateVerification],
  );

  // 自动编译验证：当收到新的 LLM 助手消息（含 OpenSCAD 代码）时自动触发
  useEffect(() => {
    if (!messages.length) return;

    // 找到最新的助手消息（排除已经处理过的）
    const latestAssistantMsg = [...messages]
      .reverse()
      .find(
        (m) =>
          m.role === 'assistant' &&
          getCodeFromMessage(m) &&
          !processedMessagesRef.current.has(m.id),
      );

    if (latestAssistantMsg) {
      // 延迟一小段时间执行，确保 UI 更新
      const timer = setTimeout(() => {
        verifyMessage(latestAssistantMsg);
      }, 800);

      return () => clearTimeout(timer);
    }
  }, [messages, verifyMessage, currentMessageId]);

  const getVerification = useCallback(
    (messageId: string) => {
      return verifications.get(messageId);
    },
    [verifications],
  );

  const clearVerifications = useCallback(() => {
    setVerifications(new Map());
    processedMessagesRef.current.clear();
  }, []);

  return {
    verifications,
    verifyMessage,
    getVerification,
    clearVerifications,
    isCompiling,
  };
}
