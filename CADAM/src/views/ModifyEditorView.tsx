import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Content, Message, Parameter } from '@shared/types';
import { useIsMutating } from '@tanstack/react-query';
import ModifyView from './ModifyView';
import { useConversation } from '@/contexts/ConversationContext';
import { useCurrentMessage } from '@/contexts/CurrentMessageContext';
import {
  useEditMessageMutation,
  useMessagesQuery,
  useRestoreMessageMutation,
  useRetryMessageMutation,
  useSendContentMutation,
  useChangeRatingMutation,
} from '@/services/messageService';
import { analyzeAssemblyFeatures, AnalysisResult } from '@/services/modifyChatService';
import { useModifyOpenSCAD } from '@/hooks/useModifyOpenSCAD';
import { saveAnalysisResult, loadAnalysisResult } from '@/services/modifyOpenSCADService';
import { useAuth } from '@/contexts/AuthContext';
import { useMeshFiles } from '@/contexts/MeshFilesContext';
import Tree from '@shared/Tree';
import { useRequestCancellation } from '@/hooks/useRequestCancellation';
import posthog from 'posthog-js';
import { useMediaQuery } from '@/hooks/useMediaQuery';

export function ModifyEditorView() {
  const { conversation, updateConversationAsync } = useConversation();
  const { currentMessage, setCurrentMessage } = useCurrentMessage();
  const { totalTokens } = useAuth();
  const [currentOutput, setCurrentOutput] = useState<Blob | undefined>();
  const [color, setColor] = useState('#00A6FF');
  const { cancelRequest } = useRequestCancellation();
  const isTabletOrMobile = useMediaQuery('(max-width: 1024px)');

  // ---- Reco analysis debug state ----
  const [analysisData, setAnalysisData] = useState<AnalysisResult | null>(null);
  const [isAnalysisRunning, setIsAnalysisRunning] = useState(false);
  const analysisMeshFileRef = useRef<File | null>(null);

  const { getLatestSTLFile, getSTLFileByName, clearConversationFiles } = useMeshFiles();
  const prevConvIdRef = useRef<string | null>(null);

  const { data: messages = [] } = useMessagesQuery();

  const lastMessage = useMemo(() => {
    if (conversation.current_message_leaf_id) {
      return messages.find(
        (msg) => msg.id === conversation.current_message_leaf_id,
      );
    }
    return messages[messages.length - 1];
  }, [messages, conversation.current_message_leaf_id]);

  const messageTree = useMemo(() => {
    return new Tree<Message>(messages);
  }, [messages]);

  const currentMessageBranch = useMemo(() => {
    return messageTree.getPath(lastMessage?.id ?? '');
  }, [lastMessage, messageTree]);

  // ---- OpenSCAD 编译验证（Modify 模式闭环） ----
  const currentMsgId = currentMessage?.id;
  const {
    verifications: openscadVerifications,
    getVerification: getOpenSCADVerification,
    isCompiling: isOpenSCADCompiling,
  } = useModifyOpenSCAD(currentMessageBranch, currentMsgId);

  // 切换对话时清除旧会话的 STL 文件缓存
  useEffect(() => {
    if (prevConvIdRef.current && prevConvIdRef.current !== conversation.id) {
      console.log(`🟡 Conversation changed: ${prevConvIdRef.current} → ${conversation.id}, clearing old files`);
      analysisMeshFileRef.current = null;
      setAnalysisData(null);
    }
    prevConvIdRef.current = conversation.id;
  }, [conversation.id]);

  // 从 MeshFilesContext 获取 STL 文件（消息保存到数据库后 File 对象会丢失）
  // 优先根据文件名精确匹配，否则取最新上传的 STL
  const loadSTLFromMeshFiles = useCallback((filenameHint?: string): File | null => {
    let stlEntry;
    if (filenameHint) {
      stlEntry = getSTLFileByName(filenameHint);
    }
    if (!stlEntry) {
      stlEntry = getLatestSTLFile();
    }
    if (stlEntry) {
      const file = new File([stlEntry.blob], stlEntry.name, { type: 'application/sla' });
      return file;
    }
    return null;
  }, [getLatestSTLFile, getSTLFileByName]);

  const handleRunAnalysis = useCallback(async () => {
    // 优先使用 ref 里缓存的 File，否则从 MeshFilesContext 加载
    let stlFile = analysisMeshFileRef.current;
    if (!stlFile) {
      stlFile = loadSTLFromMeshFiles();
    }
    if (!stlFile) {
      console.warn('⚠️ No STL file available for analysis. Upload an STL first.');
      return;
    }
    setIsAnalysisRunning(true);
    try {
      const result = await analyzeAssemblyFeatures({
        stlFile,
        conversationId: conversation.id,
        meshId: `mesh_debug_${Date.now()}`,
        layerHeight: 1.0,  // ← 改这里！值越小切片越精细（0.5=普通，0.2=精细，1.0=快速）
      });
      setAnalysisData(result);
      console.log('🔬 Reco analysis result:', result);

      // 🟢 分析完成后保存到 DB（缓存），下次进入对话不再重新切片
      if (result.success && lastMessage?.content.mesh?.id) {
        const meshId = lastMessage.content.mesh.id;
        saveAnalysisResult(meshId, conversation.id, result as unknown as Record<string, unknown>)
          .then(() => console.log(`📦 [ModifyEditorView] Saved analysis result to cache for mesh ${meshId.slice(0, 8)}`))
          .catch((err) => console.warn(`⚠️ [ModifyEditorView] Failed to save analysis:`, err));
      }
    } catch (err) {
      console.error('❌ Reco analysis failed:', err);
    } finally {
      setIsAnalysisRunning(false);
    }
  }, [conversation.id, loadSTLFromMeshFiles, lastMessage]);

  const currentProcessingMessageRef = useRef<string | null>(null);

  const { mutate: sendMessageMutation, isPending: isSendingMessage } =
    useSendContentMutation({
      conversation,
    });

  const { mutate: retryMessage, isPending: isRetryingMessage } =
    useRetryMessageMutation({
      conversation,
      updateConversationAsync,
    });

  const { mutate: editMessage, isPending: isEditingMessage } =
    useEditMessageMutation({ conversation });

  const { mutate: restoreMessage } = useRestoreMessageMutation();

  const { mutate: changeRating } = useChangeRatingMutation({
    conversationId: conversation.id,
  });

  const isSending = useIsMutating({
    mutationKey: ['modify-chat', conversation.id],
  });

  const isLoading =
    !!isSending || isRetryingMessage || isSendingMessage || isEditingMessage;

  useEffect(() => {
    if (lastMessage?.role === 'user' && isLoading) {
      currentProcessingMessageRef.current = lastMessage.id;
    } else if (!isLoading) {
      currentProcessingMessageRef.current = null;
    }
  }, [lastMessage, isLoading]);

  const stopGenerating = useCallback(async () => {
    if (currentProcessingMessageRef.current) {
      try {
        await cancelRequest(currentProcessingMessageRef.current);
        currentProcessingMessageRef.current = null;
      } catch (error) {
        console.error('Failed to cancel request:', error);
      }
    }
  }, [cancelRequest]);

  useEffect(() => {
    setCurrentMessage(null);
  }, [conversation.id, setCurrentMessage]);

  useEffect(() => {
    // Modify mode special: if we have a last message (user or assistant) and it has a mesh/artifact, set it as current
    // This ensures that right after user sends STL, the user message becomes current so we can see the STL
    if (lastMessage && !isTabletOrMobile) {
      if (lastMessage.role === 'assistant' || (lastMessage.role === 'user' && lastMessage.content.mesh)) {
        setCurrentMessage(lastMessage);
      }
    }
  }, [lastMessage, setCurrentMessage, isTabletOrMobile]);

  const changeParameters = useCallback(
    (_message: Message | null, _updatedParameters: Parameter[]) => {
      // Placeholder for future parameter adjustment logic in Modify mode
      console.log('Parameters changed in modify mode:', _updatedParameters);
    },
    [],
  );

  const sendMessage = useCallback(
    (content: Content) => {
      posthog.capture('message_sent', {
        type: 'modify',
        model_name: conversation.settings?.model ?? 'none',
        text: content.text ?? '',
        image_count: content.images?.length ?? 0,
        mesh_count: content.mesh ? 1 : 0,
        conversation_id: conversation.id,
      });
      sendMessageMutation(content);
    },
    [sendMessageMutation, conversation.id, conversation.settings?.model],
  );

  // ===== 🟢 从 DB 缓存恢复分析结果（避免重新切片） =====
  // 当进入已有对话时，所有消息已从数据库加载
  // 找到第一条含 mesh 的用户消息，尝试恢复分析缓存
  useEffect(() => {
    if (analysisData !== null) return;  // 已有数据则跳过
    
    const meshMessage = messages.find(
      (m) => m.role === 'user' && m.content.mesh?.id
    );
    if (!meshMessage?.content.mesh?.id) return;
    
    const meshId = meshMessage.content.mesh.id;
    
    loadAnalysisResult(meshId)
      .then((cached) => {
        if (cached) {
          console.log(`📦 [ModifyEditorView] Restored analysis from cache for mesh ${meshId.slice(0, 8)}`);
          setAnalysisData(cached.result as unknown as AnalysisResult);
        }
      })
      .catch((err) => console.warn(`⚠️ [ModifyEditorView] Failed to load analysis cache:`, err));
  }, [messages, analysisData]);

  // 当用户发送了包含 STL 的消息后，自动触发 Reco 分析
  // 注意：不能依赖 lastMessage.content.mesh.file（存入数据库后 File 对象丢失）
  // 必须从 MeshFilesContext 获取实际文件
  useEffect(() => {
    if (!lastMessage?.content.mesh) return;
    
    // 确认这是一条刚发送的含 STL 的用户消息
    if (lastMessage.role !== 'user') return;
    
    const stlEntry = getLatestSTLFile();
    if (!stlEntry) return;
    
    // 🟢 先检查 DB 是否已有该 mesh 的分析缓存（避免重复切片）
    const meshId = lastMessage.content.mesh.id;
    loadAnalysisResult(meshId).then((cached) => {
      if (cached) {
        console.log(`📦 [ModifyEditorView] Analysis cache hit for mesh ${meshId.slice(0, 8)}, skipping slice`);
        setAnalysisData(cached.result as unknown as AnalysisResult);
        return; // 跳过分析
      }
      
      // 缓存未命中 → 正常执行分析
      const file = new File([stlEntry.blob], stlEntry.name, { type: 'application/sla' });
      analysisMeshFileRef.current = file;
      console.log(`🟢 Auto-triggering Reco analysis for ${stlEntry.name}`);
      
      // 延迟一小段时间再触发，确保消息完全保存
      const timer = setTimeout(async () => {
        await handleRunAnalysis();
      }, 1500);
    });
  }, [lastMessage, handleRunAnalysis, getLatestSTLFile]);

  return (
        <ModifyView
          messages={currentMessageBranch}
          sendMessage={sendMessage}
          editMessage={editMessage}
          retryMessage={retryMessage}
          isLoading={isLoading}
          currentOutput={currentOutput}
          setCurrentOutput={setCurrentOutput}
          color={color}
          setColor={setColor}
          changeParameters={changeParameters}
          stopGenerating={stopGenerating}
          changeRating={changeRating}
          restoreMessage={restoreMessage}
          limitReached={totalTokens <= 0}
          analysisData={analysisData}
          isAnalysisRunning={isAnalysisRunning}
          onRunAnalysis={handleRunAnalysis}
          openscadVerifications={openscadVerifications}
          isOpenSCADCompiling={isOpenSCADCompiling}
        />
  );
}
