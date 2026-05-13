import { useNavigate, Link, useOutletContext } from 'react-router-dom';
import { LogIn, Eye } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { useToast } from '@/hooks/use-toast';
import { useAuth } from '@/contexts/AuthContext';
import { supabase } from '@/lib/supabase';
import TextAreaChat from '@/components/TextAreaChat';
import { useQueryClient, useMutation } from '@tanstack/react-query';
import { useState, useMemo, useEffect, useRef } from 'react';
import { Content, Conversation, Model } from '@shared/types';
import { MessageItem } from '../types/misc.ts';
import { LimitReachedMessage } from '@/components/LimitReachedMessage';
import { LowPromptsWarningMessage } from '@/components/LowPromptsWarningMessage';
import { useIsMobile } from '@/hooks/useIsMobile';
import { cn } from '@/lib/utils';
import { SelectedItemsContext } from '@/contexts/SelectedItemsContext';
import posthog from 'posthog-js';
import * as Sentry from '@sentry/react';
import {
  useInsertMessageMutation,
  useCreativeChatMutation,
  useModifyChatMutation,
  useParametricChatMutation,
} from '@/services/messageService';

export function PromptView() {
  const navigate = useNavigate();
  const { toast } = useToast();
  const { user, totalTokens, isLoading } = useAuth();
  const { isSidebarOpen } = useOutletContext<{ isSidebarOpen: boolean }>();
  const queryClient = useQueryClient();

  const [type, setType] = useState<'parametric' | 'creative'| 'modify'>('parametric');
  const typeRef = useRef<'parametric' | 'creative' | 'modify'>('parametric');
  const [previewMode, setPreviewMode] = useState(false);
  const previewModeRef = useRef(false);

  const [model, setModel] = useState<Model>('google/gemini-3.1-pro-preview');
  const modelRef = useRef<Model>('google/gemini-3.1-pro-preview');
  useEffect(() => {
    modelRef.current = model;
  }, [model]);

  const handleTypeChange = (newType: 'parametric' | 'creative'| 'modify') => {
    setType(newType);
    typeRef.current = newType; // 立即同步给 ref
    if (newType === 'creative') {
      setModel('quality');
      modelRef.current = 'quality'; // 同步更新 ref，避免闭包陷阱
    } else if (newType === 'modify') {
      setModel('google/gemini-3.1-pro-preview');
      modelRef.current = 'google/gemini-3.1-pro-preview';
    } else {
      setModel('google/gemini-3.1-pro-preview');
      modelRef.current = 'google/gemini-3.1-pro-preview';
    }
  };

  const [isLoaded, setIsLoaded] = useState(false);
  const isMobile = useIsMobile();
  const [images, setImages] = useState<MessageItem[]>([]);
  const [mesh, setMesh] = useState<MessageItem | null>(null);

  const newConversationId = useMemo(() => {
    return crypto.randomUUID();
  }, []);

  const lowPrompts = useMemo(() => {
    if (isLoading) return false;
    return totalTokens > 0 && totalTokens <= 10;
  }, [totalTokens, isLoading]);

  const limitReached = useMemo(() => {
    if (isLoading) return false;
    return totalTokens <= 0;
  }, [totalTokens, isLoading]);

  // 直接在 mutationFn 中根据 effectiveType 调用对应的 chat mutation
  // 避免 useSendContentMutation 的闭包陷阱
  const { mutateAsync: insertMessage } = useInsertMessageMutation();
  const { mutateAsync: sendToCreativeChat } = useCreativeChatMutation({
    conversationId: newConversationId,
  });
  const { mutateAsync: sendToModifyChat } = useModifyChatMutation({
    conversationId: newConversationId,
  });
  const { mutateAsync: sendToParametricChat } = useParametricChatMutation({
    conversationId: newConversationId,
  });

  // Trigger fade in on mount
  useEffect(() => {
    const frame = requestAnimationFrame(() => {
      setIsLoaded(true);
    });
    return () => cancelAnimationFrame(frame);
  }, []);

  const getTimeBasedGreeting = useMemo(() => {
    const hour = new Date().getHours();
    if (hour < 12) {
      return 'Good morning';
    } else if (hour < 18) {
      return 'Good afternoon';
    } else {
      return 'Good evening';
    }
  }, []);

  const { mutate: handleGenerate } = useMutation({
    mutationFn: async (content: Content) => {
      // 🟢 Preview mode: skip DB calls, navigate directly to preview page
      if (previewModeRef.current && content.mesh) {
        navigate('/preview');
        return { conversationId: '', content };
      }

      // 🟢 完全基于 content 对象判断，不依赖任何外部 ref/state
      const effectiveType = content.mesh ? 'modify' : typeRef.current;
      // 🟢 使用 content.model 而非 modelRef.current，因为 content 是由 TextAreaChat.handleSubmit
      //    直接构建的，已包含正确的 model（有 mesh 时固定为 'google/gemini-3.1-pro-preview'）
      const currentModel = content.model ?? modelRef.current;
      console.log('🔍 [handleGenerate] content.model:', content.model, 'effectiveType:', effectiveType, 'hasMesh:', !!content.mesh);

      posthog.capture('new_conversation', {
        type: effectiveType,
        model_name: currentModel,
        text: (content.text ?? '').trim().slice(0, 100),
        image_count: content.images?.length ?? 0,
        mesh_count: content.mesh ? 1 : 0,
        conversation_id: newConversationId,
      });

      // Create conversation in database with effectiveType
      console.log('🟢 [handleGenerate] inserting conversation type:', effectiveType, 'model:', currentModel);
      const { data: conversation, error: conversationError } = await supabase
        .from('conversations')
        .insert([
          {
            id: newConversationId,
            user_id: user?.id ?? '',
            title: 'New Conversation',
            type: effectiveType,
            settings: { model: currentModel },
          },
        ])
        .select()
        .single();

      if (conversationError) throw conversationError;

      // 🔵 补插 mesh DB 记录（上传阶段因 FK 约束跳过，现在 conversation 已存在）
      if (content.mesh) {
        const { error: meshDbError } = await supabase
          .from('meshes')
          .upsert({
            id: content.mesh.id,
            conversation_id: newConversationId,
            user_id: user?.id ?? '',
            status: 'success',
            prompt: { text: 'User uploaded mesh' },
            file_type: content.mesh.fileType || 'stl',
          }, {
            onConflict: 'id',
            ignoreDuplicates: true,
          });

        if (meshDbError) {
          console.error('[PromptView] Failed to upsert mesh DB record:', meshDbError);
        }
      }

      // 🔵 补插 images DB 记录（包括 preview 渲染图和用户上传图片）
      if (content.images?.length) {
        const imagePromises = content.images.map((imageId) =>
          supabase
            .from('images')
            .upsert({
              id: imageId,
              conversation_id: newConversationId,
              user_id: user?.id ?? '',
              status: 'success',
              prompt: { text: 'User uploaded image' },
            }, {
              onConflict: 'id',
              ignoreDuplicates: true,
            })
        );
        const results = await Promise.allSettled(imagePromises);
        results.forEach((result, index) => {
          if (result.status === 'rejected' || result.value?.error) {
            console.error(`[PromptView] Failed to upsert image DB record ${content.images?.[index]}:`, result.status === 'rejected' ? result.reason : result.value?.error);
          }
        });
      }

      // --- 直接内联 sendMessage 逻辑，避免闭包 ---
      // 1. 插入用户消息
      const userMessage = await insertMessage({
        role: 'user',
        content,
        parent_message_id: null,
        conversation_id: newConversationId,
      });

      // 2. 🚀 预先填充 React Query 缓存，让 EditorView 立即拿到正确的 conversation 数据
      //    避免 EditorView 及其子组件（如 useMeshData）因缓存缺失而使用默认值（user_id/id 为空）
      queryClient.setQueryData(['conversation', conversation.id], conversation);
      
      // 3. 🚀 立即导航到编辑器页面，不等慢速 API 返回
      //    通过 location state 传递 mesh 信息，让 EditorView 能初始化 3D 预览
      const navigationState = content.mesh ? {
        meshId: content.mesh.id,
        meshFileType: content.mesh.fileType || 'stl',
      } : undefined;
      navigate(`/editor/${conversation.id}`, { state: navigationState });

      // 3. 根据 effectiveType 调用对应的 chat 函数（可能较慢的 API 调用）
      const chatOptions = {
        model: currentModel,
        messageId: userMessage.id,
        conversationId: newConversationId,
      };

      if (effectiveType === 'creative') {
        await sendToCreativeChat(chatOptions);
      } else if (effectiveType === 'modify') {
        await sendToModifyChat(chatOptions);
      } else {
        await sendToParametricChat(chatOptions);
      }

      return {
        conversationId: conversation.id,
        content: content,
      };
    },
    onSuccess: (data) => {
      supabase.functions
        .invoke('title-generator', {
          body: { content: data.content, conversationId: data.conversationId },
        })
        .then(({ data: titleData, error }) => {
          if (!error && titleData?.title) {
            supabase
              .from('conversations')
              .update({ title: titleData.title })
              .eq('id', data.conversationId)
              .then(() => {
                queryClient.invalidateQueries({ queryKey: ['conversations'] });
                queryClient.setQueryData(
                  ['conversation', data.conversationId],
                  (oldConversation: Conversation) => ({
                    ...oldConversation,
                    title: titleData.title,
                  }),
                );
              });
          }
        })
        .catch((error) => {
          console.error('Error generating title:', error);
        });
      queryClient.invalidateQueries({ queryKey: ['conversations'] });
      // 导航已在 mutationFn 中完成，此处不再重复
    },
    onError: (error) => {
      Sentry.captureException(error);
      const errorMessage = error instanceof Error ? error.message : 'Unknown error';
      console.error('[PromptView] handleGenerate failed:', errorMessage, error);
      toast({
        title: 'Failed to process prompt',
        description: errorMessage,
        variant: 'destructive',
      });
    },
  });

  return (
    <div
      className={cn(
        'relative h-full min-h-full w-full transition-all duration-300 ease-in-out',
        isSidebarOpen && !isMobile && user?.id && 'pb-6 pr-6 pt-6',
      )}
    >
      <div
        className={cn(
          'h-full min-h-full bg-adam-bg-secondary-dark',
          isSidebarOpen && !isMobile && user?.id && 'rounded-xl shadow-[0_0_15px_rgba(0,0,0,0.1)]',
        )}
      >
        {!user && (
          <div className="fixed right-4 top-4 z-10 flex flex-row gap-2">
            <Button variant="light" onClick={() => navigate('/signup')} className="w-auto">
              Sign Up
            </Button>
            <Button onClick={() => navigate('/signin')} className="w-auto">
              <LogIn className="mr-2 h-4 w-4" />
              Sign In
            </Button>
          </div>
        )}

        <main className="flex h-full w-full flex-col items-center justify-center px-4 md:px-8">
          <div className="mx-auto flex max-w-3xl flex-col items-center justify-center">
            <h1
              className={cn(
                'mb-8 text-center text-2xl font-medium text-adam-text-primary md:text-3xl lg:text-4xl',
                'motion-safe:transition-opacity motion-safe:duration-1000 motion-safe:ease-out',
                isLoaded ? 'opacity-100' : 'opacity-0',
              )}
            >
              {getTimeBasedGreeting}!
            </h1>
          </div>
          <div className="flex w-full flex-col items-center">
            <div className="w-full max-w-3xl space-y-4 pb-12">
              <div className="flex items-center justify-end gap-2 mb-2">
                <button
                  onClick={() => {
                    const newVal = !previewMode;
                    setPreviewMode(newVal);
                    previewModeRef.current = newVal;
                  }}
                  className={cn(
                    'flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-all duration-200',
                    previewMode
                      ? 'bg-adam-blue/20 text-adam-blue border border-adam-blue/40'
                      : 'bg-adam-neutral-800 text-adam-text-secondary border border-adam-neutral-700 hover:border-adam-neutral-500'
                  )}
                >
                  <Eye className="h-3.5 w-3.5" />
                  {previewMode ? 'Preview Mode Active' : 'Preview Mode'}
                </button>
              </div>
              <SelectedItemsContext.Provider value={{ images, setImages, mesh, setMesh }}>
                <TextAreaChat
                  onSubmit={handleGenerate}
                  conversation={{ id: newConversationId, user_id: user?.id ?? '' }}
                  onFocus={() => {
                    if (!user) {
                      navigate('/signin');
                      return;
                    }
                  }}
                  placeholder="Start building with Adam..."
                  type={type}
                  disabled={limitReached}
                  model={model}
                  setModel={setModel}
                  showPromptGenerator={true}
                  showFullLabels={true}
                  onTypeChange={handleTypeChange}
                />
              </SelectedItemsContext.Provider>
              <div className="relative">
                {isLoading && (
                  <div className="absolute left-0 right-0 top-0">
                    <div className="h-5 w-5 animate-spin rounded-full border-2 border-adam-blue border-t-transparent" />
                  </div>
                )}
                {!isLoading && user && limitReached && (
                  <div className="absolute left-0 right-0 top-0">
                    <LimitReachedMessage />
                  </div>
                )}
                {!isLoading && user && lowPrompts && !limitReached && (
                  <div className="absolute left-0 right-0 top-0">
                    <LowPromptsWarningMessage tokensRemaining={totalTokens} />
                  </div>
                )}
              </div>
              {!user && (
                <p className="text-center text-sm text-gray-500">
                  <Link to="/signin" className="!text-adam-blue hover:!text-adam-blue/80">
                    Sign in
                  </Link>{' '}
                  or{' '}
                  <Link to="/signup" className="!text-adam-blue hover:!text-adam-blue/80">
                    create an account
                  </Link>{' '}
                  to start generating
                </p>
              )}
            </div>
          </div>
        </main>
      </div>
    </div>
  );
}
