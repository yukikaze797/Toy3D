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
import { useAuth } from '@/contexts/AuthContext';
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
    />
  );
}
