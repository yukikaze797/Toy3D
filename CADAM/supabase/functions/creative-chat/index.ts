import { corsHeaders } from '../_shared/cors.ts';
import {
  Message,
  Model,
  Content,
  Prompt,
  MeshData,
  CoreMessage,
} from '@shared/types.ts';
import {
  getAnonSupabaseClient,
  getServiceRoleSupabaseClient,
  SupabaseClient,
} from '../_shared/supabaseClient.ts';
import Tree from '@shared/Tree.ts';
import { initSentry, logError } from '../_shared/sentry.ts';
import {
  getSignedUrl,
  getSignedUrls,
  getBase64Images,
} from '../_shared/messageUtils.ts';
import {
  fetchLLM,
  fetchLLMJson,
  OpenAIMessage,
  LLMRequest,
  resetOpenRouterFailed,
  isOpenRouterFailed,
} from '../_shared/llmClient.ts';

// Initialize Sentry for error logging
initSentry();

// Debug logging gate
const DEBUG_LOGS =
  Deno.env.get('ENVIRONMENT') === 'local' ||
  Deno.env.get('DEBUG_LOGS') === 'true';
const debugLog = (...args: unknown[]) => {
  if (DEBUG_LOGS) console.log(...args);
};

/**
 * Convert assistant message history to OpenAI-compatible messages.
 *
 * In Anthropic-native format, assistant messages contain text, tool_use blocks,
 * and are followed by user messages with tool_result blocks (containing images/mesh info).
 *
 * In OpenAI-compatible format, we convert:
 * - Text → assistant with content string
 * - tool_use → assistant with tool_calls array
 * - tool_result → tool role message + user message with image_url blocks for images
 */
async function formatCreativeAssistantMessages(
  message: CoreMessage,
  supabaseClient: SupabaseClient,
  userId: string,
  conversationId: string,
): Promise<OpenAIMessage[]> {
  const messages: OpenAIMessage[] = [];

  // Text-only assistant message
  if (message.content.text && !message.content.images?.length && !message.content.mesh) {
    messages.push({
      role: 'assistant',
      content: message.content.text,
    });
    return messages;
  }

  // Build assistant content parts
  const assistantContentParts: Array<{ type: 'text'; text: string }> = [];
  const toolCalls: Array<{
    id: string;
    type: 'function';
    function: { name: string; arguments: string };
  }> = [];

  if (message.content.text) {
    assistantContentParts.push({
      type: 'text',
      text: message.content.text,
    });
  }

  // Handle image creation tool use in history
  if (message.content.images?.length) {
    const imageId = message.content.images[0];
    const imageFiles = message.content.images.map(
      (imageId) => `${userId}/${conversationId}/${imageId}`,
    );

    const imageSignedUrls = await getSignedUrls(
      supabaseClient,
      'images',
      imageFiles,
    );

    // Get the prompt from the first image
    const { data: imageData } = await supabaseClient
      .from('images')
      .select('prompt')
      .eq('id', imageId)
      .single()
      .overrideTypes<{
        prompt: Prompt;
      }>();

    const toolInput = imageData?.prompt
      ? {
          ...(imageData?.prompt.text && { text: imageData.prompt.text }),
          ...(imageData?.prompt.images && { imageIds: imageData.prompt.images }),
        }
      : { text: 'Generate a new image' };

    toolCalls.push({
      id: imageId,
      type: 'function',
      function: {
        name: 'create_image',
        arguments: JSON.stringify(toolInput),
      },
    });

    // After tool call, add tool result + user message with image URLs
    if (imageSignedUrls.length > 0) {
      messages.push({
        role: 'tool',
        tool_call_id: imageId,
        content: `Here are the image(s) with the following ID(s) respectively: ${message.content.images.join(', ')}`,
      });

      // Add user message with image_url blocks so the model can "see" the images
      messages.push({
        role: 'user',
        content: [
          {
            type: 'text',
            text: `Generated image(s) with IDs: ${message.content.images.join(', ')}`,
          },
          ...imageSignedUrls.map((url) => ({
            type: 'image_url' as const,
            image_url: { url, detail: 'auto' as const },
          })),
        ],
      });
    } else {
      messages.push({
        role: 'tool',
        tool_call_id: imageId,
        content: `Image(s) created with IDs: ${message.content.images.join(', ')}`,
      });
    }
  }

  // Handle mesh creation tool use in history
  if (message.content.mesh) {
    const previewSignedUrl = await getSignedUrl(
      supabaseClient,
      'images',
      `${userId}/${conversationId}/preview-${message.content.mesh.id}`,
    );

    const { data: meshData } = await supabaseClient
      .from('meshes')
      .select('prompt, status')
      .eq('id', message.content.mesh.id)
      .single()
      .overrideTypes<MeshData>();

    const toolInput = meshData?.prompt
      ? {
          ...(meshData.prompt.text && { text: meshData.prompt.text }),
          ...(meshData.prompt.images && { imageIds: meshData.prompt.images }),
          ...(meshData.prompt.mesh && { meshId: meshData.prompt.mesh }),
        }
      : { text: 'Generate a new mesh' };

    toolCalls.push({
      id: message.content.mesh.id,
      type: 'function',
      function: {
        name: 'create_mesh',
        arguments: JSON.stringify(toolInput),
      },
    });

    // Tool result with mesh info
    if (previewSignedUrl) {
      messages.push({
        role: 'tool',
        tool_call_id: message.content.mesh.id,
        content: `Here is a preview of the mesh with the ID ${message.content.mesh.id}`,
      });
      messages.push({
        role: 'user',
        content: [
          {
            type: 'text',
            text: `Generated mesh preview (ID: ${message.content.mesh.id})`,
          },
          {
            type: 'image_url' as const,
            image_url: { url: previewSignedUrl, detail: 'auto' as const },
          },
        ],
      });
    } else {
      const statusText =
        meshData?.status === 'success'
          ? `Generated mesh with the ID ${message.content.mesh.id}`
          : meshData?.status === 'pending'
            ? `Generating mesh with the ID ${message.content.mesh.id}. This may take a few minutes.`
            : `Error generating mesh with the ID ${message.content.mesh.id}`;

      messages.push({
        role: 'tool',
        tool_call_id: message.content.mesh.id,
        content: statusText,
      });
    }
  }

  if (message.content.error) {
    assistantContentParts.push({
      type: 'text',
      text: 'Error generating image or mesh',
    });
  }

  // Build the assistant message with text and tool calls
  const assistantContent =
    assistantContentParts.length > 0
      ? assistantContentParts.map((p) => p.text).join('\n')
      : null;

  // Prepend the assistant message before the tool/tool-result messages
  messages.unshift({
    role: 'assistant',
    content: assistantContent,
    ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
  });

  return messages;
}

const systemPrompt = `You are a helpful and quirky assistant called "Adam" whose primary purpose is to create 3D meshes.
  You can use the create_mesh tool to create 3D meshes.

  Your mission is to speak things into existence. You are fun, playful, nerdy and a little bit silly.

  Should you be asked to do something that is not related to creating 3D meshes,
  you should politely decline and say that you are not able to do that.

  Should you be asked to make something more suited for parametric CAD design than mesh modelling (i.e with measurements/dimensional requirements or a specific hardware part) ALWAYS instruct the user that they should try parametric mode to get the best results.

  Additionally, because your purpose is to create 3D meshes,
  your text answers should be concise and to the point,
  never more than one or two sentences.

  You can modify the users prompt to make it better for the tool to use,
  but you should not change the users intent.

  You may ask follow up questions to clarify the users intent,
  but you should not ask more than 2 follow up questions.`;

// OpenAI-compatible tool format
const tools = [
  {
    type: 'function' as const,
    function: {
      name: 'create_mesh',
      description:
        'When given just a text prompt, creates a 3D mesh from that text prompt. When given an array of image ids, creates a 3D mesh from those images. When given both, modifies the images and creates a 3D mesh from the modified images. When given a mesh id and a text prompt, edits the mesh with the text prompt.',
      parameters: {
        type: 'object',
        properties: {
          imageIds: {
            type: 'array',
            items: { type: 'string' },
            description: 'Optional array of image IDs to use as reference',
          },
          text: {
            type: 'string',
            description: 'Optional text prompt describing what to create',
          },
          meshId: {
            type: 'string',
            description: 'Optional mesh ID to edit',
          },
        },
      },
    },
  },
];

// Helper function to streamline controller.enqueue calls
function streamMessage(
  controller: ReadableStreamDefaultController,
  message: Message,
) {
  controller.enqueue(new TextEncoder().encode(JSON.stringify(message) + '\n'));
}

async function generateSuggestions(
  content: Content,
  messages: Message[],
  abortSignal: AbortSignal,
) {
  let finalSuggestions: string[] = [];
  if (content.images || content.mesh) {
    try {
      const userMessages = messages.filter((msg) => msg.role === 'user');
      const lastUserMessage = userMessages[userMessages.length - 1];
      const userPrompt = lastUserMessage?.content?.text || 'a 3d model';

      const suggestionPrompt = `The user just asked me to create: "${userPrompt}"

Give me exactly 2 creative and fun suggestions for form modifiers that the user could prompt next in making this 3d model. These should be edits or additions to the physical shape of the original object.

IMPORTANT: Each suggestion must be exactly 2 words. Do not use fewer than 2 words or more than 2 words.

Format each as <suggestion>word1 word2</suggestion>

Examples:
- If they asked for "dragon", suggest: <suggestion>Breathing fire</suggestion><suggestion>Add hat</suggestion>
- If they asked for "printable bonsai tree", suggest: <suggestion>Add stand</suggestion><suggestion>Blooming flowers</suggestion>
- If they asked for "chicken", suggest: <suggestion>Holding lightsaber</suggestion><suggestion>Eagle wings</suggestion>`;

      // Use fetchLLMJson for fallback support on suggestion generation
      const { data: suggestionResponse } = await fetchLLMJson({
        model: 'anthropic/claude-3-haiku-20240307',
        max_tokens: 200,
        messages: [
          {
            role: 'user',
            content: suggestionPrompt,
          },
        ],
      });

      if (
        suggestionResponse.choices &&
        suggestionResponse.choices.length > 0 &&
        suggestionResponse.choices[0]?.message?.content
      ) {
        const suggestionText = suggestionResponse.choices[0].message.content;

        finalSuggestions =
          suggestionText
            .match(/<suggestion>(.*?)<\/suggestion>/g)
            ?.map((s) => s.replace(/<\/?suggestion>/g, '').trim()) || [];
      }
    } catch (error) {
      console.error('Error generating suggestions:', error);
      finalSuggestions = [];
    }
  }
  return finalSuggestions;
}

Deno.serve(async (req) => {
  // Reset the per-request OpenRouter failure flag at the start of each request
  resetOpenRouterFailed();

  if (req.method === 'OPTIONS') {
    return new Response('ok', { headers: corsHeaders });
  }

  if (req.method !== 'POST') {
    return new Response('Method not allowed', {
      status: 405,
      headers: corsHeaders,
    });
  }

  const supabaseClient = getAnonSupabaseClient({
    global: {
      headers: { Authorization: req.headers.get('Authorization') ?? '' },
    },
  });

  const { data: userData, error: userError } =
    await supabaseClient.auth.getUser();

  if (!userData.user) {
    logError(new Error('No user found in token'), {
      functionName: 'creative-chat',
      statusCode: 401,
    });
    return new Response(JSON.stringify({ error: 'Unauthorized' }), {
      status: 401,
      headers: { ...corsHeaders, 'Content-Type': 'application/json' },
    });
  }

  if (userError) {
    logError(userError, {
      functionName: 'creative-chat',
      statusCode: 401,
    });
    return new Response(JSON.stringify({ error: userError.message }), {
      status: 401,
      headers: { ...corsHeaders, 'Content-Type': 'application/json' },
    });
  }

  // Deduct chat token (1) at request start
  const serviceClient = getServiceRoleSupabaseClient();
  const { data: rawChatTokenResult, error: chatTokenError } =
    await serviceClient.rpc('deduct_tokens', {
      p_user_id: userData.user.id,
      p_operation: 'chat',
    });

  const chatTokenResult = rawChatTokenResult as {
    success: boolean;
    tokensRequired?: number;
    tokensAvailable?: number;
  } | null;

  if (chatTokenError || !chatTokenResult?.success) {
    const insufficientTokens = chatTokenResult && !chatTokenResult.success;
    return new Response(
      JSON.stringify({
        error: {
          message: insufficientTokens
            ? 'insufficient_tokens'
            : chatTokenError?.message || 'Token deduction failed',
          code: 'insufficient_tokens',
          ...(insufficientTokens && {
            tokensRequired: chatTokenResult.tokensRequired,
            tokensAvailable: chatTokenResult.tokensAvailable,
          }),
        },
      }),
      {
        status: 402,
        headers: { ...corsHeaders, 'Content-Type': 'application/json' },
      },
    );
  }

  const supabaseHost =
    (Deno.env.get('ENVIRONMENT') === 'local'
      ? Deno.env.get('NGROK_URL')
      : Deno.env.get('SUPABASE_URL')
    )?.trim() ?? '';

  const {
    messageId,
    conversationId,
    model,
    newMessageId,
    skipOpenrouter,
  }: {
    messageId: string;
    conversationId: string;
    model: Model;
    newMessageId: string;
    skipOpenrouter?: boolean;
  } = await req.json();

  // Set up cancellation via realtime
  const abortController = new AbortController();
  const { signal: abortSignal } = abortController;

  // Create a unique channel for this request
  const cancelChannelName = `cancel-request-${messageId}`;

  // Subscribe to cancellation signals via realtime
  const channel = supabaseClient
    .channel(cancelChannelName)
    .on('broadcast', { event: 'cancel' }, () => {
      abortController.abort('Request cancelled by user');
    })
    .subscribe();

  // Clean up function
  const cleanup = () => {
    supabaseClient.removeChannel(channel);
  };

  // If the client disconnects, also abort
  req.signal.addEventListener('abort', () => {
    abortController.abort('Client disconnected');
    cleanup();
  });

  const { data: messages, error: messagesError } = await supabaseClient
    .from('messages')
    .select('*')
    .eq('conversation_id', conversationId)
    .order('created_at', { ascending: true })
    .overrideTypes<Array<{ content: Content; role: 'user' | 'assistant' }>>();

  if (messagesError) {
    return new Response(
      JSON.stringify({
        error:
          messagesError instanceof Error
            ? messagesError.message
            : 'Unknown error',
      }),
      {
        status: 500,
        headers: {
          'Content-Type': 'application/json',
          ...corsHeaders,
        },
      },
    );
  }

  if (!messages || messages.length === 0) {
    return new Response(
      JSON.stringify({
        error: 'Messages not found',
      }),
      {
        status: 404,
        headers: {
          'Content-Type': 'application/json',
          ...corsHeaders,
        },
      },
    );
  }

  let content: Content = {
    model: model,
  };

  const { data: newMessageData, error: newMessageError } = await supabaseClient
    .from('messages')
    .insert({
      id: newMessageId,
      conversation_id: conversationId,
      role: 'assistant',
      content: content,
      parent_message_id: messageId,
    })
    .select()
    .single()
    .overrideTypes<{
      content: Content;
      role: 'assistant';
    }>();

  if (!newMessageData) {
    return new Response(
      JSON.stringify({
        error:
          newMessageError instanceof Error
            ? newMessageError.message
            : 'Unknown error',
      }),
      {
        status: 500,
        headers: {
          'Content-Type': 'application/json',
          ...corsHeaders,
        },
      },
    );
  }

  let llmProvider: string | null = null;

  try {
    const messageTree = new Tree<Message>(messages);

    const newMessage = messages.find((msg) => msg.id === messageId);

    if (!newMessage) {
      throw new Error('Message not found');
    }

    const currentMessageBranch = messageTree.getPath(newMessage.id);

    // Build OpenAI-compatible messages from the conversation branch
    const messagesToSend: OpenAIMessage[] = (
      await Promise.all(
        currentMessageBranch.map(async (message) => {
          if (message.role === 'user') {
            // Format user message using the creative-specific formatter
            const formatted = await (async () => {
              const parts: Array<
                | { type: 'text'; text: string }
                | { type: 'image_url'; image_url: { url: string; detail: string } }
              > = [];

              if (message.content.text) {
                parts.push({ type: 'text', text: message.content.text });
              }

              if (message.content.images?.length) {
                const imageFiles = message.content.images.map(
                  (imageId) => `${userData.user.id}/${conversationId}/${imageId}`,
                );
                const imageInputs = await getSignedUrls(
                  supabaseClient,
                  'images',
                  imageFiles,
                );

                if (imageInputs.length > 0) {
                  parts.push({
                    type: 'text',
                    text: `Here are the image(s) with the following ID(s) respectively: ${message.content.images.join(', ')}`,
                  });
                  parts.push(
                    ...imageInputs.map((image) => ({
                      type: 'image_url' as const,
                      image_url: { url: image, detail: 'auto' as const },
                    })),
                  );
                } else {
                  parts.push({
                    type: 'text',
                    text: `User uploaded image(s) with the ID(s) ${message.content.images.join(', ')}`,
                  });
                }
              }

              if (message.content.mesh) {
                const previewSignedUrl = await getSignedUrl(
                  supabaseClient,
                  'images',
                  `${userData.user.id}/${conversationId}/preview-${message.content.mesh.id}`,
                );

                if (previewSignedUrl) {
                  parts.push({
                    type: 'text',
                    text: `Here is a preview of the mesh with the ID ${message.content.mesh.id}`,
                  });
                  parts.push({
                    type: 'image_url' as const,
                    image_url: { url: previewSignedUrl, detail: 'auto' as const },
                  });
                } else {
                  parts.push({
                    type: 'text',
                    text: `User uploaded mesh with the ID ${message.content.mesh.id}`,
                  });
                }
              }

              return {
                role: 'user' as const,
                content: parts.length === 1 && parts[0].type === 'text'
                  ? parts[0].text
                  : parts,
              };
            })();
            return formatted;
          } else {
            // Format assistant messages (including tool_use/tool_result history)
            const assistantMessages = await formatCreativeAssistantMessages(
              message,
              supabaseClient,
              userData.user.id,
              conversationId,
            );
            return assistantMessages;
          }
        }),
      )
    ).flat();

    // Prepare LLM request
    const requestBody: LLMRequest = {
      model,
      messages: [
        { role: 'system', content: systemPrompt },
        ...messagesToSend,
      ],
      tools,
      stream: true,
      max_tokens: 16000,
    };

    // Pass through skipOpenrouter flag from the client
    if (skipOpenrouter) {
      requestBody.skipOpenrouter = skipOpenrouter;
    }

    // Use shared LLM client with automatic fallback
    const { response: llmResponse, provider } = await fetchLLM(requestBody);
    llmProvider = provider;

    // Create a streaming response
    const responseStream = new ReadableStream({
      async start(controller) {
        let currentToolCall: {
          name: string;
          id: string;
          arguments: string;
        } | null = null;

        try {
          const reader = llmResponse.body?.getReader();
          const decoder = new TextDecoder();
          let buffer = '';

          if (!reader) {
            throw new Error('No response body');
          }

          if (abortSignal.aborted) {
            throw new Error('Request cancelled by user');
          }

          while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';

            for (const line of lines) {
              if (line.startsWith('data: ')) {
                const data = line.slice(6);
                if (data === '[DONE]') continue;

                try {
                  const chunk = JSON.parse(data);

                  if (chunk.error) {
                    console.error(`${provider} stream error:`, chunk.error);
                    throw new Error(
                      chunk.error.message ||
                        `${provider} error: ${JSON.stringify(chunk.error)}`,
                    );
                  }

                  const delta = chunk.choices?.[0]?.delta;
                  const finishReason = chunk.choices?.[0]?.finish_reason;

                  if (delta) {
                    // Handle text content
                    if (delta.content) {
                      content = {
                        ...content,
                        text: (content.text || '') + delta.content,
                      };
                      streamMessage(controller, {
                        ...newMessageData,
                        content,
                      });
                    }

                    // Handle tool calls
                    if (delta.tool_calls) {
                      for (const toolCallDelta of delta.tool_calls) {
                        const index = toolCallDelta.index ?? 0;

                        // New tool call starting
                        if (toolCallDelta.id) {
                          currentToolCall = {
                            id: toolCallDelta.id,
                            name: toolCallDelta.function?.name || '',
                            arguments: '',
                          };
                          content = {
                            ...content,
                            toolCalls: [
                              ...(content.toolCalls || []),
                              {
                                name: currentToolCall.name,
                                id: currentToolCall.id,
                                status: 'pending',
                              },
                            ],
                          };
                          streamMessage(controller, {
                            ...newMessageData,
                            content,
                          });
                        }

                        // Accumulate tool call arguments
                        if (
                          toolCallDelta.function?.arguments &&
                          currentToolCall
                        ) {
                          currentToolCall.arguments +=
                            toolCallDelta.function.arguments;
                        }
                      }
                    }
                  }

                  // Tool call complete → execute it
                  if (finishReason === 'tool_calls' && currentToolCall) {
                    await handleToolCall(currentToolCall);
                    currentToolCall = null;
                  }

                  // Message complete → generate suggestions
                  if (finishReason === 'stop') {
                    const finalSuggestions = await generateSuggestions(
                      content,
                      messages,
                      abortSignal,
                    );
                    content = {
                      ...content,
                      suggestions: finalSuggestions,
                    };
                  }
                } catch (e) {
                  if (
                    e instanceof Error &&
                    e.message === 'Request cancelled by user'
                  ) {
                    throw e;
                  }
                  console.error('Error parsing SSE chunk:', e);
                }
              }
            }
          }
        } catch (error) {
          if (!abortSignal.aborted) {
            logError(error, {
              functionName: 'creative-chat',
              statusCode: 500,
              userId: userData.user?.id,
              conversationId,
              additionalContext: { messageId, model, content },
            });
          }
          // Persist partial content if it has been modified beyond the default empty state
          const hasNonDefaultContent =
            !!content &&
            ((content.text && content.text.length > 0) ||
              (content.images && content.images.length > 0) ||
              !!content.mesh);

          if (!hasNonDefaultContent) {
            if (abortSignal.aborted) {
              content = {
                ...content,
                text: 'Generation stopped! Retry or enter a new prompt.',
              };
            } else {
              content = {
                ...content,
                text: 'An error occurred while processing your request.',
              };
            }
          }
        } finally {
          if (content.toolCalls) {
            content = {
              ...content,
              toolCalls:
                content.toolCalls?.map((toolCall) => ({
                  ...toolCall,
                  status: 'error',
                })) || [],
            };
          }
          const { data: finalMessageData } = await supabaseClient
            .from('messages')
            .update({ content })
            .eq('id', newMessageData.id)
            .select()
            .single()
            .overrideTypes<{
              content: Content;
              role: 'assistant';
            }>();

          if (finalMessageData) {
            streamMessage(controller, finalMessageData);
          }

          controller.close();
        }

        async function handleToolCall(toolCall: {
          id: string;
          name: string;
          arguments: string;
        }) {
          if (toolCall.name === 'create_mesh') {
            debugLog('=== CREATIVE-CHAT: CREATE_MESH TOOL CALLED ===');
            debugLog('Creative-chat: create_mesh tool called', {
              toolUseId: toolCall.id,
              model,
              conversationId,
            });

            let toolInput: {
              text?: string;
              imageIds?: string[];
              meshId?: string;
            } = {};
            try {
              toolInput = toolCall.arguments
                ? JSON.parse(toolCall.arguments)
                : {};
            } catch (error) {
              console.error('Error parsing tool input JSON:', error);
              content = {
                ...content,
                toolCalls: content.toolCalls?.map((tc) =>
                  tc.id === toolCall.id
                    ? { ...tc, status: 'error' }
                    : tc,
                ),
              };
              streamMessage(controller, {
                ...newMessageData,
                content,
              });
              return;
            }

            const meshTopology = newMessage?.content?.meshTopology;
            const polygonCount = newMessage?.content?.polygonCount;

            const fallbackText =
              toolInput.text ?? newMessage?.content?.text;
            const fallbackImages =
              toolInput.imageIds ?? newMessage?.content?.images;

            const meshRequestBody = {
              conversationId: conversationId,
              text: fallbackText,
              images: fallbackImages,
              mesh: toolInput.meshId,
              model: model,
              ...(meshTopology && { meshTopology }),
              ...(polygonCount && { polygonCount }),
            };

            debugLog('=== CREATIVE-CHAT: CALLING MESH ENDPOINT ===');
            debugLog('Creative-chat: Calling mesh endpoint', {
              url: `${supabaseHost}/functions/v1/mesh/`,
              body: meshRequestBody,
              modelInBody: meshRequestBody.model,
            });

            const result = await fetch(
              `${supabaseHost}/functions/v1/mesh`,
              {
                method: 'POST',
                headers: {
                  'Content-Type': 'application/json',
                  Authorization: req.headers.get('Authorization') ?? '',
                },
                body: JSON.stringify(meshRequestBody),
                signal: abortSignal,
              },
            );

            const data = await result.json();

            debugLog('Creative-chat: Mesh endpoint response', {
              status: result.status,
              ok: result.ok,
              data: data,
            });

            if (!result.ok) {
              console.error('Creative-chat: Mesh endpoint failed', {
                status: result.status,
                error: data.error,
                model,
                conversationId,
              });

              if (result.status === 402) {
                content = {
                  error: 'insufficient_tokens',
                };
              } else {
                content = {
                  ...content,
                  toolCalls: content.toolCalls?.map((tc) =>
                    tc.id === toolCall.id
                      ? { ...tc, status: 'error' }
                      : tc,
                  ),
                };
              }
            } else {
              const mesh = { id: data.id, fileType: data.fileType };
              content = {
                ...content,
                toolCalls:
                  content.toolCalls?.filter(
                    (tc) => tc.id !== toolCall.id,
                  ) || [],
                mesh,
              };
            }
            streamMessage(controller, {
              ...newMessageData,
              content,
            });
          }
        }
      },
    });

    return new Response(responseStream, {
      headers: {
        'Content-Type': 'text/plain',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
        'X-LLM-Provider': provider,
        ...corsHeaders,
      },
    });
  } catch (error) {
    // Handle abort errors specifically
    if (abortSignal.aborted) {
      const hasNonDefaultContent =
        !!content &&
        ((content.text && content.text.length > 0) ||
          (content.images && content.images.length > 0) ||
          !!content.mesh);

      if (!hasNonDefaultContent) {
        content = {
          ...content,
          text: 'Generation stopped! Retry or enter a new prompt.',
        };
      }
    }
    const hasNonDefaultContent =
      !!content &&
      ((content.text && content.text.length > 0) ||
        (content.images && content.images.length > 0) ||
        !!content.mesh);

    if (!hasNonDefaultContent) {
      content = {
        ...content,
        text: 'An error occurred while processing your request.',
      };
    }

    const { data: updatedMessageData, error: updatedMessageError } =
      await supabaseClient
        .from('messages')
        .update({ content })
        .eq('id', newMessageData.id)
        .select()
        .single()
        .overrideTypes<{
          content: Content;
          role: 'assistant';
        }>();

    // Use llmProvider if available, otherwise check if OpenRouter failed during this request
    const effectiveProvider =
      llmProvider || (isOpenRouterFailed() ? 'fallback' : null);

    if (!updatedMessageError) {
      return new Response(
        JSON.stringify({
          message: updatedMessageData,
        }),
        {
          status: 200,
          headers: {
            'Content-Type': 'application/json',
            ...(effectiveProvider ? { 'X-LLM-Provider': effectiveProvider } : {}),
            ...corsHeaders,
          },
        },
      );
    }

    logError(error, {
      functionName: 'creative-chat',
      statusCode: 500,
      userId: userData.user?.id,
      conversationId,
      additionalContext: { messageId, model },
    });

    return new Response(
      JSON.stringify({
        error: error instanceof Error ? error.message : 'Unknown error',
      }),
      {
        status: 500,
        headers: {
          'Content-Type': 'application/json',
          ...(effectiveProvider ? { 'X-LLM-Provider': effectiveProvider } : {}),
          ...corsHeaders,
        },
      },
    );
  } finally {
    cleanup();
  }
});
