/**
 * Shared LLM client with automatic fallback support.
 *
 * Primary: OpenRouter (OPENROUTER_API_KEY + OPENROUTER_API_URL)
 * Fallback: OpenAI-compatible 中转站 (FALLBACK_API_KEY + FALLBACK_API_BASE_URL)
 *
 * IMPORTANT: Some proxy providers (e.g., 中转站) require a specific User-Agent header
 * to avoid 403 errors. The UA is chosen dynamically based on the model being called:
 *   - anthropic/ (Claude) → "claude-cli/2.0.76 (external, cli)"
 *   - openai/ (GPT)      → browser-style UA
 *   - google/ (Gemini)   → browser-style UA
 *   - deepseek/ etc.     → browser-style UA (国产模型)
 * You can override via FALLBACK_USER_AGENT env var if needed.
 *
 * If the primary provider fails (network error or HTTP error status),
 * the request will automatically retry against the fallback provider.
 */

// ---- Configuration ----

const OPENROUTER_API_URL = 'https://openrouter.ai/api/v1/chat/completions';
const OPENROUTER_API_KEY = Deno.env.get('OPENROUTER_API_KEY') ?? '';

const FALLBACK_API_BASE_URL = (
  Deno.env.get('FALLBACK_API_BASE_URL') ?? ''
).replace(/\/+$/, '');
const FALLBACK_API_KEY = Deno.env.get('FALLBACK_API_KEY') ?? '';

export interface OpenAIMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content:
    | string
    | Array<{ type: string; text?: string; image_url?: { url: string } }>;
  tool_call_id?: string;
  tool_calls?: Array<{
    id: string;
    type: 'function';
    function: { name: string; arguments: string };
  }>;
}

export interface LLMRequest {
  model: string;
  messages: OpenAIMessage[];
  tools?: unknown[];
  stream?: boolean;
  max_tokens?: number;
  reasoning?: {
    max_tokens?: number;
    effort?: 'high' | 'medium' | 'low';
  };
  /** If true, skip OpenRouter entirely and go straight to fallback for this call */
  skipOpenrouter?: boolean;
}

export interface LLMResponse {
  choices: Array<{
    finish_reason: string | null;
    delta?: {
      content?: string | null;
      reasoning?: string | null;
      tool_calls?: Array<{
        id?: string;
        index?: number;
        function?: { name?: string; arguments?: string };
      }>;
    };
    message?: {
      content: string | null;
      tool_calls?: Array<{
        id: string;
        type: 'function';
        function: { name: string; arguments: string };
      }>;
    };
  }>;
  error?: { message: string };
}

type ProviderName = 'openrouter' | 'fallback';

// ---- Request-level OpenRouter failure cache ----
// Within a single Edge Function request, if OpenRouter fails once,
// all subsequent calls skip directly to fallback.

let openRouterFailedThisRequest = false;

/**
 * Call this when OpenRouter fails in the current request.
 * Subsequent fetchLLM/fetchLLMJson calls will skip OpenRouter entirely.
 */
export function markOpenRouterFailed(): void {
  openRouterFailedThisRequest = true;
  console.log('[llmClient] OpenRouter marked as failed for this request. Skipping OpenRouter in subsequent calls.');
}

/**
 * Reset the failure flag. Called at the start of each new request
 * (the callee functions should call this, or rely on module re-evaluation per request).
 */
export function resetOpenRouterFailed(): void {
  openRouterFailedThisRequest = false;
}

/**
 * Check if OpenRouter has failed in the current request.
 * Used by callers to set X-LLM-Provider header on error responses.
 */
export function isOpenRouterFailed(): boolean {
  return openRouterFailedThisRequest;
}

// ---- Provider fetch helpers ----

function buildOpenRouterHeaders(): Record<string, string> {
  return {
    'Content-Type': 'application/json',
    Authorization: `Bearer ${OPENROUTER_API_KEY}`,
    'HTTP-Referer': 'https://adam-cad.com',
    'X-Title': 'Adam CAD',
  };
}

/**
 * Select User-Agent based on model name.
 * 中转站等代理按模型类型校验 User-Agent:
 *   - anthropic/ → Claude: "claude-cli/2.0.76 (external, cli)"
 *   - 其他 (GPT, Gemini, 国产模型等): browser-style UA
 */
function selectUserAgentForModel(model: string): string {
  // Environment variable takes precedence
  const overridden = Deno.env.get('FALLBACK_USER_AGENT');
  if (overridden) return overridden;

  // Claude models → Claude CLI UA
  if (model.startsWith('anthropic/')) {
    return 'claude-cli/2.0.76 (external, cli)';
  }

  // All other models → browser-style UA (covers openai/, google/, deepseek/, etc.)
  return 'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:149.0) Gecko/20100101 Firefox/149.0';
}

function buildFallbackHeaders(model: string): Record<string, string> {
  return {
    'Content-Type': 'application/json',
    Authorization: `Bearer ${FALLBACK_API_KEY}`,
    'User-Agent': selectUserAgentForModel(model),
  };
}

function buildFallbackUrl(): string | null {
  if (!FALLBACK_API_BASE_URL || !FALLBACK_API_KEY) return null;
  return `${FALLBACK_API_BASE_URL}/chat/completions`;
}

// ---- Model name mapping ----

/**
 * Maps internal model names to provider-specific model names.
 *
 * OpenRouter uses prefixed names like "anthropic/claude-sonnet-4.6".
 * Standard OpenAI-compatible APIs (including most fallback providers)
 * use bare model names like "claude-sonnet-4.6".
 */
function mapModelForProvider(model: string, provider: ProviderName): string {
  if (provider === 'openrouter') {
    // OpenRouter uses prefixed model names like "anthropic/claude-sonnet-4.6"
    return model;
  }

  // Fallback provider: may need different model names
  // You can customize via FALLBACK_MODEL_MAP env var (JSON format)
  const modelMapEnv = Deno.env.get('FALLBACK_MODEL_MAP');
  if (modelMapEnv) {
    try {
      const map: Record<string, string> = JSON.parse(modelMapEnv);
      if (map[model]) return map[model];
    } catch {
      console.warn('Invalid FALLBACK_MODEL_MAP JSON, ignoring');
    }
  }

    // Default: strip the provider/ prefix
    // e.g. "anthropic/claude-sonnet-4.6" → "claude-sonnet-4.6"
    //      "openai/gpt-5.4"             → "gpt-5.4"
    //      "google/gemini-3.1-pro-preview" → "gemini-3.1-pro-preview"
    const slashIndex = model.indexOf('/');
    if (slashIndex !== -1) {
      const stripped = model.slice(slashIndex + 1);
      console.log(`[llmClient] Mapped ${model} → ${stripped} for ${provider}`);
      return stripped;
    }

    return model;
  }

  /**
   * Prepares the request body for a specific provider.
   * Removes tools for fallback providers that don't support function calling.
   */
  function prepareBodyForProvider(body: LLMRequest, provider: ProviderName): Record<string, unknown> {
    const mappedModel = mapModelForProvider(body.model, provider);
    const result: Record<string, unknown> = { ...body, model: mappedModel };

    // Fallback providers (中转站) typically don't support Anthropic-style tools/function calling.
    // Remove tools and reasoning to avoid API errors.
    if (provider === 'fallback') {
      delete result.tools;
      delete result.reasoning;
      console.log('[llmClient] Removed tools and reasoning for fallback provider');
    }

    return result;
  }

  // ---- Primary fetch function ----

/**
 * Timeout for OpenRouter requests (ms).
 * When GFW blocks openrouter.ai, the TCP connection hangs indefinitely.
 * We set a short timeout so we can quickly fall back to the 中转站.
 */
const OPENROUTER_TIMEOUT_MS = 2000;

  async function attemptFetch(
    url: string,
    headers: Record<string, string>,
    body: LLMRequest,
    provider: ProviderName,
    timeoutMs: number = 0,
  ): Promise<Response> {
    const requestBody = prepareBodyForProvider(body, provider);

    console.log(`[llmClient] Attempting ${provider} with model: ${requestBody.model}`);

  const fetchOptions: RequestInit = {
    method: 'POST',
    headers,
    body: JSON.stringify(requestBody),
  };

  // Apply timeout only when specified (for OpenRouter)
  if (timeoutMs > 0) {
    const abortController = new AbortController();
    fetchOptions.signal = abortController.signal;
    const timeoutId = setTimeout(() => {
      abortController.abort();
      console.warn(`[llmClient] ${provider} timed out after ${timeoutMs}ms`);
    }, timeoutMs);

    try {
      const response = await fetch(url, fetchOptions);
      clearTimeout(timeoutId);
      return response;
    } catch (error) {
      clearTimeout(timeoutId);
      if ((error as Error).name === 'AbortError') {
        throw new Error(`${provider} timeout after ${timeoutMs}ms (likely blocked by GFW)`);
      }
      throw error;
    }
  }

  const response = await fetch(url, fetchOptions);
  return response;
}

/**
 * Attempt to fetch from a provider and handle errors.
 * Returns the Response on success, throws on failure.
 */
async function tryProvider(
  url: string,
  headers: Record<string, string>,
  body: LLMRequest,
  provider: ProviderName,
  timeoutMs: number = 0,
): Promise<Response> {
  const response = await attemptFetch(url, headers, body, provider, timeoutMs);

  if (!response.ok) {
    // Try to read error body for logging
    let errorBody = '';
    try {
      errorBody = await response.text();
    } catch {
      errorBody = '(unable to read body)';
    }
    throw new Error(
      `${provider} error (${response.status}): ${response.statusText} - ${errorBody}`,
    );
  }

  return response;
}

// ---- Public API ----

export interface LLMFetchResult {
  response: Response;
  provider: ProviderName;
}

/**
 * Fetch from LLM with automatic fallback.
 *
 * 1. Try OpenRouter first
 * 2. If it fails and fallback is configured, try fallback
 * 3. If both fail, throw the last error
 *
 * Returns the Response plus which provider was used.
 */
export async function fetchLLM(
  body: LLMRequest,
): Promise<LLMFetchResult> {
  // If caller explicitly asked to skip OpenRouter, go straight to fallback
  if (body.skipOpenrouter) {
    console.log('[llmClient] skipOpenrouter=true, going directly to fallback...');
    const fallbackUrl = buildFallbackUrl();
    if (!fallbackUrl) {
      throw new Error('skipOpenrouter requested but no fallback is configured');
    }
    const fallbackHeaders = buildFallbackHeaders(body.model);
    const response = await tryProvider(
      fallbackUrl,
      fallbackHeaders,
      body,
      'fallback',
    );
    return { response, provider: 'fallback' };
  }

  // If OpenRouter already failed in this request, skip straight to fallback
  if (openRouterFailedThisRequest) {
    console.log('[llmClient] OpenRouter already failed this request, skipping directly to fallback...');
    const fallbackUrl = buildFallbackUrl();
    if (!fallbackUrl) {
      throw new Error('OpenRouter previously failed and no fallback is configured');
    }
    const fallbackHeaders = buildFallbackHeaders(body.model);
    try {
      const response = await tryProvider(
        fallbackUrl,
        fallbackHeaders,
        body,
        'fallback',
      );
      return { response, provider: 'fallback' };
    } catch (fallbackError) {
      console.error(`[llmClient] Fallback failed:`, (fallbackError as Error).message);
      throw fallbackError;
    }
  }

  // Try OpenRouter first (with timeout to avoid hanging on GFW blocks)
  const openRouterHeaders = buildOpenRouterHeaders();

  try {
    const response = await tryProvider(
      OPENROUTER_API_URL,
      openRouterHeaders,
      body,
      'openrouter',
      OPENROUTER_TIMEOUT_MS,
    );
    return { response, provider: 'openrouter' };
  } catch (openRouterError) {
    console.warn(
      `[llmClient] OpenRouter failed:`,
      (openRouterError as Error).message,
    );

    // Mark OpenRouter as failed for all subsequent calls in this request
    markOpenRouterFailed();

    console.warn(`[llmClient] Falling back to fallback provider...`);

    // Try fallback
    const fallbackUrl = buildFallbackUrl();
    if (!fallbackUrl) {
      console.error(`[llmClient] No fallback configured, re-throwing OpenRouter error`);
      throw openRouterError;
    }

    const fallbackHeaders = buildFallbackHeaders(body.model);
    try {
      const response = await tryProvider(
        fallbackUrl,
        fallbackHeaders,
        body,
        'fallback',
      );
      return { response, provider: 'fallback' };
    } catch (fallbackError) {
      console.error(`[llmClient] Fallback also failed:`, (fallbackError as Error).message);
      throw openRouterError;
    }
  }
}

/**
 * Non-streaming fetch: returns parsed JSON response.
 */
export async function fetchLLMJson(
  body: LLMRequest,
): Promise<{ data: LLMResponse; provider: ProviderName }> {
  const { response, provider } = await fetchLLM({ ...body, stream: false });
  const data: LLMResponse = await response.json();
  return { data, provider };
}

/**
 * Check if fallback provider is configured.
 */
export function isFallbackConfigured(): boolean {
  return !!(FALLBACK_API_BASE_URL && FALLBACK_API_KEY);
}
