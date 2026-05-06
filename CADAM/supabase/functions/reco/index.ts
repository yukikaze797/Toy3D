/**
 * Reco Edge Function - 将请求代理转发到 Python Reco 后端
 *
 * 职责：
 * 1. 验证用户认证（Bearer Token）
 * 2. 将请求转发到 Python FastAPI 服务
 * 3. 返回响应给前端
 *
 * 路由：
 * - POST /analyze  → Python /analyze  (完整分析：切片 + 孔洞检测)
 * - POST /slice    → Python /slice    (三轴切片)
 * - POST /render   → Python /render   (六视图渲染)
 * - GET  /health   → Python /health   (健康检查)
 */

import { corsHeaders } from '../_shared/cors.ts';
import {
  getServiceRoleSupabaseClient,
} from '../_shared/supabaseClient.ts';

// Python 后端地址
// 本地开发：host.docker.internal (Docker 内访问宿主机)
// 生产环境：Python 服务的容器名或内网地址
const PYTHON_WORKER_URL = Deno.env.get('PYTHON_WORKER_URL') || 'http://host.docker.internal:8000';

console.log(`[reco] Initialized, Python worker URL: ${PYTHON_WORKER_URL}`);

Deno.serve(async (req: Request) => {
  // 处理 CORS 预检请求
  if (req.method === 'OPTIONS') {
    return new Response('ok', { headers: corsHeaders });
  }

  try {
    const url = new URL(req.url);
    // 提取 /functions/v1/reco 后面的路径
    const path = url.pathname.replace(/^\/functions\/v1\/reco\/?/, '/');
    const targetPath = path !== '/' ? path : '/health';
    const targetUrl = `${PYTHON_WORKER_URL}${targetPath}`;

    console.log(`[reco] Proxying ${req.method} ${targetPath} → ${targetUrl}`);

    // 认证：验证 Bearer Token
    const supabaseClient = getServiceRoleSupabaseClient();
    const authHeader = req.headers.get('Authorization');
    const token = authHeader?.replace('Bearer ', '');

    if (token) {
      const { data: userData, error: userError } =
        await supabaseClient.auth.getUser(token);

      if (userError || !userData?.user) {
        console.error(`[reco] Auth failed: ${userError?.message}`);
        return new Response(
          JSON.stringify({ success: false, error: 'Unauthorized' }),
          {
            status: 401,
            headers: { ...corsHeaders, 'Content-Type': 'application/json' },
          },
        );
      }
      console.log(`[reco] Authenticated user: ${userData.user.id}`);
    }
    // 注意：某些端点（如 /health）可能不需要认证
    // 生产环境建议所有写操作都要求认证

    // 转发请求到 Python 后端
    const fetchOptions: RequestInit = {
      method: req.method,
      headers: {
        'Content-Type': 'application/json',
      },
    };

    // 对于 POST 请求，转发 body
    if (req.method === 'POST') {
      const contentType = req.headers.get('content-type') || '';
      if (contentType.includes('application/json')) {
        const body = await req.text();
        fetchOptions.body = body;
      }
    }

    const pythonResponse = await fetch(targetUrl, fetchOptions);

    // 获取 Python 后端的响应
    const responseBody = await pythonResponse.text();
    const responseHeaders = {
      ...corsHeaders,
      'Content-Type': 'application/json',
    };

    console.log(`[reco] Python response: ${pythonResponse.status} (${responseBody.length} bytes)`);

    return new Response(responseBody, {
      status: pythonResponse.status,
      headers: responseHeaders,
    });
  } catch (error) {
    console.error(`[reco] Error:`, error);
    return new Response(
      JSON.stringify({
        success: false,
        error: error instanceof Error ? error.message : 'Internal server error',
      }),
      {
        status: 500,
        headers: { ...corsHeaders, 'Content-Type': 'application/json' },
      },
    );
  }
});
