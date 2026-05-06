import { serve } from 'https://deno.land/std@0.168.0/http/server.ts';
import { createClient } from 'https://esm.sh/@supabase/supabase-js@2';

serve(async (req: Request) => {
  try {
    const { conversationId, messageId, text, meshId, meshFilename, meshBoundingBox } = await req.json();
    
    // 1. 从存储中获取原始 STL 文件
    const supabase = createClient(
      Deno.env.get('SUPABASE_URL')!,
      Deno.env.get('SUPABASE_ANON_KEY')!
    );
    
    const { data: meshData } = await supabase.storage
      .from('meshes')
      .download(`${conversationId}/${meshId}.stl`);
    
    // 2. 解析 STL 并生成修改指令
    const openSCADCode = await generateModifyCode(text, meshFilename, meshBoundingBox);
    
    // 3. 编译 OpenSCAD 代码生成新 STL
    const modifiedSTL = await compileOpenSCAD(openSCADCode);
    
    // 4. 上传修改后的 STL
    const newMeshId = crypto.randomUUID();
    await supabase.storage
      .from('meshes')
      .upload(`${conversationId}/${newMeshId}.stl`, modifiedSTL);
    
    // 5. 返回结果
    return new Response(JSON.stringify({
      success: true,
      modifiedMeshId: newMeshId,
      modifiedMeshUrl: `/${conversationId}/${newMeshId}.stl`,
      openSCADCode,
      explanation: '修改说明...',
    }), {
      headers: { 'Content-Type': 'application/json' },
    });
  } catch (error) {
    return new Response(JSON.stringify({ error: error.message }), {
      status: 500,
      headers: { 'Content-Type': 'application/json' },
    });
  }
});