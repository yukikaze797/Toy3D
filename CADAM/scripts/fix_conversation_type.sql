-- =====================================================
-- 修复 conversation-type 枚举，添加 'modify' 值
-- 在 Supabase Studio (http://localhost:54323) 的 SQL Editor 中执行
-- =====================================================

-- 给枚举类型添加 'modify' 值
ALTER TYPE "public"."conversation-type" ADD VALUE 'modify';

-- 验证
SELECT enum_range(NULL::"public"."conversation-type");
