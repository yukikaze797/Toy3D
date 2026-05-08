-- =====================================================
-- 创建管理员测试用户 + 无限额度
-- 在 Supabase Studio (http://localhost:54323) 的 SQL Editor 中粘贴执行
-- =====================================================

-- 第1步：在 auth.users 中创建测试用户（密码已加密）
INSERT INTO auth.users (
    instance_id, id, aud, role, email, encrypted_password,
    email_confirmed_at, raw_app_meta_data, raw_user_meta_data,
    created_at, updated_at,
    confirmation_token, email_change, email_change_token_new, recovery_token
) VALUES (
    '00000000-0000-0000-0000-000000000000',
    gen_random_uuid(),
    'authenticated',
    'authenticated',
    'test@local.com',
    crypt('password123', gen_salt('bf')),
    now(),
    '{"provider":"email","providers":["email"]}',
    '{}',
    now(), now(),
    '', '', '', ''
);

-- 第2步：初始化 subscriptions + token_balances + transaction
DO $$
DECLARE
    v_user_id uuid;
    v_count integer;
BEGIN
    -- 获取刚创建的 user_id
    SELECT id INTO v_user_id FROM auth.users WHERE email = 'test@local.com';
    IF v_user_id IS NULL THEN
        RAISE EXCEPTION '用户创建失败';
    END IF;

    -- 删除旧的 subscriptions 记录（该表无 user_id 唯一约束，不能用 ON CONFLICT）
    DELETE FROM public.subscriptions WHERE user_id = v_user_id;

    -- 插入 subscriptions（pro 等级 + active 状态）
    INSERT INTO public.subscriptions (user_id, stripe_customer_id, stripe_subscription_id, status, level, created_at)
    VALUES (v_user_id, 'cus_admin', 'sub_admin', 'active', 'pro', now());

    -- 插入/更新 token_balances（该表有 (user_id, source) 唯一约束）
    INSERT INTO public.token_balances (user_id, source, balance, expires_at)
    VALUES (v_user_id, 'subscription', 999999, NULL)
    ON CONFLICT (user_id, source) DO UPDATE SET balance = 999999, expires_at = NULL, updated_at = now();

    INSERT INTO public.token_balances (user_id, source, balance, expires_at)
    VALUES (v_user_id, 'purchased', 999999, NULL)
    ON CONFLICT (user_id, source) DO UPDATE SET balance = 999999, expires_at = NULL, updated_at = now();

    -- 交易审计日志
    INSERT INTO public.token_transactions (user_id, operation, amount, source, reference_id, subscription_balance_after, purchased_balance_after)
    VALUES (v_user_id, 'chat', 999999, 'subscription', 'admin_grant', 999999, 999999);

    RAISE NOTICE '✅ 创建成功！ 邮箱: test@local.com / 密码: password123 / 额度: 999,999';
END $$;

-- 验证
SELECT id, email FROM auth.users WHERE email = 'test@local.com';
