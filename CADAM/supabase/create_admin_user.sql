-- ===========================================================
--  创建管理员 + 建表 + 无限额度（完全自包含）
--  在 Supabase Studio (http://127.0.0.1:54323) 的 SQL Editor 中一次性运行
-- ===========================================================

-- ===========================================================
-- 1. 创建所需的自定义类型（如果不存在）
-- ===========================================================
DO $$ BEGIN
    CREATE TYPE public.stripe_level AS ENUM ('free', 'standard', 'pro');
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

DO $$ BEGIN
    CREATE TYPE public.token_source_type AS ENUM ('subscription', 'purchased');
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

DO $$ BEGIN
    CREATE TYPE public.token_operation_type AS ENUM ('chat', 'generate_image', 'refund');
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

-- ===========================================================
-- 2. 创建 subscriptions 表（如果不存在）
-- ===========================================================
CREATE TABLE IF NOT EXISTS public.subscriptions (
    id uuid DEFAULT gen_random_uuid() NOT NULL,
    user_id uuid NOT NULL,
    stripe_customer_id text,
    stripe_subscription_id text,
    status text,
    created_at timestamp with time zone DEFAULT now(),
    level public.stripe_level DEFAULT 'pro'::public.stripe_level NOT NULL,
    CONSTRAINT subscriptions_status_check CHECK (status = ANY (ARRAY['active', 'canceled', 'incomplete', 'incomplete_expired', 'past_due', 'trialing', 'unpaid']))
);

CREATE UNIQUE INDEX IF NOT EXISTS subscriptions_pkey ON public.subscriptions USING btree (id);
ALTER TABLE public.subscriptions ADD CONSTRAINT subscriptions_pkey PRIMARY KEY USING INDEX subscriptions_pkey;
ALTER TABLE public.subscriptions ADD CONSTRAINT subscriptions_user_id_fkey FOREIGN KEY (user_id) REFERENCES auth.users(id) NOT VALID;
ALTER TABLE public.subscriptions VALIDATE CONSTRAINT subscriptions_user_id_fkey;
CREATE INDEX IF NOT EXISTS idx_subscriptions_user_id ON public.subscriptions USING btree (user_id);
ALTER TABLE public.subscriptions ENABLE ROW LEVEL SECURITY;

-- 删除旧策略再重新创建（防止重复）
DROP POLICY IF EXISTS "Service role can manage all subscriptions" ON public.subscriptions;
DROP POLICY IF EXISTS "Users can read their own subscriptions" ON public.subscriptions;
CREATE POLICY "Service role can manage all subscriptions" ON public.subscriptions TO service_role USING (true) WITH CHECK (true);
CREATE POLICY "Users can read their own subscriptions" ON public.subscriptions FOR SELECT TO authenticated USING ((SELECT auth.uid()) = user_id);

-- ===========================================================
-- 3. 创建 token_balances 表（如果不存在）
-- ===========================================================
CREATE TABLE IF NOT EXISTS public.token_balances (
    id uuid DEFAULT gen_random_uuid() NOT NULL,
    user_id uuid NOT NULL,
    source public.token_source_type NOT NULL,
    balance integer DEFAULT 0 NOT NULL,
    expires_at timestamp with time zone,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now(),
    CONSTRAINT token_balances_balance_check CHECK (balance >= 0)
);

CREATE UNIQUE INDEX IF NOT EXISTS token_balances_pkey ON public.token_balances USING btree (id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_token_balances_user_source ON public.token_balances USING btree (user_id, source);
ALTER TABLE public.token_balances ADD CONSTRAINT token_balances_pkey PRIMARY KEY USING INDEX token_balances_pkey;
ALTER TABLE public.token_balances ADD CONSTRAINT token_balances_user_id_fkey FOREIGN KEY (user_id) REFERENCES auth.users(id) NOT VALID;
ALTER TABLE public.token_balances VALIDATE CONSTRAINT token_balances_user_id_fkey;
ALTER TABLE public.token_balances ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "Service role can manage all token_balances" ON public.token_balances;
DROP POLICY IF EXISTS "Users can read their own token_balances" ON public.token_balances;
CREATE POLICY "Service role can manage all token_balances" ON public.token_balances TO service_role USING (true) WITH CHECK (true);
CREATE POLICY "Users can read their own token_balances" ON public.token_balances FOR SELECT TO authenticated USING ((SELECT auth.uid()) = user_id);

-- ===========================================================
-- 4. 创建 token_costs 表（如果不存在）
-- ===========================================================
CREATE TABLE IF NOT EXISTS public.token_costs (
    operation public.token_operation_type NOT NULL,
    cost integer NOT NULL,
    description text,
    CONSTRAINT token_costs_pkey PRIMARY KEY (operation)
);

INSERT INTO public.token_costs (operation, cost, description) VALUES
    ('chat', 1, 'Per chat message'),
    ('generate_image', 5, 'Per image generation'),
    ('refund', 0, 'Refund operation')
ON CONFLICT (operation) DO NOTHING;

-- ===========================================================
-- 5. 创建 token_transactions 表（如果不存在）
-- ===========================================================
CREATE TABLE IF NOT EXISTS public.token_transactions (
    id uuid DEFAULT gen_random_uuid() NOT NULL,
    user_id uuid NOT NULL,
    operation public.token_operation_type NOT NULL,
    amount integer NOT NULL,
    source public.token_source_type,
    reference_id text,
    subscription_balance_after integer,
    purchased_balance_after integer,
    created_at timestamp with time zone DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS token_transactions_pkey ON public.token_transactions USING btree (id);
ALTER TABLE public.token_transactions ADD CONSTRAINT token_transactions_pkey PRIMARY KEY USING INDEX token_transactions_pkey;
ALTER TABLE public.token_transactions ADD CONSTRAINT token_transactions_user_id_fkey FOREIGN KEY (user_id) REFERENCES auth.users(id) NOT VALID;
ALTER TABLE public.token_transactions VALIDATE CONSTRAINT token_transactions_user_id_fkey;
CREATE INDEX IF NOT EXISTS idx_token_transactions_user_id ON public.token_transactions USING btree (user_id);
ALTER TABLE public.token_transactions ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "Service role can manage all transactions" ON public.token_transactions;
DROP POLICY IF EXISTS "Users can read their own transactions" ON public.token_transactions;
CREATE POLICY "Service role can manage all transactions" ON public.token_transactions TO service_role USING (true) WITH CHECK (true);
CREATE POLICY "Users can read their own transactions" ON public.token_transactions FOR SELECT TO authenticated USING ((SELECT auth.uid()) = user_id);

-- ===========================================================
-- 6. 创建 trial_users 表（如果不存在）
-- ===========================================================
CREATE TABLE IF NOT EXISTS public.trial_users (
    user_id uuid NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    CONSTRAINT trial_users_pkey PRIMARY KEY (user_id),
    CONSTRAINT trial_users_user_id_fkey FOREIGN KEY (user_id) REFERENCES auth.users(id) NOT VALID
);
ALTER TABLE public.trial_users VALIDATE CONSTRAINT trial_users_user_id_fkey;

-- ===========================================================
-- 7. 创建 user_data 复合类型（如果不存在）
-- ===========================================================
DO $$ BEGIN
    CREATE TYPE public.user_data AS (
        "hasTrialed" boolean,
        "sublevel" text,
        "subscriptionTokens" integer,
        "purchasedTokens" integer,
        "totalTokens" integer,
        "subscriptionTokenLimit" integer,
        "subscriptionExpiresAt" timestamptz
    );
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

-- ===========================================================
-- 8. 创建管理员用户 test@local.com / password123
-- ===========================================================
DO $$
DECLARE
    v_user_id uuid := gen_random_uuid();
    v_now timestamptz := now();
BEGIN
    IF NOT EXISTS (SELECT 1 FROM auth.users WHERE email = 'test@local.com') THEN
        INSERT INTO auth.users (
            instance_id, id, aud, role, email,
            encrypted_password, email_confirmed_at,
            confirmation_sent_at, confirmation_token,
            recovery_token, email_change_token_current, email_change_token_new,
            raw_app_meta_data, raw_user_meta_data,
            created_at, updated_at, is_super_admin,
            is_sso_user, is_anonymous
        ) VALUES (
            '00000000-0000-0000-0000-000000000000',
            v_user_id,
            'authenticated',
            'authenticated',
            'test@local.com',
            -- password123 的 bcrypt hash
            '$2a$10$qEQXVw13bcaBdKInvE9Av.8x/Ni0FVyzDFFwXokycczXYvNvjx67y',
            v_now, v_now,
            '', '', '', '',
            '{"provider": "email", "providers": ["email"]}',
            '{"name": "Admin"}',
            v_now, v_now,
            true,
            false, false
        );
        RAISE NOTICE 'User created: test@local.com / password123';
    ELSE
        RAISE NOTICE 'User test@local.com already exists';
    END IF;
END $$;

-- ===========================================================
-- 9. 给予 pro 订阅
-- ===========================================================
INSERT INTO public.subscriptions (user_id, level, status, stripe_customer_id)
SELECT id, 'pro'::public.stripe_level, 'active', 'admin_local_customer'
FROM auth.users WHERE email = 'test@local.com'
  AND NOT EXISTS (SELECT 1 FROM public.subscriptions s WHERE s.user_id = auth.users.id);

-- ===========================================================
-- 10. 给予无限 token 额度（999,999,999 ≈ ∞）
-- ===========================================================
INSERT INTO public.token_balances (user_id, source, balance, expires_at)
SELECT id, 'subscription'::public.token_source_type, 999999999, '2099-12-31 23:59:59+08'::timestamptz
FROM auth.users WHERE email = 'test@local.com'
  AND NOT EXISTS (SELECT 1 FROM public.token_balances tb WHERE tb.user_id = auth.users.id AND tb.source = 'subscription');

INSERT INTO public.token_balances (user_id, source, balance)
SELECT id, 'purchased'::public.token_source_type, 999999999
FROM auth.users WHERE email = 'test@local.com'
  AND NOT EXISTS (SELECT 1 FROM public.token_balances tb WHERE tb.user_id = auth.users.id AND tb.source = 'purchased');

-- ===========================================================
-- 11. 验证结果
-- ===========================================================
SELECT
    u.email,
    u.is_super_admin,
    s.level,
    s.status,
    tb_sub.balance AS subscription_tokens_remaining,
    tb_pur.balance AS purchased_tokens_remaining
FROM auth.users u
LEFT JOIN public.subscriptions s ON s.user_id = u.id
LEFT JOIN public.token_balances tb_sub ON tb_sub.user_id = u.id AND tb_sub.source = 'subscription'
LEFT JOIN public.token_balances tb_pur ON tb_pur.user_id = u.id AND tb_pur.source = 'purchased'
WHERE u.email = 'test@local.com';
