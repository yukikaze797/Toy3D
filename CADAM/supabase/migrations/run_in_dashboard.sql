-- ============================================================
-- 1. analysis_results: 缓存 STL 分析结果（孔洞、特征等）
--    避免每次进入对话都重新切片
-- ============================================================
CREATE TABLE IF NOT EXISTS "public"."analysis_results" (
    "id" "uuid" DEFAULT "gen_random_uuid"() NOT NULL,
    "mesh_id" "uuid" NOT NULL,
    "conversation_id" "uuid" NOT NULL,
    "user_id" "uuid" NOT NULL,
    "result" "jsonb" NOT NULL,
    "slice_svg_paths" "jsonb",
    "created_at" timestamp with time zone DEFAULT "now"() NOT NULL,
    "updated_at" timestamp with time zone DEFAULT "now"() NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS analysis_results_pkey ON "public"."analysis_results" USING btree (id);
ALTER TABLE "public"."analysis_results" ADD CONSTRAINT "analysis_results_pkey" PRIMARY KEY USING INDEX "analysis_results_pkey";
ALTER TABLE "public"."analysis_results" ADD CONSTRAINT "analysis_results_mesh_id_fkey" FOREIGN KEY (mesh_id) REFERENCES meshes(id) ON DELETE CASCADE;
ALTER TABLE "public"."analysis_results" ADD CONSTRAINT "analysis_results_conversation_id_fkey" FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE;
ALTER TABLE "public"."analysis_results" ADD CONSTRAINT "analysis_results_user_id_fkey" FOREIGN KEY (user_id) REFERENCES auth.users(id) ON DELETE CASCADE;

CREATE UNIQUE INDEX IF NOT EXISTS analysis_results_mesh_id_idx ON "public"."analysis_results" (mesh_id);

ALTER TABLE "public"."analysis_results" ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Users can manage their analysis results" ON "public"."analysis_results"
    USING ( (SELECT "auth"."uid"()) = "user_id" );
CREATE POLICY "Users can insert their analysis results" ON "public"."analysis_results"
    FOR INSERT WITH CHECK ( (SELECT "auth"."uid"()) = "user_id" );
CREATE POLICY "Users can update their analysis results" ON "public"."analysis_results"
    FOR UPDATE USING ( (SELECT "auth"."uid"()) = "user_id" );


-- ============================================================
-- 2. compile_results: 缓存 OpenSCAD 编译结果（六视图 PNG）
--    避免每次重试/重进入都重新编译
-- ============================================================
CREATE TABLE IF NOT EXISTS "public"."compile_results" (
    "id" "uuid" DEFAULT "gen_random_uuid"() NOT NULL,
    "message_id" "uuid" NOT NULL,
    "conversation_id" "uuid" NOT NULL,
    "user_id" "uuid" NOT NULL,
    "status" "text" DEFAULT 'pending' NOT NULL,
    "compile_log" "jsonb",
    "error" "text",
    "render_storage_paths" "jsonb",
    "stl_storage_path" "text",
    "created_at" timestamp with time zone DEFAULT "now"() NOT NULL,
    "updated_at" timestamp with time zone DEFAULT "now"() NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS compile_results_pkey ON "public"."compile_results" USING btree (id);
ALTER TABLE "public"."compile_results" ADD CONSTRAINT "compile_results_pkey" PRIMARY KEY USING INDEX "compile_results_pkey";
ALTER TABLE "public"."compile_results" ADD CONSTRAINT "compile_results_message_id_fkey" FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE;
ALTER TABLE "public"."compile_results" ADD CONSTRAINT "compile_results_conversation_id_fkey" FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE;
ALTER TABLE "public"."compile_results" ADD CONSTRAINT "compile_results_user_id_fkey" FOREIGN KEY (user_id) REFERENCES auth.users(id) ON DELETE CASCADE;

CREATE UNIQUE INDEX IF NOT EXISTS compile_results_message_id_idx ON "public"."compile_results" (message_id);

ALTER TABLE "public"."compile_results" ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Users can manage their compile results" ON "public"."compile_results"
    USING ( (SELECT "auth"."uid"()) = "user_id" );
CREATE POLICY "Users can insert their compile results" ON "public"."compile_results"
    FOR INSERT WITH CHECK ( (SELECT "auth"."uid"()) = "user_id" );
CREATE POLICY "Users can update their compile results" ON "public"."compile_results"
    FOR UPDATE USING ( (SELECT "auth"."uid"()) = "user_id" );
