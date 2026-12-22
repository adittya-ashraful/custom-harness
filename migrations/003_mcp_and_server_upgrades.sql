-- Additive migration for Distributed MCP 2.0 Control Plane & AgentServer Upgrades
-- Compatible with PostgreSQL 16+ and Supabase Transaction Pooler (port 6543).

ALTER TABLE agent_runs
    ADD COLUMN IF NOT EXISTS cancel_requested BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE agent_runs
    ADD COLUMN IF NOT EXISTS webhook_url TEXT;

ALTER TABLE agent_runs
    ADD COLUMN IF NOT EXISTS idempotency_key TEXT;

CREATE UNIQUE INDEX IF NOT EXISTS uq_agent_runs_thread_idempotency
    ON agent_runs (thread_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;

ALTER TABLE agent_subtasks
    ADD COLUMN IF NOT EXISTS batch_id TEXT;

CREATE INDEX IF NOT EXISTS idx_agent_subtasks_parent_batch
    ON agent_subtasks (parent_run_id, batch_id)
    WHERE batch_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS mcp_servers (
    name TEXT PRIMARY KEY,
    config JSONB NOT NULL,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS mcp_agent_policies (
    agent_name TEXT PRIMARY KEY,
    policy JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS mcp_worker_health (
    worker_id TEXT NOT NULL,
    server_name TEXT NOT NULL,
    health JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (worker_id, server_name)
);

CREATE INDEX IF NOT EXISTS idx_mcp_worker_health_server
    ON mcp_worker_health (server_name, updated_at DESC);

CREATE TABLE IF NOT EXISTS agent_crons (
    cron_id TEXT PRIMARY KEY,
    thread_id TEXT,
    user_id TEXT NOT NULL DEFAULT 'default_user',
    graph_id TEXT NOT NULL DEFAULT 'orchestrator',
    schedule TEXT NOT NULL,
    input JSONB NOT NULL DEFAULT '{}'::jsonb,
    config JSONB NOT NULL DEFAULT '{}'::jsonb,
    webhook_url TEXT,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    last_run_at TIMESTAMPTZ,
    next_run_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_crons_due
    ON agent_crons (enabled, next_run_at ASC)
    WHERE enabled = TRUE;
