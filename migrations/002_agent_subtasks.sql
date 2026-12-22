-- Additive migration for Durable Async Sub-Agent Orchestration (`agent_subtasks`)
-- Compatible with PostgreSQL 16+ and Supabase Transaction Pooler (port 6543).

ALTER TABLE agent_runs
    ADD COLUMN IF NOT EXISTS parent_run_id TEXT REFERENCES agent_runs(run_id) ON DELETE CASCADE;

ALTER TABLE agent_runs
    ADD COLUMN IF NOT EXISTS cancel_requested BOOLEAN NOT NULL DEFAULT FALSE;

CREATE TABLE IF NOT EXISTS agent_subtasks (
    task_id UUID PRIMARY KEY,
    parent_run_id TEXT NOT NULL REFERENCES agent_runs(run_id) ON DELETE CASCADE,
    parent_thread_id TEXT NOT NULL,
    subtask_thread_id TEXT NOT NULL UNIQUE,
    batch_id TEXT,
    idempotency_key TEXT NOT NULL,
    agent_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    depends_on JSONB NOT NULL DEFAULT '[]'::jsonb,
    input JSONB NOT NULL DEFAULT '{}'::jsonb,
    result JSONB,
    error TEXT,
    attempt INT NOT NULL DEFAULT 0,
    max_attempts INT NOT NULL DEFAULT 3,
    available_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    worker_id TEXT,
    fencing_token BIGINT NOT NULL DEFAULT 0,
    heartbeat_at TIMESTAMPTZ,
    lease_expires_at TIMESTAMPTZ,
    acked_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_agent_subtasks_parent_idempotency UNIQUE (parent_run_id, idempotency_key)
);

ALTER TABLE agent_subtasks
    ADD COLUMN IF NOT EXISTS batch_id TEXT;

CREATE INDEX IF NOT EXISTS idx_agent_subtasks_parent_status
    ON agent_subtasks (parent_run_id, status);

CREATE INDEX IF NOT EXISTS idx_agent_subtasks_parent_batch
    ON agent_subtasks (parent_run_id, batch_id)
    WHERE batch_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_agent_subtasks_claim
    ON agent_subtasks (status, available_at ASC, created_at ASC)
    WHERE status = 'pending';

CREATE INDEX IF NOT EXISTS idx_agent_subtasks_running_lease
    ON agent_subtasks (lease_expires_at ASC)
    WHERE status = 'running';
