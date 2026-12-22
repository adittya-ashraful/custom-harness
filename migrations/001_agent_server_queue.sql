-- Durable Task Queue, Thread Leases with Fencing Tokens, and Worker Heartbeats
-- Compatible with PostgreSQL 16+ and Supabase Transaction Pooler (port 6543).

CREATE TABLE IF NOT EXISTS agent_threads (
    thread_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default_user',
    status TEXT NOT NULL DEFAULT 'idle',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    last_fencing_token BIGINT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_threads_user_updated
    ON agent_threads (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS agent_runs (
    run_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL DEFAULT 'default_user',
    graph_id TEXT NOT NULL DEFAULT 'orchestrator',
    status TEXT NOT NULL DEFAULT 'pending',
    input JSONB,
    command JSONB,
    config JSONB NOT NULL DEFAULT '{}'::jsonb,
    multitask_strategy TEXT NOT NULL DEFAULT 'enqueue',
    durability TEXT NOT NULL DEFAULT 'async',
    resumed_from_run_id TEXT,
    attempt INT NOT NULL DEFAULT 0,
    max_attempts INT NOT NULL DEFAULT 3,
    available_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    worker_id TEXT,
    lease_owner TEXT,
    fencing_token BIGINT NOT NULL DEFAULT 0,
    lease_expires_at TIMESTAMPTZ,
    result JSONB,
    interrupts JSONB,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_runs_claim
    ON agent_runs (status, available_at ASC, created_at ASC)
    WHERE status = 'pending';

CREATE INDEX IF NOT EXISTS idx_agent_runs_thread_created
    ON agent_runs (thread_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_agent_runs_resumed_from
    ON agent_runs (resumed_from_run_id)
    WHERE resumed_from_run_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS agent_thread_leases (
    thread_id TEXT PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    run_id TEXT NOT NULL UNIQUE REFERENCES agent_runs(run_id) ON DELETE CASCADE,
    worker_id TEXT NOT NULL,
    fencing_token BIGINT NOT NULL,
    acquired_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_thread_leases_expires
    ON agent_thread_leases (expires_at ASC);

CREATE TABLE IF NOT EXISTS agent_workers (
    worker_id TEXT PRIMARY KEY,
    hostname TEXT NOT NULL,
    max_jobs INT NOT NULL DEFAULT 10,
    active_jobs INT NOT NULL DEFAULT 0,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_heartbeat_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
