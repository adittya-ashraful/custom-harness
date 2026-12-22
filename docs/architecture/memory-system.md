# Memory System

An independent, Deep Agents-inspired Persistent Memory System built on LangGraph's `AsyncPostgresSaver` and `AsyncPostgresStore` (with OpenAI `pgvector` embeddings) and exposed via both agent tools and the `/api/v1/memories` REST API.

---

## 1. Memory Categories & Scopes

The **Custom AI Harness** enforces **three** strictly separated memory scopes:

| Category | Backing Store | Scope / Namespace | Survives Restart | Orchestrator Access | Sub-Agent Access |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Short-Term Memory** | `AsyncPostgresSaver` (fallback: `MemorySaver`) | Per `thread_id` | Yes | Read / Write / Resume | Own `task_id` / `subtask_thread_id` |
| **User Long-Term Memory** | `AsyncPostgresStore` + `pgvector` | `("memory", "user", user_id)` | Yes | Read / Write / Update / Delete / Consolidate | **Read-only** |
| **Agent Memory** | `AsyncPostgresStore` + `pgvector` | `("memory", "agent", user_id, agent_name)` | Yes | Read / Write / Update / Delete / Consolidate (any agent for active user) | Read / Write **own** `agent_name` for active user only |

> [!NOTE]
> `project` and `shared` memory scopes are intentionally excluded to keep memory boundaries strictly partitioned by thread, user, and `(user_id, agent_name)`.

---

## 2. Architecture & Data Flow

```mermaid
flowchart TB
    ENV[".env (DATABASE_URL + OPENAI_API_KEY)"] --> PM["MemoryPersistenceManager (Shared psycopg AsyncConnectionPool)"]
    PM --> CP["AsyncPostgresSaver (Short-Term Checkpoints)"]
    PM --> ST["AsyncPostgresStore (OpenAI text-embedding-3-small, 1536d)"]

    ST --> MM["MemoryManager (Noise Guard, Semantic Dedup, Cap Pruning, Hybrid Recall, Atomic Consolidate)"]
    ST --> STATS["Unindexed Stats Namespace (memory_access_stats, index=False)"]
    ST --> TS["BaseStoreTaskStore (Standalone Async Task Persistence, index=False)"]

    MM --> CTX["MemoryContextBuilder (persistent_memory Prompt Injection)"]
    MM --> TOOLS["Memory Tools in ToolRegistry (save, recall, update, delete, consolidate)"]
    MM --> REST["Memory REST Router (/api/v1/memories CRUD, Search, GDPR Wipe)"]

    CTX --> ORCH["Orchestrator SystemMessage 1"]
    CTX --> WORKER["WorkerGraph System Prompt"]
    TOOLS --> ORCH
    TOOLS -->|"recall_memory + save_memory"| WORKER
```

---

## 3. Modules (`src/harness/memory/`)

| File | Key Symbols | Responsibility |
| :--- | :--- | :--- |
| [`schemas.py`](../../src/harness/memory/schemas.py) | `MemoryScope`, `MemoryCategory`, `MemoryRecord`, `MemoryWriteResult`, `MemorySearchHit`, `ConsolidationReport` | Pydantic data models for JSON storage in `BaseStore` |
| [`checkpointer.py`](../../src/harness/memory/checkpointer.py) | `create_postgres_pool`, `should_use_postgres`, `build_checkpointer` | Short-term checkpointer factory and Supavisor-safe pool config |
| [`store.py`](../../src/harness/memory/store.py) | `build_embeddings`, `build_store_index_config`, `build_store`, `MemoryPersistenceManager` | Long-term store factory, OpenAI embedding setup, and async lifecycle (`startup` / `shutdown`) |
| [`manager.py`](../../src/harness/memory/manager.py) | `MemoryManager` | Scoped CRUD, access control, Unicode noise filtering, exact + Jaccard + vector dedup, cap pruning, hybrid search, atomic consolidation, auto-extraction, GDPR erasure |
| [`context.py`](../../src/harness/memory/context.py) | `MemoryContextBuilder`, `inject_memory_into_system_prompt` | Token-budgeted `<persistent_memory>` retrieval and prompt formatting |
| [`__init__.py`](../../src/harness/memory/__init__.py) | Public package exports | Clean top-level API for the memory subsystem |

---

## 4. PostgreSQL & Supabase Pooler Configuration

`create_postgres_pool()` creates a shared `psycopg_pool.AsyncConnectionPool` used by both `AsyncPostgresSaver` and `AsyncPostgresStore`:

- `autocommit=True` — required for `await checkpointer.setup()` and `await store.setup()` DDL migrations.
- `prepare_threshold=None` — disables server-side prepared statements for Supabase Transaction Pooler (Supavisor port `6543`) compatibility.
- `row_factory=dict_row` — required by LangGraph's PostgreSQL saver and store drivers.
- `check=AsyncConnectionPool.check_connection`, `max_idle=300.0`, `max_lifetime=1800.0` — evicts dropped or idle database connections cleanly.

```python
from harness.core.settings import Settings
from harness.memory import MemoryContextBuilder, MemoryPersistenceManager

settings = Settings()  # Loads DATABASE_URL & OPENAI_API_KEY from .env

async with MemoryPersistenceManager(settings) as persistence:
    checkpointer = persistence.checkpointer
    store = persistence.store
    memory_manager = persistence.create_memory_manager()
    context_builder = MemoryContextBuilder(memory_manager)
```

---

## 5. Quality Controls in `MemoryManager`

### Noise Filtering, Semantic Deduplication & Cap Enforcement (`save`)
1. **Unicode-Aware Noise Guard:** Rejects empty strings, inputs shorter than 6 characters, and trivial filler (`"ok"`, `"thanks"`, `"got it"`, `"hello"`, etc.) while fully supporting Bengali and other non-Latin scripts (`action="rejected_noise"`).
2. **Exact, Key, Jaccard & Vector Deduplication:** Hashes normalized text via SHA-256 (`content_hash`), matches explicit keys, checks Jaccard token overlap, and runs semantic vector deduplication (`MEMORY_DEDUP_SIMILARITY_THRESHOLD=0.85`). Matches merge tags and higher importance in place.
3. **Automatic Scope Cap Enforcement:** Enforces `MEMORY_MAX_ITEMS_PER_SCOPE` (default `100`) on write by pruning lowest-priority overflow records automatically.

### Hybrid Semantic + Keyword Retrieval (`recall`)
- Queries `BaseStore.asearch(namespace, query=query, filter=...)` with store-level category filtering (`filter={"category": ...}`) for pinned preferences/instructions and `pgvector` cosine similarity using `openai:text-embedding-3-small`, applying a minimum similarity floor (`MEMORY_MIN_RECALL_SCORE=0.35`).
- Combines vector similarity with Unicode-aware keyword/tag overlap, substring match bonus, `importance` (`1..5`), and a gentle recency boost.
- **Zero Per-Turn Re-Embedding:** `recall(..., track_access=False)` is read-only by default (and `MemoryContextBuilder` always passes `track_access=False`). When `track_access=True` is enabled, access counters are written to a separate unindexed `("memory_access_stats", *namespace)` namespace with `index=False`.

### Atomic Consolidation (`consolidate`) & Optional Auto-Extraction
- **Atomic Write-Before-Delete:** Both deterministic and optional LLM-assisted consolidation validate/sanitize keys and write all replacement entries before deleting superseded records, rolling back newly written keys on write failure.
- **Optional Post-Turn Auto-Extraction (`AUTO_EXTRACT_MEMORIES=true`):** Opt-in hook extracting durable user preferences/instructions after orchestrator turns.

---

## 6. Context Injection (`MemoryContextBuilder`)

`MemoryContextBuilder.build_prompt_block(run_ctx, query=..., agent_name=...)` renders a `<persistent_memory>` Markdown block bounded by `MEMORY_MAX_CONTEXT_CHARS` (default `4000` chars):

1. **Pinned User Preferences & Permanent Instructions** (`scope="user"`, `category in {"preference", "instruction"}`) loaded via store-level `filter`.
2. **Relevant User Memory** (`scope="user"`) ranked against the active query.
3. **Agent Memory** (`scope="agent"`) scoped exclusively to `(user_id, agent_name)`.

---

## 7. Memory REST & GDPR API (`src/harness/agent_server/routers/memories.py`)

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/v1/memories` | List memories by `scope`, `agent_name`, and optional `category` for the authenticated user |
| `POST /api/v1/memories` | Create or deduplicate-merge a persistent memory |
| `POST /api/v1/memories/search` | Hybrid semantic + keyword search across `user` / `agent` scopes |
| `PUT /api/v1/memories/{memory_id}` | Update memory content, tags, or importance by `memory_id` or `key` |
| `DELETE /api/v1/memories/{memory_id}` | Delete a single memory by `memory_id` or `key` |
| `DELETE /api/v1/memories` | GDPR erasure (`delete_all_for_user()`) across user and registered agent scopes |
