# MCP 2.0 Integration

The **Custom AI Harness** includes a distributed **Model Context Protocol (MCP 2.0)** integration built on `langchain[mcp]` (`fastmcp`, `mcp`, `httpx2`), backed by a PostgreSQL + Redis Pub/Sub control plane (`MCPConfigStore` + `harness:mcp:sync`) and managed via the FastAPI `/api/v1/mcp` router.

---

## 1. Distributed Control Plane Overview

```mermaid
flowchart LR
    ADMIN["Admin Client (HARNESS_ADMIN_API_KEYS)"] -->|"/api/v1/mcp/*"| API["FastAPI API Server (routers/mcp.py)"]
    API -->|"persist servers & policies"| PG["PostgreSQL (mcp_servers, mcp_agent_policies, mcp_worker_health)"]
    API -->|"publish harness:mcp:sync"| REDIS["Redis Pub/Sub"]
    REDIS -->|"hot-reload sync"| W1["QueueWorker A (MCPManager)"]
    REDIS -->|"hot-reload sync"| W2["QueueWorker B (MCPManager)"]
    W1 -->|"upsert health"| PG
    W2 -->|"upsert health"| PG
    W1 -->|"tool calls + resources"| SRV["External MCP 2.0 Servers (streamable_http / sse / stdio)"]
    W2 -->|"tool calls + resources"| SRV
```

Each external or in-memory MCP server runs on its own isolated `MCPServerConnection` managed by `MCPManager`, providing independent protocol negotiation (`modern` stateless `server/discover` vs `legacy` handshake), independent authentication, isolated failure domains, and shared `httpx2` connection pooling.

### Core Modules (`src/harness/mcp/`)

| Module | Responsibility |
| :--- | :--- |
| [`config.py`](../../src/harness/mcp/config.py) | Frozen Pydantic v2 schemas (`MCPServerConfig`, `MCPAuthConfig`, `MCPRetryConfig`, `MCPToolFilterConfig`) and `load_mcp_servers_from_json()`. |
| [`auth.py`](../../src/harness/mcp/auth.py) | Secret-redacted `AuthResolver` (`none`, `bearer`, `api_key`, `headers` with `${ENV_VAR}` allowlist, `oauth2`, `oauth2_client_credentials`, `per_user` `CredentialProvider`), SSRF validator (`validate_mcp_url_ssrf`), env-prefix allowlist (`validate_env_template_allowlist`), and optional Fernet-encrypted `BaseStoreTokenStorage`. |
| [`transports.py`](../../src/harness/mcp/transports.py) | Explicit transport builders (`streamable_http`, `stdio`, `sse`, `in_memory`) and `SharedHTTPPool` (`httpx2.AsyncHTTPTransport`). |
| [`results.py`](../../src/harness/mcp/results.py) | Multimodal MCP 2.0 result converter (`TextContent`, `ImageContent`, `AudioContent`, `ResourceLink`, `EmbeddedResource`, `structuredContent` JSON rendering + `ToolMessage.artifact`) with inline size and text-only downgrade guards. |
| [`access.py`](../../src/harness/mcp/access.py) | Per-agent RBAC (`MCPAccessPolicy`, `MCPAccessController`) with deny-wins precedence, glob filters, `read_only_only`, and `allow_destructive`. |
| [`hitl.py`](../../src/harness/mcp/hitl.py) | Human-in-the-Loop `HITLGate` (`never` / `destructive` / `non_readonly` / `always`), LangGraph `interrupt()` + `Command(resume=...)`, `HarnessState.approved_calls` tracking (`"once"` marked `consumed=True` after execution), and custom async `ApprovalHandler`. |
| [`filtering.py`](../../src/harness/mcp/filtering.py) | Discovery-time `apply_static_tool_filter()` and runtime query-aware `ToolSelector` (BM25 lexical + optional embedding reranking). |
| [`health.py`](../../src/harness/mcp/health.py) | Per-server `CircuitBreaker` (`closed` / `open` / `half_open`), `ServerHealthSnapshot`, and periodic background `HealthMonitor`. |
| [`connection.py`](../../src/harness/mcp/connection.py) | Single-server lifecycle, `is_connected()` liveness check & auto-reconnect, explicit `client.close()` subprocess cleanup, `notifications/tools/list_changed` handling, MCP Resources (`list_resources`/`read_resource`), SEP-2322 elicitation interrupts, concurrency semaphores, and idempotent-only retries. |
| [`manager.py`](../../src/harness/mcp/manager.py) | Multi-server `MCPManager` (`async with` and FastAPI lifespan), zero-downtime `reload_server()`, cross-server tool-name collision disambiguation, atomic `ToolRegistry` sync, and MCP Resource helpers. |
| [`store.py`](../../src/harness/mcp/store.py) | Durable `MCPConfigStore` (`PostgresMCPConfigStore` + `InMemoryMCPConfigStore`) persisting `mcp_servers`, `mcp_agent_policies`, and per-worker `mcp_worker_health` (`migrations/003_mcp_and_server_upgrades.sql`). |

---

## 2. Unified Native + MCP Tool Experience

- Both native Harness tools (`ls`, `glob`, `grep`, `read_file`, `write_todos`, `save_memory`, `web_search`, `task`, etc.) and dynamically discovered MCP tools live as `ToolBinding` entries in [`src/harness/tools/registry.py`](../../src/harness/tools/registry.py).
- Native tools are protected against shadowing: an MCP tool can never overwrite a `source="native"` binding, and colliding names across different MCP servers are automatically disambiguated.
- `ToolRegistry.get_tools_for_agent(agent_name, mcp_manager=mcp, query=...)` returns a single `list[BaseTool]` combining native tools with ACL-authorized, query-selected MCP tools (capped by `MCP_MAX_TOOLS_PER_TURN=24`).
- `ToolOutcome.to_tool_message()` preserves multimodal content blocks (`image`, `file`, `audio`, `text`), `artifact` (`structured_content`), and `status="error"` across both Orchestrator and Workers.
- Orchestrator-only inspection tools (`list_mcp_servers`, `check_mcp_health`, `refresh_mcp_tools`) live in [`src/harness/tools/mcp.py`](../../src/harness/tools/mcp.py) and are blocked for workers via `FORBIDDEN_WORKER_TOOLS`.

---

## 3. Security & Governance Defaults

- **HITL Approval (`MCP_HITL_DEFAULT_MODE="destructive"`):** Tools annotated `destructive_hint=True` (or matching `require_approval_tools` / custom argument predicates) pause via pre-flight LangGraph `interrupt({"type": "mcp_tool_approval", ...})`. Single-use (`"once"`) approvals are marked `consumed=True` on execution.
- **HTTP Registration & Network Hardening:**
  - `MCP_ALLOW_HTTP_STDIO=false`: Blocks registering `stdio` command servers over HTTP by default.
  - `MCP_ALLOW_PRIVATE_URLS=false`: Blocks loopback, private RFC1918, link-local, and cloud metadata SSRF targets.
  - `MCP_ALLOWED_ENV_PREFIXES="MCP_"`: Restricts `${ENV_VAR}` header interpolation to allowlisted environment variable prefixes.
  - `MCP_TOKEN_ENCRYPTION_KEY`: Optional Fernet encryption for OAuth2 tokens stored in `BaseStoreTokenStorage`.
  - `MCP_HEADLESS=true`: Disables interactive browser redirects in container deployments.
- **Admin RBAC on `/api/v1/mcp`:** Requires admin API key (`HARNESS_ADMIN_API_KEYS`) whenever auth is enabled.
- **Sub-Agent Default (Opt-In):** Sub-agents (`general-purpose`, `researcher`) have no MCP access by default. Grant access explicitly via `SubAgentSpec.mcp_servers`, `SubAgentSpec.mcp_policy`, or `MCPManager.set_agent_policy()`. Destructive MCP tools stay blocked unless `allow_destructive=True`.
- **Subprocess Isolation:** `stdio` servers receive a restricted allowlist of host environment variables plus explicitly configured `env` entries.

---

## 4. MCP Administration REST Endpoints (`src/harness/agent_server/routers/mcp.py`)

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/v1/mcp/servers`, `POST /api/v1/mcp/servers` | List registered servers or add & connect a server (persists to `MCPConfigStore` + broadcasts `harness:mcp:sync`) |
| `GET /api/v1/mcp/servers/{name}`, `DELETE /api/v1/mcp/servers/{name}` | Inspect server status/tools or remove a server cluster-wide |
| `POST /api/v1/mcp/servers/{name}/reload`, `/enable`, `/disable`, `/refresh` | Zero-downtime reload, toggle availability, or force tool re-discovery |
| `POST /api/v1/mcp/tools/refresh`, `GET /api/v1/mcp/tools` | Refresh tool discovery across all servers or list discovered MCP tools |
| `GET /api/v1/mcp/health?live=true\|false`, `GET /api/v1/mcp/servers/{name}/health` | Aggregate health (including per-worker health snapshots from `mcp_worker_health`) |
| `GET /api/v1/mcp/servers/{name}/resources`, `POST /api/v1/mcp/servers/{name}/resources/read` | List and read MCP 2.0 Resources exposed by a connected server |
| `PUT /api/v1/mcp/policies/{agent_name}`, `DELETE /api/v1/mcp/policies/{agent_name}` | Configure or clear per-agent `MCPAccessPolicy` cluster-wide |
