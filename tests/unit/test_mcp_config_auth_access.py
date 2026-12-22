"""Unit tests for MCP 2.0 configuration, authentication, secret redaction, ACL, and filtering."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from langgraph.store.memory import InMemoryStore
from mcp.types import Tool, ToolAnnotations
from pydantic import SecretStr, ValidationError

from harness.core.config import RunContext
from harness.core.settings import ConfigurationError
from harness.mcp.access import (
    ORCHESTRATOR_DEFAULT_MCP_POLICY,
    WORKER_DENY_ALL_MCP_POLICY,
    MCPAccessController,
    MCPAccessPolicy,
    make_read_only_mcp_policy,
)
from harness.mcp.auth import (
    AuthResolver,
    BaseStoreTokenStorage,
    MCPAuthError,
    ResolvedAuth,
    interpolate_env_template,
)
from harness.mcp.config import (
    MCPAuthConfig,
    MCPServerConfig,
    MCPToolFilterConfig,
    load_mcp_servers_from_json,
)
from harness.mcp.filtering import ToolCandidate, ToolSelector, apply_static_tool_filter


class TestMCPConfigAuthAccessAndFiltering(unittest.IsolatedAsyncioTestCase):
    def test_server_config_validation_and_json_loader(self) -> None:
        with self.assertRaises((ConfigurationError, ValidationError)):
            MCPServerConfig(name="bad_http", transport="streamable_http", url="ftp://example.com/mcp")

        with self.assertRaises((ConfigurationError, ValidationError)):
            MCPServerConfig(name="bad_stdio", transport="stdio", command="")

        with self.assertRaises((ConfigurationError, ValidationError)):
            MCPServerConfig(name="bad_mem", transport="in_memory")

        with self.assertRaises((ConfigurationError, ValidationError)):
            MCPAuthConfig(type="bearer")

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "mcp_servers.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "docs": {
                                "url": "https://docs.langchain.com/mcp",
                                "tags": ["docs", "knowledge"],
                            },
                            "local_cli": {
                                "command": "python",
                                "args": ["-m", "demo_server"],
                                "auth": {"type": "none"},
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_mcp_servers_from_json(cfg_file)
            self.assertEqual([c.name for c in loaded], ["docs", "local_cli"])
            self.assertEqual(loaded[0].transport, "streamable_http")
            self.assertEqual(loaded[1].transport, "stdio")

    async def test_auth_resolution_secret_redaction_and_token_store(self) -> None:
        env = {
            "API_KEY_SECRET": "super-secret-api-key-999",
            "BEARER_SECRET": "super-secret-bearer-888",
            "CUSTOM_HDR": "hdr-secret-777",
        }
        store = InMemoryStore()
        resolver = AuthResolver(token_store=store, env=env)

        bearer_cfg = MCPServerConfig(
            name="crm",
            transport="streamable_http",
            url="https://crm.example.com/mcp",
            headers={"X-Tenant": "${CUSTOM_HDR}"},
            auth=MCPAuthConfig(type="bearer", token_env="BEARER_SECRET"),
        )
        redacted = bearer_cfg.redacted_dict()
        self.assertNotIn("super-secret-bearer-888", json.dumps(redacted))

        resolved_bearer = await resolver.resolve(bearer_cfg)
        self.assertEqual(resolved_bearer.headers["X-Tenant"], "hdr-secret-777")
        self.assertIsNotNone(resolved_bearer.httpx_auth)
        self.assertNotIn("super-secret-bearer-888", repr(resolved_bearer))
        self.assertNotIn("hdr-secret-777", repr(resolved_bearer))

        api_key_cfg = MCPServerConfig(
            name="analytics",
            transport="streamable_http",
            url="https://analytics.example.com/mcp",
            auth=MCPAuthConfig(
                type="api_key",
                token=SecretStr("inline-secret-123"),
                header_name="X-Analytics-Key",
            ),
        )
        self.assertNotIn("inline-secret-123", json.dumps(api_key_cfg.redacted_dict()))
        resolved_key = await resolver.resolve(api_key_cfg)
        self.assertEqual(resolved_key.headers["X-Analytics-Key"], "inline-secret-123")
        self.assertNotIn("inline-secret-123", repr(resolved_key))

        # Per-user credential resolution
        per_user_cfg = MCPServerConfig(
            name="tenant_srv",
            transport="streamable_http",
            url="https://tenant.example.com/mcp",
            auth=MCPAuthConfig(type="per_user"),
        )
        with self.assertRaises(MCPAuthError):
            await resolver.resolve(per_user_cfg)

        async def provider(server_name: str, run_ctx: RunContext) -> ResolvedAuth:
            return ResolvedAuth(
                headers={"X-User-Token": f"tok-{server_name}-{run_ctx.user_id}"},
                cache_key_scope=f"user:{run_ctx.user_id}",
            )

        resolver.set_credential_provider(provider)
        ctx = RunContext(thread_id="t1", user_id="alice")
        resolved_user = await resolver.resolve(per_user_cfg, run_ctx=ctx)
        self.assertEqual(resolved_user.headers["X-User-Token"], "tok-tenant_srv-alice")
        self.assertEqual(resolved_user.cache_key_scope, "user:alice")

        # BaseStoreTokenStorage persistence and TTL
        tok_store = BaseStoreTokenStorage(store)
        await tok_store.put("oauth_k1", {"access_token": "abc"}, collection="crm", ttl=60)
        fetched = await tok_store.get("oauth_k1", collection="crm")
        self.assertEqual(fetched, {"access_token": "abc"})
        val, remaining = await tok_store.ttl("oauth_k1", collection="crm")
        self.assertEqual(val, {"access_token": "abc"})
        self.assertIsNotNone(remaining)
        self.assertTrue(await tok_store.delete("oauth_k1", collection="crm"))
        self.assertIsNone(await tok_store.get("oauth_k1", collection="crm"))

        with self.assertRaises(MCPAuthError):
            interpolate_env_template("${MISSING_VAR_XYZ}", env={})

    def test_per_agent_access_control(self) -> None:
        controller = MCPAccessController(
            orchestrator_policy=ORCHESTRATOR_DEFAULT_MCP_POLICY,
            default_worker_policy=WORKER_DENY_ALL_MCP_POLICY,
        )

        # Orchestrator can access destructive & non-destructive tools across servers
        ok, _ = controller.check_access(
            agent_name="orchestrator",
            server_name="github",
            registered_tool_name="github_delete_repo",
            upstream_tool_name="delete_repo",
            annotations={"destructive_hint": True},
        )
        self.assertTrue(ok)

        # Default worker is denied (opt-in)
        ok_worker, _ = controller.check_access(
            agent_name="researcher",
            server_name="github",
            registered_tool_name="github_get_issue",
            upstream_tool_name="get_issue",
            annotations={"read_only_hint": True},
        )
        self.assertFalse(ok_worker)

        # Grant researcher read-only access to docs & github (except *secret*)
        ro_policy = make_read_only_mcp_policy(
            ("docs", "github"),
            denied_tools=("*secret*",),
        )
        controller.set_policy("researcher", ro_policy)

        ok_ro, _ = controller.check_access(
            agent_name="researcher",
            server_name="github",
            registered_tool_name="github_get_issue",
            upstream_tool_name="get_issue",
            annotations={"read_only_hint": True},
        )
        self.assertTrue(ok_ro)

        # Non-read-only tool blocked under read_only_only
        ok_mut, _ = controller.check_access(
            agent_name="researcher",
            server_name="github",
            registered_tool_name="github_create_issue",
            upstream_tool_name="create_issue",
            annotations={"read_only_hint": False},
        )
        self.assertFalse(ok_mut)

        # Denied glob beats allow
        with self.assertRaises(PermissionError):
            controller.assert_access(
                agent_name="researcher",
                server_name="github",
                registered_tool_name="github_get_secret",
                upstream_tool_name="get_secret",
                annotations={"read_only_hint": True},
            )

        # Custom policy with deny_servers overriding wildcard allow
        denied_srv_policy = MCPAccessPolicy(
            allowed_servers="*",
            denied_servers=("billing",),
            allow_destructive=False,
        )
        allowed, _ = denied_srv_policy.allows(
            server_name="billing",
            registered_tool_name="billing_list",
            annotations={"read_only_hint": True},
        )
        self.assertFalse(allowed)

    def test_static_tool_filter_and_query_selector(self) -> None:
        tools = [
            Tool(
                name="search_docs",
                description="Search documentation pages",
                inputSchema={"type": "object", "properties": {}},
                annotations=ToolAnnotations(readOnlyHint=True),
            ),
            Tool(
                name="delete_index",
                description="Delete search index permanently",
                inputSchema={"type": "object", "properties": {}},
                annotations=ToolAnnotations(destructiveHint=True),
            ),
            Tool(
                name="debug_internal",
                description="Internal debug helper",
                inputSchema={"type": "object", "properties": {}},
                annotations=ToolAnnotations(readOnlyHint=True),
            ),
        ]
        filtered = apply_static_tool_filter(
            tools,
            MCPToolFilterConfig(
                exclude_tools=("debug_*",),
                exclude_destructive=True,
            ),
        )
        self.assertEqual([t.name for t in filtered], ["search_docs"])

        candidates = [
            ToolCandidate(name="github_list_issues", description="List repository issues and bugs", server_name="github"),
            ToolCandidate(name="stripe_create_invoice", description="Create billing invoice for customer", server_name="stripe"),
            ToolCandidate(name="docs_search", description="Search API reference documentation", server_name="docs"),
            ToolCandidate(name="slack_post_message", description="Send a message to a Slack channel", server_name="slack"),
        ]
        selector = ToolSelector(max_tools=2)
        picked = selector.select(candidates, query="find open github bugs and issues")
        self.assertEqual(len(picked), 2)
        self.assertEqual(picked[0], "github_list_issues")

        picked_pinned = selector.select(
            candidates,
            query="billing invoice",
            limit=2,
            pinned_names=("docs_search",),
        )
        self.assertIn("docs_search", picked_pinned)
        self.assertIn("stripe_create_invoice", picked_pinned)


if __name__ == "__main__":
    unittest.main()
