"""Unit tests for deployment Settings and caller-controlled RunContext config."""

from __future__ import annotations

import subprocess
import sys
import unittest

from pydantic import ValidationError

from harness.core.config import (
    ALLOWED_CONFIGURABLE_KEYS,
    MAX_ID_LENGTH,
    RunContext,
    _LANGGRAPH_INTERNAL_PREFIXES,
    extract_run_context,
    validate_safe_identifier,
)
from harness.core.settings import (
    BackendMismatchError,
    ConfigurationError,
    Settings,
    _validate_postgres_uri,
)


class TestSettingsAndConfig(unittest.TestCase):
    def test_no_circular_imports(self) -> None:
        for stmt in (
            "import harness.core.settings, harness.core.config",
            "import harness.core.config, harness.core.settings",
            "import harness.memory, harness.tools, harness.subagents, harness.core.spawner",
            "import harness.tools, harness.memory, harness.subagents, harness.core.spawner",
        ):
            subprocess.run([sys.executable, "-c", stmt], check=True)

    def test_exceptions_hierarchy(self) -> None:
        self.assertTrue(issubclass(ConfigurationError, ValueError))
        self.assertTrue(issubclass(BackendMismatchError, RuntimeError))

    def test_settings_frozen_and_defaults(self) -> None:
        settings = Settings(_env_file=None)
        self.assertIs(settings.model_config.get("frozen"), True)
        self.assertEqual(settings.model_config.get("env_file"), ".env")
        self.assertEqual(settings.vfs_backend, "memory")
        self.assertFalse(hasattr(settings, "vfs_root_dir"))
        self.assertEqual(settings.memory_embedding_model, "openai:text-embedding-3-small")
        self.assertEqual(settings.memory_embedding_dims, 1536)

        with self.assertRaises(ValidationError):
            settings.vfs_backend = "memory"  # type: ignore[misc]

        with self.assertRaises(ValidationError):
            Settings(_env_file=None, vfs_backend="disk")  # type: ignore[arg-type]

    def test_postgres_uri_validation_and_require(self) -> None:
        valid = "postgresql://user:pass@localhost:5432/db"
        self.assertEqual(_validate_postgres_uri(valid), valid)

        for bad_uri in (
            "",
            "mysql://localhost/db",
            "postgresql://user:pa@ss@localhost/db",
            "postgresql:///db",
        ):
            with self.assertRaises(ConfigurationError):
                _validate_postgres_uri(bad_uri)

        s_empty = Settings(_env_file=None)
        with self.assertRaises(ConfigurationError):
            s_empty.require_db_uri()

        s_db = Settings(_env_file=None, supabase_db_uri=valid)
        self.assertEqual(s_db.require_db_uri(), valid)

    def test_context_truncation_and_removed_offload_settings(self) -> None:
        settings = Settings(_env_file=None)
        self.assertFalse(hasattr(settings, "offload_threshold_chars"))
        self.assertFalse(hasattr(settings, "offload_preview_chars"))
        self.assertEqual(settings.max_tool_output_chars, 60000)
        with self.assertRaises(ValidationError):
            Settings(_env_file=None, max_tool_output_chars=10)

    def test_safe_identifier_and_extract_run_context(self) -> None:
        self.assertEqual(ALLOWED_CONFIGURABLE_KEYS, frozenset({"thread_id", "user_id"}))
        self.assertEqual(MAX_ID_LENGTH, 64)
        self.assertEqual(_LANGGRAPH_INTERNAL_PREFIXES, ("__pregel", "checkpoint_", "langgraph_"))
        self.assertEqual(validate_safe_identifier("abc_123-xyz", "thread_id"), "abc_123-xyz")

        for bad_id in (None, 123, "", "a" * 65, "../etc", "a/b", "a\\b", "a\x00b", "-bad", "bad$id"):
            with self.assertRaises(ConfigurationError):
                validate_safe_identifier(bad_id, "thread_id")

        run_ctx = extract_run_context(
            {
                "configurable": {
                    "thread_id": "t_1",
                    "user_id": "u_1",
                    "vfs_backend": "memory",
                    "__pregel_ns": "internal",
                    "checkpoint_id": "cp_1",
                    "langgraph_node": "n_1",
                    "extra_bad": "ignored",
                }
            }
        )
        self.assertIsInstance(run_ctx, RunContext)
        self.assertEqual(run_ctx.thread_id, "t_1")
        self.assertEqual(run_ctx.user_id, "u_1")
        self.assertEqual(run_ctx.ignored_keys, ("extra_bad", "vfs_backend"))
        self.assertEqual(run_ctx.user_memory_namespace, ("memory", "user", "u_1"))
        self.assertEqual(run_ctx.agent_memory_namespace("researcher"), ("memory", "agent", "u_1", "researcher"))


if __name__ == "__main__":
    unittest.main()
