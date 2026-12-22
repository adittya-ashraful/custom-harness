"""SQL sub-agent runtime settings loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[4]

_ASYNC_DRIVER_PREFIX = "postgresql+asyncpg://"
_PLAIN_PREFIXES = ("postgresql://", "postgres://")


class SQLAgentSettings(BaseSettings):
    """Typed runtime configuration for the read-only SQL sub-agent.

    Loads the dedicated read-only target database URL from `DB_URL` (or `SQL_AGENT_DB_URL`)
    in `.env` so the SQL sub-agent stays strictly isolated from the Harness's own
    `DATABASE_URL` / `SUPABASE_DB_URI` persistence database.
    """

    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        frozen=True,
        extra="ignore",
        populate_by_name=True,
    )

    # Read-only target database for sql_agent (DB_URL in .env)
    db_url: SecretStr = Field(
        validation_alias=AliasChoices("DB_URL", "SQL_AGENT_DB_URL"),
        description="URL of the READ-ONLY role (DB_URL in .env), e.g. postgresql://sql_agent_ro:...@host/db",
    )
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=5, ge=0)
    db_pool_recycle_s: int = Field(default=1800, ge=30)

    # LLM (falls back to Harness WORKER_MODEL / OPENAI_API_KEY / DEEPSEEK_API_KEY when unset)
    llm_provider: str | None = Field(default=None, description="init_chat_model provider key")
    llm_model: str | None = Field(default=None)
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None
    llm_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    llm_timeout_s: float = Field(default=60.0, gt=0)

    # Fallback Harness provider keys & model
    worker_model: str = Field(default="openai:gpt-4.1-mini", validation_alias="WORKER_MODEL")
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    deepseek_api_key: SecretStr | None = Field(default=None, validation_alias="DEEPSEEK_API_KEY")

    # Agent limits & schema scope
    max_attempts: int = Field(default=3, ge=1, le=10)
    row_limit: int = Field(default=50, ge=1, le=10_000)
    statement_timeout_ms: int = Field(default=5000, ge=100, le=600_000)
    db_schemas: str = Field(
        default="public",
        validation_alias="SQL_AGENT_SCHEMAS",
        description="Comma-separated PostgreSQL schemas to introspect (default: 'public').",
    )

    def __init__(self, **values: Any) -> None:
        # Support explicit Python kwarg `database_url=...` while NEVER reading env `DATABASE_URL`.
        if (
            "database_url" in values
            and "db_url" not in values
            and "DB_URL" not in values
            and "SQL_AGENT_DB_URL" not in values
        ):
            values["db_url"] = values.pop("database_url")
        super().__init__(**values)

    @field_validator("db_url")
    @classmethod
    def _validate_db_url(cls, value: SecretStr) -> SecretStr:
        to_async_url(value.get_secret_value())
        return value

    @property
    def database_url(self) -> SecretStr:
        """Backwards-compatible alias returning `db_url`."""
        return self.db_url

    @property
    def async_database_url(self) -> str:
        """Return the read-only SQL sub-agent database URL using the asyncpg driver."""
        return to_async_url(self.db_url.get_secret_value())

    @property
    def resolved_provider_and_model(self) -> tuple[str, str]:
        """Resolve `(provider, model)` using explicit SQL overrides or Harness `WORKER_MODEL`."""
        if self.llm_model:
            if ":" in self.llm_model and not self.llm_provider:
                prov, mod = self.llm_model.split(":", 1)
                return prov.strip(), mod.strip()
            return (self.llm_provider or "openai"), self.llm_model.strip()
        if ":" in self.worker_model:
            prov, mod = self.worker_model.split(":", 1)
            return (self.llm_provider or prov.strip()), mod.strip()
        return (self.llm_provider or "openai"), self.worker_model.strip()

    @property
    def resolved_api_key(self) -> str | None:
        """Resolve LLM API key from explicit `LLM_API_KEY` or provider env keys."""
        if self.llm_api_key is not None:
            return self.llm_api_key.get_secret_value()
        provider, _ = self.resolved_provider_and_model
        if provider == "openai" and self.openai_api_key is not None:
            return self.openai_api_key.get_secret_value()
        if provider == "deepseek" and self.deepseek_api_key is not None:
            return self.deepseek_api_key.get_secret_value()
        return None

    @property
    def schema_list(self) -> tuple[str, ...]:
        """Return validated list of PostgreSQL schemas to introspect."""
        parsed = tuple(s.strip() for s in self.db_schemas.split(",") if s.strip())
        return parsed or ("public",)


# Backwards-compatible alias inside sql_agent package
Settings = SQLAgentSettings


def to_async_url(url: str) -> str:
    """Rewrite `postgresql://` / `postgres://` URLs to `postgresql+asyncpg://`."""
    raw = url.strip()
    if not raw:
        raise ValueError("DB_URL cannot be empty.")
    if raw.startswith(_ASYNC_DRIVER_PREFIX):
        rewritten = raw
    else:
        rewritten = ""
        for prefix in _PLAIN_PREFIXES:
            if raw.startswith(prefix):
                rewritten = _ASYNC_DRIVER_PREFIX + raw[len(prefix) :]
                break
        if not rewritten:
            raise ValueError("DB_URL must be a PostgreSQL URL (postgresql://...)")

    parts = urlsplit(rewritten)
    if parts.netloc.count("@") > 1:
        raise ValueError(
            "DB_URL contains multiple '@' characters in netloc. "
            "URL-encode any '@' in the database password as '%40'."
        )
    if not parts.hostname:
        raise ValueError("DB_URL is missing a valid hostname.")
    return rewritten


@lru_cache(maxsize=1)
def get_sql_settings() -> SQLAgentSettings:
    """Return the process-wide cached SQL sub-agent settings instance."""
    return SQLAgentSettings()


get_settings = get_sql_settings
