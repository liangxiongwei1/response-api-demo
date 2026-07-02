"""Runtime settings loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global runtime configuration.

    Values are loaded (in order of precedence) from:
    1. Environment variables
    2. `.env` file in project root
    3. Defaults defined below
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- Model access ----
    openai_api_key: str = Field(default="", description="API key for OpenAI or LiteLLM gateway.")
    openai_base_url: str | None = Field(
        default=None,
        description=(
            "Optional base URL. Leave empty for direct OpenAI; "
            "set to LiteLLM gateway URL otherwise."
        ),
    )
    openai_api_mode: Literal["responses", "chat_completions"] = Field(
        default="responses",
        description=(
            "API endpoint mode. Use 'chat_completions' when the gateway "
            "does not expose /v1/responses."
        ),
    )

    # ---- Custom HTTP headers ----
    # Comma-separated "Key: Value" pairs, appended to every request.
    # Useful for private gateways that require auth headers beyond Bearer token,
    # e.g. LiteLLM internal deployments requiring `AIGC-USER: <account>`.
    ragent_extra_headers: str = Field(
        default="",
        description="Extra HTTP headers as 'Key1: Value1, Key2: Value2'.",
    )

    # ---- Agent defaults ----
    ragent_model: str = Field(default="gpt-4o", description="Default model name.")

    # ---- Observability ----
    ragent_tracing: Literal["disabled", "openai", "logfire"] = Field(
        default="disabled",
        description=(
            "Tracing backend. 'disabled' turns off OpenAI Tracing (recommended for LiteLLM)."
        ),
    )

    # ---- Local storage ----
    ragent_home: Path = Field(
        default=Path.home() / ".ragent",
        description="Directory for sessions DB, notes and logs.",
    )

    # ---- Session compaction ----
    # When the on-disk session grows past `threshold` items, the pre-turn hook
    # summarises the older `threshold - keep_tail` items with the `compactor`
    # agent and rewrites the session as [<summary-note>, *tail_items]. Set
    # `enabled=False` to disable entirely (e.g. during CI or short scripts).
    ragent_compact_enabled: bool = Field(
        default=True,
        description="Enable automatic session compaction when items exceed the threshold.",
    )
    ragent_compact_threshold: int = Field(
        default=40,
        ge=4,
        description="Item count at or above which compaction is triggered.",
    )
    ragent_compact_keep_tail: int = Field(
        default=20,
        ge=2,
        description="Number of most-recent items to preserve verbatim after compaction.",
    )

    def sessions_db_path(self) -> Path:
        """Path to the SQLite file backing session persistence."""
        return self.ragent_home / "sessions.db"

    def notes_dir(self) -> Path:
        """Directory where save_note tool writes markdown files."""
        return self.ragent_home / "notes"

    def mcp_config_path(self) -> Path:
        """Path to the user's MCP server config (TOML). May not exist."""
        return self.ragent_home / "mcp.toml"

    def log_path(self) -> Path:
        """Structured log file path (JSON lines)."""
        return self.ragent_home / "ragent.log"

    def parse_extra_headers(self) -> dict[str, str]:
        """Parse `ragent_extra_headers` into a dict."""
        headers: dict[str, str] = {}
        if not self.ragent_extra_headers.strip():
            return headers
        for pair in self.ragent_extra_headers.split(","):
            if ":" not in pair:
                continue
            key, _, value = pair.partition(":")
            key, value = key.strip(), value.strip()
            if key and value:
                headers[key] = value
        return headers


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
