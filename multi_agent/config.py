"""Configuration management for MultiAgentChatSystem.

Priority (highest → lowest): env vars > .env file > config.yaml > field defaults.
All other modules import the module-level ``settings`` singleton — never
instantiate ``Settings`` directly so the lru_cache keeps a single object alive.

Call ``get_settings.cache_clear()`` in tests to force re-instantiation.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Tuple, Type

import yaml
from pydantic import Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from multi_agent.exceptions import MultiAgentError

_VALID_LOG_LEVELS: frozenset = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})

# config.yaml lives at the project root, one level above the multi_agent package.
_YAML_PATH: Path = Path(__file__).parent.parent / "config.yaml"


class ConfigurationError(MultiAgentError):
    """Settings are invalid or missing at startup."""


class YamlConfigSettingsSource(PydanticBaseSettingsSource):
    """Load defaults from ``config.yaml`` at the project root.

    The path is resolved relative to *this* file so it is always absolute and
    independent of the caller's working directory.  YAML is read once at
    construction and cached to avoid repeated disk I/O.
    """

    def __init__(self, settings_cls: Type[BaseSettings]) -> None:
        super().__init__(settings_cls)
        self._data: dict = self._load_yaml()

    def _load_yaml(self) -> dict:
        if not _YAML_PATH.exists():
            return {}
        with _YAML_PATH.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    def get_field_value(self, field: Any, field_name: str) -> Tuple[Any, str, bool]:
        """Return (value, field_name, value_is_complex) for pydantic-settings."""
        return self._data.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return {k: v for k, v in self._data.items() if v is not None}


class Settings(BaseSettings):
    """Runtime settings for MultiAgentChatSystem.

    Fields map 1-to-1 with keys in ``config.yaml`` and environment variable
    names (upper-cased automatically by Pydantic).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM / Ollama
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL of the local Ollama server.",
    )
    ollama_model: str = Field(
        default="mistral",
        description="Ollama model tag to use for routing, agent queries, and aggregation.",
    )
    llm_timeout: float = Field(
        default=120.0,
        description="Seconds before an Ollama API call times out.",
    )
    retry_attempts: int = Field(
        default=3,
        description="Number of Ollama API call retry attempts (tenacity).",
    )
    retry_backoff: float = Field(
        default=1.0,
        description="Multiplier for exponential backoff between retries.",
    )

    # Workspace
    workspace_dir: str = Field(
        default="./workspace",
        description="Base directory for per-product workspaces and session storage.",
    )

    # Agent ReAct loop
    max_agent_turns: int = Field(
        default=10,
        description="Maximum ReAct loop iterations before forced termination.",
    )

    # Session / conversation memory
    max_history_turns: int = Field(
        default=10,
        description="Maximum past conversation turns injected as context.",
    )
    session_persistence: bool = Field(
        default=True,
        description="Flush session history to disk for cross-restart continuity.",
    )

    # Logging
    log_level: str = Field(
        default="INFO",
        description="Python logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).",
    )

    # Routing
    routing_max_agents: int = Field(
        default=3,
        description="Maximum number of agents the orchestrator may route to in one call.",
    )

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        upper = v.upper()
        if upper not in _VALID_LOG_LEVELS:
            raise ValueError(
                f"log_level must be one of {sorted(_VALID_LOG_LEVELS)}, got {v!r}"
            )
        return upper

    @field_validator("retry_attempts", "max_agent_turns", "max_history_turns", "routing_max_agents")
    @classmethod
    def _validate_positive_int(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"Value must be >= 1, got {v}")
        return v

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached Settings singleton.

    Call ``get_settings.cache_clear()`` in tests to force re-instantiation.

    Raises:
        ConfigurationError: If any setting fails validation.
    """
    try:
        return Settings()
    except Exception as exc:
        raise ConfigurationError(f"Invalid configuration: {exc}") from exc


# Module-level singleton — all modules import this directly.
settings: Settings = get_settings()
