"""Centralized logging for MultiAgentChatSystem.

All modules call ``get_logger(__name__)`` to obtain a child logger under the
``multi_agent`` root.  The root logger is configured exactly once (idempotent).

Log files are written to ``<project_root>/logs/multi_agent.log`` regardless of
the caller's current working directory, using a rotating file handler capped at
10 MB with 5 backups.
"""
from __future__ import annotations

import logging
import logging.handlers
import sys
import threading
from pathlib import Path

# Log directory sits two levels above multi_agent/__: project_root/logs/
_LOG_DIR: Path = Path(__file__).parent.parent / "logs"
_LOG_FILE: Path = _LOG_DIR / "multi_agent.log"
_FMT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FMT: str = "%Y-%m-%d %H:%M:%S"
_ROOT_LOGGER_NAME: str = "multi_agent"

# File rotation limits.
_MAX_LOG_BYTES: int = 10 * 1024 * 1024  # 10 MB
_LOG_BACKUP_COUNT: int = 5

# Idempotency guard — set to True after first configuration.
_configured: bool = False
_configure_lock: threading.Lock = threading.Lock()


def _configure_root_logger(level: str = "INFO") -> None:
    """Configure the ``multi_agent`` root logger exactly once.

    Subsequent calls are no-ops so that importing multiple modules does not add
    duplicate handlers.  Double-checked locking ensures the guard is safe under
    concurrent imports from multiple threads.

    Args:
        level: Python logging level string (e.g. ``"DEBUG"``, ``"INFO"``).
    """
    global _configured  # noqa: PLW0603
    if _configured:
        return

    with _configure_lock:
        if _configured:
            return

        _LOG_DIR.mkdir(parents=True, exist_ok=True)

        formatter = logging.Formatter(fmt=_FMT, datefmt=_DATE_FMT)

        # Rotating file handler.
        file_handler = logging.handlers.RotatingFileHandler(
            filename=_LOG_FILE,
            maxBytes=_MAX_LOG_BYTES,
            backupCount=_LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)

        # Stream handler — stdout so it plays well with Rich / Typer output.
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)

        root = logging.getLogger(_ROOT_LOGGER_NAME)
        root.setLevel(getattr(logging, level.upper(), logging.INFO))
        root.addHandler(file_handler)
        root.addHandler(stream_handler)
        # Prevent log records from bubbling up to the Python root logger.
        root.propagate = False

        _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the ``multi_agent`` namespace.

    Configures the root logger on first call using the level from
    ``multi_agent.config.settings``.

    Args:
        name: Typically ``__name__`` from the calling module.
              If it already starts with ``multi_agent.``, it is used as-is;
              otherwise it is nested under ``multi_agent``.

    Returns:
        A ``logging.Logger`` instance ready for use.
    """
    # Lazy import avoids a circular dependency at module load time.
    from multi_agent.config import settings  # noqa: PLC0415

    _configure_root_logger(settings.log_level)

    if name == _ROOT_LOGGER_NAME or name.startswith(f"{_ROOT_LOGGER_NAME}."):
        logger_name = name
    else:
        leaf = name.rsplit(".", 1)[-1]
        logger_name = f"{_ROOT_LOGGER_NAME}.{leaf}"

    return logging.getLogger(logger_name)
