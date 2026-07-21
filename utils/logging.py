"""Logging setup with Rich console support."""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import Console
    from rich.logging import RichHandler


def setup_logging(level: str = "INFO", use_rich: bool = True) -> logging.Logger:
    """Configure root logger with optional Rich handler."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    handlers: list[logging.Handler] = []

    if use_rich:
        try:
            from rich.logging import RichHandler

            handlers.append(
                RichHandler(
                    rich_tracebacks=True,
                    show_time=True,
                    show_path=False,
                    markup=True,
                )
            )
        except ImportError:
            use_rich = False

    if not handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        handlers.append(handler)

    logging.basicConfig(
        level=log_level,
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("phoenix-guard")


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger."""
    return logging.getLogger(f"phoenix-guard.{name}")


def get_console() -> Console:
    """Return a Rich console instance."""
    from rich.console import Console

    return Console()
