"""Logging utilities using structlog + rich."""
from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logging(level: str = "INFO", log_dir: str = "logs", json_format: bool = False) -> None:
    """Configure application-wide logging."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    numeric = getattr(logging, level.upper(), logging.INFO)

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    log_file = Path(log_dir) / "paintinsp.log"
    fh = logging.FileHandler(str(log_file), encoding="utf-8")
    handlers.append(fh)

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    logging.basicConfig(level=numeric, format=fmt, handlers=handlers, force=True)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger."""
    return logging.getLogger(name)


class TimingContext:
    """Context manager that measures elapsed milliseconds."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.elapsed_ms: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "TimingContext":
        import time
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        import time
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000
