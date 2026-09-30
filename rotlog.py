"""Shared log for the rotator and the failover proxy.

One file (rotator.log), every line tagged with its source: `[rotator]` or `[proxy]`.
Rotates at 10 MB with 4 backups (50 MB max). Writes are serialized across
processes with flock, so the proxy service, the timer, hooks and the wrapper
can log at the same time without breaking rotation.
"""
from __future__ import annotations

import fcntl
import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG = Path(os.path.expanduser(os.environ.get("QWEN_ROT_LOG", str(Path(__file__).resolve().parent / "rotator.log"))))
LOG_MAX_BYTES = int(os.environ.get("QWEN_ROT_LOG_MAX_BYTES", str(10 * 1024 * 1024)))
LOG_BACKUPS = int(os.environ.get("QWEN_ROT_LOG_BACKUPS", "4"))
SOURCES = ("rotator", "proxy")


class LockedRotatingFileHandler(RotatingFileHandler):
    def emit(self, record):
        lock_path = self.baseFilename + ".lock"
        with open(lock_path, "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                # another process may have rotated the file under us
                if self.stream is not None:
                    try:
                        if os.fstat(self.stream.fileno()).st_ino != os.stat(self.baseFilename).st_ino:
                            self.stream.close()
                            self.stream = None
                    except FileNotFoundError:
                        self.stream.close()
                        self.stream = None
                super().emit(record)
                if self.stream is not None:
                    self.stream.flush()
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)


_logger: logging.Logger | None = None
_key: tuple | None = None


def _get() -> logging.Logger:
    global _logger, _key
    key = (str(LOG), LOG_MAX_BYTES, LOG_BACKUPS)
    if _logger is None or _key != key:
        lg = logging.getLogger("qwen-rot")
        for h in list(lg.handlers):
            lg.removeHandler(h)
            h.close()
        Path(LOG).parent.mkdir(parents=True, exist_ok=True)
        h = LockedRotatingFileHandler(LOG, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        lg.addHandler(h)
        lg.setLevel(logging.INFO)
        lg.propagate = False
        _logger, _key = lg, key
    return _logger


def log(source: str, msg: str, echo: bool = False) -> None:
    line = f"[{source}] {msg}"
    if echo:
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}", file=sys.stderr, flush=True)
    try:
        _get().info(line)
    except OSError:
        pass


def files() -> list[Path]:
    """Log files oldest first: rotator.log.N ... rotator.log.1, rotator.log."""
    out = [Path(f"{LOG}.{i}") for i in range(LOG_BACKUPS, 0, -1)]
    out.append(Path(LOG))
    return [p for p in out if p.is_file()]


def read(source: str | None = None, n: int | None = None) -> list[str]:
    tag = f"[{source}] " if source else None
    lines: list[str] = []
    for p in files():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if tag is None or tag in line:
                lines.append(line)
    return lines[-n:] if n else lines
