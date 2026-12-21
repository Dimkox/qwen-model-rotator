#!/usr/bin/env python3
"""Synchronize free, tool-capable OpenRouter models."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = "https://openrouter.ai/api/v1/models"
MIN_FREE_MODELS = 3


def fetch_models(url: str = URL, opener=None) -> list[str]:
    opener = opener or urllib.request.urlopen
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with opener(request, timeout=30) as response:
        if response.status != 200:
            raise ValueError(f"OpenRouter returned HTTP {response.status}")
        payload = json.load(response)
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("invalid OpenRouter model response")
    names = []
    for item in payload["data"]:
        if not isinstance(item, dict):
            continue
        ident = item.get("id")
        pricing = item.get("pricing")
        params = item.get("supported_parameters")
        context = item.get("context_length")
        if (isinstance(ident, str) and ident.endswith(":free")
                and isinstance(pricing, dict) and pricing.get("prompt") == "0"
                and pricing.get("completion") == "0"
                and isinstance(params, list) and "tools" in params
                and isinstance(context, int) and not isinstance(context, bool) and context >= 32768):
            names.append(ident)
    return list(dict.fromkeys(names))


def read_list(path: Path) -> list[str]:
    if not path.exists():
        return []
    return list(dict.fromkeys(line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                              if line.strip() and not line.lstrip().startswith("#")))


def atomic_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write("".join(f"{line}\n" for line in lines))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def sync(root: Path = ROOT, *, models: list[str] | None = None) -> tuple[list[str], list[str]]:
    # Fetch and validate before touching either target file.
    candidates = fetch_models() if models is None else list(dict.fromkeys(models))
    if len(candidates) < MIN_FREE_MODELS:
        raise ValueError(f"only {len(candidates)} eligible free models")
    deny = set(read_list(root / "models-deny.txt"))
    eligible = [name for name in candidates if name not in deny]
    if len(eligible) < MIN_FREE_MODELS:
        raise ValueError(f"only {len(eligible)} eligible free models after deny list")
    paths = (root / "models-openrouter.txt", root / "models.txt")
    old_lists = [read_list(path) for path in paths]
    allowed = set(eligible)
    new_lists = [[name for name in old if name in allowed] + [name for name in eligible if name not in old]
                 for old in old_lists]
    added = [name for name in eligible if name not in old_lists[0]]
    removed = [name for name in old_lists[0] if name not in allowed]
    # Prepare both files first, then replace each atomically. Preserve old bytes if preparation fails.
    backups = [path.read_bytes() if path.exists() else None for path in paths]
    try:
        for path, values in zip(paths, new_lists):
            atomic_lines(path, values)
    except BaseException:
        for path, data in zip(paths, backups):
            if data is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(data)
        raise
    return added, removed


def main() -> int:
    try:
        added, removed = sync()
    except (OSError, ValueError, urllib.error.URLError, json.JSONDecodeError) as exc:
        print(f"sync failed: {exc}", file=sys.stderr)
        return 1
    print(f"sync complete: added {len(added)} [{', '.join(added)}]; removed {len(removed)} [{', '.join(removed)}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
