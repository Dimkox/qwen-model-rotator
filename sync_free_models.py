#!/usr/bin/env python3
"""Synchronize free, tool-capable OpenRouter models."""
from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = "https://openrouter.ai/api/v1/models"
MIN_FREE_MODELS = 3
FACTORY_FREE_SNAPSHOT = "factory-free-models.txt"
CANONICAL_FREE_MODEL = re.compile(r"[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*:free")
COMMENT_MODEL = re.compile(r"[a-z0-9][a-z0-9._-]*/[a-z0-9._*-]+(?:\(-[a-z0-9._-]+\))?(?::[a-z0-9.*_-]+)?")
OPTIONAL_SUFFIX = re.compile(r"\((-[a-z0-9._-]+)\)")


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


def canonical_free(name) -> bool:
    return isinstance(name, str) and len(name) <= 128 and CANONICAL_FREE_MODEL.fullmatch(name) is not None


def model_id(line: str) -> str:
    return line.partition("#")[0].strip()


def managed(name: str) -> bool:
    return name.endswith(":free")


def comment_exclusions(lines: list[str]) -> set[str]:
    blocked = set()
    for line in lines:
        for name in COMMENT_MODEL.findall(line.partition("#")[2]):
            match = OPTIONAL_SUFFIX.search(name)
            if match:
                blocked.add(name[:match.start()] + name[match.end():])
                name = name[:match.start()] + match[1] + name[match.end():]
            blocked.add(name)
    return blocked


def update_lines(lines: list[str], eligible: list[str]) -> tuple[str, list[str], list[str]]:
    allowed = set(eligible)
    existing = {model_id(line) for line in lines}
    added = [name for name in eligible if name not in existing]
    removed = []
    kept = []
    for line in lines:
        name = model_id(line)
        if managed(name) and name not in allowed:
            if name not in removed:
                removed.append(name)
        else:
            kept.append(line)
    if added:
        newline = next(("\r\n" if line.endswith("\r\n") else "\n"
                        for line in lines if line.endswith("\n")), "\n")
        if kept and not kept[-1].endswith(("\r", "\n")):
            kept[-1] += newline
        kept.extend(name + newline for name in added)
    return "".join(kept), added, removed


def atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def sync(root: Path = ROOT, *, models: list[str] | None = None,
         factory_free_snapshot: bool = False) -> tuple[list[str], list[str]]:
    # Fetch and validate before touching either target file.
    supplied = fetch_models() if models is None else models
    candidates = list(dict.fromkeys(name for name in supplied if managed(name)))
    if len(candidates) < MIN_FREE_MODELS:
        raise ValueError(f"only {len(candidates)} eligible free models")
    paths = (root / "models-openrouter.txt", root / "models.txt")
    backups = [path.read_bytes() if path.exists() else None for path in paths]
    lines = [data.decode("utf-8").splitlines(keepends=True) if data is not None else []
             for data in backups]
    deny_path = root / "models-deny.txt"
    deny = set()
    if deny_path.exists():
        deny.update(filter(None, map(model_id, deny_path.read_text(encoding="utf-8").splitlines())))
    for old in lines:
        deny.update(comment_exclusions(old))
    eligible = [name for name in candidates if not any(fnmatchcase(name, pattern) for pattern in deny)]
    if len(eligible) < MIN_FREE_MODELS:
        raise ValueError(f"only {len(eligible)} eligible free models after deny list")
    updated = [update_lines(old, eligible) for old in lines]
    added = list(dict.fromkeys(name for _, additions, _ in updated for name in additions))
    removed = list(dict.fromkeys(name for _, _, removals in updated for name in removals))
    if factory_free_snapshot:
        # Use the newly qualified set and the updated preference order. The
        # generic files retain their unmanaged aliases; this snapshot never does.
        allowed = {name for name in eligible if canonical_free(name)}
        strict = list(dict.fromkeys(name for line in updated[1][0].splitlines()
                                    if (name := model_id(line)) in allowed))
        if len(strict) < MIN_FREE_MODELS:
            raise ValueError(f"only {len(strict)} canonical Factory free models")
        if len(strict) > 128:
            raise ValueError("Factory free snapshot exceeds its profile capacity")
        strict_path = root / FACTORY_FREE_SNAPSHOT
        paths += (strict_path,)
        backups.append(strict_path.read_bytes() if strict_path.exists() else None)
        updated.append(("\n".join(strict) + "\n", [], []))
    # Prepare the complete contents before replacing either file.
    try:
        for path, (content, _, _), previous in zip(paths, updated, backups):
            if content.encode("utf-8") != previous:
                atomic_text(path, content)
    except BaseException:
        for path, data in zip(paths, backups):
            if data is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(data)
        raise
    return added, removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="existing staged model-cache directory (default: alongside script)")
    parser.add_argument("--factory-free-snapshot", action="store_true",
                        help="also stage the canonical Factory-only free candidate snapshot")
    args = parser.parse_args(argv)
    try:
        if not args.root.is_dir():
            raise ValueError(f"model-cache directory does not exist: {args.root}")
        added, removed = sync(args.root, factory_free_snapshot=args.factory_free_snapshot)
    except (OSError, ValueError, urllib.error.URLError, json.JSONDecodeError) as exc:
        print(f"sync failed: {exc}", file=sys.stderr)
        return 1
    print(f"sync complete: added {len(added)} [{', '.join(added)}]; removed {len(removed)} [{', '.join(removed)}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
