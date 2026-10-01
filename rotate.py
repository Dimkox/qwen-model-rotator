#!/usr/bin/env python3
"""Qwen CLI model rotator: next model after 999k tokens (incl. cached)."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import rotlog

def default_qwen_home() -> Path:
    for key in ("QWEN_HOME", "QWEN_DATA_DIR"):
        val = os.environ.get(key)
        if val:
            return Path(os.path.expanduser(val))
    return Path.home() / ".qwen"


def _ensure_no_proxy() -> None:
    for key in ("NO_PROXY", "no_proxy"):
        cur = [x for x in (os.environ.get(key) or "").split(",") if x]
        for h in ("127.0.0.1", "localhost"):
            if h not in cur:
                cur.append(h)
        os.environ[key] = ",".join(cur)


_ensure_no_proxy()
QWEN_DIR = default_qwen_home()
RUNTIME_DIR = Path(os.path.expanduser(os.environ["QWEN_RUNTIME_DIR"])) if os.environ.get("QWEN_RUNTIME_DIR") else QWEN_DIR
SETTINGS = QWEN_DIR / "settings.json"
STATE = QWEN_DIR / "rotator-state.json"
USAGE = QWEN_DIR / "usage_record.jsonl"
DEFAULT_MODELS = Path(__file__).resolve().parent / "models.txt"
THRESHOLD = 999_000
SKIP_RE = re.compile(
    r"(?:^wan|"
    r"qwen-image|happyhorse|qwen-tts|qwen-audio|qwen3-tts|qwen3-asr|"
    r"fun-asr|cosyvoice|qwen-voice|tongyi-embedding|text-embedding|"
    r"qwen3-rerank|qwen-vl-ocr|qwen-mt-image|"
    r"i2v|t2v|r2v|t2i|i2i|videoedit|animate|video-prime|^wan3)",
    re.I,
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path, default):
    if not path.is_file():
        return default
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def atomic_write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(path)


def load_models(path: Path, include_all: bool) -> list[str]:
    models = []
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.strip()
        if not name or name.startswith("#") or name in seen:
            continue
        if not include_all and SKIP_RE.search(name):
            continue
        seen.add(name)
        models.append(name)
    if not models:
        raise SystemExit("empty models list")
    return models


def current_model(settings: dict) -> str:
    model = settings.get("model") or {}
    name = model.get("name")
    if name:
        return name
    providers = (settings.get("modelProviders") or {}).get("openai") or []
    if providers:
        return providers[0].get("id") or providers[0].get("name") or ""
    return ""


PROVIDERS_FILE = Path(__file__).resolve().parent / "providers.json"


def provider_for(model: str) -> dict | None:
    reg = load_json(PROVIDERS_FILE, {})
    key = "openrouter" if "/" in model else "dashscope"
    return reg.get(key)


def apply_model(settings: dict, model: str) -> dict:
    settings = dict(settings)
    prov = provider_for(model)
    if prov:
        base, env_key = prov.get("baseUrl"), prov.get("envKey") or "DASHSCOPE_API_KEY"
    else:
        openai0 = ((settings.get("modelProviders") or {}).get("openai") or [{}])[0]
        base = ((settings.get("model") or {}).get("baseUrl")) or openai0.get("baseUrl")
        env_key = openai0.get("envKey") or "DASHSCOPE_API_KEY"
    settings["model"] = {**(settings.get("model") or {}), "name": model}
    if base:
        settings["model"]["baseUrl"] = base
    providers = dict(settings.get("modelProviders") or {})
    entry = {"id": model, "name": model, "envKey": env_key}
    if base:
        entry["baseUrl"] = base
    providers["openai"] = [entry]
    settings["modelProviders"] = providers
    return settings


def parse_ts(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) / (1000.0 if value > 10_000_000_000 else 1.0)
    s = str(value).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def _num(obj: dict, *keys) -> int:
    for k in keys:
        v = obj.get(k)
        if v:
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
    return 0


def tokens_from_usage(obj: dict) -> int:
    """Tokens of one response/summary. Cached tokens are part of the prompt."""
    if not isinstance(obj, dict):
        return 0
    prompt = _num(obj, "prompt", "input", "input_token_count", "inputTokens",
                  "promptTokenCount", "input_tokens", "prompt_tokens")
    out = _num(obj, "candidates", "completion", "output", "output_token_count",
               "outputTokens", "candidatesTokenCount", "output_tokens", "completion_tokens")
    thoughts = _num(obj, "thoughts", "thoughts_token_count", "thoughtsTokens", "thoughtsTokenCount")
    cached = _num(obj, "cached", "cached_content_token_count", "cachedTokens",
                  "cachedContentTokenCount", "cached_tokens")
    total = _num(obj, "total", "total_token_count", "totalTokens", "totalTokenCount", "total_tokens")
    if total:
        # total = prompt (incl. cached) + output (incl. thoughts)
        return max(total, prompt + out, cached)
    # no total: thoughts may or may not be inside output; take the larger estimate once
    return max(prompt, cached) + out + (thoughts if thoughts > out else 0)


def walk_dict(obj, acc: list):
    if isinstance(obj, dict):
        acc.append(obj)
        for v in obj.values():
            walk_dict(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            walk_dict(v, acc)


def event_model(obj: dict) -> str:
    for key in ("model", "model_name", "modelName"):
        v = obj.get(key)
        if isinstance(v, str) and v:
            return v
    inner = obj.get("message")
    if isinstance(inner, dict):
        v = inner.get("model")
        if isinstance(v, str) and v:
            return v
    return ""


def event_id(obj: dict) -> str | None:
    for key in ("response_id", "responseId", "uuid", "id"):
        v = obj.get(key)
        if v:
            return str(v)
    return None


# Incremental measuring: chat logs only grow, so each file is parsed once and
# afterwards only the bytes appended since the last call are read. The cache is
# keyed by (model, since) and reset when a file shrinks or is replaced.
_MEASURE_CACHE: dict = {"chats": {"key": None, "files": {}}, "usage": {"key": None, "file": {}}}


def reset_measure_cache() -> None:
    _MEASURE_CACHE["chats"] = {"key": None, "files": {}}
    _MEASURE_CACHE["usage"] = {"key": None, "file": {}}


def _new_lines(path: Path, entry: dict) -> list[str]:
    """Complete lines appended to path since the last call (entry keeps offset/inode)."""
    try:
        st = path.stat()
    except OSError:
        return []
    if entry.get("ino") != st.st_ino or st.st_size < entry.get("off", 0):
        entry.clear()
        entry.update({"ino": st.st_ino, "off": 0, "nline": 0, "data": {}})
    off = entry["off"]
    if st.st_size == off:
        return []
    try:
        with path.open("rb") as f:
            f.seek(off)
            raw = f.read(st.st_size - off)
    except OSError:
        return []
    cut = raw.rfind(b"\n")
    if cut < 0:
        return []  # partial last line: wait until it is complete
    entry["off"] = off + cut + 1
    return raw[:cut].decode("utf-8", "ignore").split("\n")


def collect_from_usage_record(since_ts: float | None, model: str) -> tuple[int, set[str]]:
    """usage_record.jsonl: one summary per session run. Keep the largest per session."""
    cache = _MEASURE_CACHE["usage"]
    key = (model, since_ts, str(USAGE))
    if cache["key"] != key:
        cache["key"], cache["file"] = key, {}
    if not USAGE.is_file():
        return 0, set()
    entry = cache["file"]
    lines = _new_lines(USAGE, entry)
    per_session: dict[str, int] = entry["data"] if "data" in entry else {}
    for line in lines:
        n_line = entry["nline"]
        entry["nline"] += 1
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        ts = parse_ts(rec.get("timestamp") or rec.get("endTime") or rec.get("startTime"))
        start = parse_ts(rec.get("startTime")) or ts
        if since_ts and ts and ts < since_ts:
            continue
        metrics = rec.get("metrics") or rec.get("stats") or rec
        models = (metrics.get("models") if isinstance(metrics, dict) else None) or {}
        if model not in models or not isinstance(models[model], dict):
            continue
        tok = models[model].get("tokens")
        n = tokens_from_usage(tok if isinstance(tok, dict) else models[model])
        if not n:
            continue
        if since_ts and start and start < since_ts:
            continue  # run began before the switch; chats give the exact share
        sid = str(rec.get("sessionId") or rec.get("session_id") or f"line{n_line}")
        k = f"{sid}:{rec.get('startTime')}"
        per_session[k] = max(per_session.get(k, 0), n)
    return sum(per_session.values()), set()


def _chat_line(line: str, path: Path, since_ts: float | None, model: str, tele: dict, assist: dict) -> None:
    line = line.strip()
    if not line or model not in line:
        return
    try:
        rec = json.loads(line)
    except json.JSONDecodeError:
        return
    if not isinstance(rec, dict):
        return
    sid = str(rec.get("sessionId") or path)
    ev = (rec.get("systemPayload") or {}).get("uiEvent") if isinstance(rec.get("systemPayload"), dict) else None
    if isinstance(ev, dict):
        if ev.get("event.name") != "qwen-code.api_response" or ev.get("model") != model:
            return
        ts = parse_ts(ev.get("event.timestamp") or rec.get("timestamp"))
        if since_ts and ts and ts < since_ts:
            return
        n = tokens_from_usage(ev)
        rid = str(ev.get("response_id") or rec.get("uuid") or f"{path}:{ts}:{n}")
        if n:
            tele.setdefault(sid, {})[rid] = n
        return
    if event_model(rec) != model:
        return
    um = rec.get("usageMetadata") or rec.get("usage")
    if not isinstance(um, dict):
        return
    ts = parse_ts(rec.get("timestamp"))
    if since_ts and ts and ts < since_ts:
        return
    n = tokens_from_usage(um)
    uid = str(rec.get("uuid") or f"{path}:{ts}:{n}")
    if n:
        assist.setdefault(sid, {})[uid] = n


def collect_from_chats(since_ts: float | None, model: str, seen: set[str]) -> int:
    """Count each API response once.

    qwen-code logs every response twice: an api_response ui_telemetry event and
    the assistant message's usageMetadata. Telemetry (keyed by response_id) is
    preferred; assistant usageMetadata is used only for sessions without telemetry.
    Only bytes appended since the previous call are parsed (see _MEASURE_CACHE).
    """
    roots = []
    for base in (QWEN_DIR, RUNTIME_DIR):
        p = base / "projects"
        if p.is_dir() and p not in roots:
            roots.append(p)
    cache = _MEASURE_CACHE["chats"]
    key = (model, since_ts, tuple(str(x) for x in roots))
    if cache["key"] != key:
        cache["key"], cache["files"] = key, {}
    files = []
    for root in roots:
        files.extend(root.glob("**/chats/*.jsonl"))
    tele: dict[str, dict[str, int]] = {}
    assist: dict[str, dict[str, int]] = {}
    for path in files:
        entry = cache["files"].setdefault(str(path), {})
        lines = _new_lines(path, entry)
        if "data" not in entry:
            continue
        data = entry["data"]
        ftele, fassist = data.setdefault("tele", {}), data.setdefault("assist", {})
        for line in lines:
            _chat_line(line, path, since_ts, model, ftele, fassist)
        for src, dst in ((ftele, tele), (fassist, assist)):
            for sid, recs in src.items():
                dst.setdefault(sid, {}).update(recs)
    total = 0
    for sid in set(tele) | set(assist):
        src = tele.get(sid) or assist.get(sid) or {}
        total += sum(src.values())
    return total


def measure(model: str, since_iso: str | None) -> int:
    since_ts = parse_ts(since_iso) if since_iso else None
    usage_total, seen = collect_from_usage_record(since_ts, model)
    chat_total = collect_from_chats(since_ts, model, seen)
    return max(usage_total, chat_total)


def load_state(models: list[str], settings: dict) -> dict:
    state = load_json(STATE, {})
    cur = current_model(settings)
    if cur in models:
        idx = models.index(cur)
    elif "/" in cur and any("/" in m for m in models):
        # an OpenRouter model removed from models.txt: start again from the best one
        idx = next(i for i, m in enumerate(models) if "/" in m)
        cur = models[idx]
    else:
        idx = int(state.get("index") or 0) % len(models)
        cur = models[idx]
    state["model"] = cur
    state["index"] = idx
    state.setdefault("threshold", THRESHOLD)
    return state


def rotate_to(settings: dict, models: list[str], state: dict, nxt: str) -> dict:
    idx = models.index(nxt)
    settings = apply_model(settings, nxt)
    atomic_write(SETTINGS, settings)
    state.update(
        {
            "model": nxt,
            "index": idx,
            "switched_at": now_iso(),
            "prev": state.get("model"),
            "last_tokens": 0,
            "rotated_at": now_iso(),
        }
    )
    atomic_write(STATE, state)
    return settings


def token_limited(model: str) -> bool:
    """Only DashScope free quota is counted in tokens. OpenRouter free models are
    limited per request, and a resumed session re-sends its whole history, so a
    token threshold there just restarts qwen every few minutes. Their failover
    is done by failover_proxy.py on API errors instead."""
    return "/" not in model


def maybe_rotate(models: list[str], threshold: int, dry: bool) -> dict:
    settings = load_json(SETTINGS, {})
    if not settings:
        print(f"WARN no settings at {SETTINGS}", file=sys.stderr)
        return {"model": "?", "tokens": 0, "threshold": threshold, "rotated": False, "next": None}
    state = load_state(models, settings)
    model = state["model"]
    if current_model(settings) != model:
        settings = apply_model(settings, model)
        if not dry:
            atomic_write(SETTINGS, settings)
    # OpenRouter models are not token-limited: skip the (expensive) log parsing
    used = measure(model, state.get("switched_at")) if token_limited(model) else 0
    state["last_tokens"] = used
    state["checked_at"] = now_iso()
    info = {
        "model": model,
        "tokens": used,
        "threshold": threshold,
        "rotated": False,
        "next": models[(state["index"] + 1) % len(models)],
    }
    info["token_limited"] = token_limited(model)
    if used >= threshold and info["token_limited"]:
        nxt = info["next"]
        info["rotated"] = True
        info["from"] = model
        info["model"] = nxt
        if not dry:
            rotate_to(settings, models, state, nxt)
        print(f"ROTATE {model} -> {nxt} ({used}/{threshold})", file=sys.stderr)
        rotlog.log("rotator", f"ROTATE {model} -> {nxt} ({used}/{threshold} tok){' (dry)' if dry else ''}")
    else:
        if not dry:
            atomic_write(STATE, state)
        if os.environ.get("QWEN_ROT_VERBOSE"):
            print(f"OK {model} {used}/{threshold}", file=sys.stderr)
    return info


def cmd_status(models: list[str], threshold: int) -> int:
    settings = load_json(SETTINGS, {})
    state = load_state(models, settings) if settings else {}
    model = state.get("model") or current_model(settings) or "?"
    used = measure(model, state.get("switched_at")) if model != "?" else 0
    print(f"dir        {QWEN_DIR}")
    print(f"settings   {SETTINGS} {'ok' if SETTINGS.is_file() else 'MISSING'}")
    print(f"usage      {USAGE} {'ok' if USAGE.is_file() else 'missing'}")
    print(f"model      {model}")
    print(f"index      {state.get('index', '-')}/{len(models)}")
    print(f"tokens     {used}/{threshold}")
    print(f"since      {state.get('switched_at', '-')}")
    print(f"next       {models[(int(state.get('index') or 0) + 1) % len(models)]}")
    return 0


def cmd_watch(models: list[str], threshold: int, interval: float) -> int:
    while True:
        maybe_rotate(models, threshold, dry=False)
        time.sleep(interval)


def find_qwen() -> str | None:
    qwen = shutil.which("qwen")
    if qwen:
        return qwen
    for cand in (
        "/usr/local/bin/qwen",
        os.path.expanduser("~/.npm-global/bin/qwen"),
        os.path.expanduser("~/.local/bin/qwen"),
        "/usr/bin/qwen",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def pid_file() -> Path:
    return QWEN_DIR / "rotator-wrap.pid"


def restart_flag() -> Path:
    return QWEN_DIR / "rotator-restart.flag"


def remember_session(session_id: str | None, cwd: str | None = None) -> None:
    if not session_id:
        return
    state = load_json(STATE, {})
    state["session_id"] = session_id
    state["session_cwd"] = cwd or os.getcwd()
    state["session_at"] = now_iso()
    atomic_write(STATE, state)


def latest_session(cwd: str | None = None) -> str | None:
    state = load_json(STATE, {})
    if state.get("session_id") and (not cwd or state.get("session_cwd") == cwd):
        return state.get("session_id")
    qwen = find_qwen()
    if qwen:
        try:
            raw = subprocess.check_output(
                [qwen, "sessions", "list", "--json", "--limit", "20"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
        except (subprocess.SubprocessError, FileNotFoundError, OSError):
            raw = ""
        cwd_n = os.path.abspath(cwd or os.getcwd())
        best = None
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = rec.get("sessionId") or rec.get("session_id")
            if not sid:
                continue
            rec_cwd = rec.get("cwd") or rec.get("CWD")
            if rec_cwd and os.path.abspath(str(rec_cwd)) != cwd_n:
                continue
            best = sid
            break
        if best:
            return str(best)
    return None


def strip_session_args(argv: list[str]) -> list[str]:
    out: list[str] = []
    drop_alone = {("--continue", "-c")}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in drop_alone:
            i += 1
            continue
        if a in ("--resume", "-r", "--model", "-m", "--session-id"):
            i += 2
            continue
        if a.startswith("--resume=") or a.startswith("--model=") or a.startswith("--session-id="):
            i += 1
            continue
        out.append(a)
        i += 1
    return out


def _ppid_map() -> dict[int, int]:
    """pid -> ppid for all processes, read once from /proc (no `ps` spawns)."""
    out: dict[int, int] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat", encoding="utf-8", errors="replace") as f:
                out[int(d)] = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
    return out


def descendants(pid: int) -> list[int]:
    kids: dict[int, list[int]] = {}
    for p, pp in _ppid_map().items():
        kids.setdefault(pp, []).append(p)
    out: list[int] = []
    todo = list(kids.get(pid, []))
    while todo:
        k = todo.pop(0)
        if k in out:
            continue
        out.append(k)
        todo.extend(kids.get(k, []))
    return out


def kill_tree(pid: int, sig: int) -> None:
    for p in [*reversed(descendants(pid)), pid]:
        try:
            os.kill(p, sig)
        except ProcessLookupError:
            pass


def pid_alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            state = f.read().rsplit(")", 1)[1].split()[0]
        return state not in ("Z", "X")
    except (FileNotFoundError, ProcessLookupError, IndexError, OSError):
        return False


def stop_proc(proc: subprocess.Popen, timeout: float = 8.0) -> None:
    """Terminate qwen and every process it spawned (cli-entry.js -> cli.js).

    Qwen ignores the first Ctrl-C and its child outlives the parent, so we snapshot
    the tree before signalling, use SIGTERM, wait for ALL pids, then SIGKILL."""
    pids = [proc.pid, *descendants(proc.pid)]
    for sig, wait in ((signal.SIGTERM, timeout), (signal.SIGKILL, 3.0)):
        for p in list(pids):
            if pid_alive(p):
                pids.extend(x for x in descendants(p) if x not in pids)
        for p in pids:
            if pid_alive(p):
                try:
                    os.kill(p, sig)
                except ProcessLookupError:
                    pass
        t0 = time.time()
        while time.time() - t0 < wait:
            proc.poll()
            if not any(pid_alive(p) for p in pids):
                break
            time.sleep(0.1)
        proc.poll()
        if not any(pid_alive(p) for p in pids):
            break
    left = [p for p in pids if pid_alive(p)]
    if left:
        rotlog.log("rotator", f"WARN processes survived stop: {left}")


# Every process started by the wrapper carries MARKER=<wrapper pid> and
# MARKER_START=<wrapper start time> in its environment (inherited by cli.js and
# anything qwen runs). That finds the whole tree even after it was reparented
# to init, and tells orphans of a dead wrapper from processes of a live one.
MARKER = os.environ.get("QWEN_ROT_MARKER", "QWEN_ROT_WRAPPER_PID")


def proc_start(pid: int) -> str | None:
    """Kernel start time of pid (field 22 of /proc/pid/stat); pid + start is unique."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
            return f.read().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def proc_marker(pid: int) -> tuple[int, str | None] | None:
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            env = f.read().split(b"\0")
    except OSError:
        return None
    want, want_start = f"{MARKER}=".encode(), f"{MARKER}_START=".encode()
    wpid = wstart = None
    for item in env:
        if item.startswith(want):
            try:
                wpid = int(item[len(want):])
            except ValueError:
                return None
        elif item.startswith(want_start):
            wstart = item[len(want_start):].decode("ascii", "replace")
    return (wpid, wstart) if wpid else None


def marked_procs() -> list[tuple[int, int, str | None]]:
    """(pid, wrapper_pid, wrapper_start) for live processes of this user carrying MARKER."""
    me, uid = os.getpid(), os.getuid()
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            if os.stat(f"/proc/{d}").st_uid != uid:
                continue
        except OSError:
            continue
        m = proc_marker(int(d))
        if m and pid_alive(int(d)):
            out.append((int(d), m[0], m[1]))
    return out


def wrapper_alive(wpid: int, wstart: str | None) -> bool:
    if not pid_alive(wpid):
        return False
    return wstart is None or proc_start(wpid) == wstart


def _ancestors(pid: int) -> set[int]:
    pp, out = _ppid_map(), set()
    while pid in pp and pid not in out and pid > 1:
        out.add(pid)
        pid = pp[pid]
    return out


def terminate(pids: list[int], timeout: float = 3.0) -> list[int]:
    """SIGTERM, wait, then SIGKILL. Returns pids that survived both."""
    for sig, wait in ((signal.SIGTERM, timeout), (signal.SIGKILL, 2.0)):
        for p in pids:
            if pid_alive(p):
                try:
                    os.kill(p, sig)
                except (ProcessLookupError, PermissionError):
                    pass
        t0 = time.time()
        while time.time() - t0 < wait and any(pid_alive(p) for p in pids):
            time.sleep(0.05)
        if not any(pid_alive(p) for p in pids):
            return []
    return [p for p in pids if pid_alive(p)]


def clean_orphans() -> list[int]:
    """Kill leftovers of wrappers that died (SIGKILL, crash): processes of this
    user whose MARKER points to a wrapper that is no longer alive."""
    mine = _ancestors(os.getpid())
    victims: dict[int, list[int]] = {}
    for pid, wpid, wstart in marked_procs():
        if pid in mine or wrapper_alive(wpid, wstart):
            continue
        victims.setdefault(wpid, []).append(pid)
    for wpid, pids in victims.items():
        left = terminate(pids)
        rotlog.log("rotator", f"CLEAN orphans of dead wrapper {wpid}: killed {sorted(set(pids) - set(left))}"
                              + (f" survived {left}" if left else ""))
    return sorted(p for ps in victims.values() for p in ps)


def kill_marked(wpid: int, wstart: str | None) -> list[int]:
    """Kill everything this wrapper started that is still running (incl. reparented)."""
    mine = _ancestors(os.getpid())
    pids = [p for p, w, s in marked_procs() if w == wpid and s == wstart and p not in mine]
    if pids:
        left = terminate(pids)
        rotlog.log("rotator", f"CLEAN leftovers of this wrapper: {pids}" + (f" survived {left}" if left else ""))
    return pids


def with_yolo(args: list[str]) -> list[str]:
    """Start qwen in YOLO mode unless the user chose an approval mode or QWEN_ROT_YOLO=0."""
    if os.environ.get("QWEN_ROT_YOLO", "1") == "0":
        return args
    if any(a in ("-y", "--yolo") or str(a).startswith("--approval-mode") for a in args):
        return args
    return ["--yolo", *args]


POLL = float(os.environ.get("QWEN_ROT_POLL", "15"))  # token check interval (token-limited models only)
TICK = float(os.environ.get("QWEN_ROT_TICK", "1"))  # child / signal / restart-flag check


def say(msg: str) -> None:
    try:
        print(msg, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass  # terminal is gone (SIGHUP)


def needs_token_check() -> bool:
    try:
        return token_limited(current_model(load_json(SETTINGS, {})))
    except (OSError, ValueError):
        return False


def cmd_wrap(models: list[str], threshold: int, argv: list[str]) -> int:
    qwen = find_qwen()
    if not qwen:
        print("qwen binary not found in PATH", file=sys.stderr)
        return 127
    me = os.getpid()
    my_start = proc_start(me)
    pid_file().parent.mkdir(parents=True, exist_ok=True)
    pid_file().write_text(str(me))
    restart_flag().unlink(missing_ok=True)
    stop = {"sig": 0}

    def on_sig(signum, _frame):
        stop["sig"] = signum

    old_handlers = {s: signal.signal(s, on_sig) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    child_env = dict(os.environ)
    child_env[MARKER] = str(me)
    child_env[f"{MARKER}_START"] = my_start or ""

    first = True
    code = 0
    proc: subprocess.Popen | None = None
    try:
        try:
            clean_orphans()
        except Exception as e:  # noqa: BLE001 - never block qwen start on cleanup
            rotlog.log("rotator", f"WARN orphan cleanup failed: {e}")
        while not stop["sig"]:
            info = maybe_rotate(models, threshold, dry=False)
            model = info.get("model") or current_model(load_json(SETTINGS, {}))
            args = strip_session_args(list(argv))
            args = with_yolo(args)
            sid = latest_session(os.getcwd())
            user_resume = any(
                a in ("--resume", "-r") or str(a).startswith("--resume=")
                for a in argv
            )
            if sid and (not first or not user_resume):
                args = ["--resume", sid, *args]
            if model:
                args = ["--model", model, *args]
            say(f"RUN qwen model={model} session={sid or 'new'}")
            rotlog.log("rotator", f"RUN qwen model={model} session={sid or 'new'} cwd={os.getcwd()}")
            proc = subprocess.Popen([qwen, *args], env=child_env)  # inherits the terminal fds
            bumped = False
            last_poll = time.monotonic()
            while proc.poll() is None and not stop["sig"]:
                time.sleep(TICK)
                if stop["sig"] or proc.poll() is not None:
                    break
                if restart_flag().is_file():
                    bumped = True
                elif time.monotonic() - last_poll >= POLL:
                    last_poll = time.monotonic()
                    # OpenRouter models are not token-limited: no log parsing at all
                    if needs_token_check() and maybe_rotate(models, threshold, dry=False).get("rotated"):
                        bumped = True
                if bumped:
                    restart_flag().unlink(missing_ok=True)
                    say("LIMIT hit - restart session on next model")
                    rotlog.log("rotator", "LIMIT hit, restarting session on next model")
                    stop_proc(proc)
                    kill_marked(me, my_start)
                    break
            if stop["sig"]:
                break
            code = proc.returncode if proc.returncode is not None else 0
            first = False
            if bumped:
                time.sleep(0.4)
                continue
            return code
        name = signal.Signals(stop["sig"]).name
        rotlog.log("rotator", f"STOP {name}: stopping qwen tree")
        return 128 + stop["sig"]
    finally:
        try:
            if proc is not None and proc.poll() is None:
                stop_proc(proc)
            kill_marked(me, my_start)
        except Exception as e:  # noqa: BLE001
            rotlog.log("rotator", f"WARN cleanup on exit failed: {e}")
        for s, h in old_handlers.items():
            try:
                signal.signal(s, h)
            except (OSError, ValueError, TypeError):
                pass
        try:
            if pid_file().is_file() and pid_file().read_text().strip() == str(me):
                pid_file().unlink(missing_ok=True)
        except OSError:
            pass


HOOK_EVENTS = ("SessionStart", "UserPromptSubmit", "Stop", "SessionEnd")


def hook_block(script: Path) -> dict:
    cmd = f"python3 {script} --dir {QWEN_DIR} hook"
    return {
        "hooks": [
            {
                "type": "command",
                "command": cmd,
                "name": "qwen-model-rotator",
                "timeout": 15,
            }
        ]
    }


def install_hooks(settings: dict) -> dict:
    settings = dict(settings)
    hooks = dict(settings.get("hooks") or {})
    block = hook_block(Path(__file__).resolve())
    for ev in HOOK_EVENTS:
        groups = list(hooks.get(ev) or [])
        groups = [
            g
            for g in groups
            if not any(
                isinstance(h, dict) and h.get("name") == "qwen-model-rotator"
                for h in (g.get("hooks") or [])
            )
        ]
        groups.append(block)
        hooks[ev] = groups
    settings["hooks"] = hooks
    return settings


def cmd_hook(models: list[str], threshold: int) -> int:
    raw = sys.stdin.read() if not sys.stdin.isatty() else "{}"
    try:
        payload = json.loads(raw or "{}")
    except json.JSONDecodeError:
        payload = {}
    event = payload.get("hook_event_name") or ""
    sid = payload.get("session_id") or payload.get("sessionId")
    remember_session(sid, payload.get("cwd"))
    wrap_alive = False
    if pid_file().is_file():
        try:
            os.kill(int(pid_file().read_text().strip()), 0)
            wrap_alive = True
        except (OSError, ValueError):
            wrap_alive = False
    info = maybe_rotate(models, threshold, dry=False)
    if wrap_alive and info.get("rotated"):
        restart_flag().write_text(json.dumps({"session_id": sid, "at": now_iso()}))
    extra = None
    if info.get("rotated"):
        extra = (
            f"[rotator] {info.get('from')} exhausted {info['tokens']} tok "
            f"(>= {info['threshold']}). Next session model: {info['model']}"
        )
    elif event == "SessionStart":
        if info.get("token_limited", True):
            extra = f"[rotator] {info['model']} {info['tokens']}/{info['threshold']}"
        else:
            extra = f"[rotator] {info['model']} (OpenRouter; failover via proxy)"
    out: dict = {}
    if extra:
        out["hookSpecificOutput"] = {
            "hookEventName": event or "UserPromptSubmit",
            "additionalContext": extra,
        }
    sys.stdout.write(json.dumps(out) + "\n")
    return 0


def cmd_install_hooks() -> int:
    settings = load_json(SETTINGS, {})
    if not settings:
        raise SystemExit(f"no settings at {SETTINGS}")
    settings = install_hooks(settings)
    atomic_write(SETTINGS, settings)
    print(f"hooks -> {SETTINGS}", file=sys.stderr)
    return 0


def set_paths(root: Path) -> None:
    global QWEN_DIR, RUNTIME_DIR, SETTINGS, STATE, USAGE
    QWEN_DIR = root
    runtime = os.environ.get("QWEN_RUNTIME_DIR")
    RUNTIME_DIR = Path(os.path.expanduser(runtime)) if runtime else QWEN_DIR
    SETTINGS = QWEN_DIR / "settings.json"
    STATE = QWEN_DIR / "rotator-state.json"
    usage_home = QWEN_DIR / "usage_record.jsonl"
    usage_rt = RUNTIME_DIR / "usage_record.jsonl"
    USAGE = usage_rt if usage_rt.is_file() and not usage_home.is_file() else usage_home
    reset_measure_cache()


def main() -> int:
    p = argparse.ArgumentParser(description="Rotate Qwen CLI model at 999k tokens")
    p.add_argument("--dir", default=str(default_qwen_home()), help="QWEN_HOME / ~/.qwen")
    p.add_argument("--models", default=str(DEFAULT_MODELS))
    p.add_argument("--threshold", type=int, default=THRESHOLD)
    p.add_argument("--all-models", action="store_true", help="include image/video/audio")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("status")
    w = sub.add_parser("watch")
    w.add_argument("--interval", type=float, default=30)
    wr = sub.add_parser("wrap")
    wr.add_argument("qwen_args", nargs=argparse.REMAINDER)
    nxt = sub.add_parser("next")
    nxt.add_argument("--force", action="store_true")
    sub.add_parser("hook")
    sub.add_parser("install-hooks")
    lg = sub.add_parser("log", help="show shared log lines")
    lg.add_argument("--source", choices=rotlog.SOURCES, help="only this source")
    lg.add_argument("-n", type=int, default=50, help="last N lines (0 = all)")
    args = p.parse_args()

    set_paths(Path(os.path.expanduser(args.dir)))

    models_path = Path(os.path.expanduser(args.models))
    models = load_models(models_path, args.all_models)

    if args.cmd == "status":
        return cmd_status(models, args.threshold)
    if args.cmd == "check":
        maybe_rotate(models, args.threshold, dry=False)
        return 0
    if args.cmd == "watch":
        return cmd_watch(models, args.threshold, args.interval)
    if args.cmd == "wrap":
        extra = args.qwen_args
        if extra and extra[0] == "--":
            extra = extra[1:]
        return cmd_wrap(models, args.threshold, extra)
    if args.cmd == "next":
        settings = load_json(SETTINGS, {})
        state = load_state(models, settings)
        nxt_name = models[(state["index"] + 1) % len(models)]
        rotate_to(settings, models, state, nxt_name)
        print(f"ROTATE -> {nxt_name}", file=sys.stderr)
        rotlog.log("rotator", f"NEXT (manual) {state.get('prev')} -> {nxt_name}")
        return 0
    if args.cmd == "hook":
        return cmd_hook(models, args.threshold)
    if args.cmd == "log":
        for line in rotlog.read(args.source, args.n or None):
            print(line)
        return 0
    if args.cmd == "install-hooks":
        return cmd_install_hooks()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
