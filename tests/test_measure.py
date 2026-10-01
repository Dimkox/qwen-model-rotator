"""Incremental token measuring and the cheap paths for OpenRouter models."""
import json
from pathlib import Path

import pytest

import rotate as r


def tele(sid, rid, model, total):
    return json.dumps({"sessionId": sid, "systemPayload": {"uiEvent": {
        "event.name": "qwen-code.api_response", "model": model, "response_id": rid,
        "input_token_count": total - 10, "output_token_count": 10, "total_token_count": total}}}) + "\n"


def assist(sid, uid, model, total):
    return json.dumps({"sessionId": sid, "uuid": uid, "model": model,
                       "usageMetadata": {"totalTokenCount": total}}) + "\n"


@pytest.fixture
def chat(qhome):
    d = qhome / "projects" / "p1" / "chats"
    d.mkdir(parents=True)
    return d / "s1.jsonl"


def fresh(model):
    r.reset_measure_cache()
    return r.measure(model, None)


def test_measure_counts_telemetry_once(chat):
    chat.write_text(tele("s1", "r1", "qwen-a", 100) + tele("s1", "r1", "qwen-a", 100)
                    + tele("s1", "r2", "qwen-a", 50) + assist("s1", "u1", "qwen-a", 999)
                    + tele("s1", "r3", "qwen-b", 7))
    assert r.measure("qwen-a", None) == 150


def test_measure_incremental_reads_only_appended_bytes(chat, monkeypatch):
    chat.write_text(tele("s1", "r1", "qwen-a", 100))
    assert r.measure("qwen-a", None) == 100
    entry = r._MEASURE_CACHE["chats"]["files"][str(chat)]
    assert entry["off"] == chat.stat().st_size
    with chat.open("a") as f:
        f.write(tele("s1", "r2", "qwen-a", 40))
    parsed = []
    orig = r._chat_line
    monkeypatch.setattr(r, "_chat_line", lambda line, *a: parsed.append(line) or orig(line, *a))
    assert r.measure("qwen-a", None) == 140
    assert len(parsed) == 1                     # only the new line was parsed
    assert r.measure("qwen-a", None) == 140     # nothing new: nothing parsed
    assert len(parsed) == 1
    assert fresh("qwen-a") == 140


def test_measure_waits_for_partial_line(chat):
    full = tele("s1", "r1", "qwen-a", 100)
    chat.write_text(full[:20])
    assert r.measure("qwen-a", None) == 0
    with chat.open("a") as f:
        f.write(full[20:])
    assert r.measure("qwen-a", None) == 100


def test_measure_resets_when_file_replaced_or_truncated(chat):
    chat.write_text(tele("s1", "r1", "qwen-a", 100) + tele("s1", "r2", "qwen-a", 100))
    assert r.measure("qwen-a", None) == 200
    chat.write_text(tele("s1", "r9", "qwen-a", 5))
    assert r.measure("qwen-a", None) == 5


def test_measure_cache_keyed_by_model_and_since(chat):
    chat.write_text(tele("s1", "r1", "qwen-a", 100) + tele("s1", "r2", "qwen-b", 30))
    assert r.measure("qwen-a", None) == 100
    assert r.measure("qwen-b", None) == 30
    assert r.measure("qwen-a", None) == 100


def test_measure_assistant_fallback_and_usage_record(chat, qhome):
    chat.write_text(assist("s2", "u1", "qwen-a", 70) + assist("s2", "u2", "qwen-a", 30))
    assert r.measure("qwen-a", None) == 100
    rec = {"sessionId": "x", "startTime": "2026-01-01T00:00:00Z",
           "metrics": {"models": {"qwen-a": {"tokens": {"total": 500}}}}}
    r.USAGE.write_text(json.dumps(rec) + "\n")
    assert r.measure("qwen-a", None) == 500
    with r.USAGE.open("a") as f:
        rec["metrics"]["models"]["qwen-a"]["tokens"]["total"] = 800
        f.write(json.dumps(rec) + "\n")
    assert r.measure("qwen-a", None) == 800      # max per session run, incrementally
    assert fresh("qwen-a") == 800


def test_maybe_rotate_skips_measure_for_openrouter(qhome, monkeypatch):
    models = r.load_models(r.DEFAULT_MODELS, False)
    r.atomic_write(r.SETTINGS, r.apply_model(json.loads(r.SETTINGS.read_text()), "vendor/a:free"))
    calls = []
    monkeypatch.setattr(r, "measure", lambda m, s: calls.append(m) or 0)
    info = r.maybe_rotate(models, 100, dry=False)
    assert calls == [] and info["tokens"] == 0 and info["rotated"] is False


def test_removed_openrouter_model_in_settings_restarts_from_top(qhome):
    """settings still name a model that was removed from models.txt -> best model."""
    models = r.load_models(r.DEFAULT_MODELS, False)
    r.atomic_write(r.SETTINGS, r.apply_model(json.loads(r.SETTINGS.read_text()), "nvidia/removed-small:free"))
    r.atomic_write(r.STATE, {"index": 2})
    info = r.maybe_rotate(models, 100, dry=False)
    assert info["model"] == "vendor/a:free"
    assert json.loads(r.SETTINGS.read_text())["model"]["name"] == "vendor/a:free"


def test_real_models_list_has_no_small_models():
    names = r.load_models(Path(__file__).resolve().parent.parent / "models.txt", False)
    for bad in ("nvidia/nemotron-3.5-lightning:free", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                "poolside/laguna-xs-2.1:free", "liquid/lfm-2.5-2.6b:free"):
        assert bad not in names
    assert names[0] == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert names[-1] == "openrouter/free"
