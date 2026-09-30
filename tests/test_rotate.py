import json
import os

import rotate as r
from conftest import DS_URL, OR_URL


def settings(home):
    return json.loads((home / "settings.json").read_text())


def test_load_models_skips_comments_dupes_and_media(tmp_path):
    p = tmp_path / "m.txt"
    p.write_text("# x\n\nqwen3.7-plus\nqwen3.7-plus\nwan2.5-t2v\nqwen-image-plus\nvendor/a:free\n")
    assert r.load_models(p, False) == ["qwen3.7-plus", "vendor/a:free"]
    assert "wan2.5-t2v" in r.load_models(p, True)


def test_load_models_empty_raises(tmp_path):
    p = tmp_path / "m.txt"
    p.write_text("# only comments\n")
    try:
        r.load_models(p, False)
    except SystemExit as e:
        assert "empty" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_provider_for_routes_by_slash(qhome):
    assert r.provider_for("vendor/a:free")["envKey"] == "OPENROUTER_API_KEY"
    assert r.provider_for("qwen3.7-plus")["envKey"] == "DASHSCOPE_API_KEY"


def test_apply_model_openrouter(qhome):
    s = r.apply_model(settings(qhome), "vendor/a:free")
    assert s["model"] == {"name": "vendor/a:free", "baseUrl": OR_URL}
    assert s["modelProviders"]["openai"] == [
        {"id": "vendor/a:free", "name": "vendor/a:free", "envKey": "OPENROUTER_API_KEY", "baseUrl": OR_URL}
    ]


def test_apply_model_switch_back_to_dashscope_keeps_right_url(qhome):
    s = r.apply_model(settings(qhome), "vendor/a:free")
    s = r.apply_model(s, "qwen3.7-plus")
    entry = s["modelProviders"]["openai"][0]
    assert entry["baseUrl"] == DS_URL and entry["envKey"] == "DASHSCOPE_API_KEY"
    assert s["model"]["baseUrl"] == DS_URL


def test_apply_model_without_registry_falls_back_to_first_entry(qhome, monkeypatch, tmp_path):
    monkeypatch.setattr(r, "PROVIDERS_FILE", tmp_path / "missing.json")
    s = r.apply_model(settings(qhome), "qwen-max")
    entry = s["modelProviders"]["openai"][0]
    assert entry == {"id": "qwen-max", "name": "qwen-max", "envKey": "DASHSCOPE_API_KEY", "baseUrl": DS_URL}


def test_apply_model_keeps_other_settings(qhome):
    s = settings(qhome)
    s["hooks"] = {"Stop": []}
    s["modelProviders"]["anthropic"] = [{"id": "x"}]
    out = r.apply_model(s, "vendor/b:free")
    assert out["hooks"] == {"Stop": []}
    assert out["modelProviders"]["anthropic"] == [{"id": "x"}]


def test_maybe_rotate_below_threshold_stays(qhome, monkeypatch):
    models = r.load_models(r.DEFAULT_MODELS, False)
    monkeypatch.setattr(r, "measure", lambda model, since: 10)
    info = r.maybe_rotate(models, 100, dry=False)
    assert info["rotated"] is False
    assert info["model"] == "vendor/a:free"
    assert settings(qhome)["model"]["name"] == "vendor/a:free"


def test_maybe_rotate_over_threshold_moves_to_next_and_writes_state(qhome, monkeypatch):
    models = r.load_models(r.DEFAULT_MODELS, False)
    s = r.apply_model(settings(qhome), "vendor/a:free")
    r.atomic_write(r.SETTINGS, s)
    monkeypatch.setattr(r, "measure", lambda model, since: 500)
    info = r.maybe_rotate(models, 100, dry=False)
    assert info["rotated"] is True and info["from"] == "vendor/a:free" and info["model"] == "vendor/b:free"
    s = settings(qhome)
    assert s["model"]["name"] == "vendor/b:free"
    assert s["modelProviders"]["openai"][0]["envKey"] == "OPENROUTER_API_KEY"
    state = json.loads(r.STATE.read_text())
    assert state["model"] == "vendor/b:free" and state["index"] == 1 and state["prev"] == "vendor/a:free"


def test_maybe_rotate_wraps_around(qhome, monkeypatch):
    models = r.load_models(r.DEFAULT_MODELS, False)
    r.atomic_write(r.SETTINGS, r.apply_model(settings(qhome), "vendor/c:free"))
    monkeypatch.setattr(r, "measure", lambda model, since: 500)
    assert r.maybe_rotate(models, 100, dry=False)["model"] == "vendor/a:free"


def test_maybe_rotate_dry_run_does_not_write(qhome, monkeypatch):
    models = r.load_models(r.DEFAULT_MODELS, False)
    r.atomic_write(r.SETTINGS, r.apply_model(settings(qhome), "vendor/a:free"))
    monkeypatch.setattr(r, "measure", lambda model, since: 500)
    info = r.maybe_rotate(models, 100, dry=True)
    assert info["rotated"] is True
    assert settings(qhome)["model"]["name"] == "vendor/a:free"


def test_rotate_to_specific_model(qhome):
    models = r.load_models(r.DEFAULT_MODELS, False)
    s = settings(qhome)
    st = r.load_state(models, s)
    r.rotate_to(s, models, st, "vendor/c:free")
    assert settings(qhome)["model"]["name"] == "vendor/c:free"
    assert json.loads(r.STATE.read_text())["index"] == 2


def test_no_proxy_includes_localhost():
    for key in ("NO_PROXY", "no_proxy"):
        parts = os.environ[key].split(",")
        assert "127.0.0.1" in parts and "localhost" in parts


def test_ensure_no_proxy_is_idempotent(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "example.com")
    monkeypatch.setenv("no_proxy", "")
    r._ensure_no_proxy()
    r._ensure_no_proxy()
    assert os.environ["NO_PROXY"] == "example.com,127.0.0.1,localhost"
    assert os.environ["no_proxy"] == "127.0.0.1,localhost"
