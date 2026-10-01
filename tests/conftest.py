import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import rotate as r  # noqa: E402
import rotlog  # noqa: E402

DS_URL = "https://dashscope.example/compatible-mode/v1"
OR_URL = "http://127.0.0.1:18790/v1"


@pytest.fixture
def qhome(tmp_path, monkeypatch):
    """Isolated QWEN_HOME with settings, models list and providers registry."""
    home = tmp_path / "qwen"
    home.mkdir()
    (home / "settings.json").write_text(json.dumps({
        "model": {"name": "qwen3.7-plus", "baseUrl": DS_URL},
        "modelProviders": {"openai": [
            {"id": "qwen3.7-plus", "name": "qwen3.7-plus", "baseUrl": DS_URL, "envKey": "DASHSCOPE_API_KEY"}
        ]},
    }))
    models = tmp_path / "models.txt"
    models.write_text("# comment\nvendor/a:free\nvendor/b:free\nvendor/c:free\n")
    providers = tmp_path / "providers.json"
    providers.write_text(json.dumps({
        "dashscope": {"baseUrl": DS_URL, "envKey": "DASHSCOPE_API_KEY"},
        "openrouter": {"baseUrl": OR_URL, "envKey": "OPENROUTER_API_KEY"},
    }))
    monkeypatch.setattr(r, "DEFAULT_MODELS", models)
    monkeypatch.setattr(r, "PROVIDERS_FILE", providers)
    monkeypatch.delenv("QWEN_RUNTIME_DIR", raising=False)
    r.set_paths(home)
    return home


@pytest.fixture(autouse=True)
def isolated_log(tmp_path, monkeypatch):
    """Never touch the real rotator.log from tests."""
    log = tmp_path / "logs" / "rotator.log"
    monkeypatch.setattr(rotlog, "LOG", log)
    return log


@pytest.fixture
def ds_models(qhome, tmp_path, monkeypatch):
    """Token-limited (DashScope) models list; token rotation applies only to these."""
    p = tmp_path / "models-ds.txt"
    p.write_text("qwen-a\nqwen-b\nqwen-c\n")
    monkeypatch.setattr(r, "DEFAULT_MODELS", p)
    return r.load_models(p, False)


@pytest.fixture(autouse=True)
def test_marker(monkeypatch):
    """Tests never touch real wrapper-marked processes (QWEN_ROT_WRAPPER_PID)."""
    monkeypatch.setattr(r, "MARKER", "QWEN_ROT_TEST_WRAPPER_PID")
    return "QWEN_ROT_TEST_WRAPPER_PID"
