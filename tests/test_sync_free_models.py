import json
from pathlib import Path

import pytest

import sync_free_models as syncer


def item(ident, *, prompt="0", completion="0", tools=True, context=32768):
    return {"id": ident, "pricing": {"prompt": prompt, "completion": completion},
            "supported_parameters": ["tools"] if tools else [], "context_length": context}


class Response:
    status = 200

    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps({"data": self.data}).encode()


def test_fetch_filters_free_tools_context_and_price():
    rows = [item("a/x:free"), item("b/x:free", prompt="0.0001"), item("c/x:free", tools=False),
            item("d/x:free", context=32767), item("e/x")]
    assert syncer.fetch_models(opener=lambda *a, **k: Response(rows)) == ["a/x:free"]


def test_sync_preserves_existing_order_appends_new_and_removes_missing(tmp_path):
    (tmp_path / "models-openrouter.txt").write_text("b/x:free\na/x:free\nold/x:free\n")
    (tmp_path / "models.txt").write_text("b/x:free\na/x:free\nold/x:free\n")
    added, removed = syncer.sync(tmp_path, models=["a/x:free", "b/x:free", "c/x:free"])
    assert (tmp_path / "models-openrouter.txt").read_text() == "b/x:free\na/x:free\nc/x:free\n"
    assert (tmp_path / "models.txt").read_text() == "b/x:free\na/x:free\nc/x:free\n"
    assert added == ["c/x:free"] and removed == ["old/x:free"]


def test_deny_list_is_never_added(tmp_path):
    (tmp_path / "models-deny.txt").write_text("b/x:free\n")
    (tmp_path / "models-openrouter.txt").write_text("a/x:free\n")
    (tmp_path / "models.txt").write_text("a/x:free\n")
    syncer.sync(tmp_path, models=["a/x:free", "b/x:free", "c/x:free", "d/x:free"])
    assert "b/x:free" not in (tmp_path / "models-openrouter.txt").read_text()
    assert "b/x:free" not in (tmp_path / "models.txt").read_text()


@pytest.mark.parametrize("models", [[], ["a/x:free", "b/x:free"]])
def test_empty_or_too_small_result_leaves_files_untouched(tmp_path, models):
    for name in ("models-openrouter.txt", "models.txt"):
        (tmp_path / name).write_text("original\n")
    with pytest.raises(ValueError):
        syncer.sync(tmp_path, models=models)
    assert (tmp_path / "models-openrouter.txt").read_text() == "original\n"
    assert (tmp_path / "models.txt").read_text() == "original\n"


def test_http_error_leaves_files_untouched(tmp_path, monkeypatch):
    import urllib.error

    class ErrorResponse:
        status = 503
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    monkeypatch.setattr(syncer.urllib.request, "urlopen", lambda *a, **k: ErrorResponse())
    (tmp_path / "models-openrouter.txt").write_text("original\n")
    (tmp_path / "models.txt").write_text("original\n")
    with pytest.raises(ValueError, match="503"):
        syncer.sync(tmp_path)
    assert (tmp_path / "models-openrouter.txt").read_text() == "original\n"
    assert (tmp_path / "models.txt").read_text() == "original\n"
