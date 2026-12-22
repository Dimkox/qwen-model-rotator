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


def test_real_lists_keep_comments_and_manual_entries_without_restoring_denied_models(tmp_path):
    fixtures = Path(__file__).parent / "fixtures" / "curated-models"
    originals = {}
    for name in ("models-openrouter.txt", "models.txt"):
        originals[name] = (fixtures / name).read_bytes()
        (tmp_path / name).write_bytes(originals[name])
    deny_file = Path(syncer.__file__).parent / "models-deny.txt"
    if deny_file.exists():
        (tmp_path / deny_file.name).write_bytes(deny_file.read_bytes())
    denied = (
        "qwen/qwen3.8-27b:free", "thinkingmachines/inkling:free",
        "thinkingmachines/inkling-small:free", "google/gemma-4-26b-a4b-it:free",
        "google/gemma-4-31b-it:free", "google/gemma-4-new:free",
        "nvidia/nemotron-3.5-lightning:free", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        "poolside/laguna-xs-2.1:free", "liquid/lfm-2.5-2.6b:free",
    )
    eligible = [
        "nvidia/nemotron-3-ultra-550b-a55b:free", "poolside/laguna-s-2.1:free",
        "cohere/north-mini-code:free", "example/new:free",
    ]
    syncer.sync(tmp_path, models=eligible + list(denied))
    for name, old in originals.items():
        new = (tmp_path / name).read_bytes()
        assert [x for x in new.splitlines() if x.startswith(b"#")] == [
            x for x in old.splitlines() if x.startswith(b"#")
        ]
        lines = new.decode("utf-8").splitlines()
        assert "openrouter/free" in lines
        assert lines[-1] == "example/new:free"
        assert not set(denied).intersection(lines)
    catalog = (tmp_path / "models-openrouter.txt").read_bytes()
    assert catalog.splitlines()[1] == b"stealth/space-bunny-alpha"


def test_comment_exclusions_are_shared_without_reformatting_crlf(tmp_path):
    original = b"# manually removed: vendor/blocked:free\r\nrouter/custom  \r\n"
    (tmp_path / "models.txt").write_bytes(original)
    (tmp_path / "models-openrouter.txt").write_bytes(b"router/catalog\r\n")
    syncer.sync(tmp_path, models=["a/x:free", "b/x:free", "c/x:free", "vendor/blocked:free"])
    assert (tmp_path / "models.txt").read_bytes() == original + b"a/x:free\r\nb/x:free\r\nc/x:free\r\n"
    assert (tmp_path / "models-openrouter.txt").read_bytes() == b"router/catalog\r\na/x:free\r\nb/x:free\r\nc/x:free\r\n"


def test_update_command_refreshes_only_the_requested_staging_directory(tmp_path, monkeypatch, capsys):
    source = tmp_path / 'source'
    stage = tmp_path / 'stage'
    source.mkdir()
    stage.mkdir()
    for directory in (source, stage):
        for name in ('models.txt', 'models-openrouter.txt'):
            (directory / name).write_text('b/x:free\na/x:free\nold/x:free\n')
    (stage / 'models-deny.txt').write_text('blocked/x:free\n')
    monkeypatch.setattr(syncer, 'ROOT', source)
    calls = []

    def fetch():
        calls.append(True)
        return ['a/x:free', 'b/x:free', 'new/x:free', 'blocked/x:free']

    monkeypatch.setattr(syncer, 'fetch_models', fetch)
    assert syncer.main(['--root', str(stage)]) == 0
    assert calls == [True]
    for name in ('models.txt', 'models-openrouter.txt'):
        assert (source / name).read_text() == 'b/x:free\na/x:free\nold/x:free\n'
        assert (stage / name).read_text() == 'b/x:free\na/x:free\nnew/x:free\n'
    assert 'added 1' in capsys.readouterr().out


def test_update_command_retains_last_working_cache_on_fetch_failure(tmp_path, monkeypatch, capsys):
    for name in ('models.txt', 'models-openrouter.txt'):
        (tmp_path / name).write_bytes(b'a/x:free\n')

    def fail():
        raise ValueError('catalog unavailable')

    monkeypatch.setattr(syncer, 'fetch_models', fail)
    assert syncer.main(['--root', str(tmp_path)]) == 1
    for name in ('models.txt', 'models-openrouter.txt'):
        assert (tmp_path / name).read_bytes() == b'a/x:free\n'
    assert 'catalog unavailable' in capsys.readouterr().err
