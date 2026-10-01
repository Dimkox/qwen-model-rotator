"""Wrapper lifecycle (signals, orphans) and polling cost."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import rotate as r

ROOT = Path(__file__).resolve().parent.parent
TEST_MARKER = "QWEN_ROT_TEST_WRAPPER_PID"

# fake `qwen`: writes its pid and a grandchild's pid (the grandchild ignores
# SIGHUP/SIGINT like cli.js), then sleeps or exits after FAKE_QWEN_EXIT seconds
FAKE_QWEN = r'''#!/usr/bin/env python3
import os, subprocess, sys, time
if "sessions" in sys.argv:
    sys.exit(0)
out = os.environ.get("FAKE_QWEN_OUT")
child = subprocess.Popen([sys.executable, "-c",
    "import signal, time\n"
    "signal.signal(signal.SIGHUP, signal.SIG_IGN)\n"
    "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
    "while True: time.sleep(0.1)\n"])
if out:
    with open(out, "w") as f:
        f.write(f"{os.getpid()} {child.pid}\n")
ex = float(os.environ.get("FAKE_QWEN_EXIT", "0"))
t0 = time.time()
while not ex or time.time() - t0 < ex:
    time.sleep(0.05)
'''


def wait_for(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return pred()


@pytest.fixture
def fakebin(tmp_path):
    b = tmp_path / "bin"
    b.mkdir()
    q = b / "qwen"
    q.write_text(FAKE_QWEN)
    q.chmod(0o755)
    return b


def start_wrapper(qhome, fakebin, tmp_path, **extra_env):
    out = tmp_path / "pids.txt"
    env = dict(os.environ)
    env.update({
        "PATH": f"{fakebin}:{env.get('PATH', '')}",
        "QWEN_ROT_MARKER": TEST_MARKER,
        "QWEN_ROT_LOG": str(tmp_path / "wrap.log"),
        "QWEN_ROT_TICK": "0.1",
        "FAKE_QWEN_OUT": str(out),
        **extra_env,
    })
    env.pop("QWEN_HOME", None)
    w = subprocess.Popen([sys.executable, str(ROOT / "rotate.py"), "--dir", str(qhome),
                          "--models", str(r.DEFAULT_MODELS), "wrap", "--"],
                         env=env, cwd=str(tmp_path), stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert wait_for(lambda: out.is_file() and len(out.read_text().split()) == 2, 10)
    qpid, child = map(int, out.read_text().split())
    return w, qpid, child


def kill_quiet(*pids):
    for p in pids:
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.parametrize("sig", [signal.SIGHUP, signal.SIGTERM])
def test_wrapper_signal_stops_whole_tree(qhome, fakebin, tmp_path, sig):
    """Regression: terminal/SSH closed -> SIGHUP killed only the wrapper, qwen trees kept running."""
    w, qpid, child = start_wrapper(qhome, fakebin, tmp_path)
    try:
        assert r.pid_alive(qpid) and r.pid_alive(child)
        w.send_signal(sig)
        assert w.wait(15) == 128 + sig
        assert not r.pid_alive(qpid) and not r.pid_alive(child)
        assert f"STOP {signal.Signals(sig).name}" in (tmp_path / "wrap.log").read_text()
    finally:
        kill_quiet(w.pid, qpid, child)


def test_wrapper_exit_kills_reparented_leftovers(qhome, fakebin, tmp_path):
    """qwen exits by itself but its child lives on (reparented): finally-cleanup kills it."""
    w, qpid, child = start_wrapper(qhome, fakebin, tmp_path, FAKE_QWEN_EXIT="0.8")
    try:
        assert w.wait(15) == 0
        assert not r.pid_alive(child)
        assert "CLEAN leftovers of this wrapper" in (tmp_path / "wrap.log").read_text()
    finally:
        kill_quiet(w.pid, qpid, child)


def test_child_env_has_wrapper_marker(qhome, fakebin, tmp_path):
    w, qpid, child = start_wrapper(qhome, fakebin, tmp_path)
    try:
        for p in (qpid, child):
            assert r.proc_marker(p) == (w.pid, r.proc_start(w.pid))
    finally:
        w.terminate()
        w.wait(15)
        kill_quiet(w.pid, qpid, child)


def test_orphans_of_sigkilled_wrapper_cleaned_on_next_start(qhome, fakebin, tmp_path):
    w, qpid, child = start_wrapper(qhome, fakebin, tmp_path)
    try:
        w.kill()                      # no chance to clean up
        w.wait(5)
        time.sleep(0.3)
        assert r.pid_alive(qpid) and r.pid_alive(child)
        cleaned = r.clean_orphans()   # what a new wrapper does first
        assert {qpid, child} <= set(cleaned)
        assert wait_for(lambda: not r.pid_alive(qpid) and not r.pid_alive(child))
    finally:
        kill_quiet(qpid, child)


def _spawn_marked(env_extra):
    env = dict(os.environ)
    env.update(env_extra)
    p = subprocess.Popen([sys.executable, "-c", "import time\nwhile True: time.sleep(0.1)"], env=env)
    time.sleep(0.3)
    return p


def test_clean_orphans_only_kills_processes_of_dead_wrappers(qhome):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    me, start = os.getpid(), r.proc_start(os.getpid())
    live = _spawn_marked({TEST_MARKER: str(me), f"{TEST_MARKER}_START": start})
    orphan = _spawn_marked({TEST_MARKER: str(dead.pid), f"{TEST_MARKER}_START": "1"})
    reused = _spawn_marked({TEST_MARKER: str(me), f"{TEST_MARKER}_START": "1"})   # pid reused by someone else
    plain = _spawn_marked({})
    other_key = _spawn_marked({"QWEN_ROT_OTHER_PID": str(dead.pid)})
    procs = (live, orphan, reused, plain, other_key)
    try:
        cleaned = r.clean_orphans()
        assert orphan.pid in cleaned and reused.pid in cleaned
        assert wait_for(lambda: orphan.poll() is not None and reused.poll() is not None)
        for p in (live, plain, other_key):
            assert p.poll() is None and p.pid not in cleaned
    finally:
        for p in procs:
            p.kill()
            p.wait()


def test_marker_ignored_when_env_unreadable_or_missing():
    assert r.proc_marker(os.getpid()) is None or r.proc_marker(os.getpid())[0] != os.getpid()
    assert r.proc_marker(999_999_999) is None


# ---- polling cost ------------------------------------------------------------

@pytest.fixture
def inproc_wrap(qhome, fakebin, monkeypatch, tmp_path):
    monkeypatch.setattr(r, "find_qwen", lambda: str(fakebin / "qwen"))
    monkeypatch.setattr(r, "latest_session", lambda cwd=None: None)
    monkeypatch.setattr(r, "POLL", 0.3)
    monkeypatch.setattr(r, "TICK", 0.05)
    monkeypatch.setenv("FAKE_QWEN_EXIT", "1.6")
    calls = []
    monkeypatch.setattr(r, "measure", lambda model, since: calls.append(model) or 10)
    return calls


def test_wrapper_never_measures_openrouter_models(inproc_wrap, qhome):
    """Regression: wrapper burnt ~18% CPU re-parsing a 6.5 MB chat log every 4 s
    although OpenRouter models are not token-limited."""
    models = r.load_models(r.DEFAULT_MODELS, False)
    r.atomic_write(r.SETTINGS, r.apply_model(json.loads(r.SETTINGS.read_text()), "vendor/a:free"))
    assert r.cmd_wrap(models, 100_000, []) == 0
    assert inproc_wrap == []


def test_wrapper_polls_token_limited_models_at_poll_interval(inproc_wrap, qhome, ds_models):
    r.atomic_write(r.SETTINGS, r.apply_model(json.loads(r.SETTINGS.read_text()), "qwen-a"))
    assert r.cmd_wrap(ds_models, 100_000, []) == 0
    # 1 check at launch + one per POLL (0.3 s) during the 1.6 s run, not one per TICK
    assert 3 <= len(inproc_wrap) <= 8


def test_default_poll_interval_is_relaxed():
    assert r.POLL >= 15 or os.environ.get("QWEN_ROT_POLL")


def test_wrapper_restores_signal_handlers(inproc_wrap, qhome):
    before = signal.getsignal(signal.SIGHUP)
    models = r.load_models(r.DEFAULT_MODELS, False)
    r.cmd_wrap(models, 100_000, [])
    assert signal.getsignal(signal.SIGHUP) == before
