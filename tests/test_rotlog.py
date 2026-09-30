import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import rotate as r
import rotlog

ROOT = Path(__file__).resolve().parent.parent


def test_lines_are_tagged_by_source(isolated_log):
    rotlog.log("rotator", "ROTATE a -> b")
    rotlog.log("proxy", "FAIL a 429 -> next")
    text = isolated_log.read_text()
    assert "[rotator] ROTATE a -> b" in text and "[proxy] FAIL a 429 -> next" in text


def test_read_filters_by_source_and_tail(isolated_log):
    for i in range(5):
        rotlog.log("rotator", f"r{i}")
        rotlog.log("proxy", f"p{i}")
    assert [l.split("] ")[1] for l in rotlog.read("proxy")] == ["p0", "p1", "p2", "p3", "p4"]
    assert [l.split("] ")[1] for l in rotlog.read("rotator", 2)] == ["r3", "r4"]
    assert len(rotlog.read()) == 10


def test_rotates_and_stays_under_cap(isolated_log, monkeypatch):
    monkeypatch.setattr(rotlog, "LOG_MAX_BYTES", 2000)
    monkeypatch.setattr(rotlog, "LOG_BACKUPS", 2)
    for i in range(500):
        rotlog.log("proxy", f"FAIL vendor/a:free 429 line {i} " + "x" * 40)
    files = sorted(p.name for p in isolated_log.parent.glob("rotator.log*") if not p.name.endswith(".lock"))
    assert files == ["rotator.log", "rotator.log.1", "rotator.log.2"]
    assert all((isolated_log.parent / f).stat().st_size <= 2000 for f in files)
    assert "line 499" in isolated_log.read_text()


def test_read_spans_rotated_files_in_order(isolated_log, monkeypatch):
    monkeypatch.setattr(rotlog, "LOG_MAX_BYTES", 300)
    monkeypatch.setattr(rotlog, "LOG_BACKUPS", 3)
    for i in range(12):
        rotlog.log("rotator", f"event {i:02d} " + "y" * 20)
    got = [int(l.split("event ")[1][:2]) for l in rotlog.read("rotator")]
    assert got == sorted(got) and got[-1] == 11 and len(got) > 3


def test_default_cap_is_50mb():
    assert rotlog.LOG_MAX_BYTES * (rotlog.LOG_BACKUPS + 1) == 50 * 1024 * 1024


def _writer(path, source, n, max_bytes):
    rotlog.LOG = Path(path)
    rotlog.LOG_MAX_BYTES = max_bytes
    for i in range(n):
        rotlog.log(source, f"{source}-{i:04d} " + "z" * 30)


def test_concurrent_processes_do_not_lose_or_tear_lines(isolated_log):
    isolated_log.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_writer, args=(str(isolated_log), s, 300, 10**7)) for s in ("rotator", "proxy")]
    for p in procs:
        p.start()
    for p in procs:
        p.join(30)
    lines = isolated_log.read_text().splitlines()
    assert len(lines) == 600
    assert all(l.endswith("z" * 30) for l in lines)
    assert len(rotlog.read("proxy")) == 300 and len(rotlog.read("rotator")) == 300


def test_concurrent_rotation_keeps_cap(isolated_log):
    isolated_log.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_writer, args=(str(isolated_log), s, 400, 3000)) for s in ("rotator", "proxy")]
    for p in procs:
        p.start()
    for p in procs:
        p.join(30)
    files = [p for p in isolated_log.parent.glob("rotator.log*") if not p.name.endswith(".lock")]
    assert len(files) <= rotlog.LOG_BACKUPS + 1
    assert all(p.stat().st_size <= 3000 + 200 for p in files)


def test_rotator_logs_rotation(qhome, monkeypatch, isolated_log):
    models = r.load_models(r.DEFAULT_MODELS, False)
    r.atomic_write(r.SETTINGS, r.apply_model(json.loads(r.SETTINGS.read_text()), "vendor/a:free"))
    monkeypatch.setattr(r, "measure", lambda model, since: 500)
    r.maybe_rotate(models, 100, dry=False)
    assert rotlog.read("rotator")[-1].endswith("[rotator] ROTATE vendor/a:free -> vendor/b:free (500/100 tok)")
    assert rotlog.read("proxy") == []


def test_log_subcommand_filters(tmp_path):
    log = tmp_path / "rotator.log"
    env_code = (
        "import sys; sys.path.insert(0, %r); import rotlog; "
        "rotlog.log('rotator','R1'); rotlog.log('proxy','P1'); rotlog.log('proxy','P2')" % str(ROOT)
    )
    env = {"QWEN_ROT_LOG": str(log), "PATH": "/usr/bin:/bin"}
    subprocess.run([sys.executable, "-c", env_code], check=True, env=env)
    out = subprocess.run([sys.executable, str(ROOT / "rotate.py"), "--dir", str(tmp_path), "log", "--source", "proxy"],
                         check=True, env=env, capture_output=True, text=True).stdout.splitlines()
    assert [l.split("] ")[1] for l in out] == ["P1", "P2"]
    out = subprocess.run([sys.executable, str(ROOT / "rotate.py"), "--dir", str(tmp_path), "log", "-n", "1"],
                         check=True, env=env, capture_output=True, text=True).stdout.splitlines()
    assert out[0].endswith("[proxy] P2")
