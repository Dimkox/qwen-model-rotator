"""Regression: qwen = cli-entry.js -> cli.js; the child ignored Ctrl-C and outlived
the parent, so every restart left another qwen drawing on the same terminal."""
import subprocess
import sys
import time

import rotate as r

PARENT = r'''
import signal, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", {child!r}])
print(child.pid, flush=True)
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))   # parent dies at once, child stays
signal.signal(signal.SIGINT, lambda *a: sys.exit(0))
while True:
    time.sleep(0.1)
'''

CHILD_IGNORES_INT = r'''
import signal, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
while True:
    time.sleep(0.1)
'''

CHILD_IGNORES_ALL = r'''
import signal, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
while True:
    time.sleep(0.1)
'''


def spawn(child_code):
    proc = subprocess.Popen([sys.executable, "-c", PARENT.format(child=child_code)], stdout=subprocess.PIPE, text=True)
    child = int(proc.stdout.readline())
    time.sleep(0.3)
    return proc, child


def test_stop_proc_kills_child_that_outlives_parent():
    proc, child = spawn(CHILD_IGNORES_INT)
    assert r.pid_alive(child)
    r.stop_proc(proc, timeout=3)
    assert proc.poll() is not None
    assert not r.pid_alive(child)


def test_stop_proc_escalates_to_sigkill():
    proc, child = spawn(CHILD_IGNORES_ALL)
    t0 = time.time()
    r.stop_proc(proc, timeout=1)
    assert not r.pid_alive(child) and proc.poll() is not None
    assert time.time() - t0 < 6


def test_descendants_finds_grandchildren():
    proc, child = spawn(CHILD_IGNORES_INT)
    try:
        assert child in r.descendants(proc.pid)
    finally:
        r.stop_proc(proc, timeout=2)


def test_pid_alive_false_for_dead_and_zombie():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    time.sleep(0.5)                 # exited but not reaped yet -> zombie
    assert r.pid_alive(p.pid) is False
    p.wait()
    assert r.pid_alive(p.pid) is False
