"""Loading generated files and running them under the watchdog."""

from __future__ import annotations

import os
import py_compile
import signal
import sys
import time

import pytest

from pyrualean import LiberoRobot, PolicyLoadError, load_policy, run_policy
from pyrualean.runner import run_host


def _write(tmp_path, name, body):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def test_two_codebases_with_the_same_module_name_do_not_collide(tmp_path):
    first = _write(tmp_path / "gen1", "policy.py", "def run(robo):\n    return 'one'\n")
    second = _write(tmp_path / "gen2", "policy.py", "def run(robo):\n    return 'two'\n")
    assert load_policy(first)(None) == "one"
    assert load_policy(second)(None) == "two"
    assert load_policy(first)(None) == "one"


def test_missing_entrypoint_and_import_errors_are_load_errors(tmp_path):
    with pytest.raises(PolicyLoadError, match="callable 'run'"):
        load_policy(_write(tmp_path, "nope.py", "x = 1\n"))
    with pytest.raises(PolicyLoadError, match="importing"):
        load_policy(_write(tmp_path, "bad.py", "import definitely_missing_module\n"))
    with pytest.raises(PolicyLoadError):
        load_policy(tmp_path / "absent.py")


def test_run_policy_reports_completion_errors_and_finish(robo, backend):
    def ok(r):
        r.move_to([0.05, -0.10, 0.6])

    def boom(r):
        raise RuntimeError("boom")

    def finishes(r):
        r.move_to([0.05, -0.10, 0.6])
        r.pi0_pick("pick up the black bowl")
        r.set_gripper(1)
        r.move_to([0.05, 0.20, 0.55], gripper=1)
        r.release()
        r.move_to([0.0, 0.0, 0.68])  # raises EpisodeFinished("terminated")

    assert run_policy(ok, robo).status == "completed"
    outcome = run_policy(boom, robo)
    assert outcome.status == "error" and outcome.error_type == "RuntimeError"
    assert "boom" in (outcome.traceback or "")
    outcome = run_policy(finishes, robo)
    assert outcome.status == "finished" and outcome.reason == "terminated"
    assert backend.solved()


def test_run_policy_timeout_stops_a_busy_policy(backend):
    robo = LiberoRobot(backend)

    def forever(r):
        while True:
            r.set_gripper(1, steps=1)
            time.sleep(0.01)

    started = time.perf_counter()
    outcome = run_policy(forever, robo, timeout_s=0.3)
    assert outcome.status == "timeout"
    assert time.perf_counter() - started < 5
    assert backend.cancelled


def test_policy_except_exception_cannot_swallow_episode_finished(robo):
    def stubborn(r):
        r.move_to([0.05, -0.10, 0.6])
        r.pi0_pick("pick up the black bowl")
        r.set_gripper(1)
        r.move_to([0.05, 0.20, 0.55], gripper=1)
        r.release()
        for _ in range(3):
            try:
                r.move_to([0.0, 0.0, 0.68])
            except Exception:
                pass

    outcome = run_policy(stubborn, robo)
    assert outcome.status == "finished"


def test_load_policy_uses_source_even_with_timestamp_valid_bytecode(tmp_path):
    policy = _write(tmp_path, "policy.py", "def run(robo):\n    return 'one'\n")
    py_compile.compile(str(policy), doraise=True)
    original = policy.stat()
    policy.write_text("def run(robo):\n    return 'two'\n", encoding="utf-8")
    os.utime(policy, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert policy.stat().st_size == original.st_size
    assert load_policy(policy)(None) == "two"


def test_load_policy_preserves_source_encoding(tmp_path):
    policy = tmp_path / "encoded.py"
    policy.write_bytes("# coding: latin-1\ndef run(robo):\n    return 'café'\n".encode("latin-1"))
    assert load_policy(policy)(None) == "café"


@pytest.mark.skipif(os.name == "nt", reason="run_host process groups use POSIX signals")
def test_run_host_kills_descendants_that_ignore_sigterm(tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    child = _write(
        tmp_path,
        "child.py",
        "import os, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
        "time.sleep(30)\n",
    )
    host = _write(
        tmp_path,
        "host.py",
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, sys.argv[1], sys.argv[2]])\n"
        "while not __import__('os').path.exists(sys.argv[2]): time.sleep(0.01)\n"
        "time.sleep(30)\n",
    )

    try:
        returncode = run_host(
            [sys.executable, str(host), str(child), str(pid_file)], timeout_s=1.0, grace_s=0.2
        )
        child_pid = int(pid_file.read_text(encoding="utf-8"))
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.01)
        else:
            pytest.fail("run_host left a SIGTERM-ignoring descendant alive")
        assert returncode == -signal.SIGTERM
    finally:
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text(encoding="utf-8")), signal.SIGKILL)
            except ProcessLookupError:
                pass
