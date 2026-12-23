"""Single-slot Arena validation. Run the scripted control before the real policy."""

import json
import os
import shutil
import signal
import ssl
import subprocess
import sys
import time
from contextlib import chdir
from pathlib import Path

import httpx

from pyrualean import play
from pyrualean.hosts.chansey import Endpoint
from pyrualean.hosts.xpolicylab_robodojo import Cell
from pyrualean.qwen_layout import format_tool_call


def wait_ready(probe, timeout=1200):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return probe()
        except RuntimeError:
            time.sleep(5)
    raise TimeoutError("readiness deadline expired")


def scripted():
    code = """print(robo.locate('the cube').found)
print(robo.move_to([0.25, 0.0, 0.95], arm='right', pitch=45).reached)
print(robo.state(0).step, robo.state().step)
robo.show()"""
    replies = iter(
        [
            format_tool_call("python", {"code": code}),
            format_tool_call("finish", {"status": "success", "summary": "Moved the arm"}),
        ]
    )

    def post(url, body, timeout_s):
        message = {"role": "assistant", "content": next(replies)}
        return 200, {"choices": [{"message": message, "finish_reason": "stop"}]}

    return post


def run_child(endpoint, label, base, output):
    client = endpoint.connect()

    class Prepared(Endpoint):
        def connect(self):
            return client

    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    assert not os.access("/auth/token", os.R_OK)
    options = dict(play.EVAL_OPENAI_OPTIONS)
    if label == "control":
        options["transport"] = scripted()
    with chdir("/tmp"):
        result = play.play_episode(
            Cell("arx_x5", "stack_blocks", 3),
            output,
            model="scripted" if label == "control" else "PyRUA-Coder-1.0",
            base_url=base,
            robot="robodojo_xpl",
            max_attempts=1,
            openai_options=options,
            boot_options={"chansey": Prepared(endpoint.url, endpoint.pins), "eval_seed": 0},
        )
    print(
        label,
        json.dumps(
            {
                key: result.get(key)
                for key in ("status", "error", "ending", "env_steps", "total_wall_s", "tool_turns")
            }
        ),
    )
    sys.exit(0 if result["status"] in ("completed", "call_budget") else 2)


def main():
    name = sys.argv[1]
    url = f"https://{name}:8090"
    base = f"http://{name}-policy:30000/v1"
    endpoint = Endpoint(url, Path("/app/eval/chansey/live.json"), Path("/auth"))
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    health = wait_ready(endpoint.health)
    print("Chansey ready", health)
    with httpx.Client(verify=ssl.create_default_context(cafile="/auth/cert"), trust_env=False) as client:
        assert client.get(url + "/health").status_code == 401
    for label in ("control", "policy", "repeat"):
        if label == "policy":

            def check():
                try:
                    httpx.get(base + "/models", timeout=5, trust_env=False).raise_for_status()
                except httpx.HTTPError:
                    raise RuntimeError from None

            wait_ready(check)
            subprocess.run([sys.executable, "/app/serve/check_server.py", "--base-url", base], check=True)
        # Read the mounted secret as root, then drop privileges for the entire
        # episode. Each child gets one immutable attempt and a fresh sandbox.
        output = Path("/tmp") / label
        output.mkdir()
        os.chown(output, 65534, 65534)
        pid = os.fork()
        if pid == 0:
            run_child(endpoint, label, base, output)
        try:
            status = os.waitpid(pid, 0)[1]
        except KeyboardInterrupt:
            os.kill(pid, signal.SIGTERM)
            os.waitpid(pid, 0)
            raise
        shutil.copytree(output, Path("/output") / label, symlinks=True)
        if status:
            raise RuntimeError(f"{label} failed")
        assert endpoint.health()["capacity"]["available"] == 1
        result = json.loads((output / "result.json").read_text())
        if label == "control":
            assert result["env_steps"] > 1 and not result["ending"]["success"]
        elif result["ending"]["success"]:
            break


if __name__ == "__main__":
    main()
