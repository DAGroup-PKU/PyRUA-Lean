"""Installed-command contracts. Only the local HTTP fixture receives traffic."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from pyrualean.cli import main
from pyrualean.coder import openai_runtime, provider
from pyrualean.coder.evaluation import run


def test_offline_catalog_and_doctor(capsys):
    assert main(["coder", "list", "benchmarks", "--json"]) == 0
    counts = json.loads(capsys.readouterr().out)
    assert counts == dict(libero=200, libero_pro=800, robotwin=245, robolab=240, robodojo=270)
    for command in (["coder", "doctor"], ["doctor", "--profile", "coder"]):
        assert main([*command, "--json"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["ok"] and report["benchmarks"] == counts


@pytest.mark.parametrize("bench", run.BENCHES)
def test_preview_never_claims_an_episode(bench, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(provider.HOSTED_KEY, raising=False)
    out = tmp_path / "run"
    assert (
        main(
            [
                "coder",
                "eval",
                "--bench",
                bench,
                "--dry-run",
                "--every",
                "4",
                "--limit",
                "2",
                "--out",
                str(out),
                "--reclaim",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["count"] == 2 and report["cells"] == run.cells(bench)[::4][:2]
    assert not out.exists()


def test_team_template_and_auth(monkeypatch):
    requests = []

    def transport(key):
        def post(url, body, timeout):
            requests.append((key, url, body))
            return 200, {
                "choices": [{}],
                "usage": {"prompt_tokens": 7629 if len(requests) == 1 else 42},
            }

        return post

    monkeypatch.setattr(openai_runtime, "httpx_transport", transport)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    monkeypatch.delenv(provider.HOSTED_KEY, raising=False)
    with pytest.raises(SystemExit):
        main(["coder", "check-server"])
    assert not requests
    monkeypatch.setenv(provider.HOSTED_KEY, "team-test")
    assert main(["coder", "check-server"]) == 0
    key, url, body = requests[0]
    assert key == "team-test" and url == provider.HOSTED + "/chat/completions"
    assert body["model"] == provider.MODEL and body["chat_template_kwargs"] == {
        "enable_thinking": False
    }
    assert main(["coder", "check-server"]) == 1
    assert main(["coder", "check-server", "--base-url", "http://localhost/v1"]) == 0
    assert requests[-1][0] is None


def test_custom_service(monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":"OK"}}]}')

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv(provider.HOSTED_KEY, "team-test")
    monkeypatch.setenv("MY_KEY", "my-test")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1/"
            assert (
                main(
                    [
                        "coder",
                        "check-server",
                        "--base-url",
                        url,
                        "--model",
                        "custom",
                        "--api-key-env",
                        "MY_KEY",
                    ]
                )
                == 0
            )
        finally:
            server.shutdown()
            thread.join()
    path, auth, body = requests[0]
    assert path == "/v1/chat/completions" and auth == "Bearer my-test"
    assert body["model"] == "custom" and body["max_tokens"] == 1
    assert [p["type"] for p in body["messages"][0]["content"]] == ["text", "image_url", "image_url"]
    assert {tool["function"]["name"] for tool in body["tools"]} == {"finish", "python"}
    assert "separate_reasoning" not in body and "chat_template_kwargs" not in body


def test_batch_resume_and_summary(tmp_path, monkeypatch, capsys):
    out = tmp_path / "run"
    args = [
        "coder",
        "eval",
        "--bench",
        "libero",
        "--out",
        str(out),
        "--base-url",
        "http://localhost/v1",
        "--slots",
        "0:1",
        "--limit",
        "1",
        "--model",
        "model",
        "--api-key-env",
        "MY_KEY",
    ]
    monkeypatch.setenv("MY_KEY", "never-record-me")
    commands = []

    def episode(config, cell, path, url, sam, gpu):
        commands.append(run.play_cmd(config, cell, path, url, sam, gpu))
        return {
            "tag": cell["tag"],
            "status": "completed",
            "solved_within_budget": True,
            "output_tokens": 30,
        }

    monkeypatch.setattr(run, "run_play", episode)
    assert main(args) == main(args) == 0 and len(commands) == 1
    assert main([*args, "--robodojo-policy", "unused"]) == 0 and len(commands) == 1
    cmd = commands[0]
    assert (
        cmd[1:3] == ["-m", "pyrualean.coder.play"]
        and cmd[cmd.index("--wire-format") + 1] == "openai"
    )
    assert "never-record-me" not in (out / "run.json").read_text() + str(cmd)
    capsys.readouterr()
    assert main(["coder", "summarize", str(out), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["success_rate"] == 100 and report["cells"] == 1
    with pytest.raises(SystemExit):
        main([*args, "--model", "changed"])
    assert main(["coder", "summarize", str(out / "missing")]) != 0


def test_robodojo_resume_keeps_policy_but_allows_other_worker_envs(tmp_path, monkeypatch, capsys):
    out = tmp_path / "run"
    args = [
        "coder",
        "eval",
        "--bench",
        "robodojo",
        "--out",
        str(out),
        "--base-url",
        "http://localhost/v1",
        "--model",
        "model",
        "--slots",
        "0:1",
        "--limit",
        "2",
    ]
    calls = []

    def episode(config, cell, path, url, sam, gpu):
        calls.append((config.robodojo_policy, cell["tag"]))
        if len(calls) == 1:
            (out / "STOP").touch()
        return {"tag": cell["tag"], "status": "completed"}

    monkeypatch.setattr(run, "free_mb", lambda gpu: 100000)
    monkeypatch.setattr(run, "run_robodojo", episode)
    assert main(args) == 1
    (out / "STOP").unlink()
    rows = (out / "rows.jsonl").read_bytes()
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        main([*args, "--robodojo-policy", "another"])
    assert exc.value.code == 2 and "--robodojo-policy" in capsys.readouterr().err
    assert (out / "rows.jsonl").read_bytes() == rows
    envs = ["--robodojo-policy-env", "other-policy-env", "--robodojo-eval-env", "other-sim"]
    assert main([*args, *envs]) == 0
    assert calls == [("PyRUA_Lean", cell["tag"]) for cell in run.cells("robodojo")[:2]]

    # An unrecorded policy cannot safely be assumed to be the default.
    metadata = out / "run.json"
    record = json.loads(metadata.read_text())
    del record["robodojo_policy"]
    metadata.write_text(json.dumps(record))
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2 and "--robodojo-policy" in capsys.readouterr().err


@pytest.mark.parametrize(
    "option",
    [
        ["--slots", "0:0"],
        ["--limit", "0"],
        ["--base-url", provider.HOSTED + ",http://localhost/v1"],
        ["--base-url", "http://user:key@localhost/v1"],
        ["--base-url", "https://example.org/v1?key=bad"],
    ],
)
def test_invalid_batch_invocation(option, tmp_path, monkeypatch):
    monkeypatch.setenv(provider.HOSTED_KEY, "test")
    with pytest.raises(SystemExit):
        main(["coder", "eval", "--bench", "libero", "--out", str(tmp_path / "bad"), *option])
    assert not (tmp_path / "bad").exists()


def test_early_failure_keeps_logs_and_can_be_reclaimed(tmp_path, monkeypatch):
    out = tmp_path / "run"
    args = [
        "coder",
        "eval",
        "--bench",
        "libero",
        "--out",
        str(out),
        "--base-url",
        "http://localhost/v1",
        "--attempts",
        "1",
        "--limit",
        "1",
    ]
    outcomes = iter(["boot_error", "completed"])

    def episode(config, cell, path, *rest):
        status = next(outcomes)
        (path / "diagnostic.txt").write_text(status)
        return {"tag": cell["tag"], "status": status}

    monkeypatch.setattr(run, "run_play", episode)
    assert main(args) == 1
    assert main(args) == 1
    assert main([*args, "--reclaim"]) == 0
    assert sorted(f.read_text() for f in (out / "ep").glob("*/diagnostic.txt")) == [
        "boot_error",
        "completed",
    ]
    assert main(args) == 0


def test_xpolicylab_policy_paths_are_distinct():
    from pyrualean.coder.hosts import xpolicylab_robodojo as coder
    from pyrualean.hosts import xpolicylab_robodojo as lean

    assert lean.adapter_dir() != coder.adapter_dir()
    for host, package in ((lean, "pyrualean"), (coder, "pyrualean.coder")):
        policy = host.adapter_dir()
        assert f"from {package}.play import play_episode" in (policy / "model.py").read_text()
        for name in ("deploy.py", "deploy.yml", "eval.sh", "setup_eval_env_client.sh"):
            assert (policy / name).is_file()
