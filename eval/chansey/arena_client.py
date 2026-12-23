"""Submit a separate CPU evaluation using Chansey's Arena chart helper.

The optional policy Service is only for the one-GPU co-location test.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def policy_network(arena, args):
    selector = {"chansey-job": args.name}
    caller = {"chansey-job": args.name + "-pyrua"}
    port = 30000
    for kind, spec in [
        (
            "NetworkPolicy",
            {
                "podSelector": {"matchLabels": selector},
                "policyTypes": ["Ingress"],
                "ingress": [
                    {
                        "from": [{"podSelector": {"matchLabels": caller}}],
                        "ports": [{"protocol": "TCP", "port": port}],
                    }
                ],
            },
        ),
        ("Service", {"selector": selector, "ports": [{"port": port}]}),
    ]:
        arena.kubectl(
            args,
            "create",
            "-f",
            "-",
            data={
                "apiVersion": "v1" if kind == "Service" else "networking.k8s.io/v1",
                "kind": kind,
                "metadata": {"name": args.name + "-policy"},
                "spec": spec,
            },
        )


def submit(arena, args, run):
    name = args.name + "-pyrua"
    root = ROOT / "runs" / name
    root.mkdir(mode=0o700)
    app = root / "app"
    output = root / "output"
    output.mkdir()
    for directory in ("src/pyrualean", "serve/fixtures", "eval/chansey"):
        shutil.copytree(ROOT / directory, app / directory, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "serve/check_server.py", app / "serve")
    # Only public sources live here. The dropped UID must still be able to
    # read the mounted tree when the submitting shell uses a private umask.
    for entry in [app, *app.rglob("*")]:
        entry.chmod(0o755 if entry.is_dir() else 0o644)
    hashes = {
        str(p.relative_to(app)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(app.rglob("*"))
        if p.is_file()
    }
    (root / "client-files.json").write_text(json.dumps(hashes, indent=2))
    # Reuse only placement, resources and the restricted mount layout of the
    # zero-GPU client. Supply our own code, identity and writable output.
    spec = json.loads((run / "client.json").read_text())
    cmd = spec["command"]
    cmd[cmd.index("--name") + 1] = name
    cmd[cmd.index("--label=chansey-job=" + args.name + "-check")] = "--label=chansey-job=" + name
    cmd[-1] = "exec python3 /app/eval/chansey/evaluate.py " + args.name
    auth, files = spec["volumes"]
    auth["secret"]["secretName"] = name
    spec["volumeMounts"][1]["subPath"] = str(app.relative_to("/cpfs01"))
    spec["volumeMounts"].append(
        {"name": files["name"], "mountPath": "/output", "subPath": str(output.relative_to("/cpfs01"))}
    )
    (root / "job.json").write_text(json.dumps(spec, indent=2))
    arena.submit(run, spec)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["network", "submit", "down"])
    parser.add_argument("name")
    parser.add_argument("--namespace", default="algo-group")
    parser.add_argument("--chansey", type=Path, default=ROOT.parent / "chansey")
    args = parser.parse_args()
    if not re.fullmatch(r"chansey-[a-z0-9-]+", args.name):
        parser.error("invalid server name")
    run = args.chansey / "runs" / args.name
    if "pyrua" not in json.loads((run / "consumers.json").read_text()):
        parser.error("deploy Chansey with --consumer pyrua")
    spec = importlib.util.spec_from_file_location("arena", args.chansey / "deploy/arena.py")
    arena = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arena)
    if args.action == "network":
        policy_network(arena, args)
    elif args.action == "submit":
        submit(arena, args, run)
    else:
        job = args.name + "-pyrua"
        if subprocess.check_output(
            ["kubectl", "-n", args.namespace, "get", "pytorchjob", job, "--ignore-not-found", "-o", "name"],
            env=arena.environment(),
        ).strip():
            subprocess.run(
                ["arena", "delete", job, "-n", args.namespace], check=True, env=arena.environment()
            )
        arena.kubectl(args, "delete", "service,networkpolicy", args.name + "-policy", "--ignore-not-found")


if __name__ == "__main__":
    main()
