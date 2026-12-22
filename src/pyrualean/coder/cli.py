"""Run PyRUA-Coder or your own multimodal model with the Coder robot API."""

from __future__ import annotations

import argparse
import json
import sys
from importlib import import_module, metadata
from pathlib import Path

from . import ROBOTS, __version__

COMMANDS = {
    "play": (".play", "run one episode"),
    "eval": (".evaluation.run", "run a benchmark or preview it with --dry-run"),
    "summarize": (".evaluation.summarize", "report success, tokens and timing"),
    "check-server": (".check_server", "send a one-token multimodal test request"),
    "sam3": (".hosts.sam3_service", "start a SAM3 service for perception"),
}


def doctor(as_json: bool) -> int:
    """Inspect the installed harness and its data without starting a simulator or model."""
    from .check_server import FIXTURE
    from .evaluation.run import BENCHES, cells
    from .evaluation.summarize import TOTAL, reference

    versions = {"pyrualean": __version__, "python": sys.version.split()[0]}
    errors = []
    for dependency in ("numpy", "pillow", "httpx", "pyyaml", "websockets", "msgpack-numpy"):
        try:
            versions[dependency] = metadata.version(dependency)
        except metadata.PackageNotFoundError:
            errors.append(f"Missing {dependency}")
    if errors:
        errors.append("Install with python -m pip install 'pyrualean[coder]'")
    else:
        try:
            from .hosts import xpolicylab_robodojo, xpolicylab_robotwin
            from .play import build_prompt
            from .prompt import TaskCard

            xpolicylab_robodojo.adapter_dir()
            xpolicylab_robotwin.adapter_dir()
            prompt = build_prompt(TaskCard.from_json(FIXTURE / "card.json"))
            if prompt != (FIXTURE / "prompt.txt").read_text(encoding="utf-8"):
                errors.append("Coder prompt differs from the training fixture")
        except (ImportError, OSError, ValueError) as exc:
            errors.append(str(exc))
    counts = {}
    for bench in BENCHES:
        try:
            tags = [cell["tag"] for cell in cells(bench)]
            counts[bench] = len(tags)
            if (
                len(tags) != TOTAL[bench]
                or len(set(tags)) != len(tags)
                or set(tags) != set(reference(bench))
            ):
                errors.append(f"{bench} protocol and reference disagree")
        except (OSError, ValueError, KeyError, IndexError) as exc:
            errors.append(f"{bench} data error: {exc}")
    report = dict(
        ok=not errors, profile="coder", versions=versions, benchmarks=counts, errors=errors
    )
    if as_json:
        print(json.dumps(report))
    else:
        print(f"PyRUA-Coder offline checks for pyrualean {__version__}")
        for bench, count in counts.items():
            print(f"{bench:<15} {count} episodes")
        for error in errors:
            print(error, file=sys.stderr)
        if not errors:
            print("OK. The model service and simulators were not contacted.")
    return int(bool(errors))


def _run(argv: list[str]) -> int:
    if argv and argv[0] in COMMANDS:
        module, _ = COMMANDS[argv[0]]
        return import_module(module, __package__).main(argv[1:]) or 0
    parser = argparse.ArgumentParser(prog="pyrualean coder", description=__doc__)
    parser.add_argument("--version", action="version", version=f"pyrualean coder {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="verify the offline installation").add_argument(
        "--json", action="store_true"
    )
    listing = sub.add_parser("list", help="list Coder robots or benchmarks")
    listing.add_argument("kind", choices=("robots", "benchmarks"))
    listing.add_argument("--json", action="store_true")
    for name, (_, help_text) in COMMANDS.items():
        sub.add_parser(name, help=help_text, add_help=False)
    api = sub.add_parser("api", help="print the Coder robot API")
    api.add_argument("--robot", default="robodojo_xpl", choices=ROBOTS)
    prompt = sub.add_parser("prompt", help="print the prompt for a saved task card")
    prompt.add_argument("card", type=Path)
    prompt.add_argument("--max-calls", type=int, default=100)
    prompt.add_argument("--episode-end", choices=("finish", "evaluator"), default="finish")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return doctor(args.json)
    if args.command == "list":
        if args.kind == "robots":
            print(json.dumps(ROBOTS) if args.json else "\n".join(ROBOTS))
        else:
            from .evaluation.run import BENCHES, cells

            counts = {name: len(cells(name)) for name in BENCHES}
            print(
                json.dumps(counts)
                if args.json
                else "\n".join(f"{k:<15} {v}" for k, v in counts.items())
            )
        return 0
    if args.command == "api":
        from .prompt import api_reference
        from .robots import get_adapter

        print(api_reference(get_adapter(args.robot).robot_cls))
        return 0
    from .play import build_prompt
    from .prompt import TaskCard

    card = TaskCard.from_json(args.card)
    print(build_prompt(card, max_calls=args.max_calls, episode_end=args.episode_end))
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return _run(list(sys.argv[1:] if argv is None else argv))
    except ImportError as exc:
        print(
            f"{exc}. Install 'pyrualean[coder]' and the required simulation stack.", file=sys.stderr
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"pyrualean coder: {exc}", file=sys.stderr)
    return 2
