# Modified for PyRUA-Skydive simulation support.
# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Command line.

``pyrualean play ...``   one episode with --runtime openai (default) or skydive (needs a simulator)
``pyrualean api``        print the API reference of the ``robo`` object (no simulator needed)
``pyrualean prompt CARD`` print the full prompt for a saved task card (``card.json`` of an episode)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "play":
        from .play import main as play_main

        return play_main(argv[1:])
    parser = argparse.ArgumentParser(
        prog="pyrualean", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", action="version", version=f"pyrualean {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("play", help="run one episode (see `pyrualean play --help`)", add_help=False)
    api = sub.add_parser("api", help="print the API reference of the robo object")
    api.add_argument("--robot", default="robodojo_xpl", help="robot whose Coder API to render")
    prompt = sub.add_parser("prompt", help="print the full prompt for a saved task card")
    prompt.add_argument("card", type=Path, help="an episode's card.json")
    prompt.add_argument("--max-calls", type=int, default=100)
    prompt.add_argument("--episode-end", choices=("finish", "evaluator"), default="finish")
    prompt.add_argument("--runtime", choices=("openai", "skydive"), default="openai")
    args = parser.parse_args(argv)
    if args.command == "api":
        from .prompt import api_reference
        from .robots import get_adapter

        print(api_reference(get_adapter(args.robot).robot_cls))
        return 0
    if args.command == "prompt":
        from .play import build_prompt
        from .prompt import TaskCard

        card = TaskCard.from_json(args.card)
        if args.runtime == "skydive":
            from .robots import get_adapter
            from .skydive.runtime import build_instruction

            cls = get_adapter(card.robot).robot_cls
            print(build_instruction(cls, card, max_turns=args.max_calls, episode_end=args.episode_end))
        else:
            print(build_prompt(card, max_calls=args.max_calls, episode_end=args.episode_end))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
