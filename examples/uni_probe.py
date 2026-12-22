"""Compatibility entry point for the installed Uni catalog and simulation probe."""

import argparse
import sys
from pathlib import Path

from pyrualean.cli import main
from pyrualean.uni_probe import write_worker_probes


def run(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--write-worker-probes", type=Path)
    actions.add_argument("--list-tasks", action="store_true")
    args, rest = parser.parse_known_args(argv)
    if args.write_worker_probes or args.list_tasks:
        if rest:
            parser.error("unexpected arguments: " + " ".join(rest))
        if args.list_tasks:
            return main(["list", "tasks", "--json"])
        if args.write_worker_probes.exists():
            parser.error("--write-worker-probes needs a new directory")
        write_worker_probes(args.write_worker_probes)
        return 0
    return main(["probe", *argv])


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1:]))
