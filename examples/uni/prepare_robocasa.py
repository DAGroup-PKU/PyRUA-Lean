"""Compatibility entry point for the installed RoboCasa asset command."""

import sys

from pyrualean.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["setup", "robocasa", *sys.argv[1:]]))
