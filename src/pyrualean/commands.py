# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Discovery, offline checks and explicit simulation setup for the Lean CLI."""

import json
import sys
import zipfile
from importlib import metadata

from . import ROBOTS, __version__
from .hosts import uni


def register(sub):
    from . import robocasa_assets, uni_probe

    doctor = sub.add_parser("doctor", help="check installed packages offline")
    doctor.add_argument("--profile", choices=("core", "uni", "robouse", "coder"), default="core")
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(handler=diagnose)

    listing = sub.add_parser("list", help="list robot adapters, Uni integrations or RoboUse tasks")
    listing.add_argument("kind", choices=("robots", "integrations", "tasks"))
    listing.add_argument("--json", action="store_true")
    listing.set_defaults(handler=show_catalog)

    probe = sub.add_parser(
        "probe",
        help="exercise a fresh Uni episode without a model",
        description="Use one fresh episode to check RGB, two hold steps and the native verdict.",
        allow_abbrev=False,
    )
    uni_probe.add_arguments(probe)
    probe.set_defaults(handler=uni_probe.probe)

    setup = sub.add_parser("setup", help="prepare simulation resources")
    targets = setup.add_subparsers(dest="target", required=True)
    casa = targets.add_parser("robocasa", help="verify and install pinned kitchen assets")
    robocasa_assets.add_arguments(casa)
    casa.set_defaults(handler=robocasa_assets.install)


def diagnose(args):
    """Only inspect the selected interpreter. Never launch a service or contact a provider."""
    if args.profile == "coder":
        from .coder.cli import doctor

        return doctor(args.json)
    required = {}
    errors = []
    if args.profile != "core":
        if sys.version_info < (3, 11):
            errors.append("Uni requires Python 3.11 or newer")
        required.update({"uni-robot-agent": "0.2.0", "mcp": None})
    if args.profile == "robouse":
        required.update({"robouse": "0.4.1", "mujoco": "3.3.0"})
    versions = {"python": sys.version.split()[0], "pyrualean": __version__}
    for package, expected in required.items():
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError:
            errors.append(f"Missing {package}")
        else:
            versions[package] = installed
            if expected and installed != expected:
                errors.append(f"Expected {package}=={expected}, found {installed}")
    if errors:
        extra = "uni,robouse" if args.profile == "robouse" else "uni"
        errors.append(f"Install with python -m pip install 'pyrualean[{extra}]'")
    warnings = []
    if args.profile != "core" and not errors and not uni.has_robouniverse():
        warnings.append(
            "Use the pinned Uni source for RoboUniverse and locked-gripper Fetch tasks "
            "(see requirements/uni-source.txt)."
        )
    if args.json:
        print(
            json.dumps(
                dict(
                    ok=not errors,
                    profile=args.profile,
                    versions=versions,
                    warnings=warnings,
                    errors=errors,
                )
            )
        )
    else:
        for name, version in versions.items():
            print(f"{name:<20} {version}")
        for message in warnings + errors:
            print(message, file=sys.stderr)
    return int(bool(errors))


def show_catalog(args):
    if args.kind == "tasks":
        from .uni_probe import catalog

        data = catalog()
        if args.json:
            print(json.dumps(data, indent=2))
        else:
            for task, profile in data["bundled"].items():
                print(f"{profile:<18} {task}")
            for sim, ids in data["external_gpu_ids"].items():
                for name in ids:
                    print(f"{sim + ' (external)':<18} {name}")
        return
    if args.kind == "robots":
        items = ROBOTS
    else:
        items = uni.INTEGRATIONS
        if not uni.has_robouniverse():
            items = tuple(name for name in items if name != "robouniverse")
    print(json.dumps(items) if args.json else "\n".join(items))


def dispatch(args):
    try:
        return args.handler(args) or 0
    except (ImportError, ValueError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"pyrualean {args.command}: {exc}", file=sys.stderr)
        if isinstance(exc, ModuleNotFoundError) and exc.name in {"robouse", "uni_robot_agent"}:
            print("Use Python 3.11+ and install 'pyrualean[uni,robouse]'.", file=sys.stderr)
        return 2
