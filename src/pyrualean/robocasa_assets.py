# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Install checksum-pinned kitchen assets in a dedicated RoboCasa worker checkout."""

import hashlib
import shutil
import time
import urllib.request
import zipfile
from http.client import HTTPException
from pathlib import Path

DATASET = "twilighted/Robocasa365-Assets"
REVISION = "605c647591fd95911a805ce09001fa53aacb50ed"
SIZES = {"textures": 543180421, "fixtures": 529745465, "objects": 791939656}
CHUNK = 16 * 1024 * 1024


def download(url, partial, size):
    with partial.open("ab") as dst:
        while (start := dst.tell()) < size:
            end = min(start + CHUNK, size) - 1
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(request, timeout=90) as response:
                        expected = f"bytes {start}-{end}/{size}"
                        if (
                            response.status != 206
                            or response.headers.get("Content-Range") != expected
                        ):
                            raise ValueError(f"Expected HTTP 206 with Content-Range {expected}")
                        chunk = response.read(end - start + 2)
                        if len(chunk) != end - start + 1:
                            raise OSError("Incomplete download segment")
                        break
                except (OSError, HTTPException):
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)
            dst.write(chunk)
            dst.flush()
            print(f"{partial.name} {dst.tell()}/{size}", flush=True)


def verify(path, digest):
    digestor = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digestor.update(block)
    actual = digestor.hexdigest()
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {digest}, got {actual}")


def archive_for(asset, cache, endpoint):
    name = asset["name"]
    filename = "lightwheel.zip" if name == "objects" else f"{name}.zip"
    path = cache / filename
    for candidate in (path, cache / f"{name}.zip"):
        if candidate.is_file():
            verify(candidate, asset["sha256"])
            return candidate
    if not endpoint:
        raise FileNotFoundError(f"Missing {path}. Supply the archive or pass --endpoint.")
    if not endpoint.startswith("https://"):
        raise ValueError("Use an HTTPS endpoint")
    cache.mkdir(parents=True, exist_ok=True)
    url = f"{endpoint.rstrip('/')}/datasets/{DATASET}/resolve/{REVISION}/{filename}"
    partial = path.with_suffix(".zip.part")
    if partial.is_symlink():
        raise ValueError(f"Refusing symlink {partial}")
    download(url, partial, SIZES[name])
    try:
        verify(partial, asset["sha256"])
    except ValueError:
        partial.unlink()
        raise
    partial.replace(path)
    return path


def prepare(root, cache, assets, endpoint=None):
    base = root.resolve() / "robocasa/models/assets"
    if not (root / "robocasa/__init__.py").is_file() or not base.is_dir():
        raise ValueError(f"Expected a RoboCasa source checkout at {root}")
    # Check the entire set before modifying the checkout. Some fixture files
    # already ship in git and must match the archive on a clean checkout.
    bundles = []
    for asset in assets:
        path = archive_for(asset, cache, endpoint)
        dest = base / asset["destination"]
        print(f"Verified {path.name}", flush=True)
        with zipfile.ZipFile(path) as bundle:
            for member in bundle.infolist():
                target = dest / member.filename
                if (
                    Path(member.filename).is_absolute()
                    or ".." in target.parts
                    or not target.resolve().is_relative_to(base)
                ):
                    raise ValueError(f"Unsafe archive path: {member.filename}")
                if member.is_dir() or not target.exists():
                    continue
                if not target.is_file() or target.read_bytes() != bundle.read(member):
                    raise FileExistsError(f"Conflicting asset: {target}")
        bundles.append((path, dest))

    for path, dest in bundles:
        with zipfile.ZipFile(path) as bundle:
            for member in bundle.infolist():
                target = dest / member.filename
                if member.is_dir() or target.exists():
                    continue
                target.parent.mkdir(exist_ok=True, parents=True)
                with bundle.open(member) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        print(f"Installed {path.name} in {dest}", flush=True)


def add_arguments(parser):
    parser.add_argument("--root", required=True, type=Path, help="RoboCasa checkout")
    parser.add_argument("--archive-dir", required=True, type=Path, help="ZIP cache")
    parser.add_argument("--endpoint", help="Fetch missing ZIPs, e.g. https://huggingface.co")


def install(args):
    from uni_robot_agent.services.deployment.config import Recipe

    recipe = Recipe.load("uni_robot_agent.integrations.robouse", "recipes/robocasa.toml")
    prepare(args.root, args.archive_dir, recipe.settings["assets"], args.endpoint)
