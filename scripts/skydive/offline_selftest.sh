#!/bin/sh
# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
export PYTHONPATH="$root/src"
exec "${PYTHON:-python3}" -B "$root/scripts/skydive/offline_selftest.py" "$@"
