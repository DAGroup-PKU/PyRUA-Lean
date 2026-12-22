#!/usr/bin/env python3
# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The paper's numbers from ``pyrualean coder eval`` output directories.

    pyrualean coder summarize runs/libero runs/libero_pro runs/robotwin runs/robolab runs/robodojo

For each run: the success rate the paper reports (the benchmark's own check held after some native
action within the episode's budget, ``ending.solved_within_budget``), the stricter rate of the
``finish`` protocol (``finish("success")`` with the check holding then), and the generated tokens
per episode.  Every rate is over the protocol's total (LIBERO 200, LIBERO-PRO 800, RoboTwin 2.0
245, RoboLab-120 240, RoboDojo 270): a cell that never produced an episode counts as a failure.
A run made with ``--limit`` / ``--every`` is a subset and is reported over its own cells, with
the paper's number on the same cells beside it when
``src/pyrualean/coder/evaluation/reference/<bench>.jsonl`` is there.

Against the PyRUA-Coder API it also says where the time went: per reply, the model's time, the time
in the server's line and the network (the server times the first two; the rest of each wait is the
network), and the share of the episodes' wall time each took (the rest is the simulator and the
code).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOTAL = {"libero": 200, "libero_pro": 800, "robotwin": 245, "robolab": 240, "robodojo": 270}
NAME = {
    "libero": "LIBERO",
    "libero_pro": "LIBERO-PRO",
    "robotwin": "RoboTwin 2.0",
    "robolab": "RoboLab-120",
    "robodojo": "RoboDojo",
}
#: PyRUA-Coder 1.0 in the paper (success over the protocol's total, %).
PAPER = {"libero": 88.5, "libero_pro": 80.6, "robotwin": 57.1, "robolab": 61.2, "robodojo": 34.1}


def load(run: Path) -> tuple[str, list[dict], dict]:
    meta = json.loads((run / "run.json").read_text())
    rows: dict[str, dict] = {}
    path = run / "rows.jsonl"
    for line in path.read_text().splitlines() if path.is_file() else []:
        if line.strip():
            row = json.loads(line)
            rows[row["tag"]] = row  # a later line of a cell wins
    return meta["bench"], list(rows.values()), meta


def reference(bench: str) -> dict[str, dict]:
    path = HERE / "reference" / f"{bench}.jsonl"
    if not path.is_file():
        return {}
    return {
        r["tag"]: r
        for r in (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    }


def api_time(rows: list[dict]) -> dict | None:
    """The replies the server timed, summed over the episodes, per reply and as shares of
    wall time.
    """

    timed = [r for r in rows if (r.get("api") or {}).get("replies")]
    if not timed:
        return None
    replies = sum(r["api"]["replies"] for r in timed)
    wall = sum(r.get("wall_s") or 0.0 for r in timed)

    def total(key: str) -> float | None:
        values = [r["api"][key] for r in timed if r["api"].get(key) is not None]
        return sum(values) if values else None

    parts = {
        "model": total("inference_s"),
        "queue": total("queue_s"),
        "network": total("network_s"),
    }
    out = {
        "episodes": len(timed),
        "replies": replies,
        "per_reply_s": {
            k: (round(v / replies, 3) if v is not None else None) for k, v in parts.items()
        },
        "wall_s": round(wall, 1),
    }
    if wall > 0 and all(v is not None for v in parts.values()):
        share = {k: v / wall for k, v in parts.items()}
        share["simulator_and_code"] = max(0.0, 1.0 - sum(share.values()))
        out["share_of_wall_time"] = {k: round(v, 3) for k, v in share.items()}
    return out


def _secs(value: float | None) -> str:
    if value is None:
        return "?"
    return "0 s" if value < 0.005 else (f"{value:.2f} s" if value < 10 else f"{value:.1f} s")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pyrualean coder summarize",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", help="print one JSON object per run")
    args = parser.parse_args(argv)
    failed = False
    for run in args.runs:
        if not (run / "run.json").is_file():
            print(f"{run}: missing run.json", file=sys.stderr)
            failed = True
            continue
        try:
            bench, rows, meta = load(run)
            if bench not in TOTAL or not 0 < int(meta.get("cells", TOTAL[bench])) <= TOTAL[bench]:
                raise ValueError("invalid protocol or cell count")
        except (KeyError, TypeError, ValueError) as exc:
            print(f"{run}: invalid evaluation data ({exc})", file=sys.stderr)
            failed = True
            continue
        cells = int(meta.get("cells") or TOTAL[bench])
        subset = cells != TOTAL[bench]
        total = cells if subset else TOTAL[bench]
        solved = sum(r.get("solved_within_budget", False) for r in rows)
        finished = sum(r.get("finish_success", False) for r in rows)
        ran = [r for r in rows if r.get("output_tokens") is not None]
        tokens = sum(r["output_tokens"] for r in ran) / max(1, len(ran))
        statuses: dict[str, int] = {}
        for r in rows:
            statuses[r.get("status") or "?"] = statuses.get(r.get("status") or "?", 0) + 1
        out = {
            "bench": bench,
            "run": str(run),
            "cells": total,
            "episodes": len(rows),
            "success_rate": round(100 * solved / total, 1),
            "finish_success_rate": round(100 * finished / total, 1),
            "tokens_per_episode": round(tokens),
            "statuses": statuses,
        }
        ref = reference(bench)
        if ref:
            here = {r["tag"]: bool(r.get("solved_within_budget")) for r in rows}
            same = [t for t in here if t in ref]
            theirs = {t: bool(ref[t]["solved_within_budget"]) for t in same}
            ref_tokens = [
                ref[t]["output_tokens"] for t in same if ref[t].get("output_tokens") is not None
            ]
            out["reference_same_cells"] = {
                "cells": len(same),
                "solved_here": sum(here[t] for t in same),
                "solved_paper": sum(theirs.values()),
                "both": sum(here[t] and theirs[t] for t in same),
                "only_here": sum(here[t] and not theirs[t] for t in same),
                "only_paper": sum(theirs[t] and not here[t] for t in same),
                "paper_tokens_per_episode": round(sum(ref_tokens) / len(ref_tokens))
                if ref_tokens
                else None,
            }
        if not subset:
            out["paper"] = PAPER[bench]
        timing = api_time(rows)
        if timing:
            out["api_time"] = timing
        if args.json:
            print(json.dumps(out))
            continue
        line = (
            f"{NAME[bench]:13s} {out['success_rate']:5.1f}%  ({solved}/{total}"
            f"{', subset' if subset else ''})  finish-protocol {out['finish_success_rate']:5.1f}%  "
            f"{out['tokens_per_episode']} tokens/episode"
        )
        if "paper" in out:
            line += f"   paper {out['paper']:.1f}%"
        print(line)
        print(f"{'':13s} episodes {len(rows)}/{total}, statuses {statuses}")
        same = out.get("reference_same_cells")
        if same and same["cells"]:
            print(
                f"{'':13s} the paper's run on the same "
                f"{same['cells']} cells: solved {same['solved_paper']} "
                f"(here {same['solved_here']}; both {same['both']}, only here {same['only_here']}, "
                f"only the paper's run {same['only_paper']}), "
                f"{same['paper_tokens_per_episode']} tokens/episode"
            )
        if timing:
            per = timing["per_reply_s"]
            print(
                f"{'':13s} time per reply ({timing['replies']} replies the server timed): model "
                f"{_secs(per['model'])}, queue {_secs(per['queue'])}, "
                f"network {_secs(per['network'])}"
            )
            share = timing.get("share_of_wall_time")
            if share:
                print(
                    f"{'':13s} of the episodes' wall time: model {100 * share['model']:.0f}%, "
                    f"queue {100 * share['queue']:.0f}%, network {100 * share['network']:.0f}%, "
                    f"simulator and code {100 * share['simulator_and_code']:.0f}%"
                )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
