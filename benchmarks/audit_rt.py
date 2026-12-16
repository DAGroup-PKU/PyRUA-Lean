"""Check the archived three-seed RT-Bench run against each episode and export only numeric evidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

SCENARIOS = {
    "rt_static_libero": 30,
    "rt_redirect": 15,
    "rt_moving_target": 15,
    "rt_safety_hazard": 15,
    "rt_grasp_slip": 15,
}
FIELDS = (
    "case_id",
    "mode",
    "scenario",
    "seed",
    "suite",
    "task",
    "solved",
    "first_solved_step",
    "wall_s",
    "episode_ttfa_s",
    "turns",
    "env_steps",
    "trigger_fired",
    "trigger_step",
    "wasted_steps_after_trigger",
    "reaction_latency_s",
    "slip_triggered",
    "wasted_steps_after_slip",
    "hazard_triggered",
    "hazard_violation_steps",
    "moving_total_shift_m",
)


def close_cycles(actions):
    """Count transitions to CLOSE. KEEP holds the preceding command, including during transit."""
    closed = False
    count = 0
    for action in actions:
        if len(action) not in (7, 14) or action[6] not in (-1, 0, 1):
            raise ValueError("Unexpected LIBERO native action")
        if action[6] > 0 and not closed:
            count += 1
        if action[6] != 0:
            closed = action[6] > 0
    return count


def audit(root: Path) -> list[dict]:
    by_id = {}
    for line in (root / "rows.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        scene, name, mode = row["scenario"], row["case_id"], row["mode"]
        key = (scene, name, mode)
        if scene not in SCENARIOS or mode not in ("release", "skydive_duplex", "pyrua_duplex"):
            raise ValueError(f"Unexpected scenario or mode: {key}")
        if not name or not name.replace("_", "").isalnum() or key in by_id:
            raise ValueError(f"Invalid or duplicate case: {key}")
        folder = root / scene / name / mode
        episode = json.loads((folder / "rt_result.json").read_text(encoding="utf-8"))
        if row != episode or row["status"] != "completed" or not isinstance(row["solved"], bool):
            raise ValueError(f"Incomplete run or inconsistent episode: {key}")
        item = {k: row[k] for k in FIELDS}
        item["skydive"] = {"overlap_saved_s_sum": (row.get("skydive") or {}).get("overlap_saved_s_sum")}
        if scene == "rt_moving_target":
            if not row["trigger_fired"] or row["moving_total_shift_m"] <= 0:
                raise ValueError(f"Untriggered intervention: {key}")
            with (folder / "native_actions.jsonl").open(encoding="utf-8") as source:
                actions = [json.loads(x) for x in source if x.strip()]
            if len(actions) != row["env_steps"]:
                raise ValueError(f"Incomplete action record: {key}")
            item["close_cycles"] = close_cycles(actions)
        by_id[key] = item
    modes = {key[2] for key in by_id}
    if "release" not in modes or len(modes) != 2:
        raise ValueError("Expected one baseline and one Duplex mode")
    baseline = {(s, c) for s, c, m in by_id if m == "release"}
    if Counter(s for s, _ in baseline) != SCENARIOS or len(by_id) != 2 * len(baseline):
        raise ValueError("Expected all 90 pairs in the three-seed suite")
    other = next(x for x in modes if x != "release")
    for scene, name in baseline:
        a, b = (by_id[scene, name, m] for m in ("release", other))
        for k in ("suite", "task", "seed", "moving_total_shift_m"):
            if a[k] != b[k]:
                raise ValueError(f"Pair mismatch for {name}: {k}")
    return [by_id[k] for k in sorted(by_id)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Run directory containing rows.jsonl and episode directories")
    args = parser.parse_args()
    for record in audit(args.root):
        print(json.dumps(record, separators=(",", ":"), allow_nan=False))
