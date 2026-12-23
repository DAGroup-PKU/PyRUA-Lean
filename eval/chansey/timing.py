"""Report elapsed times in a standalone Chansey episode, including transport."""

import argparse
import json
from pathlib import Path


def summarize(folder):
    episode = json.loads((folder / "result.json").read_text())
    remote = episode["host"]["chansey"]
    if (
        not remote.get("closed")
        or "ending" not in episode
        or episode["status"] not in ("completed", "call_budget", "timeout")
    ):
        raise ValueError(f"{folder}: incomplete episode or infrastructure failure")
    times = remote["seconds"]
    generation = episode["generation"]
    measured = {
        "reset": times["reset"],
        "policy_requests": sum(generation.get("request_latency_s", ())),
        "perception": sum(times.get(key, 0) for key in ("locate", "segment", "back_project")),
        "motion": sum(times.get(key, 0) for key in ("move_pose", "grip", "home")),
        "state_and_images": sum(times.get(key, 0) for key in ("artifact", "view_env_state")),
        "conclude": times["conclude"],
        "close": times["close"],
    }
    total = episode["total_wall_s"]
    # Background renewals can overlap inference. Leave them out of this sum.
    measured.update(other=total - sum(measured.values()), total=total)
    return {
        "attempt": remote["attempt_id"],
        "backend": remote["backend"],
        "model": episode["model"],
        "requests": generation.get("requests", 0),
        "tokens": generation.get("output_tokens", 0),
        "calls": episode["calls"],
        "steps": episode["env_steps_total"],
        "official": remote["evidence"].get("official"),
        "ending": episode["ending"],
        "seconds": {key: round(value, 3) for key, value in measured.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    for folder in parser.parse_args().episodes:
        print(json.dumps(summarize(folder)))
