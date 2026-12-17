"""Release checks that need neither a simulator nor a model server."""

import json
import os
import re
import shlex
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from pyrualean.play import build_parser, episode_options
from pyrualean.skydive.frame_diff import VisualTargetTracker
from pyrualean.skydive.reflex import SteeringChannel
from pyrualean.skydive.stdin_control import listen, submit_line
from pyrualean.skydive.voice import VoiceDuplexStream

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("page", "minimum"), [("README.md", 1), ("docs/GETTING_STARTED.md", 2)])
def test_documented_cli(monkeypatch, page, minimum):
    for k in list(os.environ):
        if k.startswith("PYRUALEAN_"):
            monkeypatch.delenv(k)
    text = (ROOT / page).read_text().replace("\\\n", " ")
    commands = [shlex.split(line)[2:] for line in text.splitlines() if line.startswith("pyrualean play ")]
    assert len(commands) >= minimum
    for cmd in commands:
        robot = cmd[cmd.index("--robot") + 1]
        assert robot == "libero_xpl"
        parser, host = build_parser(robot)
        parser.allow_abbrev = False
        args = parser.parse_args(cmd)
        opts = episode_options(args, robot, host)
        assert opts["duplex"]
        assert args.out and host.cell_from_args(args).suite == "libero_goal"
        if args.steering_stdin:
            assert opts["voice_stream"] is not None
            opts["voice_stream"].close()


def test_numpy_tracker_handles_exposure_without_opencv(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    rgb = np.full((32, 32, 3), 110, dtype=np.uint8)
    block = np.zeros((12, 12, 3), dtype=np.uint8)
    block[:, :6] = (218, 45, 40)
    block[:, 6:] = (20, 215, 70)
    rgb[6:18, 8:20] = np.clip(block * 1.35, 0, 255).astype(np.uint8)
    r, c, score = VisualTargetTracker._match_template_fast(rgb, block, np.ones((12, 12), bool))
    assert (r, c) == (6, 8)
    assert score > 0.95


def test_steering_stdin(monkeypatch):
    stream = VoiceDuplexStream(SteeringChannel())
    rd, wr = os.pipe()
    with os.fdopen(rd) as source, os.fdopen(wr, "wb") as writer:
        monkeypatch.setattr(sys, "stdin", source)
        with listen(stream, continuous=True):
            writer.write("放到右边\n/next bring the bowl\n".encode())
            writer.flush()
            assert stream.pop_next_task(2.0) == "bring the bowl"
            assert "放到右边" in stream.steering.drain()[0].message
    with pytest.raises(ValueError, match="continuous"):
        submit_line(stream, "/next pick", continuous=False)
    with pytest.raises(ValueError, match="absolute"):
        submit_line(stream, "/wav missing.wav", continuous=False)
    stream.close()


def test_steering_wav(tmp_path):
    from pyrualean.skydive.voice import WhisperAsrWorker

    path = tmp_path / "one utterance.wav"
    path.touch()
    worker = WhisperAsrWorker(transcribe_fn=lambda _: "put it down")
    stream = VoiceDuplexStream(SteeringChannel(), asr_worker=worker)
    try:
        submit_line(stream, f"/next-wav {path}", continuous=True)
        assert stream.pop_next_task(1.0) == "put it down"
    finally:
        stream.close()


def test_archived_pairs(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import audit_rt
    import rt_bench

    data = ROOT / "docs/benchmarks"
    archive = data / "rt_bench_3seed_pairs.jsonl"
    rows = [json.loads(line) for line in archive.read_text().splitlines()]
    assert rt_bench.summarize(rows) == json.loads((data / "rt_bench_3seed_summary.json").read_text())
    interventions = ["rt_redirect", "rt_moving_target", "rt_safety_hazard", "rt_grasp_slip"]
    cases = rt_bench.build_scenarios(interventions, [40, 41, 42])
    assert Counter((x["case_id"], x["mode"]) for x in rows) == Counter(
        (s.case_id, m) for s in cases for m in ("release", "pyrua_duplex")
    )
    moving = [r for r in rows if r["scenario"] == "rt_moving_target"]
    assert all(r["trigger_fired"] for r in moving)
    for mode, expected_solved, expected_one_close in [("release", 7, 0), ("pyrua_duplex", 13, 11)]:
        part = [r for r in moving if r["mode"] == mode]
        assert sum(r["solved"] for r in part) == expected_solved
        assert sum(r["solved"] and r["close_cycles"] == 1 for r in part) == expected_one_close
    assert audit_rt.close_cycles([[0] * 6 + [x] for x in (-1, 1, 0, 1, -1, 0, 1, 1)]) == 2


def test_robodojo_relative_output(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import robodojo_bench as bench

    monkeypatch.chdir(tmp_path)
    root = Path("bench")
    layouts = root / "Assets/Eval_Layout/RoboDojo/arx_x5/2"
    layouts.mkdir(parents=True)
    (layouts / "stack_blocks_0.json").write_text("{}")
    (root / "scripts").mkdir()
    script = root / "scripts/robodojo.sh"
    script.write_text(
        'set -eu\nout="$PYRUALEAN_RESULT_DIR/stack_blocks_l0_s2-100"\nmkdir -p "$out"\n'
        'echo \'{"status":"completed","ending":{"success":true},"policy_wall_s":1.2}\' > "$out/result.json"\n'
    )
    rows = bench.run_task_batch(
        bench=root,
        task="stack_blocks",
        layouts=[0],
        mode="pyrua_duplex",
        out_dir=Path("runs/relative"),
        base_url="http://localhost:30000/v1",
        model="mock",
        gpu="0",
        release_repo=ROOT,
        skydive_repo=ROOT,
        conda_root=tmp_path,
        conda_envs_path=tmp_path,
        sam3_ckpt=Path("test.pt"),
        policy_env="mock",
        eval_env="mock",
        duplex_env={},
    )
    assert rows[0]["finish_success"] and rows[0]["policy_wall_s"] == 1.2


def test_guide_evaluation_sizes(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import libero_max_bench
    import robodojo_bench

    text = (ROOT / "docs/GETTING_STARTED.md").read_text().replace("\\\n", " ")
    per_event = int(re.search(r"--per-event (\d+)", text).group(1))
    events = libero_max_bench.ALL_EVENTS
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {"scenario": {"change_type": event}, "substrate_variant": {"benchmark": "LIBERO-PRO"}}
                    for event in events
                    for _ in range(30)
                ]
            }
        )
    )
    assert (
        len(
            libero_max_bench.select_cases(
                manifest, source="pro", events=events, per_event=per_event, case_ids=[]
            )
        )
        == 240
    )
    core = json.loads((ROOT / "docs/benchmarks/robodojo_10task_summary.json").read_text())["tasks"]
    assert set(core) == set(robodojo_bench.DEFAULT_TASKS)
