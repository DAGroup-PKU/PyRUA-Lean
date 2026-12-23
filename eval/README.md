# Evaluation

For a standalone [remote RoboDojo episode](chansey/README.md), use
`pyrualean play --robot robodojo_xpl --chansey-url ...`. The Chansey
development deployment serves one layout from set 0. Keep its results
separate from the set 2 benchmark below.

`run.py` runs one benchmark's protocol against the PyRUA-Coder API (any OpenAI-compatible endpoint
serving the model works the same way); `summarize.py` turns the output into the paper's numbers.

```bash
python eval/run.py --bench <bench> --out runs/<bench> --base-url https://pyrua-coder-api.pku-dagroup.com/v1 \
    --api-key-env PYRUA_CODER_API_KEY --sam3 127.0.0.1:8455 --slots "0:8" --python <the simulator env's python>
python eval/summarize.py runs/<bench>
```

## Protocols (`protocols/`)

| `--bench` | Benchmark | Cells | Episodes |
|---|---|---|---:|
| `libero` | LIBERO: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`; 10 tasks each; seeds 40, 41, 43, 44, 46 | `suite task seed` | 200 |
| `libero_pro` | LIBERO-PRO: the 16 perturbed suites (`_swap`, `_object`, `_lan`, `_task` of the four); 10 tasks each; seeds 0-4 | `suite task seed` | 800 |
| `robotwin` | RoboTwin 2.0, `demo_randomized`: 50 tasks, 5 seeds each from 100000 | `task seed` | 245 |
| `robolab` | RoboLab-120: 120 tasks, seeds 0 and 1 | `task seed` | 240 |
| `robodojo` | RoboDojo (`arx_x5`): 54 tasks, layouts 0-4 of layout set 2 | `task layout` | 270 |

RoboTwin's list has 245 of its 250 cells: RoboTwin's own scripted expert cannot solve the other five
seeds (`protocols/robotwin_expert_unsolvable.tsv`), and RoboTwin's client skips such a seed for
every policy, so they are not episodes.

The native-action budget of an episode is the benchmark's own (LIBERO's standard horizon of the
suite, RoboTwin's step limit of the task, RoboLab's episode length at 15 Hz, RoboDojo's step limit
of the task); 100 `python` calls and 120 model replies an episode; a wall-clock ceiling far above
an episode's length (43200 s), which the prompt does not state, so that the speed of the serving
hardware ends no episode (the paper's RoboTwin run had 7200 s there; none of its episodes reached
it).

## Metrics

- **Success** (the paper's): the benchmark's own check held after some native action within the
  budget (`ending.solved_within_budget` of `result.json`), over the protocol's total: an episode
  that never ran counts as a failure. On RoboDojo it equals RoboDojo's own verdict.
- **Finish-protocol success**: the model called `finish(status="success")` and the check held at
  that moment (`ending.success`), stricter: an episode that solved the task and then undid it, or
  never called `finish`, is not counted.
- **Tokens**: generated tokens per episode (the model's replies, summed over the episode).

## The paper's numbers

| Benchmark | Episodes | Success (%) | Tokens / episode |
|---|---:|---:|---:|
| LIBERO | 200 | 88.5 | 1.7k |
| LIBERO-PRO | 800 | 80.6 | 1.8k |
| RoboDojo | 270 | 34.1 | 8.8k |
| RoboTwin 2.0 | 245 | 57.1 | 3.9k |
| RoboLab-120 | 240 | 61.2 | 7.2k |

Rerun with this branch and the model served locally (2026-12-10), LIBERO gave 90.0% (180 / 200) and LIBERO-PRO
81.4% (651 / 800); partial reruns of RoboDojo (208 of its 270 cells), RoboTwin 2.0 (27) and
RoboLab-120 (3) solved 68, 19 and 3 cells, against 71, 18 and 3 for the paper's run on the same cells.

## Comparing with the paper's run

The model samples (temperature 0.6), so two runs of the same cell can end differently, and a run
reproduces the paper's rates, not its episodes one by one; `summarize.py` counts the cells that
only one of the two runs solved. LIBERO-PRO also places a few fixed fixtures (cabinets, stoves,
racks) with a random generator it does not seed, so they can sit about a centimetre apart from one
run to the next. A cell's prompt text, task card included, is byte for byte the one of the paper's
run (the camera images that come with it can differ, as above).

## Running

- Cells are claimed atomically (`<out>/claims`): several `run.py` processes, on one or more
  machines sharing the directory, split a protocol; a stopped run resumes. `touch <out>/STOP` stops
  starting new cells (a cell already started runs to its end, retries included).
- A cell whose run failed before the model was asked anything (the simulator did not boot, the
  client exited) is retried, at most `--attempts` times; an episode that ran is never re-run.
- `--every N` / `--limit N` run a spread subset; `summarize.py` then reports the paper's run on the
  same cells beside it (`reference/<bench>.jsonl`: the paper's run, episode by episode).
- Each episode's directory (`<out>/ep/<cell>/`) holds `prompt.txt`, `card.json`, `messages.json`
  (every request and reply, images by reference), `workspace/cell_*.py` (every cell the model
  wrote), `calls.jsonl` (every primitive call), `native_actions.jsonl` (LIBERO, RoboLab) and
  `result.json`.

## Throughput

Through the API an account runs up to 8 requests at a time, so keep the slots of all your runs at 8
or fewer; more only wait. With 3 at a time a LIBERO episode took 28 to 50 s (2026-12-12).

The paper's setup:

Two SGLang servers on B300 GPUs (`MEM=0.52`, next to the simulators), simulators on four GPUs:
LIBERO 32 episodes at a time (CPU rendering), RoboDojo 28, RoboTwin 24, RoboLab 12, one benchmark
after another. An episode took about 1 minute on LIBERO and LIBERO-PRO, and a median of 13 minutes
on RoboDojo, 16 on RoboTwin and 16 on RoboLab (a tenth of RoboTwin's and RoboLab's episodes took
over 50). Keep RoboTwin (it ray-traces its cameras) and the Isaac Sim benchmarks (RoboDojo,
RoboLab) off each other's GPUs: sharing a GPU with RoboTwin's renderer slows an Isaac Sim episode
to a crawl. Speed changes no outcome (the simulators do not step while the model thinks), only
the time a run takes.
