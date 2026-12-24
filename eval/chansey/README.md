# Standalone RoboDojo evaluation with Chansey

Use this path for a single RGB-D ARX X5 episode. The checked-in manifests
select `stack_blocks`, layout set 0, layout index 3. The service enforces
its own cell allowlist. The public evaluation in `eval/run.py` still uses
local RoboDojo and the reserved layout set 2.

| Client manifest | Service backend | Verdict |
| --- | --- | --- |
| [live.json](live.json) | `robodojo` | Isaac Sim with official RoboDojo evidence |
| [mujoco.json](mujoco.json) | `mujoco` | MuJoCo development checker with binary scores |
| [fake.json](fake.json) | `fake` | Synthetic test fixture |

## Run an episode

From the PyRUA-Lean root, install the base package on the **client**.
Use a fresh output directory. The model endpoint is independent of the
environment endpoint. Supply a model key through `--api-key-env` if needed.
The policy HTTP client honors shell proxy settings. When both services
are directly reachable, unset unused proxies (including `ALL_PROXY`
and `all_proxy`). A configured SOCKS proxy requires HTTPX's SOCKS extra.

```bash
python3 -m pip install -e .
python3 -m pyrualean.play --robot robodojo_xpl --task stack_blocks --eval-seed 0 --seed 3 \
  --chansey-url https://my-chansey:8090 --chansey-credentials /auth \
  --chansey-pins eval/chansey/live.json --base-url http://my-policy:30000/v1 \
  --out runs/dojo-001
python3 eval/chansey/timing.py runs/dojo-001
```

Omit the three Chansey flags to run the same robot locally. The remote
client uses NumPy, Pillow, HTTPX and PyYAML. Generated code can also use
optional packages installed in its own Python environment. MuJoCo, Isaac
Sim, RoboDojo, XPolicyLab, depth frames, model weights for segmentation and
the checker stay on Chansey.

Mount a private directory containing `token` and the trusted server
certificate `cert`. Use the DNS name in the certificate. The client checks
TLS and hostname, ignores proxy environment variables and refuses
redirects. The only plaintext mode is unauthenticated `http://127.0.0.1`.
Keep keys out of URLs, output directories, manifests and agent prompts.
The in-process Python sandbox is an audit and guard mechanism. Treat
generated code as untrusted and isolate the process. The Arena example
loads the client before dropping UID and GID, verifies the Secret is
unreadable by the episode, and exposes only robot operations on `robo`.
Use a separate security boundary for mutually untrusted tenants.

## MuJoCo development episodes

Keep `--robot robodojo_xpl`, the seven tools and the `finish` protocol.
Select [mujoco.json](mujoco.json) for the CPU service. This manifest pins
MuJoCo 3.3.0, the dual X5 scene, the robot and layout digests, RGB masks
and the `mujoco_stack_v2` checker. Use `segment` and `locate` with a red,
green or blue block. A generic block or cube selects the largest visible
color mask. For a separately verified SAM3 deployment, use a separate
manifest with `perception` set to `sam3` and the approved 64-character
checkpoint SHA-256 in `sam3`.

The service and client use independent PyRUA revisions. From the
PyRUA-Lean root, export the pinned **server** sources to a separate
directory. The client uses this working tree. The example assumes a
sibling Chansey checkout with the MuJoCo worker, its `mujoco` extra,
Mesa EGL with llvmpipe and access to the read-only RoboDojo assets.

```bash
set -euo pipefail
export ASSETS=/path/to/Assets
# Set LIBGL_DRIVERS_PATH if Mesa needs a nonstandard swrast_dri.so location.
server_harness=$(mktemp -d)
revision=fbabc0e341b0aad39cde12dd5c49e34a112846b3
git archive "$revision" src | tar -x -C "$server_harness"
git rev-parse "$revision" > "$server_harness/REVISION"
make -C ../chansey serve PYTHON=python3 PYRUA_ROOT="$server_harness" \
  ARGS="--mujoco $ASSETS --ledger runs/mujoco-attempts"
```

In another terminal at the PyRUA-Lean root, use the updated client.
The first command exercises a premature success claim and a complete
stack with scripted model replies and real simulation. The second
requires a running OpenAI-compatible policy endpoint.

```bash
export PYTHONPATH="$PWD/src"
export PYRUALEAN_CHANSEY_MUJOCO_URL=http://127.0.0.1:8090
python3 -m pytest -q tests/test_chansey.py -k mujoco_episode
python3 -m pyrualean.play --robot robodojo_xpl --task stack_blocks --eval-seed 0 --seed 3 \
  --chansey-url "$PYRUALEAN_CHANSEY_MUJOCO_URL" --chansey-pins eval/chansey/mujoco.json \
  --base-url http://127.0.0.1:30000/v1 --out runs/mujoco-001
```

On this layout the card specifies simulator judging and 550 native actions.
The final checker score is 1 for a stable stack with both arms home and
0 otherwise. A stack can fall after the first success. PyRUA still requires
a matching success claim at finish. Keep `host.chansey.backend` and
`host.chansey.revisions` with each record. MuJoCo evidence has no
`official` field and must remain separate from RoboDojo benchmark results.

## Python interface and identity

```python
from pathlib import Path
from pyrualean.hosts.chansey import Endpoint
from pyrualean.hosts.xpolicylab_robodojo import Cell
from pyrualean.play import play_episode

service = Endpoint("https://my-chansey:8090", Path("eval/chansey/live.json"), Path("/auth"))
capacity = service.health()["capacity"]
result = play_episode(
    Cell("arx_x5", "stack_blocks", 3), Path("runs/dojo-002").resolve(),
    robot="robodojo_xpl", model="PyRUA-Coder-1.0", base_url="http://my-policy:30000/v1",
    boot_options={"chansey": service, "eval_seed": 0},
)
```

Run one episode per process. The harness changes its working directory.
Readiness checks compatibility and health. Only a successful creation
reserves capacity. A full service can be ready and return HTTP 429 on
creation. The client never automatically starts another attempt.

- Approve the manifest independently of the service. The live map comes
  from Chansey's runtime pins and deployment input digests. The
  `harness` entry identifies the **server** checkout exported by
  `git archive fbabc0e341b0aad39cde12dd5c49e34a112846b3`. Use a checkout
  containing this object when packaging Chansey. Keep the client on
  its own revision. Changing the worker requires explicit review and
  coordinated changes to the server checks and expected manifest.
  Neither the service source revision nor the client source revision is
  part of the v1 runtime map. Record both separately in deployment records.
- Omit `--attempt-id` for a fresh UUID. For externally assigned IDs,
  pass `--attempt-id` or `boot_options["attempt_id"]`. This uses the
  optional v1 `client_id` extension in the accompanying Chansey changes.
  A second client cannot silently attach to an active external attempt.
  Original Chansey f224e10 accepts the auto-ID flow. It rejects the
  extension. Preserve the Chansey ledger across restarts.
- Only `finish` is supported. The initial card supplies the actual action
  limit. Recorded observation indices advance once per motion, while
  `env_steps_total` counts native actions. All motion retries send the
  original serialized request and ID. Unrecoverable delivery stops
  the attempt. The heartbeat renews between calls and during generation.
  Chansey's absolute lifetime still applies (default 5,400 s), even if
  PyRUA's wall budget is longer. The server also limits a session to
  512 unique primitive requests.
- Keep `host.chansey` in the private result. It contains the cell,
  attempt and session IDs, revisions, digests, timings, close acknowledgment
  and verified evidence. `ending` applies the existing PyRUA finish
  rules. A verified false verdict can be a completed episode. Discard
  infrastructure errors, missing evidence and unconfirmed cleanup before
  computing success or rewards. Never infer failure from a missing
  `ending`. Review provider errors and sandbox flags separately.
  After a hard kill or network partition Chansey must reap the lease.

## CPU checks

Use Python 3.11+ with a sibling Chansey checkout and PyRUA test
dependencies. The Chansey worker uses the synthetic scenes in `tests/`.
The optional HTTP tests skip when Chansey is absent.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/../chansey/src"
python3 -m pytest -q tests/test_chansey.py
python3 -m pytest -q
(cd ../chansey && make check PYTHON=python3 PYRUA_ROOT=../PyRUA-Lean)
```

For the full checks on the development host, run from PyRUA-Lean.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LIBERO_CONFIG_PATH=/tmp/rotom-libero/libero-config
export LIBGL_DRIVERS_PATH=/cpfs01/zijian/dev/rotom-mesa/usr/lib64/dri
export ROBODOJO_SOURCE_ROOT="$PWD/../chansey/runs/RoboDojo"
export PYTHONPATH="$PWD/../chansey/src"
python=/tmp/rotom-libero/bin/python
"$python" -m pytest -q -rs
"$python" -m pytest tests/test_chansey.py -vv --tb=short
"$python" -m pytest -q -rs tests/test_{play,cli,episode_end,robodojo_xpl,robodojo,robodojo_sight}.py
(cd ../chansey && PYTEST_ADDOPTS="-p no:cacheprovider" make check PYTHON="$python" PYRUA_ROOT=../PyRUA-Lean)
(cd ../chansey && make check-xpl PYTHON="$python" ARGS=--warm \
  ASSETS=/cpfs01/jiaxin/coder_ws/assets/robodojo-deb0a07/Assets)
```

On 2026-12-23 with Python 3.12.7 the full suite passed 469 tests,
skipping two optional source checks for RoboLab and RoboTwin. After
adding five more cases, the final client suite passed all 46 tests.
The final run of 122 existing play, CLI, finish and RoboDojo checks
also passed. These counts overlap. Chansey passed 42 tests and the optional warm
XPolicyLab check completed four scripted attempts using one worker.
The latter requires the prepared XPolicyLab dependencies described in
Chansey's `docs/handoff.md`. A separate CLI smoke test sent SIGTERM
during a blocked loopback model request. It exited with code 2, recorded
an error without a verdict, closed the session and restored capacity.

For a manual loopback smoke test with a policy endpoint, run
`make serve PYTHON=python3 PYRUA_ROOT=../PyRUA-Lean` in Chansey and
use `--chansey-url http://127.0.0.1:8090 --chansey-pins eval/chansey/fake.json`
with no credentials. This fixture uses a synthetic checker and scene.

The CPU comparison runs the same synthetic scene locally and over
HTTP, including all seven primitives, history, prompt, PNG and action
count comparisons. It drops a motion response after delivery and checks
the service's call count. Scripted model replies also exercise the normal
agent loop with both checker outcomes, a missing verdict and a call limit.
Separate cases cover TLS, revision mismatch, cancellation and renewal.

See [the Arena runbook and live measurements](arena.md) for one-GPU validation.
