# PyRUA-Coder

Install the [`pyrualean` distribution](https://pypi.org/project/pyrualean/) with the `coder` extra. The package version is **0.1.0** and the hosted model is **PyRUA-Coder 1.0**. Use `pyrualean play` for the
Lean harness and `pyrualean coder play` for Coder. The latter uses Coder's
task cards, canonical frame, Python tools and evaluation rules. Its
Python API lives under `pyrualean.coder`. Keep Lean task cards and results
separate from Coder's.

## Install and inspect

Use Python 3.10 or newer for the CLI. The benchmark setup scripts target
their own interpreters. If you previously installed an editable copy of the
standalone Coder branch, start in a clean virtual environment. That branch
also registered the distribution name `pyrualean`.

```bash
python -m pip install 'pyrualean[coder]'
# From the unified checkout, use python -m pip install -e '.[coder]'
pyrualean doctor
pyrualean coder doctor
pyrualean coder list robots
pyrualean coder list benchmarks --json
pyrualean coder api
pyrualean coder eval --bench libero --every 50 --limit 2 --dry-run
```

The Coder doctor checks packages, adapter files, the training prompt and
protocol IDs against the reference results. Previewing cells with
`--dry-run` writes no output files and requires no key or simulator.

## Select the model

`coder check-server`, `coder play` and `coder eval` share the same options.
A server check sends two synthetic images, a saved prompt and tool schemas
with a one-token generation limit. It can consume quota. It checks request
acceptance but cannot measure policy quality.

| Service | Options | Authentication |
| --- | --- | --- |
| Team API | Defaults to `https://pyrua-coder-api.pku-dagroup.com/v1` and `PyRUA-Coder-1.0` | Set `PYRUA_CODER_API_KEY` |
| Custom model | `--base-url http://127.0.0.1:8000/v1 --model my-model` | None by default. Add `--api-key-env MY_MODEL_KEY` if required |
| Self-hosted Coder | Add `--wire-format coder` to the custom endpoint options | Same as other custom services |

Set `PYRUA_CODER_API_KEY` using your [PyRUA-Coder API](https://pyrua-coder-api.pku-dagroup.com/) account for the team service. `pyrualean coder check-server` uses that service by default.

Set credentials through the environment. Pass the variable name to
`--api-key-env`. Custom URLs never inherit either the team key or
`OPENAI_API_KEY` implicitly. Use HTTPS for remote services. The API root
must exclude `/chat/completions`.

```bash
# Team API with PYRUA_CODER_API_KEY set in the environment
pyrualean coder check-server

# Your own OpenAI-compatible vision model
pyrualean coder check-server --base-url http://127.0.0.1:8000/v1 --model my-model
```

In automatic mode the team endpoint uses the training template, including
the Qwen-specific settings. Its check compares the prompt with the reference
count of 7,629 tokens. Other endpoints use Chat Completions with image
inputs and structured function calls. The model must support both, including
the `python` and `finish` tools. A different tokenizer is fine in this mode.
Use `--wire-format openai` or `--wire-format coder` to override detection.
For model hosting, see the [original serving guide](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/fbabc0e341b0aad39cde12dd5c49e34a112846b3/serve).

## Prepare the simulator

The wheel includes the harness, protocols, reference results and XPolicyLab
adapters. Use the [checkout setup scripts](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/main/install/coder)
for external simulator dependencies, licenses, assets and SAM3. Source the
environment files they generate. For RoboDojo batch evaluation link the
Coder adapter under `src/pyrualean/coder/integrations/xpolicylab` in a
dedicated simulator checkout. Lean also has a policy named `PyRUA_Lean`.
Keep these checkouts separate. Review each script before running it.

| Protocol | Robot adapter | Episodes | Perception |
| --- | --- | ---: | --- |
| `libero` | `libero_xpl` | 200 | SAM3 service |
| `libero_pro` | `libero_xpl` | 800 | SAM3 service |
| `robotwin` | `robotwin_xpl` | 245 | SAM3 service |
| `robolab` | `robolab_xpl` | 240 | SAM3 service |
| `robodojo` | `robodojo_xpl` | 270 | SAM3 in the policy process |

These are the Coder 1.0 protocols. The separate Lean Uni catalog is
available through `pyrualean list tasks`.

## Run an episode or a subset

The model writes Python and receives camera observations. Use an isolated
environment with only the files and credentials the episode requires.
Run the SAM3 service in its prepared environment, then use the simulator
environment in another terminal.

```bash
pyrualean coder sam3 --port 8455 --gpu 0
```

```bash
# One episode with the team API
pyrualean coder play --robot libero_xpl --suite libero_goal --task 0 --seed 40 \
    --sam3-endpoint 127.0.0.1:8455 --out runs/coder-demo
pyrualean coder prompt runs/coder-demo/card.json

# Two cells with your own server
pyrualean coder eval --bench libero --limit 2 --slots 0:1 --sam3 127.0.0.1:8455 \
    --base-url http://127.0.0.1:8000/v1 --model my-model --out runs/custom-libero
pyrualean coder summarize runs/custom-libero --json
```

Choose a new directory for each single episode. For a batch, rerun the same
command to reuse completed cells. Keep the protocol, selection, model,
endpoint and wire format fixed. For RoboDojo, use the same `--robodojo-policy`
on every runner sharing the directory. Choose a new `--out` if the policy
changes or `run.json` does not record it. After **all** runners have stopped, use
`--reclaim` to release unfinished cells. A quota error creates a `STOP`
file. Resolve the quota and remove that file before resuming. A run with
unfinished cells returns a nonzero status. A completed but unsolved episode
is a valid result. The summary uses the selected protocol size as the
denominator and counts missing cells as failures.
