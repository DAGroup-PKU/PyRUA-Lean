# One-GPU Arena evaluation

This development recipe uses two Arena jobs in `algo-group`. A private
Chansey HTTPS service and a separate SGLang process share **one** MOFM
L20X. A CPU job runs PyRUA-Lean in an unprivileged child for each attempt.
Only the server job mounts the checkpoint, SAM3 and simulator inputs.
Chansey owns port 8090. SGLang listens separately on 30000 with its own
ClusterIP and ingress restricted to the PyRUA job. This test uses HTTP
within the private cluster for the policy and TLS for Chansey. For
production use a separately managed policy endpoint.

## Live results on 2026-12-23

One scripted negative control and one sampled PyRUA-Coder-1.0 episode
ran on the same warm-mode worker in job `chansey-m4-1223-1509`. Both
used ARX X5, `stack_blocks`, set 0, layout 3 and a 550-action limit.
Both called `finish(status="success")`. The official checker rejected
the control after 18 actions (score 0). The model stacked the blocks,
first satisfied the checker at action 237 and finished at 241 (score 1).
PyRUA agreed in both cases. Both DELETEs succeeded and authenticated
health returned one free slot after each. Anonymous health returned 401.
We did not probe ingress from a third pod.

| Elapsed seconds at the client | Scripted, cold reset | Model, warm reset |
| --- | ---: | ---: |
| Session creation and reset | 199.644 | 7.871 |
| Policy requests | 0.000 | 126.124 |
| Perception | 4.764 | 40.605 |
| Motion | 3.307 | 50.142 |
| State and image retrieval | 0.044 | 0.098 |
| Conclusion | 0.238 | 0.329 |
| Release | 0.006 | 0.011 |
| Other harness work | 0.029 | 0.160 |
| Total | 208.032 | 225.339 |

The first model request included compilation and took 80.112 s. The
remaining 11 took 46.012 s combined. There were 2,948 output tokens,
11 Python turns and one finish. The 57 robot calls comprised 18
localizations, 2 back-projections, 18 moves, 6 grip commands, 2 home
commands, 3 state reads and 8 image requests. The model made no calls
to the standalone segment primitive. There were no generation errors
or sandbox flags. Times include transport. Background renewal overlaps
the agent. Job scheduling, image pulls and service startup precede these
measurements. The monitor sampled peaks of 108,166 MiB GPU and 54,418
MiB host memory with inference on the same L20X. A single stochastic
sample gives no estimate of success rate or sustained throughput.

The client and service were working snapshots based on PyRUA-Lean
`fbabc0e` and Chansey `f224e10`. The server harness was the unchanged
archive at the full revision in [live.json](live.json). The client
file manifest SHA-256 was
`409292fd937b855f6d6752063353aa78e1abda90ed6e4bc98f47b4f4c58644c9`.
The jobs used VeOmni v9 and the supplied PyRUA-Coder-1.0 checkpoint with
SGLang. The policy preflight matched 7,629 fixture tokens. Both attempts
had the same initial state digest and prompt. The saved results are
under `runs/chansey-m4-1223-1509-pyrua/output/{control,policy}`. Image
paths in the card refer to the child workspace. Use the corresponding
files under each archived `card/` directory for offline checks.

The live snapshot still recorded the nominal 700 in the top-level
`max_episode_steps` field. The card, prompt and worker used 550.
The final client records 550 there too. Subsequent checks for malformed
observations, images and evidence, interruption handling and startup
metadata were tested on CPU. Offline checks of the two saved episodes
matched the final prompt builder, expected pins, checker evidence, PNG
digests and summed native steps. The GPU experiment was not repeated
after these changes.

## Reproduce

Use Bash, the sibling Chansey checkout including its consumer changes,
the installed Arena chart and an authorized allocation. Check local GPU
availability first. The Chansey runbook in `docs/arena.md` covers the
prerequisites, acceptance of the Isaac Sim license and preparation of
`runs/runtime`. This test reused those files and `runs/inflate`.
Run the following from the PyRUA-Lean root. It extracts just the existing
inference environment and CUDA compatibility libraries from the local
image. No training package or Rotom checkout is needed.

```bash
set -euo pipefail
umask 077
mkdir -p runs
# Local image ID f66c13b958a9, private registry tag below.
image=ss-container-lib-registry-vpc.cn-shanghai.cr.aliyuncs.com/algo-group/rotom:libero-8f225bc-20261222-203826
docker run --rm --network none --read-only --log-driver=none --entrypoint tar "$image" \
  -cf - -C / opt/eval usr/local/cuda-13.0/compat usr/local/bin/python3.12 \
  usr/local/lib/libpython3.12.so.1.0 usr/local/lib/python3.12 usr/local/include/python3.12 \
  > runs/sglang.tar
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
nvidia-smi || true
kubectl get nodes -l pool=MOFM,accelerator=nvidia-l20x -L usage,env,aliyun.accelerator/nvidia_name
arena top node -n algo-group
```

Match Ready nodes to current allocations before submitting. Never replace a
live input archive. Use a new job name each time. The staging script runs
the repository's `serve/serve.sh` with MTP off, memory fraction 0.65, 12
Mamba slots and two concurrent requests. Keep the default context length.

```bash
name=chansey-m4-$(date +%m%d-%H%M%S)
pod=$name-master-0
client=$name-pyrua-master-0
flags=(--live --pool mofm --sim-mode warm --consumer pyrua --seconds 5400
       --server-input ../PyRUA-Lean/runs/sglang.tar
       --server-input /cpfs01/jiaxin/coder_ws/models/PyRUA-Coder-1.0
       --server-input ../PyRUA-Lean/serve)
(cd ../chansey && python3 deploy/arena.py plan "$name" "${flags[@]}")
(cd ../chansey && python3 deploy/arena.py up "$name" "${flags[@]}")
kubectl -n algo-group wait --for=create "pod/$pod" --timeout=180s
kubectl -n algo-group wait --for=condition=Ready "pod/$pod" --timeout=1200s
kubectl -n algo-group exec "$pod" -- nvidia-smi
kubectl -n algo-group exec -i "$pod" -- bash -c \
  'cat >/tmp/start-policy; nohup bash /tmp/start-policy >/tmp/sglang.log 2>&1 </dev/null & echo $!' \
  < eval/chansey/serve.sh
python3 eval/chansey/arena_client.py network "$name"
python3 eval/chansey/arena_client.py submit "$name"
kubectl -n algo-group wait --for=create "pod/$client" --timeout=180s
kubectl -n algo-group wait --for=jsonpath='{.status.phase}'=Succeeded "pod/$client" --timeout=4400s
out=runs/$name-pyrua
kubectl -n algo-group logs "$client" --timestamps > "$out/client.log"
kubectl -n algo-group logs "$pod" --timestamps > "$out/server.log"
kubectl -n algo-group exec "$pod" -- tail -10 /tmp/sglang.log
python3 eval/chansey/timing.py "$out"/output/*
```

The client checks authenticated readiness, requires a 401 without the
token and exercises an intentionally false claim after a motion. It then
checks the 7,629-token policy fixture and runs the real policy, with one
additional independent draw if the first is unsuccessful. Each attempt
must release its slot. Inspect the job logs if a pod fails. The snapshot,
file hashes and private episode outputs stay under `runs/$name-pyrua`.
The server ledger, resource samples and deployed service snapshot stay
in Chansey's `runs/$name`. Runtime pins in [live.json](live.json) must
match the service. Never generate them from its health response.

## Release

Run the cleanup even after a partial submission. The first command owns
the extra evaluation job, policy Service and NetworkPolicy. The second
removes the server job (including SGLang), check job, Secrets, Service
and NetworkPolicy. Keep the ledger for the workload's retry horizon.
In the measured run, the server container exited with code 0 and its
completed pod record lingered past the grace period. We verified that
the container had terminated before removing that record. The final
namespace check found no matching resources.

```bash
python3 eval/chansey/arena_client.py down "$name"
(cd ../chansey && python3 deploy/arena.py down "$name")
for p in "$client" "$pod" "$name-check-master-0"; do
  if [[ -n $(kubectl -n algo-group get pod "$p" --ignore-not-found -o name) ]]; then
    kubectl -n algo-group wait --for=delete "pod/$p" --timeout=300s
  fi
done
kubectl -n algo-group get pod,pytorchjob,secret,service,networkpolicy -o name | grep "$name" || true
arena top node -n algo-group
```
