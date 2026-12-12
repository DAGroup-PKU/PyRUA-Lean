# Serving PyRUA-Coder 1.0

```bash
bash serve/serve.sh <checkpoint> 30000          # GPUS=0 TP=1 MEM=0.85 MAX_RUNNING=24 MTP=1 by default
python serve/check_server.py --base-url http://127.0.0.1:30000/v1
```

## What the server must do

The harness talks to any OpenAI-compatible `/v1/chat/completions` endpoint, but the model only
behaves as evaluated when the server renders its prompts the way it was trained on them:

- **No tool-call parser.** The client reads the `<tool_call>` blocks from the reply text itself
  (`src/pyrualean/qwen_layout.py`) and asks for the raw text (`separate_reasoning: false`). A server
  that parses tool calls still works (the client puts the calls back into the text and warns), but
  the transcript then differs from training.
- **The tools block rendered the trained way.** The request carries the `python` and `finish` tool
  definitions; the chat template renders them into the system prompt. The model was trained with
  each function's fields in the order `description`, `name`, `parameters`, followed by
  `"strict": false`, and `"defer_loading": null` on each tool. Newer SGLang builds render the
  client's keys as sent; `launch_sglang.py` restores the trained rendering (it patches one method of
  SGLang's request model and changes nothing else).
- **The slow image processor** (`--disable-fast-image-processor`): the one of training.
- **The checkpoint's own chat template** (`chat_template.jinja`), thinking switched off per request
  by `chat_template_kwargs: {"enable_thinking": false}` (the client sends it).
- **A 262,144-token context.**

`check_server.py` sends the first request of one episode of the paper's evaluation and compares the
prompt-token count with the evaluation server's (7629). A mismatch means one of the above differs.

## Versions

The paper's numbers were produced with SGLang `0.5.24.dev96+gfd01715`, torch `2.14.1+cu130` and
transformers `5.19.0`, the build in the `radixark/miles:v0.2.0` Docker image, on NVIDIA B300 GPUs
(one server per GPU, `--mem-fraction-static 0.52` next to the simulators, MTP speculative decoding
with 3 steps). Any SGLang release that serves Qwen3.8 should work; run `check_server.py` after an
upgrade.

## Memory

What one server holds, as measured on B300 with `serve.sh`'s flags:

- the weights: about 56 GB in BF16, the MTP head included;
- the linear-attention state: about 0.26 GB a slot, and with MTP a running request takes 5 slots, so
  `MAMBA` (default 96 slots, about 25 GB) caps the concurrent requests (96 slots: 19 requests);
- the KV cache of the full-attention layers: about 70 KB a token (MTP draft included); a running
  episode holds a prompt of 50k-200k tokens (the transcript with its images), up to 262,144.

`MEM=0.52` next to the simulators on a 275 GB B300 left 873,728 KV tokens and 19 requests. A single
H200 (141 GB) serves the full context. On a smaller GPU lower `MAMBA` and `MAX_RUNNING` together
(`MAMBA=24 MAX_RUNNING=4`: about 6 GB of state, 4 requests), or use `TP=2`.
