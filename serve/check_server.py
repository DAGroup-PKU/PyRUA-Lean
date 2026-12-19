#!/usr/bin/env python3
# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Check that a running server renders PyRUA-Coder's prompts the way the model was trained on them.

    python serve/check_server.py --base-url http://127.0.0.1:30000/v1 [--model PyRUA-Coder-1.0]
    python serve/check_server.py --base-url https://pyrua-coder-api.pku-dagroup.com/v1 \\
        --api-key-env PYRUA_CODER_API_KEY

Sends the first request of one episode of the paper's evaluation (LIBERO, ``libero_goal`` task 0,
seed 40: the prompt, two 640 x 480 camera images, the ``python`` and ``finish`` tools, thinking off)
with ``max_tokens=1`` and compares the prompt tokens the server counts with the count the paper's
evaluation server reported for the same request.  A mismatch means the chat template, the tools
block (``serve/launch_sglang.py``) or the image processor differs from the evaluation's.  The image
token count depends only on the images' sizes, so plain pictures of those sizes stand in for the
episode's.  Needs only the standard library and this package (``pyrualean``).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "fixtures" / "libero_goal_t0_s40"


def png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """A plain RGB PNG (standard library only)."""

    row = b"\x00" + bytes(rgb) * width
    raw = zlib.compress(row * height, 9)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default="PyRUA-Coder-1.0")
    parser.add_argument("--api-key", default="local")
    parser.add_argument("--api-key-env", default=None, help="read the API key from this environment variable")
    args = parser.parse_args()

    from pyrualean.harness import coder_tools
    from pyrualean.openai_runtime import openai_tools

    prompt = (FIXTURE / "prompt.txt").read_text(encoding="utf-8")
    card = json.loads((FIXTURE / "card.json").read_text(encoding="utf-8"))
    expected = json.loads((FIXTURE / "expected.json").read_text())["first_request_prompt_tokens"]
    content = [{"type": "text", "text": prompt}]
    for index, camera in enumerate(card["images"]):
        size = next(c for c in card["station"]["cameras"] if c["name"] == camera)
        data = png(size["cols"], size["rows"], (90 + 40 * index, 110, 130))
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}})
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": content}],
        "tools": openai_tools(coder_tools()),
        "max_tokens": 1,
        "temperature": 0.0,
        "separate_reasoning": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(body).encode()
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ[args.api_key_env] if args.api_key_env else args.api_key}",
            "User-Agent": "pyrualean-check-server/1.0",
        },
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:  # noqa: S310 - a local server
        reply = json.loads(response.read())
    total = time.perf_counter() - started
    got = int(reply["usage"]["prompt_tokens"])
    if got == expected:
        print(f"OK: {got} prompt tokens, as in the paper's evaluation")
        timing = reply.get("pyrua_timing")
        if isinstance(timing, dict) and isinstance(timing.get("server_s"), (int, float)):
            # the PyRUA-Coder API times its side of the request; the rest of the wait is the network
            model, queue = timing.get("inference_s") or 0.0, timing.get("queue_s") or 0.0
            other = max(0.0, timing["server_s"] - model - queue)
            print(f"time: {total:.2f} s = model {model:.2f} s + queue {queue:.2f} s + other server {other:.2f} s "
                  f"+ network {max(0.0, total - timing['server_s']):.2f} s "
                  f"({len(data) / 1e6:.2f} MB request, 1-token reply)")
        return 0
    print(
        f"MISMATCH: the server counts {got} prompt tokens, the paper's evaluation server counted {expected}. "
        "Serve with serve/launch_sglang.py (the tools block), --disable-fast-image-processor and the "
        "checkpoint's own chat template; see serve/README.md.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
