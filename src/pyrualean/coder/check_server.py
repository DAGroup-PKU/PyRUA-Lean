#!/usr/bin/env python3
# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Test a multimodal endpoint. The Coder format also checks the training token count.

    pyrualean coder check-server --base-url http://127.0.0.1:30000/v1 --wire-format coder
    pyrualean coder check-server --base-url https://pyrua-coder-api.pku-dagroup.com/v1 \\
        --api-key-env PYRUA_CODER_API_KEY

Sends the first request of one episode of the paper's evaluation (LIBERO, ``libero_goal`` task 0,
seed 40: the prompt, two 640 x 480 camera images, the ``python`` and ``finish`` tools, thinking off)
with ``max_tokens=1`` and compares the prompt tokens the server counts with the count the paper's
evaluation server reported for the same request.  A mismatch means the chat template, the tools
block (``serve/launch_sglang.py``) or the image processor differs from the evaluation's.  The image
token count depends only on the images' sizes, so plain pictures of those sizes stand in for the
episode's.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import sys
import time
import zlib
from pathlib import Path

from . import provider

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "fixtures" / "libero_goal_t0_s40"


def png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """A plain RGB PNG (standard library only)."""

    row = b"\x00" + bytes(rgb) * width
    raw = zlib.compress(row * height, 9)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pyrualean coder check-server",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    provider.add_arguments(parser)
    args = parser.parse_args(argv)
    provider.resolve(parser, args)

    from pyrualean.coder.harness import coder_tools
    from pyrualean.coder.openai_runtime import openai_tools

    from .openai_runtime import httpx_transport

    prompt = (FIXTURE / "prompt.txt").read_text(encoding="utf-8")
    card = json.loads((FIXTURE / "card.json").read_text(encoding="utf-8"))
    expected = json.loads((FIXTURE / "expected.json").read_text())["first_request_prompt_tokens"]
    content = [{"type": "text", "text": prompt}]
    for index, camera in enumerate(card["images"]):
        size = next(c for c in card["station"]["cameras"] if c["name"] == camera)
        data = png(size["cols"], size["rows"], (90 + 40 * index, 110, 130))
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()},
            }
        )
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": content}],
        "tools": openai_tools(coder_tools()),
        "max_tokens": 1,
        "temperature": 0.0,
    }
    if args.wire_format == "coder":
        body.update(separate_reasoning=False, chat_template_kwargs={"enable_thinking": False})
    key = os.environ[args.api_key_env] if args.api_key_env else None
    started = time.perf_counter()
    try:
        code, reply = httpx_transport(key)(args.base_url + "/chat/completions", body, 60)
    except Exception as exc:
        print(f"Model request failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    total = time.perf_counter() - started
    if code != 200 or not isinstance(reply, dict) or not reply.get("choices"):
        print(f"Invalid Chat Completions response (HTTP {code})", file=sys.stderr)
        return 1
    if args.wire_format == "openai":
        print(f"OK: {args.model} accepted the multimodal request with tool definitions")
        return 0
    try:
        got = int(reply["usage"]["prompt_tokens"])
    except (KeyError, TypeError, ValueError):
        parser.error("expected usage.prompt_tokens in the server response")
    if got == expected:
        print(f"OK: {got} prompt tokens, as in the paper's evaluation")
        timing = reply.get("pyrua_timing")
        if isinstance(timing, dict) and isinstance(timing.get("server_s"), (int, float)):
            # the PyRUA-Coder API times its side of the request; the rest of the wait is the network
            model, queue = timing.get("inference_s") or 0.0, timing.get("queue_s") or 0.0
            other = max(0.0, timing["server_s"] - model - queue)
            print(
                f"time: {total:.2f} s = model {model:.2f} s + "
                f"queue {queue:.2f} s + other server {other:.2f} s "
                f"+ network {max(0.0, total - timing['server_s']):.2f} s "
                f"({len(json.dumps(body).encode()) / 1e6:.2f} MB request, 1-token reply)"
            )
        return 0
    print(
        f"MISMATCH: the server counts {got} prompt tokens, "
        f"the paper's evaluation server counted {expected}. "
        "Serve with serve/launch_sglang.py (the tools block), --disable-fast-image-processor "
        "and the "
        "checkpoint's own chat template; see the Coder branch serving guide.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
