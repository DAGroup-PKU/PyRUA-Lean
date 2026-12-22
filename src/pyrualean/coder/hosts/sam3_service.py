# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""SAM3 as a small HTTP service, and the client the tools segment through.

:mod:`.sam3_local` loads SAM3 into the process that plays an episode: right for one policy
server that plays one episode after another, costly when a machine plays many episodes at
once (every process would hold its own copy of the model on the card).  This module serves
one :class:`.sam3_local.LocalSam3` to all of them::

    python -m pyrualean.coder.hosts.sam3_service --port 8455 --gpu 0      # needs torch and sam3

and :class:`Remote` is its client, with the ``segment`` call and the answer of
:class:`.sam3_local.LocalSam3`, so the tools do not know which of them they hold.  Nothing but the
standard library on the client's side.

Protocol: ``POST /segment?min_score=..&text_prompt=..`` (or ``&row=..&col=..``), body the
picture as PNG; the answer is JSON (``found``, ``score``, ``box``, ``reason``, ``shape`` and
``mask``: the mask's bits packed row by row, zlib-compressed, base64).  ``GET /healthz``.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

from .sam3_local import Segmented


def _png(image: Any) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(np.asarray(image)[..., :3].astype(np.uint8))).save(
        buffer, format="PNG", compress_level=1
    )
    return buffer.getvalue()


def _unpng(data: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def pack_mask(mask: np.ndarray) -> dict[str, Any]:
    mask = np.asarray(mask, dtype=bool)
    bits = np.packbits(mask.reshape(-1))
    return {
        "shape": [int(mask.shape[0]), int(mask.shape[1])],
        "mask": base64.b64encode(zlib.compress(bits.tobytes(), 1)).decode("ascii"),
    }


def unpack_mask(shape: Any, data: str) -> np.ndarray:
    h, w = int(shape[0]), int(shape[1])
    bits = np.frombuffer(zlib.decompress(base64.b64decode(data)), dtype=np.uint8)
    return np.unpackbits(bits)[: h * w].reshape(h, w).astype(bool)


class Remote:
    """A SAM3 service's client: ``segment`` as :class:`.sam3_local.LocalSam3` has it."""

    def __init__(self, endpoint: str, timeout_s: float = 120.0) -> None:
        endpoint = endpoint.strip().rstrip("/")
        if "://" not in endpoint:
            endpoint = "http://" + endpoint
        self.endpoint = endpoint
        self.timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._last: tuple[int, bytes] | None = None

    def _body(self, image: Any) -> bytes:
        # the same picture is put to several prompts in a row: encode it once
        pixels = np.asarray(image)
        key = hash((pixels.shape, pixels.tobytes()))
        with self._lock:
            if self._last is None or self._last[0] != key:
                self._last = (key, _png(pixels))
            return self._last[1]

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.endpoint + "/healthz", timeout=10) as reply:  # noqa: S310
                return reply.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def segment(
        self,
        image: Any,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> Segmented:
        has_text = isinstance(text_prompt, str) and bool(text_prompt.strip())
        if has_text == (point is not None):
            raise ValueError("provide exactly one of text_prompt or point")
        query: dict[str, Any] = {"min_score": float(min_score)}
        if has_text:
            query["text_prompt"] = str(text_prompt).strip()
        else:
            assert point is not None
            query["row"], query["col"] = int(point[0]), int(point[1])
        request = urllib.request.Request(  # noqa: S310 - the configured service
            f"{self.endpoint}/segment?{urllib.parse.urlencode(query)}",
            data=self._body(image),
            headers={"Content-Type": "image/png"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as reply:  # noqa: S310
                answer = json.loads(reply.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"the SAM3 service answered {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError(
                f"the SAM3 service at {self.endpoint} is unreachable: {exc}"
            ) from exc
        mask = None
        if answer.get("found") and answer.get("mask"):
            mask = unpack_mask(answer["shape"], answer["mask"])
        return Segmented(
            found=bool(answer.get("found")),
            score=answer.get("score"),
            box=answer.get("box"),
            mask=mask,
            reason=answer.get("reason"),
        )


def _handler(model: Any) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_: Any) -> None:  # quiet: one line per request is too much
            return

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - http.server's name
            if self.path.split("?")[0] == "/healthz":
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "unknown path"})

        def do_POST(self) -> None:  # noqa: N802 - http.server's name
            path, _, raw_query = self.path.partition("?")
            if path != "/segment":
                self._send(404, {"error": "unknown path"})
                return
            query = {k: v[-1] for k, v in urllib.parse.parse_qs(raw_query).items()}
            try:
                length = int(self.headers.get("Content-Length") or 0)
                image = _unpng(self.rfile.read(length))
                kwargs: dict[str, Any] = {"min_score": float(query.get("min_score", 0.2))}
                if "text_prompt" in query:
                    kwargs["text_prompt"] = query["text_prompt"]
                else:
                    kwargs["point"] = [int(query["row"]), int(query["col"])]
                res = model.segment(image, **kwargs)
            except (ValueError, KeyError) as exc:
                self._send(400, {"error": f"{type(exc).__name__}: {exc}"})
                return
            except Exception as exc:  # noqa: BLE001 - reported to the caller
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
                return
            answer: dict[str, Any] = {
                "found": bool(res.found),
                "score": res.score,
                "box": res.box,
                "reason": res.reason,
            }
            if res.found and res.mask is not None:
                answer.update(pack_mask(res.mask))
            self._send(200, answer)

    return Handler


def serve(model: Any, host: str, port: int) -> ThreadingHTTPServer:
    """An HTTP server over ``model.segment``; the caller runs ``serve_forever()``."""

    server = ThreadingHTTPServer((host, int(port)), _handler(model))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="pyrualean coder sam3", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8455)
    parser.add_argument("--gpu", type=int, default=None, help="the card SAM3 is loaded on")
    parser.add_argument("--checkpoint", default=None, help="default: $SAM3_CHECKPOINT_PATH")
    args = parser.parse_args(argv)
    from . import sam3_local

    model = sam3_local.shared(args.checkpoint, cuda_device=args.gpu)
    server = serve(model, args.host, args.port)
    print(f"[sam3_service] serving on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()


__all__ = ["Remote", "main", "pack_mask", "serve", "unpack_mask"]
