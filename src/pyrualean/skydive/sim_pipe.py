# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
"""Binary frames and NDJSON actions for Freefall's Rust sim-pipe transport."""

from __future__ import annotations

import base64
import json
import struct
import subprocess
from threading import Lock

# Leave room for the IDs and source Freefall adds to the 8,192-byte upstream event.
_EVENT_BYTES = 7_500


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _append_bytes(text):
    return len(_json({"type": "input.text.append", "text": text}).encode())


def send_instruction(pipe, text: str) -> int:
    """Append the complete reference, splitting on lines and budgeting escaped UTF-8."""
    budget = _EVENT_BYTES - _append_bytes("")
    parts = []
    used = sent = 0
    for line in text.splitlines(keepends=True):
        size = len(_json(line).encode()) - 2  # omit the string's surrounding quotes
        if used and used + size > budget:
            pipe.append("".join(parts))
            sent += 1
            parts.clear()
            used = 0
        if size <= budget:
            parts.append(line)
            used += size
            continue
        # A single oversized line has no natural break. Never split a UTF-8 codepoint.
        for char in line:
            width = len(_json(char).encode()) - 2
            if used + width > budget:
                pipe.append("".join(parts))
                sent += 1
                parts.clear()
                used = 0
            parts.append(char)
            used += width
    if parts:
        pipe.append("".join(parts))
        sent += 1
    return sent


def send_feedback(pipe, response):
    text = _json(response)
    if _append_bytes(text) <= _EVENT_BYTES:
        pipe.append(text)
        return
    # Account for the escaped command ID and reserve ten digits per part counter.
    part = dict(
        type="pyrua.result.part", command_id=response["command_id"], index=0, count=0, base64=""
    )
    chunk_bytes = (_EVENT_BYTES - _append_bytes(_json(part)) - 18) // 4 * 3
    if chunk_bytes <= 0:
        raise ValueError("command ID too long for a feedback packet")
    data = text.encode()
    part["count"] = (len(data) + chunk_bytes - 1) // chunk_bytes
    for index, start in enumerate(range(0, len(data), chunk_bytes)):
        part["index"] = index
        part["base64"] = base64.b64encode(data[start : start + chunk_bytes]).decode("ascii")
        pipe.append(_json(part))


class SimPipe:
    """NDJSON from the main client, framed binary writes in the opposite direction."""

    def __init__(
        self, binary, *, loopback=False, timeout=2400, stderr_log=None, session_config=None
    ):
        self.loopback = loopback
        self.stderr_log = stderr_log
        self.args = [
            str(binary),
            "--mode",
            "sim-pipe",
            "--transport",
            "rust",
            "--fps",
            "15",
            "--timeout",
            str(timeout),
        ]
        if session_config is not None:
            self.args.extend(["--session-config", str(session_config)])
        if loopback:
            self.args.append("--sim-loopback")
        self.writer = Lock()

    def __enter__(self):
        stderr = open(self.stderr_log, "ab") if self.stderr_log is not None else None
        try:
            self.process = subprocess.Popen(
                self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr
            )
        finally:
            if stderr is not None:
                stderr.close()
        try:
            self.ready = self.read()
            if self.ready["kind"] != "ready" or bool(self.ready.get("loopback")) != self.loopback:
                raise RuntimeError("freefall did not confirm the requested sim-pipe mode")
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        try:
            self.process.stdin.close()
            return self.process.wait(timeout=8)
        except (subprocess.TimeoutExpired, BrokenPipeError):
            self.process.kill()
            return self.process.wait()
        finally:
            self.process.stdout.close()

    def __exit__(self, kind, exc, tb):
        code = self.close()
        if code and exc is None:
            raise RuntimeError(f"freefall exited {code}")

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise EOFError("sim-pipe closed")
        packet = json.loads(line)
        if packet["kind"] == "error":
            raise RuntimeError(packet.get("message", "sim-pipe error"))
        return packet

    def _write(self, header, payload):
        with self.writer:
            stream = self.process.stdin
            stream.write(header)
            stream.write(payload)
            stream.flush()

    def frame(self, pixels, tag=b"RGB3"):
        if len(pixels) != {b"RGB3": 2764800, b"I420": 1382400}.get(tag):
            raise ValueError("invalid sim-pipe frame")
        self._write(tag, pixels)

    def event(self, event):
        data = _json(event).encode()
        if not 1 <= len(data) <= _EVENT_BYTES:
            raise ValueError(f"EVNT outside 1..{_EVENT_BYTES} bytes")
        self._write(struct.pack(">4sI", b"EVNT", len(data)), data)

    def append(self, text):
        self.event({"type": "input.text.append", "text": text})
