"""Optional line-oriented terminal input for simulated Duplex episodes."""

from __future__ import annotations

import os
import select
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .voice import VoiceDuplexStream


def submit_line(stream: VoiceDuplexStream, line: str, *, continuous: bool) -> None:
    """Submit one typed redirect, or queue a task for the next idle period."""
    line = line.strip()
    if not line:
        return
    command, _, body = line.partition(" ")
    queued = command in ("/next", "/next-wav")
    if queued and not continuous:
        raise ValueError("Use --duplex-continuous for a follow-up task")
    if command in ("/wav", "/next-wav"):
        path = Path(body.strip()).expanduser()
        if not path.is_absolute() or not path.is_file() or path.suffix.lower() != ".wav":
            raise ValueError("Provide an absolute path to a WAV file")
        if stream.asr_worker is None:
            raise ValueError("Configure --voice-asr-url or --voice-whisper-dir for audio")
        stream.submit_wav(path, is_idle=queued)
    elif command == "/stop":
        stream.submit_text("operator stop", safety_stop=True)
    elif command == "/next" and body.strip():
        stream.submit_text(body.strip(), is_idle=True)
    elif line.startswith("/"):
        raise ValueError("Use a text redirect, /next TEXT, /wav PATH, /next-wav PATH or /stop")
    else:
        stream.submit_text(line)


@contextmanager
def listen(stream: VoiceDuplexStream, *, continuous: bool) -> Iterator[None]:
    """Read UTF-8 lines without leaving a thread blocked on buffered stdin at shutdown."""
    fd = sys.stdin.fileno()
    done = threading.Event()

    def handle(raw: bytes) -> None:
        try:
            submit_line(stream, raw.decode("utf-8"), continuous=continuous)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Steering input: {exc}", file=sys.stderr, flush=True)

    def reader() -> None:
        pending = b""
        while not done.is_set():
            if not select.select([fd], [], [], 0.1)[0]:
                continue
            chunk = os.read(fd, 4096)
            if not chunk:
                if pending:
                    handle(pending)
                return
            *lines, pending = (pending + chunk).split(b"\n")
            for line in lines:
                if done.is_set():
                    return
                handle(line)

    thread = threading.Thread(target=reader, name="duplex-stdin", daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
