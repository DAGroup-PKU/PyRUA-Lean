# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
"""Publish the latest Coder HUD and record one frame per physical step."""

from __future__ import annotations

import os
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from .hud_canvas import SIZE, HudCanvas, i420


@contextmanager
def record_video(path: Path, fps: int):
    with TemporaryDirectory(prefix=".steps-", dir=path.parent) as folder:
        staged = Path(folder) / path.name
        with subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-n",
                "-v",
                "error",
                "-xerror",
                "-filter_threads",
                "1",
                "-f",
                "rawvideo",
                "-pixel_format",
                "yuv420p",
                "-video_size",
                f"{SIZE[0]}x{SIZE[1]}",
                "-framerate",
                str(fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-crf",
                "17",
                "-preset",
                "veryfast",
                str(staged),
            ],
            stdin=subprocess.PIPE,
        ) as encoder:
            yield encoder.stdin
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, encoder.args)
        # Never overwrite another recording, even if it appeared during encoding.
        path.hardlink_to(staged)


class StepVideo:
    """One policy-thread writer. Readers see the previous or the next complete I420 frame."""

    def __init__(self, out_dir: Path, hud: HudCanvas):
        self._movie = out_dir / "skydive_steps.mp4"
        self._live = out_dir / "live_hud.i420"
        self._hud = hud
        self._stack = ExitStack()
        self._pipe = None
        self.latest = b""
        self.times: list[float] = []

    def __enter__(self):
        self._movie.parent.mkdir(parents=True, exist_ok=True)
        for path in (self._movie, self._live):
            if path.is_symlink() or path.exists():
                raise FileExistsError(f"refusing to overwrite {path}")
        self.start = time.monotonic()
        return self

    def publish(self, frame: bytes) -> None:
        if len(frame) != SIZE[0] * SIZE[1] * 3 // 2:
            raise ValueError("expected a 1280x720 I420 frame")
        pending = NamedTemporaryFile(dir=self._live.parent, delete=False)
        try:
            with pending:
                pending.write(frame)
            os.replace(pending.name, self._live)
        finally:
            Path(pending.name).unlink(missing_ok=True)
        self.latest = frame

    def write(self, images: dict[str, np.ndarray]) -> None:
        """Capture exactly the RGB observations of this native action."""
        if images.keys() != self._hud.slots.keys():
            raise ValueError(f"expected exactly the cameras {self._hud.cameras}")
        self.publish(i420(self._hud.render(images)))
        self._record()

    def _record(self):
        self.times.append(time.monotonic() - self.start)
        if self._pipe is None:
            self._pipe = self._stack.enter_context(record_video(self._movie, 20))
        self._pipe.write(self.latest)

    def __exit__(self, kind, exc, tb):
        try:
            # An observation-only episode (including loopback) still has a viewable still.
            if kind is None and self.latest and not self.times:
                self._record()
        finally:
            self._stack.close()
