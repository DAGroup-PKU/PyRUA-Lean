# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
"""Full-bleed camera pixels for the 720p media track. Metadata travels only on SCTP."""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt

import numpy as np
from PIL import Image

SIZE = (1280, 720)


def _slots(count: int):
    # Use even seams for 4:2:0. Resize each full field of view, without crops or dead zones.
    if count == 3:
        return ((0, 0, 720, 720), (720, 0, 560, 360), (720, 360, 560, 360))
    cols = isqrt(count - 1) + 1
    rows = (count + cols - 1) // cols
    if cols > SIZE[0] // 2 or rows > SIZE[1] // 2:
        raise ValueError("too many cameras for the canvas")
    slots = []
    for row in range(rows):
        n = min(cols, count - row * cols)
        top = row * 360 // rows * 2
        bottom = (row + 1) * 360 // rows * 2
        for col in range(n):
            left = col * 640 // n * 2
            right = (col + 1) * 640 // n * 2
            slots.append((left, top, right - left, bottom - top))
    return tuple(slots)


@dataclass(frozen=True)
class Region:
    """One full camera rectangle. Coordinates are half-open."""

    x: int
    y: int
    width: int
    height: int
    rows: int
    cols: int

    def pixel(self, x: int, y: int) -> tuple[int, int] | None:
        if not (self.x <= x < self.x + self.width and self.y <= y < self.y + self.height):
            return None
        # Sample the centre of the displayed pixel, even for downscaled images.
        return (
            (2 * (y - self.y) + 1) * self.rows // (2 * self.height),
            (2 * (x - self.x) + 1) * self.cols // (2 * self.width),
        )

    def screen(self, row: int, col: int) -> tuple[int, int]:
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError("pixel outside native image")
        return (
            self.x + (2 * col + 1) * self.width // (2 * self.cols),
            self.y + (2 * row + 1) * self.height // (2 * self.rows),
        )


def _image(data):
    if (
        isinstance(data, np.ndarray)
        and data.dtype == np.uint8
        and data.ndim == 3
        and data.shape[2] == 3
    ):
        data = Image.fromarray(data)
    if not isinstance(data, Image.Image) or data.mode != "RGB" or not min(data.size):
        raise ValueError("expected nonempty HWC uint8 RGB or PIL RGB")
    return data


def i420(frame: Image.Image) -> bytes:
    """BT.601 limited-range Y, then 2x2-averaged U and V. No JPEG round trip."""
    if frame.size != SIZE or frame.mode != "RGB":
        raise ValueError("expected 1280x720 RGB")
    matrix = (
        0.256788,
        0.504129,
        0.097906,
        16,
        -0.148223,
        -0.290993,
        0.439216,
        128,
        0.439216,
        -0.367788,
        -0.071427,
        128,
    )
    y, u, v = frame.convert("RGB", matrix).split()
    return b"".join(
        (y.tobytes(), *(p.resize((640, 360), Image.Resampling.BOX).tobytes() for p in (u, v)))
    )


class HudCanvas:
    """A single tiling shared by the prompt, frame renderer and click decoder."""

    def __init__(self, cameras):
        self.cameras = tuple(cameras)
        if not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("expected distinct cameras")
        self.slots = dict(zip(self.cameras, _slots(len(self.cameras)), strict=True))
        self.regions: dict[str, Region] = {}

    def camera_pixel(self, x, y) -> tuple[str, int, int]:
        if not all(
            type(v) in (int, float) and 0 <= v < n for v, n in zip((x, y), SIZE, strict=True)
        ):
            raise ValueError("expected absolute x,y in the 720p image")
        for camera, region in self.regions.items():
            rc = region.pixel(int(x), int(y))
            if rc is not None:
                return camera, *rc
        raise ValueError("no displayed observation")

    def render(self, images) -> Image.Image:
        canvas = Image.new("RGB", SIZE)
        regions = {}
        for camera, (x, y, w, h) in self.slots.items():
            source = _image(images[camera])
            regions[camera] = Region(x, y, w, h, source.height, source.width)
            if source.size != (w, h):
                source = source.resize((w, h), Image.Resampling.BILINEAR)
            canvas.paste(source, (x, y))
        self.regions = regions
        return canvas
