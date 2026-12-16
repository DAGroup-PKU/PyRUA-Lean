# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Coder perception from RoboCasa's upright RGB and optical-axis depth images."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import robotwin_sight as sight


class _View:
    def __init__(self, rgb: np.ndarray, depth: np.ndarray, meta: dict[str, Any]) -> None:
        if depth.ndim != 2 or rgb.shape != (*depth.shape, 3):
            raise ValueError(f"unaligned camera images: RGB {rgb.shape}, depth {depth.shape}")
        self.rgb = rgb
        self.depth = depth
        self.k = np.asarray(meta["intrinsic"], dtype=float)
        self.pose = np.asarray(meta["extrinsic_cam2world"], dtype=float)
        if (
            self.k.shape != (3, 3) or self.pose.shape != (4, 4)
            or not np.isfinite(self.k).all() or not np.isfinite(self.pose).all()
            or self.k[0, 0] <= 0 or self.k[1, 1] <= 0
        ):
            raise ValueError("invalid RoboCasa camera calibration")
        # The clipping planes are not observed surfaces. Strict bounds also exclude NaN and inf.
        self.near = float(meta.get("depth_near", 0.0))
        self.far = float(meta.get("depth_far", math.inf))

    def metadata(self) -> dict[str, Any]:
        """Coder and MuJoCo both use right, up, back camera axes."""
        return {
            "shape": list(self.rgb.shape),
            "intrinsic_matrix": self.k.tolist(),
            "extrinsic_matrix": self.pose.tolist(),
            "has_depth": True,
        }

    def _world(self, row: int | np.ndarray, col: int | np.ndarray, z: float | np.ndarray) -> np.ndarray:
        """The camera looks down -z, and upright image rows run against camera +y."""
        x = (col - self.k[0, 2]) * z / self.k[0, 0]
        y = (self.k[1, 2] - row) * z / self.k[1, 1]
        world = np.stack((x, y, -z), axis=-1) @ self.pose[:3, :3].T
        world += self.pose[:3, 3]
        return world

    def back_project(self, camera: str, row: int, col: int) -> dict[str, Any]:
        h, w = self.depth.shape
        if not (0 <= row < h and 0 <= col < w):
            return {"error": f"pixel out of range: row 0..{h - 1}, col 0..{w - 1}"}
        z = float(self.depth[row, col])
        if not self.near < z < self.far:
            return {"error": f"invalid depth at pixel: {z}"}
        return {
            "camera": camera,
            "pixel": [row, col],
            "depth_m": round(z, 4),
            "world_xyz": [round(float(v), 4) for v in self._world(row, col, z)],
        }

    def _points(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        z = self.depth[rows, cols]
        valid = (z > self.near) & (z < self.far)
        if not valid.all():
            rows, cols, z = rows[valid], cols[valid], z[valid]
        return self._world(rows, cols, z)

    def _support_z(self, mask: np.ndarray, rows: np.ndarray, cols: np.ndarray, points: np.ndarray) -> float:
        """Estimate the local counter, shelf or floor, not a single kitchen-wide table height."""
        # Look for a horizontal plane just outside the object, no higher than its visible foot.
        # Where none is visible, measure only the visible height, trimming stray low pixels.
        bottom = float(np.percentile(points[:, 2], 100 - sight.TOP_PERCENTILE))
        pad = sight.RIM_PX
        r0, c0 = max(0, int(rows.min()) - pad), max(0, int(cols.min()) - pad)
        crop = mask[r0 : rows.max() + pad + 1, c0 : cols.max() + pad + 1]
        r, c = np.nonzero(sight.rim(crop))
        r += r0
        c += c0
        z = self._points(r, c)[:, 2]
        levels = np.sort(z[z <= bottom + sight.ABOVE_TABLE_M])
        if levels.size < sight.MIN_POINTS:
            return bottom
        # Densest 4 mm band; a few points on a wall behind the mask are not a support.
        ends = np.searchsorted(levels, levels + sight.ABOVE_TABLE_M, side="right")
        counts = ends - np.arange(levels.size)
        start = int(counts.argmax())
        if counts[start] < max(sight.MIN_POINTS, 0.1 * z.size):
            return bottom
        return float(np.median(levels[start : ends[start]]))

    def geometry(self, mask: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> dict[str, Any]:
        points = self._points(rows, cols)
        if len(points) < sight.MIN_POINTS:
            return {"geometry_error": "too few valid depth points under the mask"}
        support = self._support_z(mask, rows, cols, points)
        above = np.count_nonzero(points[:, 2] > support + sight.ABOVE_TABLE_M)
        if above < sight.MIN_POINTS or above <= sight.FLAT_MAX_ABOVE_SHARE * len(points):
            geo = sight.flat_geometry(points, support)
        else:
            geo = sight.object_geometry(points, support)
        return geo or {"geometry_error": "too few points to measure the object's footprint"}


class Vision:
    """The current RGB-D views. Recorded steps retain their own JSON camera calibration."""

    def __init__(self, sam3: Any) -> None:
        self._sam3 = sam3
        self._views: dict[str, _View] = {}

    def update(self, views: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]]) -> None:
        self._views = {camera: _View(*view) for camera, view in views.items()}

    def metadata(self) -> dict[str, dict[str, Any]]:
        return {camera: view.metadata() for camera, view in self._views.items()}

    def execute(self, name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        if name not in ("segment", "locate", "back_project"):
            return {"error": f"unknown vision tool {name!r}"}
        camera = kwargs.get("camera", "cam_head")
        if camera not in self._views:
            return {"error": f"camera must be one of {tuple(self._views)}, got {camera!r}"}
        view = self._views[camera]
        if name == "back_project":
            try:
                row, col = int(kwargs.get("row")), int(kwargs.get("col"))
            except (TypeError, ValueError, OverflowError):
                return {"error": "row and col must be pixel indices"}
            return view.back_project(camera, row, col)

        prompt = kwargs.get("text_prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return {"error": "text_prompt must be a non-empty string"}
        try:
            minimum = float(kwargs.get("min_score", 0.2))
        except (TypeError, ValueError, OverflowError):
            return {"error": "min_score must be a number"}
        if not 0 <= minimum <= 1:
            return {"error": "min_score must be between 0 and 1"}
        if self._sam3 is None:
            return {"error": "SAM3 is not configured for locate or segment"}
        try:
            res = self._sam3.segment(view.rgb, text_prompt=prompt, min_score=minimum)
        except RuntimeError as exc:
            return {"error": str(exc)}

        out: dict[str, Any] = {"camera": camera, "text_prompt": prompt, "found": False}
        if not res.found:
            return out
        mask = np.asarray(res.mask)
        if mask.shape != view.depth.shape:
            return {"error": f"SAM3 mask {mask.shape} does not match the image {view.depth.shape}"}
        if mask.dtype != np.bool_:
            if mask.dtype.kind not in "uif" or not np.isfinite(mask).all():
                return {"error": "invalid SAM3 mask"}
            mask = mask > 0
        rows, cols = np.nonzero(mask)
        count = int(rows.size)
        if not count:
            return out
        score = float(res.score) if res.score is not None else None
        if score is not None and not minimum <= score <= 1:
            return out
        sr, sc = int(rows.sum()), int(cols.sum())
        out.update(
            found=True,
            score=round(score, 3) if score is not None else None,
            centroid_rc=[sr // count, sc // count],
        )
        if name == "segment":
            box = getattr(res, "box", None)
            out["box_px"] = [float(v) for v in box] if box is not None else None
            out["mask_shape"] = list(mask.shape)
            out["mask_moments"] = [count, sr, sc]
        else:
            out["area_px"] = count
            out.update(view.geometry(mask, rows, cols))
        return out
