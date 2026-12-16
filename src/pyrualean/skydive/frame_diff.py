# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Visual frame-diff gating and lightweight RGB-D target tracking (Tier-0 perception).

Implements two Skydive-inspired visual mechanisms on CPU (<2 ms per frame):

1. :class:`FrameDiffGate`: 64x48 dense luminance grid with unchanged-baseline semantics
   (inspired by Skydive's frame-diff encoding and Freefall's ``FrameGate``). Baseline
   updates only when change exceeds threshold so slow drift accumulates instead of
   disappearing into heartbeats.
2. :class:`VisualTargetTracker`: Fast RGB-D target anchor seeded purely from the
   non-privileged ``robo.locate`` / ``robo.segment`` mask + RGB-D observation. During
   open-gripper approach motions, tracks local target displacement while explicitly
   excluding robot-arm pixels, enabling ~5-20 Hz closed-loop visual servoing for smooth
   target motion (e.g. conveyor / nudge) and instant preemption on large target jumps.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FrameDiffResult:
    """Outcome of comparing a live RGB frame against the baseline."""

    changed: bool
    diff_pct: float  # fraction of 64x48 cells whose luma moved >= pixel_threshold
    mean_abs_diff: float  # mean absolute luma difference (0..255)
    dirty_bbox: tuple[float, float, float, float] | None  # (r0, c0, r1, c1) normalized 0..1


def _luma_grid(rgb: np.ndarray, grid_h: int = 48, grid_w: int = 64) -> np.ndarray:
    """Downsample RGB uint8 array to (grid_h, grid_w) float32 luminance in <0.3 ms."""
    arr = np.asarray(rgb)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        h, w = arr.shape[0], arr.shape[1]
        # Strided block average when evenly divisible, else nearest-grid slice
        sh = max(1, h // grid_h)
        sw = max(1, w // grid_w)
        trimmed = arr[: sh * grid_h, : sw * grid_w, :3]
        if trimmed.shape[0] == sh * grid_h and trimmed.shape[1] == sw * grid_w:
            small = trimmed.reshape(grid_h, sh, grid_w, sw, 3).mean(axis=(1, 3))
        else:
            ri = np.linspace(0, h - 1, grid_h).astype(np.intp)
            ci = np.linspace(0, w - 1, grid_w).astype(np.intp)
            small = arr[np.ix_(ri, ci)][..., :3].astype(np.float32)
        return (
            0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]
        ).astype(np.float32)
    h, w = arr.shape[0], arr.shape[1]
    ri = np.linspace(0, h - 1, grid_h).astype(np.intp)
    ci = np.linspace(0, w - 1, grid_w).astype(np.intp)
    return arr[np.ix_(ri, ci)].astype(np.float32)


class FrameDiffGate:
    """Dense 64x48 luminance diff detector with unchanged-baseline accumulation."""

    def __init__(
        self,
        *,
        grid_h: int = 48,
        grid_w: int = 64,
        pixel_threshold: float = 8.0,
        change_pct_threshold: float = 0.004,
    ) -> None:
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.pixel_threshold = float(pixel_threshold)
        self.change_pct_threshold = float(change_pct_threshold)
        self._baselines: dict[str, np.ndarray] = {}

    def reset(self, camera: str | None = None) -> None:
        if camera is None:
            self._baselines.clear()
        else:
            self._baselines.pop(camera, None)

    def update(self, camera: str, rgb: np.ndarray, *, commit_if_changed: bool = True) -> FrameDiffResult:
        """Compare ``rgb`` to ``camera``'s baseline; commit baseline only when changed."""
        grid = _luma_grid(rgb, self.grid_h, self.grid_w)
        prev = self._baselines.get(camera)
        if prev is None or prev.shape != grid.shape:
            self._baselines[camera] = grid
            return FrameDiffResult(True, 1.0, 255.0, (0.0, 0.0, 1.0, 1.0))
        diff = np.abs(grid - prev)
        mean_abs = float(diff.mean())
        mask = diff >= self.pixel_threshold
        diff_pct = float(mask.mean())
        changed = diff_pct >= self.change_pct_threshold
        bbox: tuple[float, float, float, float] | None = None
        if mask.any():
            rs, cs = np.nonzero(mask)
            bbox = (
                round(float(rs.min()) / self.grid_h, 3),
                round(float(cs.min()) / self.grid_w, 3),
                round(float(rs.max() + 1) / self.grid_h, 3),
                round(float(cs.max() + 1) / self.grid_w, 3),
            )
        if changed and commit_if_changed:
            self._baselines[camera] = grid
        return FrameDiffResult(changed, diff_pct, mean_abs, bbox)

    def commit(self, camera: str, rgb: np.ndarray) -> None:
        self._baselines[camera] = _luma_grid(rgb, self.grid_h, self.grid_w)


@dataclass
class TargetAnchor:
    """Non-privileged appearance + 3D anchor registered when ``robo.locate`` succeeds."""

    prompt: str
    camera: str
    center_xyz: tuple[float, float, float]
    top_z: float | None
    centroid_rc: tuple[int, int]
    box_rc: tuple[int, int, int, int]  # (r0, c0, r1, c1)
    color_mean: np.ndarray  # (3,) float32 RGB mean of object pixels
    color_std: np.ndarray  # (3,) float32 RGB std
    patch_rgb: np.ndarray  # 16x16 appearance patch for fast static check
    tmpl_rgb: np.ndarray  # (bh, bw, 3) uint8 object template crop
    tmpl_mask: np.ndarray  # (bh, bw) bool object mask inside crop
    area_px: int
    registered_step: int
    registered_t: float
    last_xyz: tuple[float, float, float]
    last_centroid_rc: tuple[int, int]
    origin_mask_xy: tuple[float, float] | None = None
    origin_mask_z: float | None = None
    origin_depth_m: float | None = None
    origin_yaw_rad: float | None = None
    last_yaw_rad: float | None = None
    vel_xy: tuple[float, float] = (0.0, 0.0)
    vel_rc: tuple[float, float] = (0.0, 0.0)
    last_track_t: float = 0.0
    drift_streak: int = 0
    tmpl_grad: np.ndarray | None = None
    jump_confirm_count: int = 0
    projected_box: bool = False


@dataclass(frozen=True)
class TrackUpdate:
    """Result of one fast visual tracking check (~1-3 ms on CPU)."""

    status: str  # "static" | "smooth_drift" | "large_jump" | "vanished" | "occluded" | "no_anchor"
    prompt: str = ""
    anchor_xyz: tuple[float, float, float] | None = None
    new_xyz: tuple[float, float, float] | None = None
    delta_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    delta_yaw_deg: float = 0.0
    vel_xy: tuple[float, float] = (0.0, 0.0)
    lead_xyz: tuple[float, float, float] | None = None
    shift_m: float = 0.0
    confidence: float = 0.0
    reacquired_via_sam3: bool = False


def _downsample_patch(patch: np.ndarray, size: int = 16) -> np.ndarray:
    h, w = patch.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size, 3), dtype=np.float32)
    ri = np.linspace(0, h - 1, size).astype(np.intp)
    ci = np.linspace(0, w - 1, size).astype(np.intp)
    return patch[np.ix_(ri, ci)][..., :3].astype(np.float32)


def _grad_mag_u8(rgb: np.ndarray) -> np.ndarray:
    """Fast (<0.4 ms) illumination-invariant gradient magnitude map (uint8, HxW)."""
    arr = np.asarray(rgb)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        gray = (
            0.299 * arr[..., 0].astype(np.float32)
            + 0.587 * arr[..., 1].astype(np.float32)
            + 0.114 * arr[..., 2].astype(np.float32)
        )
    else:
        gray = arr.astype(np.float32)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return np.zeros(gray.shape[:2], dtype=np.uint8)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.hypot(gx, gy)
    return np.clip(mag * 0.7, 0.0, 255.0).astype(np.uint8)


def _wrap_half_turn_deg(deg: float) -> float:
    """Wrap planar yaw delta into [-90, +90] deg (parallel-jaw two-finger symmetry)."""
    d = (deg + 90.0) % 180.0 - 90.0
    return float(d)


class VisualTargetTracker:
    """Fast RGB-D target displacement tracker for dynamic / moving-target reflex.

    Strictly non-privileged: anchored solely by ``robo.locate`` masks and tracked
    via RGB color/appearance similarity + depth back-projection inside a search ROI,
    excluding pixels belonging to the robot arm.
    """

    def __init__(
        self,
        *,
        smooth_min_m: float = 0.018,
        jump_threshold_m: float = 0.095,
        search_margin_px: int = 140,
        min_confidence: float = 0.64,
        max_anchor_age_steps: int = 350,
        enable_multiscale: bool = True,
        enable_velocity_lead: bool = True,
        velocity_lead_max_s: float = 0.28,
        enable_4dof: bool = True,
    ) -> None:
        self.smooth_min_m = float(smooth_min_m)
        self.jump_threshold_m = float(jump_threshold_m)
        self.search_margin_px = int(search_margin_px)
        self.min_confidence = float(min_confidence)
        self.max_anchor_age_steps = int(max_anchor_age_steps)
        self.enable_multiscale = bool(enable_multiscale)
        self.enable_velocity_lead = bool(enable_velocity_lead)
        self.velocity_lead_max_s = float(velocity_lead_max_s)
        self.enable_4dof = bool(enable_4dof)
        self._anchors: list[TargetAnchor] = []
        self._max_anchors = 12

    def clear(self) -> None:
        self._anchors.clear()

    def remove_near(self, xy: tuple[float, float], radius_m: float = 0.08) -> int:
        """Drop anchors near ``xy`` (e.g. an object just grasped into the robot's hand)."""
        before = len(self._anchors)
        kept: list[TargetAnchor] = []
        for a in self._anchors:
            d_last = math.hypot(float(xy[0]) - a.last_xyz[0], float(xy[1]) - a.last_xyz[1])
            d_orig = math.hypot(float(xy[0]) - a.center_xyz[0], float(xy[1]) - a.center_xyz[1])
            if min(d_last, d_orig) > radius_m:
                kept.append(a)
        self._anchors = kept
        return before - len(kept)

    def register(
        self,
        *,
        prompt: str,
        camera: str,
        center_xyz: tuple[float, float, float],
        top_z: float | None,
        centroid_rc: tuple[int, int] | None,
        box_px: Any,
        color_rgb: np.ndarray,
        mask: np.ndarray | None = None,
        depth_m: np.ndarray | None = None,
        intrinsic: np.ndarray | None = None,
        extrinsic: np.ndarray | None = None,
        step: int = 0,
        projected_box: bool = False,
    ) -> None:
        """Register or refresh an anchor from a completed ``robo.locate`` result."""
        if camera != "cam_head":
            # Head camera is fixed in world frame, ideal for world-space tracking.
            return
        h, w = color_rgb.shape[:2]
        if mask is not None and mask.shape[:2] == (h, w) and np.any(mask):
            rs, cs = np.nonzero(mask)
            r0, r1 = int(rs.min()), int(rs.max()) + 1
            c0, c1 = int(cs.min()), int(cs.max()) + 1
            obj_px = color_rgb[mask][..., :3].astype(np.float32)
            tmpl_mask = np.ascontiguousarray(mask[r0:r1, c0:c1], dtype=bool)
            area = int(rs.size)
            c_rc = (int(round(float(rs.mean()))), int(round(float(cs.mean()))))
        else:
            if box_px is not None and len(box_px) == 4:
                # SAM3 boxes are [x0, y0, x1, y1] (col, row)
                # keep room for the 2-px minimum crop inside the image
                c0 = max(0, min(w - 2, int(round(box_px[0]))))
                r0 = max(0, min(h - 2, int(round(box_px[1]))))
                c1 = max(c0 + 2, min(w, int(round(box_px[2]))))
                r1 = max(r0 + 2, min(h, int(round(box_px[3]))))
            elif centroid_rc is not None:
                cr, cc = int(centroid_rc[0]), int(centroid_rc[1])
                r0, r1 = max(0, cr - 20), min(h, cr + 20)
                c0, c1 = max(0, cc - 20), min(w, cc + 20)
            else:
                return
            crop = color_rgb[r0:r1, c0:c1, :3].astype(np.float32)
            if crop.size == 0:
                return
            ih, iw = crop.shape[:2]
            mr, mc = max(0, ih // 5), max(0, iw // 5)
            inner = crop[mr : ih - mr or ih, mc : iw - mc or iw]
            obj_px = inner.reshape(-1, 3)
            tmpl_mask = np.ones((r1 - r0, c1 - c0), dtype=bool)
            area = int(ih * iw)
            c_rc = centroid_rc if centroid_rc is not None else ((r0 + r1) // 2, (c0 + c1) // 2)

        if area < 16 or obj_px.size == 0:
            return
        mean_c = obj_px.mean(axis=0)
        std_c = np.maximum(obj_px.std(axis=0), 14.0)
        tmpl_rgb = np.ascontiguousarray(color_rgb[r0:r1, c0:c1, :3], dtype=np.uint8)
        patch = _downsample_patch(tmpl_rgb)
        xyz = (float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2]))

        # Compute self-consistent origin 3D + yaw from mask pixels at registration time
        origin_geom = self._backproject_mask_geom(
            r0, c0, tmpl_mask, depth_m, intrinsic, extrinsic, plane_z=xyz[2]
        )
        origin_xy = (origin_geom[0], origin_geom[1]) if origin_geom is not None else None
        origin_z = float(origin_geom[2]) if origin_geom is not None else None
        origin_yaw = origin_geom[3] if origin_geom is not None else None
        origin_depth: float | None = None
        if depth_m is not None:
            try:
                d_sub = np.asarray(depth_m[r0:r1, c0:c1], dtype=np.float64)
                if d_sub.ndim == 3:
                    d_sub = d_sub[..., 0]
                if d_sub.shape == tmpl_mask.shape:
                    dv = d_sub[tmpl_mask & np.isfinite(d_sub) & (d_sub > 0.05) & (d_sub < 4.0)]
                    if dv.size >= 8:
                        origin_depth = float(np.median(dv))
            except Exception:
                origin_depth = None

        now_t = time.perf_counter()
        anchor = TargetAnchor(
            prompt=prompt,
            camera=camera,
            center_xyz=xyz,
            top_z=float(top_z) if top_z is not None else None,
            centroid_rc=(int(c_rc[0]), int(c_rc[1])),
            box_rc=(r0, c0, r1, c1),
            color_mean=mean_c,
            color_std=std_c,
            patch_rgb=patch,
            tmpl_rgb=tmpl_rgb,
            tmpl_mask=tmpl_mask,
            area_px=area,
            registered_step=int(step),
            registered_t=now_t,
            last_xyz=xyz,
            last_centroid_rc=(int(c_rc[0]), int(c_rc[1])),
            origin_mask_xy=origin_xy,
            origin_mask_z=origin_z,
            origin_depth_m=origin_depth,
            origin_yaw_rad=origin_yaw,
            last_yaw_rad=origin_yaw,
            last_track_t=now_t,
            tmpl_grad=_grad_mag_u8(tmpl_rgb),
            projected_box=bool(projected_box),
        )
        self._anchors = [a for a in self._anchors if a.prompt != prompt]
        self._anchors.append(anchor)
        if len(self._anchors) > self._max_anchors:
            self._anchors = self._anchors[-self._max_anchors :]

    def has_recent_near(
        self,
        xyz: tuple[float, float, float],
        *,
        current_step: int,
        radius_m: float = 0.06,
        max_age_steps: int = 80,
    ) -> bool:
        """Return True if an active ``cam_head`` anchor already tracks an object near ``xyz``."""
        for a in self._anchors:
            if current_step - a.registered_step > max_age_steps:
                continue
            d_last = math.hypot(float(xyz[0]) - a.last_xyz[0], float(xyz[1]) - a.last_xyz[1])
            d_orig = math.hypot(float(xyz[0]) - a.center_xyz[0], float(xyz[1]) - a.center_xyz[1])
            if min(d_last, d_orig) <= radius_m:
                return True
        return False

    @staticmethod
    def project_world_to_pixel(
        xyz: tuple[float, float, float],
        intrinsic: np.ndarray | None,
        extrinsic: np.ndarray | None,
    ) -> tuple[float, float, float] | None:
        """Project world 3D ``(x, y, z)`` into ``(row, col, depth_m)`` under OpenGL camera convention."""
        if intrinsic is None or extrinsic is None:
            return None
        try:
            k = np.asarray(intrinsic, dtype=np.float64)
            t = np.asarray(extrinsic, dtype=np.float64)
            fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
            if fx <= 0 or fy <= 0:
                return None
            p_w = np.array([float(xyz[0]), float(xyz[1]), float(xyz[2])], dtype=np.float64)
            p_c = t[:3, :3].T @ (p_w - t[:3, 3])
            depth_m = float(-p_c[2])
            if depth_m <= 0.05 or depth_m >= 5.0:
                return None
            col = cx + (float(p_c[0]) / depth_m) * fx
            row = cy - (float(p_c[1]) / depth_m) * fy
            return (row, col, depth_m)
        except Exception:
            return None

    @staticmethod
    def _pca_yaw_xy(pts_xy: np.ndarray) -> float | None:
        """Principal axis angle (rad) in world XY for clearly elongated objects (aspect >= 1.8)."""
        if pts_xy.shape[0] < 16:
            return None
        if pts_xy.shape[0] > 256:
            idx = np.linspace(0, pts_xy.shape[0] - 1, 256).astype(np.intp)
            pts_xy = pts_xy[idx]
        c = pts_xy - pts_xy.mean(axis=0, keepdims=True)
        cov = (c.T @ c) / max(1, pts_xy.shape[0] - 1)
        vals, vecs = np.linalg.eigh(cov)
        if vals[0] <= 1e-9 or vals[1] / vals[0] < 1.8 * 1.8:
            return None
        major = vecs[:, 1]
        return float(math.atan2(major[1], major[0]))

    @classmethod
    def _backproject_mask_geom(
        cls,
        r0: int,
        c0: int,
        tmpl_mask: np.ndarray,
        depth_m: np.ndarray | None,
        intrinsic: np.ndarray | None,
        extrinsic: np.ndarray | None,
        *,
        plane_z: float,
    ) -> tuple[float, float, float, float | None] | None:
        """Return ``(med_x, med_y, med_z, yaw_rad_or_None)`` from mask + depth (or plane raycast)."""
        if intrinsic is None or extrinsic is None:
            return None
        k = np.asarray(intrinsic, dtype=np.float64)
        t = np.asarray(extrinsic, dtype=np.float64)
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        if fx <= 0 or fy <= 0:
            return None
        bh, bw = tmpl_mask.shape[:2]
        if depth_m is not None:
            d_sub = np.asarray(depth_m[r0 : r0 + bh, c0 : c0 + bw], dtype=np.float64)
            if d_sub.ndim == 3:
                d_sub = d_sub[..., 0]
            if d_sub.shape != tmpl_mask.shape:
                return None
            rr, cc = np.nonzero(tmpl_mask & np.isfinite(d_sub) & (d_sub > 0.05) & (d_sub < 4.0))
            if rr.size < 8:
                return None
            dv = d_sub[rr, cc]
            pts_c = np.stack(
                [(cc + c0 - cx) / fx * dv, -(rr + r0 - cy) / fy * dv, -dv, np.ones_like(dv)],
                axis=0,
            )
            pts_w = (t @ pts_c)[:3].T
            yaw = cls._pca_yaw_xy(pts_w[:, :2])
            return (
                float(np.median(pts_w[:, 0])),
                float(np.median(pts_w[:, 1])),
                float(np.median(pts_w[:, 2])),
                yaw,
            )
        # Monocular ray-plane intersection at plane_z (RoboDojo colour_only fallback)
        rr, cc = np.nonzero(tmpl_mask)
        if rr.size < 8:
            return None
        dirs_c = np.stack(
            [(cc + c0 - cx) / fx, -(rr + r0 - cy) / fy, -np.ones(rr.size, dtype=np.float64)],
            axis=0,
        )
        dirs_w = (t[:3, :3] @ dirs_c).T
        eye_w = t[:3, 3]
        denom = dirs_w[:, 2]
        ok = denom < -1e-4
        if int(ok.sum()) < 8:
            return None
        s = (plane_z - eye_w[2]) / denom[ok]
        ok2 = (s > 0.05) & (s < 4.0)
        if int(ok2.sum()) < 8:
            return None
        pts = eye_w[None, :] + s[ok2, None] * dirs_w[ok][ok2]
        yaw = cls._pca_yaw_xy(pts[:, :2])
        return (float(np.median(pts[:, 0])), float(np.median(pts[:, 1])), float(plane_z), yaw)

    @classmethod
    def _backproject_mask_xy(
        cls,
        r0: int,
        c0: int,
        tmpl_mask: np.ndarray,
        depth_m: np.ndarray | None,
        intrinsic: np.ndarray | None,
        extrinsic: np.ndarray | None,
        *,
        plane_z: float,
    ) -> tuple[float, float] | None:
        geom = cls._backproject_mask_geom(
            r0, c0, tmpl_mask, depth_m, intrinsic, extrinsic, plane_z=plane_z
        )
        return None if geom is None else (geom[0], geom[1])

    @staticmethod
    def _match_template_fast(
        roi_rgb: np.ndarray, tmpl_rgb: np.ndarray, tmpl_mask: np.ndarray
    ) -> tuple[int, int, float]:
        """Fast (<3 ms) downsampled RGB template match returning ``(off_r, off_c, score)``."""
        rh, rw = roi_rgb.shape[:2]
        th, tw = tmpl_rgb.shape[:2]
        if rh < th or rw < tw:
            return 0, 0, 0.0
        # Choose downsample factor so template is ~16-24 px wide -> <2 ms CPU!
        scale = max(1, min(4, int(round(max(th, tw) / 18.0))))
        if scale > 1:
            rs_h, rs_w = max(th // scale + 1, rh // scale), max(tw // scale + 1, rw // scale)
            ts_h, ts_w = max(4, th // scale), max(4, tw // scale)
            roi_s = roi_rgb[
                np.ix_(
                    np.linspace(0, rh - 1, rs_h).astype(np.intp),
                    np.linspace(0, rw - 1, rs_w).astype(np.intp),
                )
            ]
            tmpl_s = tmpl_rgb[
                np.ix_(
                    np.linspace(0, th - 1, ts_h).astype(np.intp),
                    np.linspace(0, tw - 1, ts_w).astype(np.intp),
                )
            ]
            mask_s = tmpl_mask[
                np.ix_(
                    np.linspace(0, th - 1, ts_h).astype(np.intp),
                    np.linspace(0, tw - 1, ts_w).astype(np.intp),
                )
            ]
        else:
            roi_s, tmpl_s, mask_s = roi_rgb, tmpl_rgb, tmpl_mask

        # Fast path via OpenCV template matching (TM_SQDIFF_NORMED for uniform objects,
        # TM_CCOEFF_NORMED for textured/glossy objects -> lighting-invariant & never div-by-0!)
        try:
            import cv2

            m3 = (
                np.repeat((mask_s.astype(np.uint8) * 255)[:, :, None], 3, axis=2)
                if float(mask_s.mean()) < 0.90
                else None
            )
            tmpl_std = (
                float(tmpl_s[mask_s].std(axis=0).max())
                if np.any(mask_s)
                else float(tmpl_s.reshape(-1, 3).std(axis=0).max())
            )
            if tmpl_std < 12.0:
                res = (
                    cv2.matchTemplate(roi_s, tmpl_s, cv2.TM_SQDIFF_NORMED, mask=m3)
                    if m3 is not None
                    else cv2.matchTemplate(roi_s, tmpl_s, cv2.TM_SQDIFF_NORMED)
                )
                res = np.nan_to_num(res, nan=1.0, posinf=1.0, neginf=1.0)
                min_val, _, min_loc, _ = cv2.minMaxLoc(res)
                off_r = min(rh - th, int(min_loc[1] * scale))
                off_c = min(rw - tw, int(min_loc[0] * scale))
                return off_r, off_c, float(max(0.0, 1.0 - min_val))
            corr = (
                cv2.matchTemplate(roi_s, tmpl_s, cv2.TM_CCOEFF_NORMED, mask=m3)
                if m3 is not None
                else cv2.matchTemplate(roi_s, tmpl_s, cv2.TM_CCOEFF_NORMED)
            )
            corr = np.nan_to_num(corr, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, max_val, _, max_loc = cv2.minMaxLoc(corr)
            off_r = min(rh - th, int(max_loc[1] * scale))
            off_c = min(rw - tw, int(max_loc[0] * scale))
            return off_r, off_c, float(max_val)
        except Exception:
            pass

        # Match the OpenCV objective in the NumPy fallback: textured targets need
        # channel centering to keep a lighting change from looking like lost motion.
        rf = roi_s.astype(np.float32)
        tf = tmpl_s.astype(np.float32)
        valid = mask_s.astype(bool)
        if not valid.any():
            return 0, 0, 0.0
        textured = tf[valid].std(axis=0).max() >= 12.0
        if valid.mean() >= 0.9:
            valid = np.ones_like(valid)
        target = tf[valid]
        if textured:
            target -= target.mean(axis=0)
        energy = float(np.sum(target * target))
        sh, sw = tf.shape[:2]
        oh, ow = rf.shape[0] - sh + 1, rf.shape[1] - sw + 1
        best_score = -1.0
        best_r, best_c = 0, 0
        for r in range(0, oh, 2):
            for c in range(0, ow, 2):
                sample = rf[r : r + sh, c : c + sw][valid]
                if textured:
                    sample -= sample.mean(axis=0)
                norm = (energy * float(np.sum(sample * sample))) ** 0.5
                if norm == 0:
                    sc = 0.0
                elif textured:
                    sc = min(1.0, float(np.sum(sample * target)) / norm)
                else:
                    sc = max(0.0, 1.0 - float(np.sum((sample - target) ** 2)) / norm)
                if sc > best_score:
                    best_score = sc
                    best_r, best_c = r, c
        off_r = min(rh - th, int(best_r * scale))
        off_c = min(rw - tw, int(best_c * scale))
        return off_r, off_c, float(best_score)

    @classmethod
    def _match_template_multiscale(
        cls,
        roi_rgb: np.ndarray,
        tmpl_rgb: np.ndarray,
        tmpl_mask: np.ndarray,
        tmpl_grad: np.ndarray | None = None,
        *,
        scales: tuple[float, ...] = (0.9, 1.0, 1.1),
    ) -> tuple[int, int, float, float, float]:
        """Multi-scale RGB + illumination-invariant gradient template matching (<2.5 ms CPU).

        Returns ``(off_r, off_c, best_rgb_score, best_grad_score, best_scale)`` mapped to
        unscaled template top-left coordinates in ``roi_rgb``.
        """
        rh, rw = roi_rgb.shape[:2]
        th, tw = tmpl_rgb.shape[:2]
        best_r, best_c = 0, 0
        best_comb = -1.0
        best_rgb = 0.0
        best_grad = 0.0
        best_scale = 1.0
        roi_grad = _grad_mag_u8(roi_rgb) if tmpl_grad is not None else None

        # Fast-first 1.0x scale: skip 0.9x/1.1x completely when 1.0x already matches strongly
        # (3x faster CPU AND prevents scale-jitter false drift on static objects!).
        ordered_scales = [1.0] + [sc for sc in scales if abs(sc - 1.0) >= 1e-3]
        for idx_s, sc in enumerate(ordered_scales):
            sth = max(6, int(round(th * sc)))
            stw = max(6, int(round(tw * sc)))
            if rh < sth or rw < stw:
                continue
            if abs(sc - 1.0) < 1e-3:
                t_rgb = tmpl_rgb
                t_mask = tmpl_mask
                t_grad = tmpl_grad
            else:
                ri = np.linspace(0, th - 1, sth).astype(np.intp)
                ci = np.linspace(0, tw - 1, stw).astype(np.intp)
                t_rgb = np.ascontiguousarray(tmpl_rgb[np.ix_(ri, ci)])
                t_mask = np.ascontiguousarray(tmpl_mask[np.ix_(ri, ci)])
                t_grad = (
                    np.ascontiguousarray(tmpl_grad[np.ix_(ri, ci)])
                    if tmpl_grad is not None
                    else None
                )
            or_i, oc_i, sc_rgb = cls._match_template_fast(roi_rgb, t_rgb, t_mask)
            # Evaluate illumination-invariant gradient correlation at the matched patch
            sc_grad = 0.0
            if roi_grad is not None and t_grad is not None:
                patch_g = roi_grad[or_i : or_i + sth, oc_i : oc_i + stw]
                if patch_g.shape == t_grad.shape:
                    mv = t_mask
                    if int(mv.sum()) >= 8:
                        a = patch_g[mv].astype(np.float32)
                        b = t_grad[mv].astype(np.float32)
                        ac = a - a.mean()
                        bc = b - b.mean()
                        den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
                        sc_grad = max(0.0, float(np.dot(ac, bc) / den)) if den > 1e-5 else 0.0
            comb = (0.72 * sc_rgb + 0.28 * sc_grad) if roi_grad is not None else sc_rgb
            # Slight tie-break preference toward 1.0x scale when scores are equal
            if abs(sc - 1.0) < 1e-3:
                comb += 0.015
            if comb > best_comb:
                best_comb = comb
                best_rgb = sc_rgb
                best_grad = sc_grad
                best_scale = sc
                # Align matched center back to unscaled (th, tw) top-left
                best_r = max(0, min(rh - th, or_i + (sth - th) // 2))
                best_c = max(0, min(rw - tw, oc_i + (stw - tw) // 2))
            if idx_s == 0 and sc_rgb >= 0.78:
                break
        return best_r, best_c, float(best_rgb), float(best_grad), float(best_scale)

    def match_target(
        self, target_xyz: tuple[float, float, float], current_step: int, max_xy_dist_m: float = 0.045
    ) -> TargetAnchor | None:
        """Find the most recent anchor whose registered or tracked XY matches an approaching ``move_to`` target.

        Matching against BOTH ``anchor.last_xyz`` and ``anchor.center_xyz`` ensures that if a
        multi-statement cell writes ``move_to(above_obj); move_to(grasp_obj)`` using the Python
        coordinate from ``robo.locate()``, and ``VisualServoReflex`` tracks the target smoothly
        during statement 1, statement 2 STILL matches the anchor and inherits the live drift delta!
        """
        best: TargetAnchor | None = None
        best_dist = max_xy_dist_m
        for anchor in reversed(self._anchors):
            if current_step - anchor.registered_step > self.max_anchor_age_steps:
                continue
            d_last = math.hypot(
                float(target_xyz[0]) - anchor.last_xyz[0],
                float(target_xyz[1]) - anchor.last_xyz[1],
            )
            d_orig = math.hypot(
                float(target_xyz[0]) - anchor.center_xyz[0],
                float(target_xyz[1]) - anchor.center_xyz[1],
            )
            dxy = min(d_last, d_orig)
            if dxy < best_dist or (best is None and dxy <= best_dist):
                best_dist = dxy
                best = anchor
        return best

    def track(
        self,
        anchor: TargetAnchor,
        rgb: np.ndarray,
        depth_m: np.ndarray | None,
        intrinsic: np.ndarray | None,
        extrinsic: np.ndarray | None,
        *,
        robot_mask: np.ndarray | None = None,
        robot_mask_fn: Any = None,
        table_z: float = 0.765,
        allow_single_frame_vanish: bool = False,
    ) -> TrackUpdate:
        """Track ``anchor`` in a live RGB-D (or monocular plane-raycast) frame (~1-2 ms on CPU).

        Masks out robot pixels (lazily fetched via ``robot_mask_fn`` only when the anchor box
        actually changed!), checks that the old location truly emptied before claiming motion,
        and back-projects the new location via live depth (or known ``anchor.center_xyz[2]``
        plane intersection when depth is unavailable, as on RoboDojo).
        """
        if intrinsic is None or extrinsic is None:
            return TrackUpdate("no_anchor", prompt=anchor.prompt)

        h, w = rgb.shape[:2]
        r0_b, c0_b, r1_b, c1_b = anchor.box_rc
        bh = max(8, r1_b - r0_b)
        bw = max(8, c1_b - c0_b)
        cr, cc = anchor.last_centroid_rc

        # Quick check BEFORE fetching robot_mask or doing any ROI math:
        # If the object's registered box (shifted by tracked centroid delta) barely changed in RGB,
        # the target is definitely static (zero occlusion / zero render cost)!
        dr_off = cr - anchor.centroid_rc[0]
        dc_off = cc - anchor.centroid_rc[1]
        or0 = max(0, min(h - 2, r0_b + dr_off))
        or1 = max(or0 + 2, min(h, r1_b + dr_off))
        oc0 = max(0, min(w - 2, c0_b + dc_off))
        oc1 = max(oc0 + 2, min(w, c1_b + dc_off))
        now_t = time.perf_counter()
        dt = max(0.02, min(1.0, now_t - (anchor.last_track_t or anchor.registered_t)))
        cur_patch = _downsample_patch(rgb[or0:or1, oc0:oc1, :3])
        patch_mad = float(np.abs(cur_patch - anchor.patch_rgb).mean())
        if patch_mad < 15.0:
            anchor.jump_confirm_count = 0
            anchor.drift_streak = 0
            anchor.vel_xy = (anchor.vel_xy[0] * 0.25, anchor.vel_xy[1] * 0.25)
            anchor.vel_rc = (anchor.vel_rc[0] * 0.25, anchor.vel_rc[1] * 0.25)
            anchor.last_track_t = now_t
            return TrackUpdate(
                status="static",
                prompt=anchor.prompt,
                anchor_xyz=anchor.center_xyz,
                new_xyz=anchor.last_xyz,
                delta_xyz=(0.0, 0.0, 0.0),
                shift_m=0.0,
                confidence=1.0,
            )

        # Anchor box changed: NOW fetch robot mask (lazily if callable provided) to check occlusion!
        if robot_mask is None and callable(robot_mask_fn):
            try:
                robot_mask = robot_mask_fn()
            except Exception:
                robot_mask = None
        old_occluded = False
        if robot_mask is not None and robot_mask.shape[:2] == (h, w):
            rob_overlap = float(robot_mask[or0:or1, oc0:oc1].mean())
            if rob_overlap >= 0.14:
                # Old box is covered by the robot arm/gripper. Do NOT claim "vanished",
                # and do NOT early-return before checking whether the target cleanly relocated
                # to an UNOCCLUDED spot inside the search ROI (e.g. pen holder slid aside while
                # the carrying arm hovers over the old spot!).
                old_occluded = True

        # #3 Constant-velocity ROI center prediction (shrinks drift lag on moving targets!)
        pred_dr = int(round(max(-45.0, min(45.0, anchor.vel_rc[0] * dt)))) if self.enable_velocity_lead else 0
        pred_dc = int(round(max(-45.0, min(45.0, anchor.vel_rc[1] * dt)))) if self.enable_velocity_lead else 0
        m = self.search_margin_px
        sr0 = max(0, min(h - 2, or0 + pred_dr) - m)
        sr1 = min(h, max(sr0 + 2, or1 + pred_dr) + m)
        sc0 = max(0, min(w - 2, oc0 + pred_dc) - m)
        sc1 = min(w, max(sc0 + 2, oc1 + pred_dc) + m)
        th, tw = anchor.tmpl_rgb.shape[:2]
        if sr1 - sr0 < th or sc1 - sc0 < tw:
            return TrackUpdate("occluded", prompt=anchor.prompt)

        # #2 Multi-scale RGB + illumination-invariant Sobel gradient template matching (<2.5 ms!)
        roi_u8 = np.ascontiguousarray(rgb[sr0:sr1, sc0:sc1, :3], dtype=np.uint8)
        if self.enable_multiscale:
            off_r, off_c, ncc_score, grad_score, _matched_scale = self._match_template_multiscale(
                roi_u8,
                anchor.tmpl_rgb,
                anchor.tmpl_mask,
                anchor.tmpl_grad,
                scales=(0.9, 1.0, 1.1),
            )
        else:
            off_r, off_c, ncc_score = self._match_template_fast(
                roi_u8, anchor.tmpl_rgb, anchor.tmpl_mask
            )
            grad_score = 0.0
        nr0 = sr0 + off_r
        nc0 = sc0 + off_c

        # Coarse-to-fine 1-px refinement over +-3 px eliminates downsampling quantization error!
        tmpl_f = anchor.tmpl_rgb.astype(np.float32)
        mf = anchor.tmpl_mask
        # Subsample mask indices to <=256 points so 49 offsets take <0.4 ms on CPU!
        mrs, mcs = np.nonzero(mf)
        if mrs.size > 256:
            idx_sub = np.linspace(0, mrs.size - 1, 256).astype(np.intp)
            mrs_s, mcs_s = mrs[idx_sub], mcs[idx_sub]
        else:
            mrs_s, mcs_s = mrs, mcs
        tmpl_pts = tmpl_f[mrs_s, mcs_s]
        best_mad = float("inf")
        best_nr0, best_nc0 = nr0, nc0
        for dr in range(-3, 4):
            cand_r = nr0 + dr
            if cand_r < 0 or cand_r + th > h:
                continue
            for dc in range(-3, 4):
                cand_c = nc0 + dc
                if cand_c < 0 or cand_c + tw > w:
                    continue
                mad = float(np.abs(rgb[cand_r + mrs_s, cand_c + mcs_s, :3] - tmpl_pts).mean())
                if mad < best_mad:
                    best_mad = mad
                    best_nr0, best_nc0 = cand_r, cand_c
        nr0, nc0 = best_nr0, best_nc0
        nr1 = nr0 + th
        nc1 = nc0 + tw

        # Check robot occlusion at the candidate match box too:
        # Reject heavy robot coverage (>=48%) outright; allow partial edge overlap (14-48%, e.g.
        # a moved pen holder sitting right beside the white Franka wrist!) ONLY when the candidate's
        # center pixel is unoccluded AND appearance confidence is strong (checked below).
        cand_partial_occ = False
        if robot_mask is not None and robot_mask.shape[:2] == (h, w):
            cand_rob_ov = float(robot_mask[nr0:nr1, nc0:nc1].mean())
            if cand_rob_ov >= 0.48:
                anchor.jump_confirm_count = 0
                return TrackUpdate("occluded", prompt=anchor.prompt, confidence=0.0)
            if cand_rob_ov >= 0.14:
                mid_r = min(h - 1, (nr0 + nr1) // 2)
                mid_c = min(w - 1, (nc0 + nc1) // 2)
                if bool(robot_mask[mid_r, mid_c]):
                    anchor.jump_confirm_count = 0
                    return TrackUpdate("occluded", prompt=anchor.prompt, confidence=0.0)
                cand_partial_occ = True

        # Combine RGB NCC, fine-aligned RGB MAD, and illumination-invariant Sobel gradient correlation
        cand_mad = best_mad if math.isfinite(best_mad) else 255.0
        appear_sim = max(0.0, 1.0 - cand_mad / 60.0)
        # Under illumination/theme shifts, gradient correlation stays high even if raw RGB MAD rises!
        eff_appear = max(appear_sim, 0.88 * grad_score) if self.enable_multiscale else appear_sim
        conf = max(
            0.50 * max(0.0, ncc_score) + 0.35 * appear_sim + 0.15 * max(0.0, grad_score),
            0.55 * max(0.0, ncc_score) + 0.45 * appear_sim,
            eff_appear if eff_appear >= 0.82 else 0.0,
        )
        strict_occ = old_occluded or cand_partial_occ
        min_conf_eff = max(self.min_confidence, 0.68) if strict_occ else self.min_confidence
        min_appear_eff = 0.65 if strict_occ else 0.56
        if conf < min_conf_eff or eff_appear < min_appear_eff:
            if strict_occ:
                anchor.jump_confirm_count = 0
                return TrackUpdate("occluded", prompt=anchor.prompt, confidence=0.0)
            # Object appears absent from its anchor box AND no match found in ROI.
            # Gate strictly against arm-shadow / lighting false positives:
            # (1) no robot pixels within a 14 px halo around the anchor box;
            # (2) when depth is available, 3D depth at the anchor box must have genuinely changed
            #     (>= 2.5 cm), since shadows/lighting leave depth unchanged while physical
            #     relocation/obstacle insertion alters depth immediately!
            halo_clear = True
            if robot_mask is not None and robot_mask.shape[:2] == (h, w):
                hr0, hr1 = max(0, or0 - 14), min(h, or1 + 14)
                hc0, hc1 = max(0, oc0 - 14), min(w, oc1 + 14)
                if float(robot_mask[hr0:hr1, hc0:hc1].mean()) >= 0.04:
                    halo_clear = False
            depth_changed = True
            obj_height_m = float(anchor.center_xyz[2]) - float(table_z)
            # Thin flat tabletop objects (e.g. a 1.2 cm marker pen) only change ZED depth by ~1 cm
            # when pulled away, so use an 8 mm depth gate for flat objects and 25 mm for tall ones!
            min_depth_delta = 0.008 if obj_height_m < 0.035 else 0.025
            if anchor.origin_depth_m is not None and depth_m is not None:
                try:
                    d_now = np.asarray(depth_m[or0:or1, oc0:oc1], dtype=np.float64)
                    if d_now.ndim == 3:
                        d_now = d_now[..., 0]
                    dv = d_now[np.isfinite(d_now) & (d_now > 0.05) & (d_now < 4.0)]
                    if dv.size >= 8:
                        depth_changed = abs(float(np.median(dv)) - anchor.origin_depth_m) >= min_depth_delta
                except Exception:
                    pass
            # Illumination/shadow-invariant chroma or strong appearance disappearance backup
            # for flat tabletop objects (e.g. a thin white plate on a table where depth delta is ~1 cm)
            chroma_changed = False
            if obj_height_m < 0.035 and patch_mad >= 28.0:
                try:
                    cur_ch = cur_patch - cur_patch.mean(axis=2, keepdims=True)
                    ref_ch = anchor.patch_rgb - anchor.patch_rgb.mean(axis=2, keepdims=True)
                    chroma_changed = float(np.abs(cur_ch - ref_ch).mean()) >= 8.0
                except Exception:
                    chroma_changed = False
                if not chroma_changed and allow_single_frame_vanish and patch_mad >= 36.0 and eff_appear < 0.35:
                    chroma_changed = True
            # 3D depth vacancy guard: if live depth at the old anchor mask STILL sits at the
            # object's original height (e.g. distractors spawned nearby without moving target!),
            # do NOT falsely declare "vanished" or let SAM3 snap onto a newly spawned distractor!
            old_still_occupied = False
            if (
                depth_m is not None
                and anchor.origin_mask_z is not None
                and anchor.center_xyz[2] >= table_z + 0.015
            ):
                old_geom_chk = self._backproject_mask_geom(
                    or0, oc0, anchor.tmpl_mask, depth_m, intrinsic, extrinsic, plane_z=anchor.center_xyz[2]
                )
                if (
                    old_geom_chk is not None
                    and old_geom_chk[2] >= table_z + 0.015
                    and abs(float(old_geom_chk[2]) - float(anchor.origin_mask_z)) <= 0.022
                ):
                    old_still_occupied = True
            if old_still_occupied:
                anchor.jump_confirm_count = 0
                return TrackUpdate(
                    status="static",
                    prompt=anchor.prompt,
                    anchor_xyz=anchor.center_xyz,
                    new_xyz=anchor.last_xyz,
                    delta_xyz=(0.0, 0.0, 0.0),
                    shift_m=0.0,
                    confidence=1.0,
                )
            if patch_mad >= 24.0 and halo_clear and (depth_changed or chroma_changed):
                anchor.jump_confirm_count += 1
                if anchor.jump_confirm_count >= 2 or allow_single_frame_vanish:
                    return TrackUpdate(
                        status="vanished",
                        prompt=anchor.prompt,
                        anchor_xyz=anchor.center_xyz,
                        confidence=conf,
                    )
                return TrackUpdate("occluded", prompt=anchor.prompt, confidence=conf)
            anchor.jump_confirm_count = 0
            return TrackUpdate("occluded", prompt=anchor.prompt, confidence=conf)

        # #4 Back-project matched mask pixels for 4-DoF (x, y, z, yaw) geometry + depth-foreground check!
        geom = self._backproject_mask_geom(
            nr0, nc0, anchor.tmpl_mask, depth_m, intrinsic, extrinsic, plane_z=anchor.center_xyz[2]
        )
        if geom is None:
            anchor.jump_confirm_count = 0
            return TrackUpdate("occluded", prompt=anchor.prompt, confidence=conf)

        # #2 Depth-foreground gate: reject flat-table false matches when anchor stands on table!
        if (
            self.enable_multiscale
            and depth_m is not None
            and anchor.center_xyz[2] >= table_z + 0.015
            and geom[2] < table_z + 0.004
        ):
            anchor.jump_confirm_count = 0
            return TrackUpdate("occluded", prompt=anchor.prompt, confidence=conf * 0.5)

        if anchor.origin_mask_xy is not None:
            total_dx = geom[0] - anchor.origin_mask_xy[0]
            total_dy = geom[1] - anchor.origin_mask_xy[1]
            new_x = anchor.center_xyz[0] + total_dx
            new_y = anchor.center_xyz[1] + total_dy
        else:
            new_x, new_y = geom[0], geom[1]
            total_dx = new_x - anchor.center_xyz[0]
            total_dy = new_y - anchor.center_xyz[1]

        # #4 Update z relative to self-consistent origin_mask_z (zero static bias on tall objects!)
        total_dz = 0.0
        new_z = float(anchor.center_xyz[2])
        if self.enable_4dof and depth_m is not None and anchor.origin_mask_z is not None:
            raw_dz = float(geom[2]) - float(anchor.origin_mask_z)
            if 0.022 <= abs(raw_dz) <= 0.12 and (anchor.center_xyz[2] + raw_dz) >= table_z + 0.005:
                total_dz = raw_dz
                new_z = float(anchor.center_xyz[2] + total_dz)

        # #4 Planar yaw delta via 2D PCA for strongly elongated objects (gated >= 12 deg, high conf)
        delta_yaw_deg = 0.0
        if (
            self.enable_4dof
            and conf >= 0.80
            and anchor.origin_yaw_rad is not None
            and geom[3] is not None
        ):
            dyaw = _wrap_half_turn_deg(math.degrees(geom[3] - anchor.origin_yaw_rad))
            if abs(dyaw) >= 12.0:
                delta_yaw_deg = round(dyaw, 1)

        new_rc = (
            anchor.centroid_rc[0] + (nr0 - r0_b),
            anchor.centroid_rc[1] + (nc0 - c0_b),
        )
        total_shift_m = math.hypot(total_dx, total_dy)
        step_shift_m = math.hypot(new_x - anchor.last_xyz[0], new_y - anchor.last_xyz[1])
        step_dz = abs(new_z - anchor.last_xyz[2])

        # Old-spot vacating verification: if the object STILL matches well at its previous pixels
        # (only faint arm shadow / slight lighting ripple), OR live 3D depth at the old mask STILL
        # sits at origin_mask_z (object physically hasn't vacated!), OR anchor is a coarse
        # wrist-projected box (wait for warm SAM3 vanish rather than box drift), suppress drift!
        if (
            not old_occluded
            and step_shift_m >= self.smooth_min_m
            and step_shift_m < self.jump_threshold_m
            and or0 + th <= h
            and oc0 + tw <= w
        ):
            old_mad = float(np.abs(rgb[or0 + mrs_s, oc0 + mcs_s, :3] - tmpl_pts).mean())
            still_at_old_3d = False
            if (
                depth_m is not None
                and anchor.origin_mask_z is not None
                and anchor.center_xyz[2] >= table_z + 0.015
                and step_shift_m < 0.055
            ):
                old_g_sd = self._backproject_mask_geom(
                    or0, oc0, anchor.tmpl_mask, depth_m, intrinsic, extrinsic, plane_z=anchor.center_xyz[2]
                )
                if (
                    old_g_sd is not None
                    and old_g_sd[2] >= table_z + 0.015
                    and abs(float(old_g_sd[2]) - float(anchor.origin_mask_z)) <= 0.016
                ):
                    still_at_old_3d = True
            if anchor.projected_box or old_mad <= cand_mad + 16.0 or (still_at_old_3d and old_mad <= cand_mad + 26.0):
                step_shift_m = 0.0
                total_shift_m = 0.0
                total_dx = 0.0
                total_dy = 0.0
                total_dz = 0.0
                step_dz = 0.0

        min_shift_eff = max(self.smooth_min_m, 0.025) if old_occluded else self.smooth_min_m
        # Compare incremental motion relative to anchor.last_xyz! After a prior smooth_drift or
        # Warm-SAM3 re-acquisition (e.g. +15 cm), a stationary target at anchor.last_xyz has
        # step_shift_m ~ 0 and MUST return "static" rather than looping bogus "large_jump"!
        if step_shift_m < min_shift_eff and (old_occluded or step_dz < 0.022):
            anchor.jump_confirm_count = 0
            if old_occluded:
                return TrackUpdate("occluded", prompt=anchor.prompt, confidence=0.0)
            anchor.drift_streak = 0
            anchor.vel_xy = (anchor.vel_xy[0] * 0.25, anchor.vel_xy[1] * 0.25)
            anchor.vel_rc = (anchor.vel_rc[0] * 0.25, anchor.vel_rc[1] * 0.25)
            anchor.last_track_t = now_t
            return TrackUpdate(
                status="static",
                prompt=anchor.prompt,
                anchor_xyz=anchor.center_xyz,
                new_xyz=anchor.last_xyz,
                delta_xyz=(0.0, 0.0, 0.0),
                shift_m=0.0,
                confidence=conf,
            )

        # #3 Constant-velocity α-β filter update (clamped <= 0.40 m/s for stability!)
        step_dx = new_x - anchor.last_xyz[0]
        step_dy = new_y - anchor.last_xyz[1]
        inst_vx = max(-0.40, min(0.40, step_dx / dt))
        inst_vy = max(-0.40, min(0.40, step_dy / dt))
        inst_vr = max(-220.0, min(220.0, (new_rc[0] - anchor.last_centroid_rc[0]) / dt))
        inst_vc = max(-220.0, min(220.0, (new_rc[1] - anchor.last_centroid_rc[1]) / dt))
        alpha_v = 0.45
        vx = alpha_v * inst_vx + (1.0 - alpha_v) * anchor.vel_xy[0]
        vy = alpha_v * inst_vy + (1.0 - alpha_v) * anchor.vel_xy[1]
        vr = alpha_v * inst_vr + (1.0 - alpha_v) * anchor.vel_rc[0]
        vc = alpha_v * inst_vc + (1.0 - alpha_v) * anchor.vel_rc[1]

        if total_shift_m >= self.jump_threshold_m:
            # 3D depth vacancy guard before claiming a large jump (prevents distractor snap!):
            if (
                not old_occluded
                and depth_m is not None
                and anchor.origin_mask_z is not None
                and anchor.center_xyz[2] >= table_z + 0.015
            ):
                old_geom_jmp = self._backproject_mask_geom(
                    or0, oc0, anchor.tmpl_mask, depth_m, intrinsic, extrinsic, plane_z=anchor.center_xyz[2]
                )
                if (
                    old_geom_jmp is not None
                    and old_geom_jmp[2] >= table_z + 0.015
                    and abs(float(old_geom_jmp[2]) - float(anchor.origin_mask_z)) <= 0.022
                ):
                    anchor.jump_confirm_count = 0
                    return TrackUpdate(
                        status="static",
                        prompt=anchor.prompt,
                        anchor_xyz=anchor.center_xyz,
                        new_xyz=anchor.last_xyz,
                        delta_xyz=(0.0, 0.0, 0.0),
                        shift_m=0.0,
                        confidence=1.0,
                    )
            anchor.jump_confirm_count += 1
            if anchor.jump_confirm_count < 2 and conf < 0.82 and not allow_single_frame_vanish:
                return TrackUpdate("occluded", prompt=anchor.prompt, confidence=conf)
            anchor.last_xyz = (new_x, new_y, new_z)
            anchor.last_centroid_rc = new_rc
            anchor.last_track_t = now_t
            anchor.drift_streak = 0
            anchor.vel_xy = (0.0, 0.0)
            anchor.vel_rc = (0.0, 0.0)
            return TrackUpdate(
                status="large_jump",
                prompt=anchor.prompt,
                anchor_xyz=anchor.center_xyz,
                new_xyz=(new_x, new_y, new_z),
                delta_xyz=(total_dx, total_dy, total_dz),
                delta_yaw_deg=delta_yaw_deg,
                shift_m=total_shift_m,
                confidence=conf,
            )

        anchor.jump_confirm_count = 0
        anchor.drift_streak += 1
        anchor.vel_xy = (vx, vy)
        anchor.vel_rc = (vr, vc)
        anchor.last_xyz = (new_x, new_y, new_z)
        anchor.last_centroid_rc = new_rc
        anchor.last_yaw_rad = geom[3] if geom[3] is not None else anchor.last_yaw_rad
        anchor.last_track_t = now_t

        # Compute lead-compensated target ONLY on confirmed multi-frame continuous motion!
        lead_xyz: tuple[float, float, float] | None = None
        speed = math.hypot(vx, vy)
        if self.enable_velocity_lead and anchor.drift_streak >= 2 and speed >= 0.025:
            lead_t = min(self.velocity_lead_max_s, 0.22)
            lead_dx = max(-0.06, min(0.06, vx * lead_t))
            lead_dy = max(-0.06, min(0.06, vy * lead_t))
            lead_xyz = (new_x + lead_dx, new_y + lead_dy, new_z)

        return TrackUpdate(
            status="smooth_drift",
            prompt=anchor.prompt,
            anchor_xyz=anchor.center_xyz,
            new_xyz=(new_x, new_y, new_z),
            delta_xyz=(total_dx, total_dy, total_dz),
            delta_yaw_deg=delta_yaw_deg,
            vel_xy=(round(vx, 4), round(vy, 4)),
            lead_xyz=lead_xyz,
            shift_m=total_shift_m,
            confidence=conf,
        )


# -- Non-privileged quality-gated visual restoration & sudden scene-change monitor ------------


def estimate_image_noise_sigma(rgb: np.ndarray) -> float:
    """Fast (<0.5 ms) Immerkaer 3x3 Laplacian MAD noise sigma estimator on RGB uint8 images.

    Clean rendered images typically read sigma in [0.4, 3.5]; heavy Gaussian sensor noise
    (e.g. std >= 25) reads sigma in [18, 45]. Strictly non-privileged (uses raw pixels only).
    """
    arr = np.asarray(rgb)
    if arr.ndim < 2 or arr.shape[0] < 8 or arr.shape[1] < 8:
        return 0.0
    if arr.ndim == 3 and arr.shape[2] >= 3:
        # Subsample by 2 for speed (<0.4 ms on 640x480)
        sub = arr[::2, ::2, :3].astype(np.float32)
        gray = 0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2]
    else:
        gray = arr[::2, ::2].astype(np.float32)
    # 3x3 noise-isolation kernel [[1, -2, 1], [-2, 4, -2], [1, -2, 1]] (L2 norm = 6)
    resp = (
        gray[:-2, :-2]
        - 2.0 * gray[:-2, 1:-1]
        + gray[:-2, 2:]
        - 2.0 * gray[1:-1, :-2]
        + 4.0 * gray[1:-1, 1:-1]
        - 2.0 * gray[1:-1, 2:]
        + gray[2:, :-2]
        - 2.0 * gray[2:, 1:-1]
        + gray[2:, 2:]
    )
    # Exclude exact-zero occluded blocks from median so black patches don't under-estimate noise
    nonzero = gray[1:-1, 1:-1] > 1.0
    vals = np.abs(resp[nonzero]) if int(nonzero.sum()) > 256 else np.abs(resp).ravel()
    if vals.size == 0:
        return 0.0
    return float(np.median(vals) / (0.6745 * 6.0))


def restore_degraded_rgb(
    rgb: np.ndarray,
    *,
    noise_sigma_threshold: float = 15.0,
    dark_luma_threshold: float = 38.0,
    bright_luma_threshold: float = 222.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Non-privileged quality-gated RGB restoration for severe sensor noise or exposure shifts.

    Bit-identical zero-copy pass-through on clean images (sigma < 15.0 and normal brightness).
    Uses fast edge-preserving median+bilateral filtering (~3 ms on CPU vs ~500 ms NLM!).
    """
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return arr, {"restored": False}
    rgb3 = arr[..., :3]
    sigma = estimate_image_noise_sigma(rgb3)
    # Compute mean luma ignoring pure-black occlusion blocks
    sub = rgb3[::4, ::4].astype(np.float32)
    luma = 0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2]
    valid = luma > 2.0
    mean_luma = float(luma[valid].mean()) if int(valid.sum()) > 32 else float(luma.mean())
    black_frac = float((rgb3.max(axis=2) <= 1).mean())

    need_denoise = sigma >= noise_sigma_threshold
    need_exposure = (mean_luma < dark_luma_threshold and mean_luma > 3.0) or (
        mean_luma > bright_luma_threshold
    )
    if not need_denoise and not need_exposure:
        return arr, {
            "restored": False,
            "sigma": round(sigma, 2),
            "mean_luma": round(mean_luma, 1),
            "black_frac": round(black_frac, 3),
        }

    out = np.ascontiguousarray(rgb3, dtype=np.uint8)
    actions: list[str] = []
    if need_denoise:
        actions.append("denoise")
        try:
            import cv2

            sig_c = float(min(95.0, max(45.0, 2.2 * sigma)))
            # Fast edge-preserving denoising (~3 ms on CPU vs ~500 ms fastNlMeans!)
            if sigma >= 25.0:
                out = cv2.medianBlur(out, 3)
            out = cv2.bilateralFilter(out, d=7, sigmaColor=sig_c, sigmaSpace=sig_c)
        except Exception:
            # Pure-NumPy 3x3 box-filter fallback if cv2 is unavailable
            pad = np.pad(out.astype(np.float32), ((1, 1), (1, 1), (0, 0)), mode="edge")
            acc = np.zeros_like(out, dtype=np.float32)
            for dr in range(3):
                for dc in range(3):
                    acc += pad[dr : dr + out.shape[0], dc : dc + out.shape[1]]
            out = np.clip(acc / 9.0, 0, 255).astype(np.uint8)

    if need_exposure:
        actions.append("exposure")
        target_luma = 120.0 if mean_luma < dark_luma_threshold else 155.0
        cur_norm = max(0.02, min(0.98, mean_luma / 255.0))
        tgt_norm = target_luma / 255.0
        gamma = float(np.clip(math.log(tgt_norm) / math.log(cur_norm), 0.42, 2.4))
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(
            np.uint8
        )
        out = lut[out]

    return out, {
        "restored": True,
        "actions": actions,
        "sigma": round(sigma, 2),
        "mean_luma": round(mean_luma, 1),
        "black_frac": round(black_frac, 3),
    }


@dataclass(frozen=True)
class SceneChangeEvent:
    """Result of one Tier-0 non-robot mid-motion sudden scene-change check."""

    triggered: bool
    kind: str = ""  # "global_visual_shift" | "world_object_change"
    non_robot_diff_pct: float = 0.0
    non_robot_mean_diff: float = 0.0
    dirty_bbox: tuple[float, float, float, float] | None = None
    obstacle_xyz: tuple[float, float, float] | None = None
    obstacle_top_z: float | None = None


def _depth_grid(depth_m: np.ndarray, grid_h: int = 48, grid_w: int = 64) -> np.ndarray:
    """Downsample HxW depth map (m) to (grid_h, grid_w) float32 grid in <0.3 ms."""
    arr = np.asarray(depth_m, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    h, w = arr.shape[:2]
    ri = np.linspace(0, h - 1, grid_h).astype(np.intp)
    ci = np.linspace(0, w - 1, grid_w).astype(np.intp)
    return arr[np.ix_(ri, ci)]


class SceneChangeMonitor:
    """Tier-0 non-robot sudden scene-change detector for mid-motion preemption (<0.5 ms typical).

    Compares consecutive ``cam_head`` frames (64x48 luma + optional depth grid) over a single
    motion stride. Lazily fetches the robot segmentation mask ONLY when raw stride change
    exceeds a fast pre-gate, dilates the robot mask generously so held objects and interacted
    fixtures stay excluded, and fires ONLY on sudden non-robot physical/visual shifts (object
    relocation, inserted obstacles/distractors, camera shift, lighting/theme/sensor onset).
    """

    def __init__(
        self,
        *,
        grid_h: int = 48,
        grid_w: int = 64,
        pixel_threshold: float = 22.0,
        global_diff_pct: float = 0.24,
        global_mean_diff: float = 15.0,
        object_diff_pct: float = 0.048,
        min_object_cells: int = 45,
        depth_jump_m: float = 0.045,
        min_depth_object_cells: int = 42,
        robot_dilate_cells: int = 6,
        carry_dilate_cells: int = 9,
        cooldown_steps: int = 24,
        max_triggers: int = 2,
    ) -> None:
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.pixel_threshold = float(pixel_threshold)
        self.global_diff_pct = float(global_diff_pct)
        self.global_mean_diff = float(global_mean_diff)
        self.object_diff_pct = float(object_diff_pct)
        self.min_object_cells = int(min_object_cells)
        self.depth_jump_m = float(depth_jump_m)
        self.min_depth_object_cells = int(min_depth_object_cells)
        self.robot_dilate_cells = int(robot_dilate_cells)
        self.carry_dilate_cells = int(carry_dilate_cells)
        self.cooldown_steps = int(cooldown_steps)
        self.max_triggers = int(max_triggers)
        self._prev_grid: np.ndarray | None = None
        self._prev_depth: np.ndarray | None = None
        self._prev_noisy: bool = False
        self._last_trigger_step: int = -1000
        self._trigger_count: int = 0

    def reset_motion(self, rgb: np.ndarray | None = None, depth_m: np.ndarray | None = None) -> None:
        """Re-anchor stride baseline at the start of a new motion primitive."""
        self._prev_grid = _luma_grid(rgb, self.grid_h, self.grid_w) if rgb is not None else None
        self._prev_depth = _depth_grid(depth_m, self.grid_h, self.grid_w) if depth_m is not None else None
        self._prev_noisy = bool(rgb is not None and estimate_image_noise_sigma(rgb) >= 12.0)

    def _downsample_and_dilate_mask(
        self, robot_mask: np.ndarray, *, dilate_cells: int | None = None
    ) -> np.ndarray:
        """Downsample HxW bool robot mask to (grid_h, grid_w) and dilate by ``dilate_cells``."""
        h, w = robot_mask.shape[:2]
        sh = max(1, h // self.grid_h)
        sw = max(1, w // self.grid_w)
        trimmed = robot_mask[: sh * self.grid_h, : sw * self.grid_w]
        if trimmed.shape[0] == sh * self.grid_h and trimmed.shape[1] == sw * self.grid_w:
            small = trimmed.reshape(self.grid_h, sh, self.grid_w, sw).any(axis=(1, 3))
        else:
            ri = np.linspace(0, h - 1, self.grid_h).astype(np.intp)
            ci = np.linspace(0, w - 1, self.grid_w).astype(np.intp)
            small = robot_mask[np.ix_(ri, ci)].astype(bool)
        r = self.robot_dilate_cells if dilate_cells is None else int(dilate_cells)
        if r <= 0 or not small.any():
            return small
        # Fast separable box dilation in pure NumPy (<0.05 ms on 48x64)
        padded_r = np.pad(small, ((r, r), (0, 0)), mode="constant", constant_values=False)
        dil = np.zeros_like(small, dtype=bool)
        for d in range(2 * r + 1):
            dil |= padded_r[d : d + self.grid_h, :]
        padded_c = np.pad(dil, ((0, 0), (r, r)), mode="constant", constant_values=False)
        out = np.zeros_like(small, dtype=bool)
        for d in range(2 * r + 1):
            out |= padded_c[:, d : d + self.grid_w]
        return out

    def check(
        self,
        rgb: np.ndarray,
        step: int,
        *,
        robot_mask: np.ndarray | None = None,
        robot_mask_fn: Any = None,
        depth_m: np.ndarray | None = None,
        intrinsic: np.ndarray | None = None,
        extrinsic: np.ndarray | None = None,
        is_carrying: bool = False,
    ) -> SceneChangeEvent:
        """Compare ``rgb`` (and optional ``depth_m``) against previous stride frame."""
        grid = _luma_grid(rgb, self.grid_h, self.grid_w)
        d_grid = _depth_grid(depth_m, self.grid_h, self.grid_w) if depth_m is not None else None
        prev = self._prev_grid
        prev_d = self._prev_depth
        self._prev_grid = grid
        self._prev_depth = d_grid
        if prev is None or prev.shape != grid.shape:
            self._prev_noisy = estimate_image_noise_sigma(rgb) >= 12.0
            return SceneChangeEvent(False)
        if self._trigger_count >= self.max_triggers:
            return SceneChangeEvent(False)
        if int(step) - self._last_trigger_step < self.cooldown_steps:
            return SceneChangeEvent(False)

        diff = np.abs(grid - prev)
        raw_changed = diff >= self.pixel_threshold
        raw_pct = float(raw_changed.mean())
        raw_mean = float(diff.mean())
        d_raw_mask: np.ndarray | None = None
        d_raw_pct = 0.0
        # Sensitive 3D depth-gated obstacle detector runs ONLY on empty-gripper moves!
        # While carrying a tall object (wine bottle, moka pot, soup can), the held object itself
        # moves outside robot_pixels and changes depth by 10-20 cm, so carrying uses a wider halo
        # and relies on VisualTargetTracker for receptacle relocations!
        if (
            not is_carrying
            and d_grid is not None
            and prev_d is not None
            and d_grid.shape == prev_d.shape
        ):
            d_valid = (
                np.isfinite(d_grid)
                & np.isfinite(prev_d)
                & (d_grid > 0.05)
                & (d_grid < 4.0)
                & (prev_d > 0.05)
                & (prev_d < 4.0)
            )
            d_abs = np.abs(d_grid - prev_d)
            d_raw_mask = d_valid & (d_abs >= self.depth_jump_m) & (diff >= 18.0)
            d_raw_pct = float(d_raw_mask.mean())
        min_pregate_pct = 0.015 if d_raw_mask is not None else self.object_diff_pct
        # Fast path: calm static steps exit in <0.3 ms without calling robot_mask_fn or noise est
        if raw_pct < min_pregate_pct and d_raw_pct < 0.015 and raw_mean < 2.2:
            self._prev_noisy = False
            return SceneChangeEvent(False)

        # Detect fresh heavy sensor noise onset (zero-mean noise averages down on the 48x64 grid,
        # so high-frequency Laplacian sigma catches onset immediately, while suppressing re-triggers
        # once noise is ongoing!)
        cur_noisy = estimate_image_noise_sigma(rgb) >= 14.0
        was_noisy = self._prev_noisy
        self._prev_noisy = cur_noisy
        if cur_noisy and not was_noisy:
            self._last_trigger_step = int(step)
            self._trigger_count += 1
            return SceneChangeEvent(
                triggered=True,
                kind="global_visual_shift",
                non_robot_diff_pct=round(raw_pct, 4),
                non_robot_mean_diff=round(raw_mean, 2),
                dirty_bbox=(0.0, 0.0, 1.0, 1.0),
            )
        if was_noisy and cur_noisy:
            return SceneChangeEvent(False)
        if raw_pct < min_pregate_pct and d_raw_pct < 0.015 and raw_mean < self.global_mean_diff * 0.6:
            return SceneChangeEvent(False)

        if robot_mask is None and callable(robot_mask_fn):
            try:
                robot_mask = robot_mask_fn()
            except Exception:
                robot_mask = None

        if robot_mask is not None and robot_mask.shape[:2] == rgb.shape[:2]:
            dil_r = self.carry_dilate_cells if is_carrying else self.robot_dilate_cells
            excl = self._downsample_and_dilate_mask(
                np.asarray(robot_mask, dtype=bool), dilate_cells=dil_r
            )
            bg = ~excl
        else:
            bg = np.ones((self.grid_h, self.grid_w), dtype=bool)

        bg_count = int(bg.sum())
        if bg_count < 128:
            return SceneChangeEvent(False)
        bg_changed = raw_changed & bg
        changed_cells = int(bg_changed.sum())
        non_rob_pct = float(changed_cells / bg_count)
        non_rob_mean = float(diff[bg].mean())

        kind = ""
        active_cells_mask = bg_changed
        eff_obj_pct = max(self.object_diff_pct, 0.065) if is_carrying else self.object_diff_pct
        eff_obj_cells = max(self.min_object_cells, 75) if is_carrying else self.min_object_cells
        if non_rob_pct >= self.global_diff_pct or non_rob_mean >= self.global_mean_diff:
            # Distinguish structural / noise shifts (camera shift, sensor noise, theme swap) from
            # pure uniform illumination scaling (which preserves spatial structure & 3D geometry!):
            p_bg = prev[bg].astype(np.float64)
            g_bg = grid[bg].astype(np.float64)
            p_c = p_bg - p_bg.mean()
            g_c = g_bg - g_bg.mean()
            denom = float(np.linalg.norm(p_c) * np.linalg.norm(g_c))
            ncc = float(np.dot(p_c, g_c) / denom) if denom > 1e-6 else 1.0
            if cur_noisy or ncc < 0.90:
                kind = "global_visual_shift"
        elif non_rob_pct >= eff_obj_pct and changed_cells >= eff_obj_cells:
            # Verify it isn't tiny flicker: require meaningful intensity jump in the changed patch
            if float(diff[bg_changed].mean()) >= self.pixel_threshold * 1.25:
                kind = "world_object_change"
        elif d_raw_mask is not None:
            # 3D depth-gated localized object/obstacle detector (empty-gripper only): catches
            # medium obstacles (even isoluminant red/gray on wood!) with ZERO shadow/carry FPs!
            bg_rgb_depth = bg & d_raw_mask
            d_cells = int(bg_rgb_depth.sum())
            if d_cells >= self.min_depth_object_cells and float(d_cells / bg_count) >= 0.015:
                kind = "world_object_change"
                active_cells_mask = bg_rgb_depth
                non_rob_pct = max(non_rob_pct, float(d_cells / bg_count))

        if not kind:
            return SceneChangeEvent(False)

        rs, cs = np.nonzero(active_cells_mask)
        bbox = (
            (
                round(float(rs.min()) / self.grid_h, 3),
                round(float(cs.min()) / self.grid_w, 3),
                round(float(rs.max() + 1) / self.grid_h, 3),
                round(float(cs.max() + 1) / self.grid_w, 3),
            )
            if rs.size
            else None
        )
        obs_xyz: tuple[float, float, float] | None = None
        obs_top_z: float | None = None
        if (
            kind == "world_object_change"
            and d_grid is not None
            and intrinsic is not None
            and extrinsic is not None
            and rs.size >= 8
        ):
            try:
                h_img, w_img = rgb.shape[:2]
                k = np.asarray(intrinsic, dtype=np.float64)
                t = np.asarray(extrinsic, dtype=np.float64)
                fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
                if fx > 0 and fy > 0:
                    dv = d_grid[rs, cs].astype(np.float64)
                    ok_d = np.isfinite(dv) & (dv > 0.05) & (dv < 4.0)
                    if int(ok_d.sum()) >= 8:
                        rr_px = (rs[ok_d].astype(np.float64) + 0.5) * (h_img / self.grid_h)
                        cc_px = (cs[ok_d].astype(np.float64) + 0.5) * (w_img / self.grid_w)
                        dv_ok = dv[ok_d]
                        pts_c = np.stack(
                            [(cc_px - cx) / fx * dv_ok, -(rr_px - cy) / fy * dv_ok, -dv_ok, np.ones_like(dv_ok)],
                            axis=0,
                        )
                        pts_w = (t @ pts_c)[:3].T
                        obs_xyz = (
                            round(float(np.median(pts_w[:, 0])), 4),
                            round(float(np.median(pts_w[:, 1])), 4),
                            round(float(np.median(pts_w[:, 2])), 4),
                        )
                        obs_top_z = round(float(np.percentile(pts_w[:, 2], 90)), 4)
            except Exception:
                obs_xyz = None
                obs_top_z = None

        self._last_trigger_step = int(step)
        self._trigger_count += 1
        return SceneChangeEvent(
            triggered=True,
            kind=kind,
            non_robot_diff_pct=round(non_rob_pct, 4),
            non_robot_mean_diff=round(non_rob_mean, 2),
            dirty_bbox=bbox,
            obstacle_xyz=obs_xyz,
            obstacle_top_z=obs_top_z,
        )
