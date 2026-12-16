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
    jump_confirm_count: int = 0


@dataclass(frozen=True)
class TrackUpdate:
    """Result of one fast visual tracking check (~1-2 ms on CPU)."""

    status: str  # "static" | "smooth_drift" | "large_jump" | "occluded" | "no_anchor"
    prompt: str = ""
    anchor_xyz: tuple[float, float, float] | None = None
    new_xyz: tuple[float, float, float] | None = None
    delta_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    shift_m: float = 0.0
    confidence: float = 0.0


def _downsample_patch(patch: np.ndarray, size: int = 16) -> np.ndarray:
    h, w = patch.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size, 3), dtype=np.float32)
    ri = np.linspace(0, h - 1, size).astype(np.intp)
    ci = np.linspace(0, w - 1, size).astype(np.intp)
    return patch[np.ix_(ri, ci)][..., :3].astype(np.float32)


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
        search_margin_px: int = 72,
        min_confidence: float = 0.64,
        max_anchor_age_steps: int = 80,
    ) -> None:
        self.smooth_min_m = float(smooth_min_m)
        self.jump_threshold_m = float(jump_threshold_m)
        self.search_margin_px = int(search_margin_px)
        self.min_confidence = float(min_confidence)
        self.max_anchor_age_steps = int(max_anchor_age_steps)
        self._anchors: list[TargetAnchor] = []
        self._max_anchors = 12

    def clear(self) -> None:
        self._anchors.clear()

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

        # Compute self-consistent origin XY from the mask pixels at registration time
        origin_xy = self._backproject_mask_xy(
            r0, c0, tmpl_mask, depth_m, intrinsic, extrinsic, plane_z=xyz[2]
        )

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
            registered_t=time.perf_counter(),
            last_xyz=xyz,
            last_centroid_rc=(int(c_rc[0]), int(c_rc[1])),
            origin_mask_xy=origin_xy,
        )
        self._anchors = [a for a in self._anchors if a.prompt != prompt]
        self._anchors.append(anchor)
        if len(self._anchors) > self._max_anchors:
            self._anchors = self._anchors[-self._max_anchors :]

    @staticmethod
    def _backproject_mask_xy(
        r0: int,
        c0: int,
        tmpl_mask: np.ndarray,
        depth_m: np.ndarray | None,
        intrinsic: np.ndarray | None,
        extrinsic: np.ndarray | None,
        *,
        plane_z: float,
    ) -> tuple[float, float] | None:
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
            return (float(np.median(pts_w[:, 0])), float(np.median(pts_w[:, 1])))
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
        return (float(np.median(pts[:, 0])), float(np.median(pts[:, 1])))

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

        # Pure-NumPy stride-2 masked normalized-SAD fallback (works with zero optional deps!)
        rf = roi_s.astype(np.float32)
        tf = tmpl_s.astype(np.float32)
        mf = mask_s[:, :, None].astype(np.float32)
        denom = max(1.0, float(mf.sum()) * 3.0)
        sh, sw = tf.shape[:2]
        oh, ow = rf.shape[0] - sh + 1, rf.shape[1] - sw + 1
        best_score = -1.0
        best_r, best_c = 0, 0
        for r in range(0, oh, 2):
            for c in range(0, ow, 2):
                mad = float(np.sum(np.abs(rf[r : r + sh, c : c + sw] - tf) * mf) / denom)
                sc = max(0.0, 1.0 - mad / 65.0)
                if sc > best_score:
                    best_score = sc
                    best_r, best_c = r, c
        off_r = min(rh - th, int(best_r * scale))
        off_c = min(rw - tw, int(best_c * scale))
        return off_r, off_c, float(best_score)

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
            if dxy <= best_dist:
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
        cur_patch = _downsample_patch(rgb[or0:or1, oc0:oc1, :3])
        patch_mad = float(np.abs(cur_patch - anchor.patch_rgb).mean())
        if patch_mad < 15.0:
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

        # Anchor box changed: NOW fetch robot mask (lazily if callable provided) to check occlusion!
        if robot_mask is None and callable(robot_mask_fn):
            try:
                robot_mask = robot_mask_fn()
            except Exception:
                robot_mask = None
        if robot_mask is not None and robot_mask.shape[:2] == (h, w):
            rob_overlap = float(robot_mask[or0:or1, oc0:oc1].mean())
            if rob_overlap >= 0.14:
                # Robot arm/gripper is occluding the anchor box itself -> do NOT hallucinate a jump!
                anchor.jump_confirm_count = 0
                return TrackUpdate("occluded", prompt=anchor.prompt, confidence=0.0)

        m = self.search_margin_px
        sr0 = max(0, or0 - m)
        sr1 = min(h, or1 + m)
        sc0 = max(0, oc0 - m)
        sc1 = min(w, oc1 + m)
        th, tw = anchor.tmpl_rgb.shape[:2]
        if sr1 - sr0 < th or sc1 - sc0 < tw:
            return TrackUpdate("occluded", prompt=anchor.prompt)

        # Masked template matching in local ROI + 1-pixel fine alignment refinement!
        roi_u8 = np.ascontiguousarray(rgb[sr0:sr1, sc0:sc1, :3], dtype=np.uint8)
        off_r, off_c, ncc_score = self._match_template_fast(roi_u8, anchor.tmpl_rgb, anchor.tmpl_mask)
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

        # Check robot occlusion at the candidate match box too
        if robot_mask is not None and robot_mask.shape[:2] == (h, w):
            if float(robot_mask[nr0:nr1, nc0:nc1].mean()) >= 0.14:
                anchor.jump_confirm_count = 0
                return TrackUpdate("occluded", prompt=anchor.prompt, confidence=0.0)

        # Combine NCC correlation and fine-aligned masked RGB MAD similarity
        cand_mad = best_mad if math.isfinite(best_mad) else 255.0
        appear_sim = max(0.0, 1.0 - cand_mad / 60.0)
        conf = max(
            0.55 * max(0.0, ncc_score) + 0.45 * appear_sim,
            appear_sim if appear_sim >= 0.85 else 0.0,
        )
        if conf < self.min_confidence or appear_sim < 0.58:
            anchor.jump_confirm_count = 0
            return TrackUpdate("occluded", prompt=anchor.prompt, confidence=conf)

        # Back-project matched mask pixels for self-consistent 3D delta (~2 mm precision!)
        new_xy = self._backproject_mask_xy(
            nr0, nc0, anchor.tmpl_mask, depth_m, intrinsic, extrinsic, plane_z=anchor.center_xyz[2]
        )
        if new_xy is None:
            anchor.jump_confirm_count = 0
            return TrackUpdate("occluded", prompt=anchor.prompt, confidence=conf)

        if anchor.origin_mask_xy is not None:
            total_dx = new_xy[0] - anchor.origin_mask_xy[0]
            total_dy = new_xy[1] - anchor.origin_mask_xy[1]
            new_x = anchor.center_xyz[0] + total_dx
            new_y = anchor.center_xyz[1] + total_dy
        else:
            new_x, new_y = new_xy[0], new_xy[1]
            total_dx = new_x - anchor.center_xyz[0]
            total_dy = new_y - anchor.center_xyz[1]
        new_z = float(anchor.center_xyz[2])
        new_rc = (
            anchor.centroid_rc[0] + (nr0 - r0_b),
            anchor.centroid_rc[1] + (nc0 - c0_b),
        )
        total_shift_m = math.hypot(total_dx, total_dy)

        if total_shift_m < self.smooth_min_m:
            anchor.jump_confirm_count = 0
            return TrackUpdate(
                status="static",
                prompt=anchor.prompt,
                anchor_xyz=anchor.center_xyz,
                new_xyz=(new_x, new_y, new_z),
                delta_xyz=(0.0, 0.0, 0.0),
                shift_m=total_shift_m,
                confidence=conf,
            )

        if total_shift_m >= self.jump_threshold_m:
            anchor.jump_confirm_count += 1
            if anchor.jump_confirm_count < 2 and conf < 0.82:
                return TrackUpdate("occluded", prompt=anchor.prompt, confidence=conf)
            anchor.last_xyz = (new_x, new_y, new_z)
            anchor.last_centroid_rc = new_rc
            return TrackUpdate(
                status="large_jump",
                prompt=anchor.prompt,
                anchor_xyz=anchor.center_xyz,
                new_xyz=(new_x, new_y, new_z),
                delta_xyz=(total_dx, total_dy, 0.0),
                shift_m=total_shift_m,
                confidence=conf,
            )

        anchor.jump_confirm_count = 0
        anchor.last_xyz = (new_x, new_y, new_z)
        anchor.last_centroid_rc = new_rc
        return TrackUpdate(
            status="smooth_drift",
            prompt=anchor.prompt,
            anchor_xyz=anchor.center_xyz,
            new_xyz=(new_x, new_y, new_z),
            delta_xyz=(total_dx, total_dy, 0.0),
            shift_m=total_shift_m,
            confidence=conf,
        )
