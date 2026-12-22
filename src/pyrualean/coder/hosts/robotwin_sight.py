# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""What a RoboTwin camera sees of an object, in 3D: the geometry behind ``locate``, ``segment``
and ``back_project``.

RoboTwin gives every camera image a world map (H x W x 3: the world point each pixel shows,
NaN where the camera saw no depth).  With a mask of an object (SAM3's) the functions here
measure the object the way RoboDojo's ``locate`` does with its depth image: the footprint on
the table (one point per 2 mm cell, so that sides seen edge-on do not outweigh the top), its
smallest rectangle or principal axes, the far half of a round object completed from its
visible arc, and the height above the table.  The algorithm and its constants are RoboDojo's
(``robodojo_tools.object_geometry``).  What differs, each checked against the simulator's own
poses and segmentation:

* the table's height is an argument (``table_z``): RoboTwin draws it per scene (0.74 m plus a
  bias of -0.03 .. 0, and 0.1 m lower in place_dual_shoes), so nothing here assumes one;
  :func:`table_height` reads it from a head-camera world map;
* the top of an object is its highest point over its footprint, not the 97th percentile of its
  heights (:data:`TOP_OVER_FOOTPRINT`): RoboTwin's depth is exact, and the percentile cut the
  button off a bell and the cap off a bottle;
* a slice completed to a full circle (the far side of a round object) must have its points fill
  half of the arc they span (:data:`ROUND_MIN_FILL`): the two ends of a hammer's handle passed
  RoboDojo's test and gave the hammer a width of 13 cm;
* a thing lying flat on the table (a mat, a pad: under 4 mm high) is still given a centre and a
  footprint, from its mask on the table top (:func:`flat_geometry`), and a thing standing
  lower than the table beside it (the dustbin of two tasks) from all of its points
  (:func:`sunk_geometry`); :func:`measure` says which rule it used and what else limits a
  measurement (the mask reaches the edge of the image, something stands in front);
* :func:`resampled` moves the points of a world map taken through the pixels' indices onto the
  rays the renderer really sampled (they sit about one pixel off).

Pure numpy: no simulator, RPC or SAM3 import, so the functions run in any process and on
recorded observations.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# -- RoboDojo's constants (hosts/robodojo_tools.py), unchanged ---------------------------------
#: A footprint is measured on a grid this fine (metres), one point per occupied cell: an
#: oblique camera sees an object's sides edge-on, and counted pixel by pixel they outweigh its
#: top (a cube's sides pulled its long axis onto the diagonal).
FOOTPRINT_CELL_M = 0.002
#: A footprint spread at least this many times further along its principal axis than across it
#: (variances) is measured along its principal axes; one nearer to a square or a circle has no
#: axis of its own and takes the sides of the smallest rectangle around it.
LONG_FOOTPRINT = 1.4
#: The extents of a footprint leave this percentage of its cells outside at either end.
FOOTPRINT_TRIM = 0.5
#: The lowest points of a mask are as often what the object stands on as the object: for an
#: object taller than FOOT_MIN_HEIGHT_M the footprint is taken from the points more than FOOT_M
#: above its lowest.
FOOT_M = 0.003
FOOT_MIN_HEIGHT_M = 0.012
#: A round object's hidden far side is completed: a slice this thick (metres) whose points lie
#: on an arc of a circle of a graspable size, within this fraction of the radius and over at
#: least this much of the circle, counts as round.
SLICE_M = 0.01
ROUND_MIN_RADIUS_M = 0.008
ROUND_MAX_RADIUS_M = 0.12
ROUND_FIT = 0.04
ROUND_MIN_ARC_DEG = 100.0
#: ... and, of three or more such slices, one whose centre is further than this (metres) from
#: the median of their centres is dropped; more than half have to be that close, or none is used.
ROUND_AXIS_M = 0.006
#: RoboTwin's own: a slice's points also have to fill this share of the arc they claim (in
#: 10-degree bins).  "The largest gap between the points' angles leaves 100 degrees" is passed
#: by two clusters on opposite sides of a large circle: the two ends of a hammer lying on the
#: table, 14 cm apart, made a circle of 13 cm and a width of 13 cm for a 2.6 cm handle.
#: 0 is RoboDojo's test.
ROUND_MIN_FILL = 0.5
ROUND_FILL_BIN_DEG = 10.0
#: Points no higher than this above the table are the table seen through gaps in the mask.
ABOVE_TABLE_M = 0.004
#: Fewer points than this do not make an object.
MIN_POINTS = 12

# -- RoboTwin's own ----------------------------------------------------------------------------
#: A table top lies in this band of z (metres).  RoboTwin puts it at 0.74 plus a per-scene bias
#: of -0.03 .. 0, and one task (place_dual_shoes) 0.1 lower still: 0.61 .. 0.74, with room on
#: both sides.  :func:`table_height` looks for the largest horizontal plane inside the band.
TABLE_BAND_M = (0.55, 0.80)
#: ... on a histogram this fine (metres), summed over three neighbouring bins; the height is
#: the median of the points within TABLE_NEAR_M of the fullest bin.
TABLE_BIN_M = 0.0005
TABLE_NEAR_M = 0.0015
#: A mask is a flat thing (a pad, a card, a mat) when no more than this share of its points on
#: or above the table rise more than ABOVE_TABLE_M over it: the few that do are the edge of
#: whatever stands on it or next to it.  Measured masks of standing objects, even small ones
#: with a rim of table around them, keep well over half of their points above the table.
FLAT_MAX_ABOVE_SHARE = 0.2
#: The top of an object is its highest point over its own footprint (the rectangle and this
#: margin around it, metres).  RoboDojo takes the 97th percentile of the heights
#: (TOP_PERCENTILE), which shrugs off stray pixels but cuts a small top off: on RoboTwin's
#: objects that read a call bell 17 mm low (its button), a shoe 8 mm, bottles 6 mm (the cap).
#: RoboTwin's world map is exact and has no mixed pixels at an object's outline, so the only
#: stray points are those of other things a mask runs over, and those lie beside the
#: footprint, not over it.  The percentile still decides what counts as the object's foot.
#: Set TOP_OVER_FOOTPRINT to False for RoboDojo's rule.
TOP_OVER_FOOTPRINT = True
TOP_MARGIN_M = 0.005
TOP_PERCENTILE = 97.0
#: A flat mask over more than this share of the image is the table itself, not a thing on it.
TABLE_MASK_SHARE = 0.25
#: A point this far below the table top is not on the table (the floor past its edge).
BELOW_TABLE_M = 0.004
#: Points this near to the floor (z = 0) are the floor, not a thing standing on it.
FLOOR_M = 0.02
#: Something is in front of part of an object when this share of the rim just outside its mask
#: (RIM_PX wide) shows points nearer to the camera than the object there, by NEARER_M at least
#: (RoboDojo's HIDDEN_RIM_SHARE and RIM_PX, there for the robot's outline in a colour image).
HIDDEN_RIM_SHARE = 0.15
RIM_PX = 3
NEARER_M = 0.015

#: Where inside a pixel RoboTwin's renderer takes the point it reports, as (column, row)
#: offsets from the pixel's indices.  The cameras are ray traced with 32 samples a pixel,
#: jittered by a Halton sequence, and the position (hence depth) image keeps the last sample:
#: Halton(31) = (31/32 in base 2, 0.4568 in base 3).  Measured in the simulator on every camera
#: at both resolutions: 0.96876, 0.45679, the same in every frame.  A world map that takes the
#: ray through the indices themselves puts its points about a pixel to the left of where they
#: are: 1.1 mm at 640 x 480, 2.2 mm at 320 x 240, and 0.3 / 0.6 mm too high.
#: :func:`resampled` moves them back.
PIXEL_SAMPLE = (0.96875, 0.4567901)

FLAT_NOTE = (
    "flat on the table (under 4 mm high): the centre and footprint are those of the mask on "
    "the table top"
)
EDGE_NOTE = "the mask touches the {edges} edge of the image: part of the object is out of view"
BELOW_NOTE = (
    "it is not on the table: most of it lies below the table top (it stands beside the "
    "table); height_m is its top against the table top"
)
HIDDEN_NOTE = "something nearer to the camera covers part of it: what is hidden is not measured"
ROBOT_NOTE = "the robot's arm or gripper is at its outline and may cover part of it"


# ---------------------------------------------------------------------------
# the world map
# ---------------------------------------------------------------------------


def resampled(
    world: np.ndarray,
    intrinsic_k: Any,
    cam2world_gl: Any,
    sample: tuple[float, float] = PIXEL_SAMPLE,
) -> np.ndarray:
    """A camera's world map with every point on the ray the renderer sampled (H x W x 3 float64).

    ``world`` is a world map whose pixels carry their depth along the ray through the pixel's
    indices, ``intrinsic_k`` and ``cam2world_gl`` the camera's calibration of the same step
    (``camera_meta``: the camera looks along its -z, +y is up).  The depth of a pixel belongs to
    the ray through ``(col + sample[0], row + sample[1])``: each point is moved sideways onto
    that ray, at its depth.  NaN stays NaN.  Against the simulator's true poses this takes the
    systematic part out of every measurement: blocks came out 0.9 mm to the left and 0.3 mm
    high before, within 0.3 mm after, and the table top's height is then exact to 0.01 mm.
    """

    k = np.asarray(intrinsic_k, dtype=np.float64)
    pose = np.asarray(cam2world_gl, dtype=np.float64)
    rot, eye = pose[:3, :3], pose[:3, 3]
    cam = (np.asarray(world, dtype=np.float64) - eye) @ rot  # camera frame: x right, y up
    depth = -cam[..., 2]
    cam[..., 0] += float(sample[0]) * depth / k[0, 0]
    cam[..., 1] -= float(sample[1]) * depth / k[1, 1]
    return cam @ rot.T + eye


# ---------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------


def table_height(world: np.ndarray) -> float:
    """The z of the table top (metres) from a head-camera world map (H x W x 3, NaN allowed).

    The table top is the largest horizontal plane in view between 0.55 and 0.80 m: the mode of
    a fine histogram of z, then the median of the points within 1.5 mm of it.  It does not
    need the table to fill the picture, as the median of all z does (that is the table only
    while more than half of the pixels show it: true of every evaluation cell at step 0, where
    the two agree within 2 mm, not of a view with an arm or a large thing across it).  Raises
    ``ValueError`` when the map shows no such plane (fewer than 50 points in the band).
    """

    z = np.asarray(world)[..., 2].astype(np.float64).ravel()
    z = z[np.isfinite(z)]
    z = z[(z > TABLE_BAND_M[0]) & (z < TABLE_BAND_M[1])]
    if len(z) < 50:
        raise ValueError("no table top in the world map (too few points between 0.55 and 0.80 m)")
    edges = np.arange(TABLE_BAND_M[0], TABLE_BAND_M[1] + TABLE_BIN_M, TABLE_BIN_M)
    count, _ = np.histogram(z, bins=edges)
    wide = np.convolve(count, np.ones(3), mode="same")  # a plane on a bin's edge fills two bins
    peak = int(np.argmax(wide))
    centre = (edges[peak] + edges[peak + 1]) / 2
    near = z[np.abs(z - centre) <= TABLE_NEAR_M]
    return float(np.median(near))


# ---------------------------------------------------------------------------
# footprints (RoboDojo's, with the table height as an argument)
# ---------------------------------------------------------------------------


def _cells(xy: np.ndarray, cell: float = FOOTPRINT_CELL_M) -> np.ndarray:
    """One point per occupied grid cell (the mean of the points in it): the footprint with
    the same weight everywhere."""

    _, cell_of, count = np.unique(
        np.floor(xy / cell).astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    cell_of = cell_of.reshape(-1)
    sums = np.stack([np.bincount(cell_of, weights=xy[:, i]) for i in (0, 1)], axis=1)
    return sums / count[:, None]


def _footprint(xy: np.ndarray, principal: bool = True) -> tuple[float, float, float, np.ndarray]:
    """A footprint's rectangle: the heading of its long side (degrees from +x, -90 .. 90), its
    length and width, and its centre.

    Every occupied cell counts once, so the answer does not depend on how densely each part
    of the object was seen.  A footprint clearly longer one way lies along its principal
    axes (a hammer, a shoe: their smallest rectangle can sit askew).  A square or a circle
    has no principal axis: there the rectangle of least area over all headings is taken,
    which finds the sides of a square.  With ``principal=False`` the rectangle of least area
    is taken whatever the shape (flat things: see :func:`flat_geometry`).
    """

    cells = _cells(xy)
    trim = [FOOTPRINT_TRIM, 100.0 - FOOTPRINT_TRIM]

    def extents(deg: float) -> tuple[float, float, float, float, float, np.ndarray, np.ndarray]:
        a = math.radians(deg)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        (ul, uh), (vl, vh) = np.percentile(cells @ u, trim), np.percentile(cells @ v, trim)
        return float((uh - ul) * (vh - vl)), ul, uh, vl, vh, u, v

    if len(cells) < 2:  # one cell: a point, with no heading and no size
        return 0.0, 0.0, 0.0, cells[0]
    spread, axes = np.linalg.eigh(np.cov((cells - cells.mean(axis=0)).T))
    if principal and spread[1] >= LONG_FOOTPRINT * max(float(spread[0]), 1e-12):
        heading = math.degrees(math.atan2(axes[1, 1], axes[0, 1]))
    else:
        coarse = min(np.arange(0.0, 90.0, 2.0), key=lambda d: extents(d)[0])
        heading = min(np.arange(coarse - 2.0, coarse + 2.01, 0.25), key=lambda d: extents(d)[0])
    _, ul, uh, vl, vh, u, v = extents(heading)
    centre = u * (ul + uh) / 2 + v * (vl + vh) / 2
    length, width = uh - ul, vh - vl
    if width > length:
        length, width, heading = width, length, heading + 90.0
    return float((heading + 90.0) % 180.0 - 90.0), float(length), float(width), centre


def _far_side(pts: np.ndarray, table_z: float) -> np.ndarray:
    """Footprint points (N x 2) of what the camera cannot see of a round object.

    A camera sees the near half of an upright bottle, cup or can, so its visible points end
    at the middle and their footprint sits towards the camera.  Each horizontal slice whose
    visible points lie on a circular arc is completed to the full circle, provided the
    circles of the object share one upright axis.  Flat-sided objects are left alone: their
    slices are not arcs, and their tops, which the camera does see, cover them.  So is a
    rounded body that is not round about an upright axis.
    """

    circles = []
    for low in np.arange(table_z + ABOVE_TABLE_M, float(pts[:, 2].max()), SLICE_M):
        xy = pts[(pts[:, 2] >= low) & (pts[:, 2] < low + SLICE_M), :2]
        if len(xy) < 15:
            continue
        # algebraic circle fit: |p|^2 = 2 c.p + (r^2 - |c|^2)
        sol, *_ = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy**2).sum(axis=1), rcond=None)
        centre = sol[:2]
        radius = math.sqrt(max(float(sol[2] + centre @ centre), 0.0))
        if not ROUND_MIN_RADIUS_M <= radius <= ROUND_MAX_RADIUS_M:
            continue
        rms = float(np.sqrt(((np.linalg.norm(xy - centre, axis=1) - radius) ** 2).mean()))
        angles = np.sort(np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0]))
        gaps = np.diff(np.r_[angles, angles[0] + 2 * math.pi])
        arc = 360.0 - math.degrees(float(gaps.max()))  # what the points cover of the circle
        filled = ROUND_FILL_BIN_DEG * len(
            np.unique(np.floor(np.degrees(angles) / ROUND_FILL_BIN_DEG))
        )
        if (
            rms <= ROUND_FIT * radius
            and arc >= ROUND_MIN_ARC_DEG
            and filled >= ROUND_MIN_FILL * arc
        ):
            circles.append((centre, radius))
    if len(circles) >= 3:
        # The slices of a round object share an axis: a circle off it is a misfit.  And when no
        # more than half of them share one, the object is not round about an upright axis.
        axis = np.median(np.array([c for c, _ in circles]), axis=0)
        alike = [(c, r) for c, r in circles if np.linalg.norm(c - axis) <= ROUND_AXIS_M]
        circles = alike if 2 * len(alike) > len(circles) else []
    turn = np.linspace(0.0, 2 * math.pi, 90, endpoint=False)
    ring = np.c_[np.cos(turn), np.sin(turn)]
    return np.vstack([c + r * ring for c, r in circles]) if circles else np.zeros((0, 2))


def _near_the_middle(pts: np.ndarray) -> np.ndarray:
    """The points without those of other things at the mask's edge: within four times the
    median distance from the median position (3 cm at least)."""

    med = np.median(pts[:, :2], axis=0)
    away = np.linalg.norm(pts[:, :2] - med, axis=1)
    return pts[away <= max(4.0 * float(np.median(away)), 0.03)]


def _highest_over(
    pts: np.ndarray, mid: np.ndarray, heading: float, length: float, width: float, least: float
) -> float:
    """The highest of the points over a footprint's rectangle (and TOP_MARGIN_M around it), no
    lower than ``least``."""

    a = math.radians(heading)
    u = np.array([math.cos(a), math.sin(a)])
    v = np.array([-u[1], u[0]])
    off = pts[:, :2] - mid
    over = (np.abs(off @ u) <= length / 2 + TOP_MARGIN_M) & (
        np.abs(off @ v) <= width / 2 + TOP_MARGIN_M
    )
    return max(least, float(pts[over, 2].max())) if over.any() else least


def _geometry(
    mid: np.ndarray,
    top: float,
    table_z: float,
    heading: float,
    length: float,
    width: float,
    points: int,
) -> dict[str, Any]:
    across_heading = (heading + 180.0) % 180.0 - 90.0
    return {
        "center_xyz": [
            round(float(mid[0]), 4),
            round(float(mid[1]), 4),
            round((top + table_z) / 2, 4),
        ],
        "top_z": round(top, 4),
        "height_m": round(top - table_z, 4),
        "length_m": round(length, 4),
        "width_m": round(width, 4),
        "long_axis_deg": round(float(heading), 1),
        # pointing straight down, this yaw closes the fingers across the narrow side
        "grasp_yaw": round(float(across_heading), 1),
        "points": int(points),
    }


def object_geometry(points: np.ndarray, table_z: float) -> dict[str, Any] | None:
    """Extent, heading and heights of an object from its visible surface points (N x 3).

    ``table_z`` is the height of the table top the object stands on.  Returns ``center_xyz``
    (the middle of the footprint's rectangle, at half the height above the table), ``top_z``,
    ``height_m``, ``length_m``, ``width_m``, ``long_axis_deg``, ``grasp_yaw`` and ``points``,
    or None when fewer than 12 points rise more than 4 mm above the table.
    """

    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    table_z = float(table_z)
    pts = points[points[:, 2] > table_z + ABOVE_TABLE_M]  # the table seen through gaps in the mask
    if len(pts) < MIN_POINTS:
        return None
    pts = _near_the_middle(pts)  # pixels of other things at the mask's edge
    top = float(np.percentile(pts[:, 2], TOP_PERCENTILE))
    low = float(pts[:, 2].min())
    standing = pts[pts[:, 2] > low + FOOT_M] if top - low > FOOT_MIN_HEIGHT_M else pts
    heading, length, width, mid = _footprint(np.vstack([standing[:, :2], _far_side(pts, table_z)]))
    if TOP_OVER_FOOTPRINT:
        top = _highest_over(pts, mid, heading, length, width, top)
    return _geometry(mid, top, table_z, heading, length, width, len(pts))


def flat_geometry(points: np.ndarray, table_z: float) -> dict[str, Any] | None:
    """The same measurement for a thing that lies flat on the table (under 4 mm high).

    Its points cannot be told from the table's by their height, so the mask is taken at its
    word: the footprint is that of the points within 4 mm of the table top, the top is their
    median height (never below the table) and ``height_m`` is what that leaves, a millimetre or
    two.  The rectangle is the one of least area whatever the shape: flat things are pads, mats
    and cards, and when something stands on one, what is left in view of it (a U, an L) has
    principal axes that are not its sides.  The dict has :func:`object_geometry`'s keys;
    :func:`measure` says in its ``info`` that the flat rule was used (``flat``, and
    :data:`FLAT_NOTE` in ``note``).  None with fewer than 12 points.
    """

    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    table_z = float(table_z)
    pts = points[np.abs(points[:, 2] - table_z) <= ABOVE_TABLE_M]
    if len(pts) < MIN_POINTS:
        return None
    pts = _near_the_middle(pts)
    top = max(float(np.median(pts[:, 2])), table_z)
    heading, length, width, mid = _footprint(pts[:, :2], principal=False)
    return _geometry(mid, top, table_z, heading, length, width, len(pts))


def sunk_geometry(points: np.ndarray, table_z: float) -> dict[str, Any] | None:
    """The same measurement for a thing that stands lower than the table top, beside the table
    (RoboTwin's dustbin stands on the floor at the table's side, its rim at the table's height).

    All of its points count, down to FLOOR_M above the floor.  What a camera sees of an open
    bin is its rim and its inside (most of the pixels lie on the far inner wall), so the points
    are not thinned to those near their middle: the footprint is the rectangle of least area
    around all of them, the top their highest over it, and ``height_m`` what the top is above
    the table top (about zero, or negative); ``center_xyz[2]`` is the top itself.  None with
    fewer than 12 points.
    """

    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    table_z = float(table_z)
    pts = points[points[:, 2] > FLOOR_M]
    if len(pts) < MIN_POINTS:
        return None
    heading, length, width, mid = _footprint(pts[:, :2], principal=False)
    least = float(np.percentile(pts[:, 2], TOP_PERCENTILE))
    top = _highest_over(pts, mid, heading, length, width, least)
    geo = _geometry(mid, top, table_z, heading, length, width, len(pts))
    geo["center_xyz"][2] = round(top, 4)
    return geo


# ---------------------------------------------------------------------------
# a mask in a world map
# ---------------------------------------------------------------------------


def _check(mask: np.ndarray, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.asarray(mask)
    world = np.asarray(world)
    if world.ndim != 3 or world.shape[2] != 3:
        raise ValueError(f"world map must be H x W x 3, got {world.shape}")
    if mask.shape != world.shape[:2]:
        raise ValueError(f"mask {mask.shape} does not match the world map {world.shape[:2]}")
    return mask.astype(bool), world


def mask_summary(mask: np.ndarray) -> dict[str, Any]:
    """``centroid_rc`` (the mean of the mask's pixels, floored: [row, col], None for an empty
    mask) and ``area_px``, as RoboDojo's ``segment`` and ``locate`` report them."""

    rows, cols = np.nonzero(np.asarray(mask).astype(bool))
    return {
        "centroid_rc": [int(rows.mean()), int(cols.mean())] if len(rows) else None,
        "area_px": int(len(rows)),
    }


def image_edges(mask: np.ndarray) -> list[str]:
    """The borders of the image a mask reaches (``"top"``, ``"bottom"``, ``"left"``, ``"right"``):
    the object may continue outside the picture there."""

    mask = np.asarray(mask).astype(bool)
    if mask.size == 0:
        return []
    sides = (("top", mask[0]), ("bottom", mask[-1]), ("left", mask[:, 0]), ("right", mask[:, -1]))
    return [name for name, line in sides if line.any()]


def touches_edge(mask: np.ndarray) -> bool:
    """Whether a mask reaches the border of the image (the object may continue outside it)."""

    return bool(image_edges(mask))


def edge_note(edges: list[str]) -> str:
    """The note for a mask that reaches these borders of the image."""

    return EDGE_NOTE.format(edges=" and ".join(edges))


def _spread(image: np.ndarray, steps: int, minimum: bool = False) -> np.ndarray:
    """A boolean image grown by ``steps`` pixels (4-connected), or the running minimum of a
    float image over the same neighbourhood."""

    out = image.copy()
    join = np.minimum if minimum else np.logical_or
    for _ in range(int(steps)):
        step = out.copy()
        step[1:] = join(step[1:], out[:-1])
        step[:-1] = join(step[:-1], out[1:])
        step[:, 1:] = join(step[:, 1:], out[:, :-1])
        step[:, :-1] = join(step[:, :-1], out[:, 1:])
        out = step
    return out


def rim(mask: np.ndarray, width: int = RIM_PX) -> np.ndarray:
    """The pixels just outside a mask, ``width`` pixels deep (H x W bool)."""

    mask = np.asarray(mask).astype(bool)
    return _spread(mask, width) & ~mask


def hidden_share(
    mask: np.ndarray,
    world: np.ndarray,
    eye: Any,
    *,
    width: int = RIM_PX,
    nearer_m: float = NEARER_M,
) -> float:
    """How much of a mask's outline is cut by something in front of the object, 0 .. 1.

    ``eye`` is the camera's position in the world (``cam2world_gl[:3, 3]``).  A pixel of the rim
    just outside the mask (``width`` pixels deep) that shows a point more than ``nearer_m``
    nearer to the camera than the object is next to it is something standing in front of the
    object (another thing, or the robot's arm).  The share of such pixels in the rim is
    returned: 0.0 for an object in full view (its rim shows the table or things behind it, all
    further away), 0.15 and more when something covers a side of it.  "The object next to it" is
    the nearest point of the mask within reach, the mask taken two pixels in from its outline,
    since a mask often runs a pixel or two over the thing in front.  Thin parts of the object
    itself that a mask left out (the pens in a pen holder, the leaves of a plant) count too.
    """

    mask, world = _check(mask, world)
    if not mask.any():
        return 0.0
    outside = rim(mask, width)
    if not outside.any():
        return 0.0
    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    dist = np.linalg.norm(world.astype(np.float64) - eye, axis=2)
    core = ~_spread(~mask, 2)
    if not core.any():  # a thin mask has no inside
        core = mask
    inside = np.where(core & np.isfinite(dist), dist, np.inf)
    reach = _spread(inside, width + 2, minimum=True)
    rim_dist, obj_dist = dist[outside], reach[outside]
    in_front = (
        np.isfinite(rim_dist) & np.isfinite(obj_dist) & (rim_dist < obj_dist - float(nearer_m))
    )
    return round(float(in_front.sum()) / float(outside.sum()), 3)


def measure(
    mask: np.ndarray,
    world: np.ndarray,
    table_z: float,
    *,
    drop: np.ndarray | None = None,
    eye: Any = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Measure the object under a mask: ``(geometry or None, info)``.

    ``mask`` is H x W bool (SAM3's), ``world`` the camera's H x W x 3 world map of the same
    image, ``table_z`` the table top (:func:`table_height`), ``drop`` an optional H x W bool of
    pixels to leave out (the robot's own arm and gripper).  ``eye``, optional, is the camera's
    position in the world (``cam2world_gl[:3, 3]``): with it the measurement says when
    something stands in front of the object (:func:`hidden_share`, :data:`HIDDEN_NOTE`);
    without it, with ``drop``, when the robot's pixels lie along the object's outline
    (:data:`ROBOT_NOTE`).

    The geometry is :func:`object_geometry`'s dict.  A mask whose points lie within 4 mm of the
    table (no more than a fifth of them higher) is a flat thing: it is measured by
    :func:`flat_geometry` (the same keys), and ``info`` says so.

    ``info`` always has ``points`` (the mask's valid 3D points, after ``drop``),
    ``robot_px_fraction`` (the share of the mask's pixels that ``drop`` took), ``error`` (None,
    or why there is no geometry) and ``note`` (None, or what limits the measurement: flat on the
    table; the mask touches an edge of the image; something covers part of the object).  Also
    ``above_share`` (the share of the points on or above the table that rise more than 4 mm
    over it), ``flat`` (the flat rule was used), ``below_table`` (most of the mask lies below
    the table top: :func:`sunk_geometry`), ``image_edges`` (which borders of the image the
    mask reaches), ``at_image_edge`` and ``hidden_share`` (the share of the mask's rim with
    something in front of the object, or on the robot; None without ``eye`` and ``drop``).
    """

    mask, world = _check(mask, world)
    table_z = float(table_z)
    info: dict[str, Any] = {
        "points": 0,
        "robot_px_fraction": 0.0,
        "error": None,
        "note": None,
        "above_share": None,
        "flat": False,
        "below_table": False,
        "image_edges": image_edges(mask),
        "at_image_edge": False,
        "hidden_share": None,
    }
    info["at_image_edge"] = bool(info["image_edges"])
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        info["error"] = "empty mask"
        return None, info
    if drop is not None:
        drop = np.asarray(drop).astype(bool)
        if drop.shape != mask.shape:
            raise ValueError(f"drop {drop.shape} does not match the mask {mask.shape}")
        on_robot = drop[rows, cols]
        info["robot_px_fraction"] = round(float(on_robot.mean()), 3)
        rows, cols = rows[~on_robot], cols[~on_robot]
    pts = world[rows, cols].astype(np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    info["points"] = int(len(pts))
    above = int((pts[:, 2] > table_z + ABOVE_TABLE_M).sum())
    level = int((np.abs(pts[:, 2] - table_z) <= ABOVE_TABLE_M).sum())
    below = int(((pts[:, 2] < table_z - BELOW_TABLE_M) & (pts[:, 2] > FLOOR_M)).sum())
    if above + level:
        info["above_share"] = round(above / (above + level), 3)
    sunk = below >= MIN_POINTS and below > above + level
    flat = (
        not sunk
        and level >= MIN_POINTS
        and (above < MIN_POINTS or above <= FLAT_MAX_ABOVE_SHARE * (above + level))
    )
    if flat and len(rows) > TABLE_MASK_SHARE * mask.size:
        info["error"] = "the mask covers the table, not a thing on it"
        return None, info
    if sunk:
        geo = sunk_geometry(pts, table_z)
    else:
        geo = flat_geometry(pts, table_z) if flat else object_geometry(pts, table_z)
    if geo is None:
        if info["robot_px_fraction"] > 0.5:
            info["error"] = "the mask lies on the robot's own arm or gripper"
        elif len(pts) < MIN_POINTS <= len(rows):
            info["error"] = "no depth under the mask"
        else:
            info["error"] = "too few points above the table (flat, far or hidden)"
        return None, info
    info["flat"], info["below_table"] = bool(flat), bool(sunk)
    notes = [FLAT_NOTE] if flat else ([BELOW_NOTE] if sunk else [])
    if info["at_image_edge"]:
        notes.append(edge_note(info["image_edges"]))
    seen = mask if drop is None else mask & ~drop
    if eye is not None:
        info["hidden_share"] = hidden_share(seen, world, eye)
        if info["hidden_share"] >= HIDDEN_RIM_SHARE:
            notes.append(HIDDEN_NOTE)
    elif drop is not None:  # without the camera's position: how much of the rim lies on the robot
        outside = rim(seen)
        info["hidden_share"] = round(float(drop[outside].mean()), 3) if outside.any() else 0.0
        if info["hidden_share"] >= HIDDEN_RIM_SHARE:
            notes.append(ROBOT_NOTE)
    info["note"] = "; ".join(notes) or None
    return geo, info


def seen_point(
    world: np.ndarray,
    row: int,
    col: int,
    table_z: float,
    *,
    window: int = 1,
) -> dict[str, Any]:
    """The world point a pixel shows: ``{"xyz": [x, y, z], "surface": "object" | "table"}``,
    or ``{"error": ...}``.

    The point is the median of the finite points in the ``(2 * window + 1)`` square around the
    pixel that lie on the pixel's own surface (within 1 cm of the pixel's own point; all of the
    finite ones when the pixel itself has no depth), so a pixel on an object's outline does not
    come back as a blend of the object and what is behind it.  ``surface`` is ``"table"`` when
    the point is within 4 mm of ``table_z`` and ``"object"`` above that.  Errors, in RoboDojo's
    words: the pixel is out of range; there is no depth there; the pixel looks past the table
    (the point is below the table top: the floor or the table's side; ``xyz`` is still given).
    """

    world = np.asarray(world)
    if world.ndim != 3 or world.shape[2] != 3:
        raise ValueError(f"world map must be H x W x 3, got {world.shape}")
    h, w = int(world.shape[0]), int(world.shape[1])
    row, col, window = int(row), int(col), max(int(window), 0)
    if not (0 <= row < h and 0 <= col < w):
        return {"error": f"pixel out of range: row 0..{h - 1}, col 0..{w - 1}"}
    patch = world[max(row - window, 0) : row + window + 1, max(col - window, 0) : col + window + 1]
    patch = patch.reshape(-1, 3).astype(np.float64)
    patch = patch[np.isfinite(patch).all(axis=1)]
    if len(patch) == 0:
        return {"error": "invalid depth at pixel: nan"}
    own = world[row, col].astype(np.float64)
    if np.isfinite(own).all():
        patch = patch[np.linalg.norm(patch - own, axis=1) <= 0.01]
    xyz = np.median(patch, axis=0)
    out: dict[str, Any] = {"xyz": [round(float(v), 4) for v in xyz]}
    height = float(xyz[2]) - float(table_z)
    if height < -BELOW_TABLE_M:
        return {"error": "the pixel looks past the table", **out}
    out["surface"] = "table" if height <= ABOVE_TABLE_M else "object"
    return out
