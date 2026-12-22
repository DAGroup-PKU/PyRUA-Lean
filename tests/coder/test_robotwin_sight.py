"""RoboTwin's perception geometry (``hosts/robotwin_sight``) on synthetic scenes.

The scenes are ray cast from where RoboTwin's head camera sits, onto a table whose height is
drawn per test: nothing in the module may assume one.  The object cases mirror RoboDojo's own
(``test_robodojo_motion``: the faces of a cube seen from the side, the far side of a round
object, a T, what an object stands on); the table height, flat things, the robot's pixels and
single pixels are RoboTwin's.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from pyrualean.coder.hosts import robotwin_sight as sight  # noqa: E402

#: RoboTwin's head camera (``cam2world_gl``: the camera looks along its -z, +y is up).
EYE = np.array([-0.032, -0.45, 1.35])
ROT = np.array([[1.0, 0.0, 0.0], [0.0, 0.8, -0.6], [0.0, 0.6, 0.8]])
TABLE_X, TABLE_Y = (-0.6, 0.6), (-0.35, 0.35)


def _render(shapes, table_z, rows=480, cols=640):
    """The head camera's world map of boxes, upright cylinders and cones standing on the table.

    Returns the world map (rows x cols x 3; the floor at z = 0 past the table's edge) and, per
    pixel, the index of the shape it shows (-1: the table, -2: the floor).
    """

    f = 358.642 * cols / 320.0
    r, c = np.mgrid[0:rows, 0:cols]
    ray = np.stack([(c - cols / 2) / f, -(r - rows / 2) / f, -np.ones((rows, cols))], axis=-1)
    d = ray @ ROT.T  # world direction per unit of depth
    pos = EYE
    hit = np.full((rows, cols), np.inf)
    owner = np.full((rows, cols), -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for index, shape in enumerate(shapes):
            cx, cy = shape["center"]
            z0 = table_z + shape.get("base", 0.0)
            if "size" in shape:
                lx, ly, h = shape["size"]
                a = math.radians(shape.get("yaw", 0.0))
                to_box = np.array(
                    [[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]
                )
                o = to_box @ (pos - np.array([cx, cy, z0 + h / 2]))
                db = d @ to_box.T
                half = np.array([lx / 2, ly / 2, h / 2])
                t1, t2 = (-half - o) / db, (half - o) / db
                near, far = np.minimum(t1, t2).max(axis=-1), np.maximum(t1, t2).min(axis=-1)
                t = np.where((near <= far) & (near > 0), near, np.inf)
            else:  # a cylinder, or a cone frustum when "top_radius" differs: radius = r0 + rk * t
                rad, h = shape["radius"], shape["height"]
                top_rad = shape.get("top_radius", rad)
                slope = (top_rad - rad) / h
                r0, rk = rad + slope * (pos[2] - z0), slope * d[..., 2]
                ox, oy = pos[0] - cx, pos[1] - cy
                qa = d[..., 0] ** 2 + d[..., 1] ** 2 - rk**2
                qb = 2 * (ox * d[..., 0] + oy * d[..., 1] - r0 * rk)
                disc = qb**2 - 4 * qa * (ox**2 + oy**2 - r0**2)
                side = (-qb - np.sqrt(np.where(disc >= 0, disc, np.nan))) / (2 * qa)
                z = pos[2] + side * d[..., 2]
                side = np.where((disc >= 0) & (side > 0) & (z >= z0) & (z <= z0 + h), side, np.inf)
                cap = (z0 + h - pos[2]) / d[..., 2]
                px, py = pos[0] + cap * d[..., 0] - cx, pos[1] + cap * d[..., 1] - cy
                on_cap = (cap > 0) & (px**2 + py**2 <= top_rad**2)
                t = np.minimum(side, np.where(on_cap, cap, np.inf))
            owner = np.where(t < hit, index, owner)
            hit = np.minimum(hit, t)
        table = (table_z - pos[2]) / d[..., 2]
        floor = (0.0 - pos[2]) / d[..., 2]
    tx, ty = pos[0] + table * d[..., 0], pos[1] + table * d[..., 1]
    on_table = (tx >= TABLE_X[0]) & (tx <= TABLE_X[1]) & (ty >= TABLE_Y[0]) & (ty <= TABLE_Y[1])
    ground = np.where(on_table, table, floor)
    owner = np.where(hit < ground, owner, np.where(on_table, -1, -2))
    depth = np.minimum(hit, ground)
    world = (pos + depth[..., None] * d).astype(np.float32)
    return world, owner


def _measured(shapes, table_z=0.7374, mask=None, cut=False, **kwargs):
    world, owner = _render(shapes, table_z)
    mask = owner >= 0 if mask is None else mask
    assert mask.sum() > 200
    assert sight.touches_edge(mask) == cut  # the camera sees x within +-0.25 m at the near edge
    geo, info = sight.measure(mask, world, table_z, **kwargs)
    return geo, info


# -- the module itself ----------------------------------------------------------------------------


def test_the_module_imports_nothing_but_numpy():
    tree = ast.parse(Path(sight.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in tree.body:  # module level only
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"__future__", "math", "typing", "numpy"}


# -- the world map -------------------------------------------------------------------------------


def test_points_are_moved_onto_the_rays_the_renderer_sampled():
    # RoboTwin's renderer reports, for pixel (row, col), the point on the ray through
    # (col + 31/32, row + 0.457): the last of its 32 jittered samples.  A world map built from the
    # depth image carries that depth along the ray through (col, row).
    table_z, rows, cols = 0.7215, 240, 320
    f = 358.642
    k = np.array([[f, 0, cols / 2], [0, f, rows / 2], [0, 0, 1]])
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = ROT, EYE
    r, c = np.mgrid[0:rows, 0:cols]
    du, dv = sight.PIXEL_SAMPLE
    assert (du, dv) == pytest.approx((31 / 32, 0.45679), abs=1e-5)

    def points(col, row, depth):
        cam = np.stack(
            [(col - cols / 2) / f * depth, -(row - rows / 2) / f * depth, -depth], axis=-1
        )
        return cam @ ROT.T + EYE

    # the depth each pixel really has: its sampled ray down to the table
    true_ray = np.stack(
        [(c + du - cols / 2) / f, -(r + dv - rows / 2) / f, -np.ones((rows, cols))], axis=-1
    )
    depth = (table_z - EYE[2]) / (true_ray @ ROT.T)[..., 2]
    truth = points(c + du, r + dv, depth)
    assert truth[..., 2] == pytest.approx(table_z, abs=1e-9)
    mapped = points(c, r, depth)  # what the world map holds
    assert sight.table_height(mapped) - table_z == pytest.approx(0.0006, abs=0.0002)  # 0.6 mm high
    assert np.abs(mapped[..., 0] - truth[..., 0]).mean() == pytest.approx(
        0.0022, abs=0.0005
    )  # 2 mm left
    fixed = sight.resampled(mapped, k, pose)
    assert fixed == pytest.approx(truth, abs=1e-9)
    assert sight.table_height(fixed) == pytest.approx(table_z, abs=1e-6)
    holes = mapped.copy()
    holes[10, 10] = np.nan
    assert np.isnan(sight.resampled(holes, k, pose)[10, 10]).all()
    assert sight.resampled(mapped, k, pose, sample=(0.0, 0.0)) == pytest.approx(mapped, abs=1e-12)


# -- the table -------------------------------------------------------------------------------------


@pytest.mark.parametrize("table_z", [0.6152, 0.7101, 0.72475, 0.7374, 0.74])
def test_table_height_is_the_dominant_plane_of_a_cluttered_scene(table_z):
    # tall and large things over much of the view, the floor past the table's edge, holes
    shapes = [
        {"center": (-0.25, 0.05), "size": (0.30, 0.25, 0.22)},
        {"center": (0.2, 0.15), "size": (0.25, 0.3, 0.12), "yaw": 20.0},
        {"center": (0.15, -0.12), "radius": 0.06, "height": 0.25},
        {"center": (-0.05, -0.15), "size": (0.2, 0.1, 0.006)},  # a low pad: a second plane, 6 mm up
    ]
    world, owner = _render(shapes, table_z)
    world[::7, ::5] = np.nan
    assert (owner == -1).mean() < 0.5  # the table is less than half of the picture
    assert sight.table_height(world) == pytest.approx(table_z, abs=0.0005)
    assert abs(float(np.nanmedian(world[..., 2])) - table_z) > 0.005  # the median of z is not it


def test_table_height_of_the_stock_resolution_and_of_a_bare_table():
    world, _owner = _render([{"center": (0.0, 0.0), "size": (0.05, 0.05, 0.05)}], 0.7312, 240, 320)
    assert sight.table_height(world) == pytest.approx(0.7312, abs=0.0005)
    bare, _owner = _render([], 0.7399)
    assert sight.table_height(bare) == pytest.approx(0.7399, abs=0.0005)


def test_table_height_refuses_a_map_without_a_table():
    world = np.full((48, 64, 3), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="no table"):
        sight.table_height(world)
    world[..., 2] = 1.2  # a wall
    world[..., :2] = 0.0
    with pytest.raises(ValueError, match="no table"):
        sight.table_height(world)


# -- boxes ---------------------------------------------------------------------------------------


def test_a_turned_block_seen_from_straight_above():
    # an overhead world map, as RoboDojo's own first test of locate
    table_z, rows, cols, f = 0.7222, 240, 320, 300.0
    centre, length, width, height, heading = (0.1, -0.1), 0.10, 0.04, 0.05, 30.0
    r, c = np.mgrid[0:rows, 0:cols]
    top_depth = 1.0 - height
    x, y = (c - cols / 2) / f * top_depth, -(r - rows / 2) / f * top_depth
    h = math.radians(heading)
    along, across = x * math.cos(h) + y * math.sin(h), -x * math.sin(h) + y * math.cos(h)
    mask = (np.abs(along) <= length / 2) & (np.abs(across) <= width / 2)
    depth = np.where(mask, top_depth, 1.0)
    world = np.stack(
        [
            centre[0] + (c - cols / 2) / f * depth,
            centre[1] - (r - rows / 2) / f * depth,
            table_z + 1.0 - depth,
        ],
        axis=-1,
    )
    geo, info = sight.measure(mask, world, table_z)
    assert info["error"] is None and info["note"] is None and info["robot_px_fraction"] == 0.0
    assert info["points"] == int(mask.sum())
    assert geo["center_xyz"][:2] == pytest.approx(centre, abs=0.005)
    assert geo["top_z"] == pytest.approx(table_z + 0.05, abs=0.002)
    assert geo["height_m"] == pytest.approx(0.05, abs=0.002)
    assert geo["center_xyz"][2] == pytest.approx(table_z + 0.025, abs=0.002)
    assert geo["length_m"] == pytest.approx(0.10, abs=0.01)
    assert geo["width_m"] == pytest.approx(0.04, abs=0.01)
    assert geo["long_axis_deg"] == pytest.approx(30, abs=2)
    assert geo["grasp_yaw"] == pytest.approx(-60, abs=2)  # the fingers close across it
    assert set(geo) == {
        "center_xyz",
        "top_z",
        "height_m",
        "length_m",
        "width_m",
        "long_axis_deg",
        "grasp_yaw",
        "points",
    }


@pytest.mark.parametrize(
    ("x", "y", "yaw", "table_z"),
    [
        (0.18, -0.15, 0.0, 0.7374),
        (0.15, -0.12, 0.0, 0.6233),
        (-0.3, 0.0, 0.0, 0.7150),
        (0.0, -0.1, 0.0, 0.7400),
        (0.22, 0.1, 20.0, 0.7260),
        (-0.2, 0.05, -35.0, 0.7374),
    ],
)
def test_the_faces_of_a_cube_the_head_camera_sees_from_the_side(x, y, yaw, table_z):
    # Off the camera's axis two side faces are in view; their pixels fall on two edges of the
    # footprint, and the principal axis of the pixels is the cube's diagonal.  The fingers have
    # to close across two faces.
    geo, _info = _measured([{"center": (x, y), "size": (0.05, 0.05, 0.05), "yaw": yaw}], table_z)
    off_a_face = (geo["grasp_yaw"] - yaw) % 90.0
    assert min(off_a_face, 90.0 - off_a_face) <= 3.0
    assert geo["center_xyz"][:2] == pytest.approx((x, y), abs=0.003)
    assert geo["length_m"] == pytest.approx(0.05, abs=0.003)
    assert geo["width_m"] == pytest.approx(0.05, abs=0.003)
    assert geo["top_z"] == pytest.approx(table_z + 0.05, abs=0.002)
    assert geo["height_m"] == pytest.approx(0.05, abs=0.002)
    assert geo["center_xyz"][2] == pytest.approx(table_z + 0.025, abs=0.002)


def test_a_long_box_the_head_camera_sees_from_the_side():
    geo, _info = _measured([{"center": (0.15, -0.1), "size": (0.10, 0.04, 0.05), "yaw": 30.0}])
    assert geo["long_axis_deg"] == pytest.approx(30, abs=2)
    assert geo["grasp_yaw"] == pytest.approx(-60, abs=2)
    assert geo["length_m"] == pytest.approx(0.10, abs=0.004)
    assert geo["width_m"] == pytest.approx(0.04, abs=0.004)
    assert geo["center_xyz"][:2] == pytest.approx((0.15, -0.1), abs=0.003)
    assert all(
        type(v) in (float, int, list) for v in geo.values()
    )  # plain numbers, JSON as they are


def test_object_geometry_takes_the_table_height_it_is_given():
    # the same points over two tables: only the heights above the table change
    world, owner = _render([{"center": (0.1, 0.0), "size": (0.06, 0.04, 0.05)}], 0.73)
    points = world[owner == 0].astype(np.float64)
    here = sight.object_geometry(points, 0.73)
    lower = sight.object_geometry(points, 0.70)
    assert here["height_m"] == pytest.approx(0.05, abs=0.002)
    assert lower["height_m"] == pytest.approx(0.08, abs=0.002)
    assert lower["top_z"] == here["top_z"]
    assert lower["center_xyz"][2] == pytest.approx(here["center_xyz"][2] - 0.015, abs=1e-4)
    # with the table put above the object nothing rises over it
    assert sight.object_geometry(points, 0.80) is None


# -- round objects -------------------------------------------------------------------------------


def test_the_far_side_of_an_upright_round_object_is_completed():
    # A bottle: the camera sees the near half of the body and shoulder and all of the narrow
    # top, so the visible points end at the neck.  Each slice of the body is an arc, which is
    # the circle.
    table_z, centre = 0.7301, (0.15, 0.0)
    bottle = [
        {"center": centre, "radius": 0.035, "height": 0.10},
        {"center": centre, "radius": 0.035, "top_radius": 0.010, "height": 0.03, "base": 0.10},
        {"center": centre, "radius": 0.010, "height": 0.07, "base": 0.13},
    ]
    geo, _info = _measured(bottle, table_z)
    assert geo["center_xyz"][:2] == pytest.approx(centre, abs=0.003)
    assert geo["length_m"] == pytest.approx(0.07, abs=0.004)
    assert geo["width_m"] == pytest.approx(0.07, abs=0.004)
    assert geo["top_z"] == pytest.approx(table_z + 0.20, abs=0.003)
    # the visible points by themselves stop at the neck: 6 mm towards the camera, over 1 cm short
    world, owner = _render(bottle, table_z)
    seen = world[owner >= 0].astype(np.float64)
    _heading, _length, width, mid = sight._footprint(seen[:, :2])
    assert np.linalg.norm(mid - centre) > 0.005 and width < 0.06


def test_a_plain_can_seen_from_one_side():
    table_z, centre = 0.7388, (-0.2, 0.1)
    geo, _info = _measured([{"center": centre, "radius": 0.033, "height": 0.12}], table_z)
    assert geo["center_xyz"][:2] == pytest.approx(centre, abs=0.003)
    assert geo["length_m"] == pytest.approx(0.066, abs=0.004)
    assert geo["width_m"] == pytest.approx(0.066, abs=0.004)
    assert geo["height_m"] == pytest.approx(0.12, abs=0.003)


def _arcs(centres, table_z, radius=0.04, per_slice=40):
    """Surface points of the near half (towards -y) of one circle per 1 cm of height."""

    turn = np.linspace(math.radians(190), math.radians(350), per_slice)
    return np.vstack(
        [
            np.c_[
                cx + radius * np.cos(turn),
                cy + radius * np.sin(turn),
                np.full(per_slice, table_z + 0.009 + 0.01 * i),
            ]
            for i, (cx, cy) in enumerate(centres)
        ]
    )


def test_circles_that_do_not_share_an_axis_complete_nothing():
    table_z = 0.7193
    upright = _arcs([(0.3, 0.0)] * 6, table_z)
    assert len(sight._far_side(upright, table_z)) == 6 * 90
    # one slice off the axis is a misfit: it is dropped, the others still count
    one_off = _arcs([(0.3, 0.0)] * 5 + [(0.33, 0.0)], table_z)
    assert len(sight._far_side(one_off, table_z)) == 5 * 90
    # a body that is round, but not about one upright axis
    lying = _arcs(
        [(0.30, 0.0), (0.30, 0.0), (0.315, 0.0), (0.33, 0.0), (0.345, 0.0), (0.36, 0.0)], table_z
    )
    assert len(sight._far_side(lying, table_z)) == 0
    geo = sight.object_geometry(lying, table_z)
    assert geo["width_m"] == pytest.approx(0.033, abs=0.004)  # the near arcs, nothing behind them


def test_two_ends_far_apart_are_not_an_arc():
    # A hammer lying on the table: low down only the two ends of its handle are seen, 14 cm apart.
    # They fit a circle 14 cm across, and the largest gap between their angles leaves 160 degrees:
    # RoboDojo's test takes that for a round object and adds the circle to the footprint.
    table_z = 0.7249
    ends = [
        [dx, y, table_z + dz]
        for y in (-0.07, 0.07)
        for dx in np.linspace(-0.01, 0.01, 6)
        for dz in (0.006, 0.009)
    ]
    top = [
        [dx, y, table_z + 0.025]
        for dx in np.linspace(-0.01, 0.01, 6)
        for y in np.linspace(-0.07, 0.07, 60)
    ]
    points = np.array(ends + top)
    geo = sight.object_geometry(points, table_z)
    assert len(sight._far_side(points, table_z)) == 0
    assert geo["width_m"] == pytest.approx(0.02, abs=0.004) and geo["length_m"] == pytest.approx(
        0.14, abs=0.005
    )
    try:
        sight.ROUND_MIN_FILL = 0.0  # RoboDojo's test
        assert len(sight._far_side(points, table_z)) == 90
        assert sight.object_geometry(points, table_z)["width_m"] > 0.1
    finally:
        sight.ROUND_MIN_FILL = 0.5


def test_nothing_is_added_behind_a_flat_sided_object():
    # a plate standing across the view, and a box with a corner towards the camera: neither
    # slice is an arc, and the top covers the footprint
    plate, _info = _measured([{"center": (0.0, 0.05), "size": (0.20, 0.02, 0.15)}])
    assert plate["width_m"] == pytest.approx(0.02, abs=0.004)
    assert plate["center_xyz"][:2] == pytest.approx((0.0, 0.05), abs=0.003)
    box, _info = _measured([{"center": (0.15, 0.0), "size": (0.06, 0.06, 0.12), "yaw": 45.0}])
    assert box["length_m"] == pytest.approx(0.06, abs=0.004)
    assert box["width_m"] == pytest.approx(0.06, abs=0.004)
    assert box["center_xyz"][:2] == pytest.approx((0.15, 0.0), abs=0.003)


# -- the top -------------------------------------------------------------------------------------


def test_a_small_top_is_the_top():
    # A call bell: a low dome with a button on it.  The button is a few dozen pixels, well under
    # the 3 % that RoboDojo's 97th percentile of the heights leaves out.
    table_z, centre = 0.7145, (-0.1, -0.05)
    bell = [
        {"center": centre, "radius": 0.045, "height": 0.02},
        {"center": centre, "radius": 0.045, "top_radius": 0.012, "height": 0.03, "base": 0.02},
        {"center": centre, "radius": 0.004, "height": 0.017, "base": 0.05},
    ]
    world, owner = _render(bell, table_z)
    mask = owner >= 0
    assert (owner == 2).sum() < 0.03 * mask.sum()
    geo, _info = sight.measure(mask, world, table_z)
    assert geo["top_z"] == pytest.approx(table_z + 0.067, abs=0.002)
    assert geo["height_m"] == pytest.approx(0.067, abs=0.002)
    assert geo["center_xyz"][:2] == pytest.approx(centre, abs=0.003)
    try:
        sight.TOP_OVER_FOOTPRINT = False  # RoboDojo's rule: the button is left out
        low, _info = sight.measure(mask, world, table_z)
    finally:
        sight.TOP_OVER_FOOTPRINT = True
    assert low["top_z"] < table_z + 0.055
    assert low["center_xyz"][:2] == geo["center_xyz"][:2] and low["length_m"] == geo["length_m"]


def test_a_taller_thing_behind_the_object_is_not_its_top():
    # A mask that took two pixels of the tall box standing behind the cube, high up on it:
    # those points lie beside the cube's footprint, not over it.  (Pixels right at the cube's
    # outline show the thing behind lower than the cube's top: the camera looks down.)
    table_z = 0.7374
    cube = {"center": (0.0, 0.0), "size": (0.05, 0.05, 0.05)}
    tall = {"center": (0.0, 0.07), "size": (0.10, 0.04, 0.25)}
    world, owner = _render([cube, tall], table_z)
    high = np.argwhere(
        (owner == 1) & (world[..., 2] > table_z + 0.15) & (np.abs(world[..., 0]) < 0.02)
    )
    mask = owner == 0
    for row, col in high[:2]:
        mask[row, col] = True
    assert world[mask][:, 2].max() > table_z + 0.15
    geo, _info = sight.measure(mask, world, table_z)
    assert geo["top_z"] == pytest.approx(table_z + 0.05, abs=0.002)
    assert geo["center_xyz"][:2] == pytest.approx((0.0, 0.0), abs=0.003)


# -- footprints ----------------------------------------------------------------------------------


def test_a_t_lies_along_its_bar_not_along_its_smallest_rectangle():
    yaw, at = 30.0, np.array([0.1, -0.15])
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    turn = np.array([[c, -s], [s, c]])
    bar = {"center": tuple(at + turn @ (0.0, 0.018)), "size": (0.08, 0.02, 0.015), "yaw": yaw}
    stem = {"center": tuple(at + turn @ (0.0, -0.010)), "size": (0.02, 0.036, 0.015), "yaw": yaw}
    geo, _info = _measured([bar, stem])
    assert geo["long_axis_deg"] == pytest.approx(yaw, abs=3)
    assert geo["center_xyz"][:2] == pytest.approx(tuple(at), abs=0.003)
    assert geo["length_m"] == pytest.approx(0.08, abs=0.004)
    assert geo["width_m"] == pytest.approx(0.056, abs=0.004)


def test_what_the_object_stands_on_is_left_out():
    # the mask of a cube on a low pad takes a strip of the pad behind it along
    table_z, centre = 0.7374, (-0.115, -0.2)
    pad = {"center": centre, "size": (0.08, 0.08, 0.0055)}
    cube = {"center": centre, "size": (0.035, 0.035, 0.035), "base": 0.0055}
    world, owner = _render([pad, cube], table_z)
    mask = owner == 1
    on_pad = (owner == 0) & (np.abs(world[..., 0] - centre[0]) < 0.02)
    on_pad &= (world[..., 1] > centre[1] + 0.0175) & (world[..., 1] < centre[1] + 0.032)
    assert on_pad.sum() > 20
    geo, _info = sight.measure(mask | on_pad, world, table_z)
    assert geo["center_xyz"][:2] == pytest.approx(centre, abs=0.003)
    assert geo["length_m"] == pytest.approx(0.035, abs=0.004)
    assert geo["top_z"] == pytest.approx(table_z + 0.0405, abs=0.002)
    # a low thing has no foot to leave out: all of it is measured
    low, _info = _measured([{"center": (0.1, -0.1), "size": (0.10, 0.04, 0.01), "yaw": 20.0}])
    assert low["length_m"] == pytest.approx(0.10, abs=0.004)
    assert low["width_m"] == pytest.approx(0.04, abs=0.004)


def test_a_footprint_of_a_few_points_in_a_row_is_still_a_rectangle():
    table_z = 0.7005
    row = np.array([[0.1 + 0.004 * i, -0.1, table_z + 0.02] for i in range(12)])
    geo = sight.object_geometry(row, table_z)
    assert geo["long_axis_deg"] == pytest.approx(0, abs=1)
    assert geo["length_m"] == pytest.approx(0.046, abs=0.004) and geo["width_m"] <= 0.004
    assert sight.object_geometry(row[:11], table_z) is None  # fewer than twelve points


def test_stray_points_of_other_things_at_the_masks_edge_are_dropped():
    table_z = 0.7374
    cube = {"center": (0.0, 0.0), "size": (0.05, 0.05, 0.05)}
    other = {"center": (0.25, 0.1), "size": (0.05, 0.05, 0.12)}
    world, owner = _render([cube, other], table_z)
    mask = owner == 0
    rows, cols = np.nonzero(owner == 1)
    mask[rows[:40], cols[:40]] = True  # a sliver of the other thing, 27 cm away
    geo, _info = sight.measure(mask, world, table_z)
    assert geo["center_xyz"][:2] == pytest.approx((0.0, 0.0), abs=0.003)
    assert geo["top_z"] == pytest.approx(table_z + 0.05, abs=0.002)


# -- flat things ---------------------------------------------------------------------------------


@pytest.mark.parametrize("thick", [0.0005, 0.001, 0.003])
def test_a_flat_card_gets_a_centre_and_a_footprint_from_its_mask(thick):
    table_z, centre = 0.7289, (0.12, -0.08)
    card = {"center": centre, "size": (0.09, 0.06, thick), "yaw": -25.0}
    world, owner = _render([card], table_z)
    mask = owner == 0
    assert (
        sight.object_geometry(world[mask].astype(np.float64), table_z) is None
    )  # RoboDojo's answer
    geo, info = sight.measure(mask, world, table_z)
    assert info["error"] is None and info["flat"] and info["note"] == sight.FLAT_NOTE
    assert info["above_share"] == 0.0 and "note" not in geo  # the keys of any other measurement
    assert geo["center_xyz"][:2] == pytest.approx(centre, abs=0.003)
    assert geo["length_m"] == pytest.approx(0.09, abs=0.004)
    assert geo["width_m"] == pytest.approx(0.06, abs=0.004)
    assert geo["long_axis_deg"] == pytest.approx(-25, abs=3)
    assert geo["height_m"] == pytest.approx(thick, abs=0.0005)
    assert geo["top_z"] == pytest.approx(table_z + thick, abs=0.0005)
    assert geo["center_xyz"][2] == pytest.approx(table_z + thick / 2, abs=0.0005)


def test_a_pad_under_something_is_still_flat_and_the_thing_on_it_still_stands():
    table_z, at = 0.7374, (-0.1, 0.0)
    pad = {"center": at, "size": (0.12, 0.10, 0.002)}
    cup = {"center": (at[0] + 0.02, at[1] + 0.01), "radius": 0.03, "height": 0.08, "base": 0.002}
    world, owner = _render([pad, cup], table_z)
    # the pad's mask with a rim of the cup's pixels in it (a mask is never exact)
    pad_mask = (owner == 0) | (sight.rim(owner == 0, 1) & (owner == 1))
    stray = int((pad_mask & (owner == 1)).sum())
    assert stray >= sight.MIN_POINTS  # RoboDojo's rule alone would measure these as the object
    geo, info = sight.measure(pad_mask, world, table_z)
    assert info["flat"] and info["note"] == sight.FLAT_NOTE
    assert 0 < info["above_share"] < sight.FLAT_MAX_ABOVE_SHARE
    assert geo["center_xyz"][:2] == pytest.approx(at, abs=0.004)
    # what the cup leaves in view of the pad is a U: its sides are still the pad's
    assert geo["length_m"] == pytest.approx(0.12, abs=0.005)
    assert geo["width_m"] == pytest.approx(0.10, abs=0.005)
    assert min(abs(geo["long_axis_deg"]), 90 - abs(geo["long_axis_deg"])) <= 3
    assert geo["height_m"] == pytest.approx(0.002, abs=0.0005)
    # the cup with a rim of the pad and the table around it is a standing object
    cup_mask = (owner == 1) | sight.rim(owner == 1, 2)
    geo, info = sight.measure(cup_mask, world, table_z)
    assert not info["flat"] and info["note"] is None and info["above_share"] > 0.5
    assert geo["center_xyz"][:2] == pytest.approx(cup["center"], abs=0.004)
    assert geo["height_m"] == pytest.approx(0.082, abs=0.003)


def test_a_mask_of_bare_table_or_of_the_floor_measures_nothing_tall():
    table_z = 0.7374
    world, owner = _render([], table_z)
    patch = np.zeros(owner.shape, dtype=bool)
    patch[200:230, 300:340] = True  # a patch of table: flat, by definition
    geo, info = sight.measure(patch, world, table_z)
    assert info["flat"] and geo["height_m"] == pytest.approx(0.0, abs=0.0005)
    floor = owner == -2
    assert floor.sum() > 200
    geo, info = sight.measure(floor, world, table_z)
    assert geo is None and "too few points above the table" in info["error"]


def test_a_bin_beside_the_table_is_measured_as_what_it_is():
    # RoboTwin's dustbin: it stands on the floor past the table's left edge, its rim 2 mm under
    # the table top.  The camera sees its rim and, through the opening, its far inner wall.
    table_z = 0.7334
    rim_z = table_z - 0.002
    turn = np.linspace(0, 2 * math.pi, 400, endpoint=False)
    centre = np.array([-0.45, 0.0])
    ring = centre + np.c_[0.15 * np.cos(turn), 0.25 * np.sin(turn)]
    rim = np.c_[ring, np.full(len(ring), rim_z)]
    far = ring[np.sin(turn) > 0.3]  # the inner wall on the far side, from the rim down
    wall = np.vstack([np.c_[far, np.full(len(far), z)] for z in np.arange(0.25, rim_z, 0.004)])
    points = np.vstack([rim, wall])
    assert len(wall) > 20 * len(rim)  # nearly all of what is seen is that wall
    side = int(math.ceil(math.sqrt(len(points))))
    inner = np.full((side * side, 3), np.nan)
    inner[: len(points)] = points
    world = np.full((side + 2, side + 2, 3), np.nan)  # a border of pixels without depth around it
    world[1:-1, 1:-1] = inner.reshape(side, side, 3)
    mask = np.isfinite(world[..., 2])
    seen = world[mask]
    geo, info = sight.measure(mask, world, table_z)
    assert info["below_table"] and not info["flat"] and info["note"] == sight.BELOW_NOTE
    assert geo["center_xyz"][:2] == pytest.approx(tuple(centre), abs=0.01)
    assert geo["length_m"] == pytest.approx(0.50, abs=0.02) and geo["width_m"] == pytest.approx(
        0.30, abs=0.02
    )
    assert geo["top_z"] == pytest.approx(rim_z, abs=0.001) == geo["center_xyz"][2]
    assert geo["height_m"] == pytest.approx(-0.002, abs=0.001)
    assert sight.object_geometry(seen, table_z) is None  # nothing of it rises over the table


# -- masks that are empty, on the robot, without depth -------------------------------------------


def test_an_empty_mask_and_mismatched_shapes():
    world, owner = _render([], 0.73, 48, 64)
    geo, info = sight.measure(np.zeros(owner.shape, dtype=bool), world, 0.73)
    assert geo is None and info["error"] == "empty mask"
    assert info["points"] == 0 and info["robot_px_fraction"] == 0.0
    assert sight.mask_summary(np.zeros(owner.shape, dtype=bool)) == {
        "centroid_rc": None,
        "area_px": 0,
    }
    with pytest.raises(ValueError, match="does not match"):
        sight.measure(np.zeros((10, 10), dtype=bool), world, 0.73)
    with pytest.raises(ValueError, match="H x W x 3"):
        sight.measure(np.zeros(owner.shape, dtype=bool), world[..., :2], 0.73)
    with pytest.raises(ValueError, match="drop"):
        sight.measure(owner == -1, world, 0.73, drop=np.zeros((10, 10), dtype=bool))


def test_holes_in_the_world_map_are_skipped():
    table_z, centre = 0.7374, (0.1, 0.05)
    world, owner = _render([{"center": centre, "size": (0.06, 0.04, 0.05)}], table_z)
    mask = owner == 0
    holes = world.copy()
    holes[::3, ::2] = np.nan  # a third of the rows, every other column
    geo, info = sight.measure(mask, holes, table_z)
    assert geo["center_xyz"][:2] == pytest.approx(centre, abs=0.003)
    assert 0 < info["points"] < int(mask.sum())
    holes[mask] = np.nan
    geo, info = sight.measure(mask, holes, table_z)
    assert geo is None and info["error"] == "no depth under the mask" and info["points"] == 0


def test_pixels_of_the_robot_are_left_out_and_a_mask_on_the_robot_is_named():
    table_z, centre = 0.7374, (0.0, 0.0)
    cube = {"center": centre, "size": (0.05, 0.05, 0.05)}
    arm = {"center": (0.2, -0.2), "size": (0.06, 0.25, 0.20)}  # stands in for an arm
    world, owner = _render([cube, arm], table_z)
    robot = owner == 1
    # a mask of the cube that also took a piece of the arm
    rows, cols = np.nonzero(robot)
    mask = owner == 0
    mask[rows[:300], cols[:300]] = True
    geo, info = sight.measure(mask, world, table_z, drop=robot)
    assert info["robot_px_fraction"] == pytest.approx(300 / mask.sum(), abs=0.002)
    assert info["points"] == int((owner == 0).sum())
    assert geo["center_xyz"][:2] == pytest.approx(centre, abs=0.003)
    # a mask of the arm itself
    geo, info = sight.measure(robot, world, table_z, drop=robot)
    assert geo is None and info["robot_px_fraction"] == 1.0
    assert info["error"] == "the mask lies on the robot's own arm or gripper"
    # without the robot's pixels it would have been measured as an object
    geo, info = sight.measure(robot, world, table_z)
    assert geo is not None and info["robot_px_fraction"] == 0.0


def test_a_mask_at_the_edge_of_the_image_says_so():
    table_z = 0.7374
    world, owner = _render([{"center": (0.0, 0.30), "size": (0.08, 0.08, 0.30)}], table_z)
    mask = owner == 0
    assert mask[0].any()  # the tall box at the far edge leaves the picture at the top
    geo, info = sight.measure(mask, world, table_z)
    assert geo is not None and info["at_image_edge"] and info["image_edges"] == ["top"]
    assert (
        info["note"]
        == "the mask touches the top edge of the image: part of the object is out of view"
    )
    assert geo["height_m"] < 0.25  # its top is out of view: the height comes out short
    inside, info = _measured([{"center": (0.0, 0.0), "size": (0.08, 0.08, 0.05)}], table_z)
    assert info["at_image_edge"] is False and info["image_edges"] == [] and info["note"] is None
    corner = np.zeros(mask.shape, dtype=bool)
    corner[-40:, :30] = True
    assert sight.image_edges(corner) == ["bottom", "left"] and sight.touches_edge(corner)
    assert sight.edge_note(["bottom", "left"]).startswith(
        "the mask touches the bottom and left edge"
    )


def test_something_in_front_of_an_object_shows_in_its_outline():
    table_z = 0.7374
    behind = {"center": (0.0, 0.10), "size": (0.10, 0.06, 0.06)}
    front = {"center": (0.05, 0.0), "size": (0.06, 0.06, 0.20)}  # hides its right end
    world, owner = _render([behind, front], table_z)
    assert sight.hidden_share(owner == 0, world, EYE) > sight.HIDDEN_RIM_SHARE
    assert sight.hidden_share(owner == 1, world, EYE) == 0.0  # the one in front is in full view
    # a mask that runs two pixels over the thing in front still shows it
    sloppy = (owner == 0) | (sight.rim(owner == 0, 2) & (owner == 1))
    assert sight.hidden_share(sloppy, world, EYE) > sight.HIDDEN_RIM_SHARE
    geo, info = sight.measure(owner == 0, world, table_z, eye=EYE)
    assert info["hidden_share"] > sight.HIDDEN_RIM_SHARE and info["note"] == sight.HIDDEN_NOTE
    # what is hidden is not measured: shorter, and off-centre towards the end in view
    assert geo["length_m"] < 0.09 and geo["center_xyz"][0] < -0.005
    geo, info = sight.measure(
        owner == 0, world, table_z
    )  # without the camera's position: no word on it
    assert info["hidden_share"] is None and info["note"] is None
    alone, owner = _render([behind], table_z)
    assert sight.hidden_share(owner == 0, alone, EYE) == 0.0
    assert sight.hidden_share(np.zeros(owner.shape, dtype=bool), alone, EYE) == 0.0
    geo, info = sight.measure(owner == 0, alone, table_z, eye=EYE)
    assert info["hidden_share"] == 0.0 and info["note"] is None


def test_the_robot_in_front_of_an_object_is_something_in_front_of_it():
    table_z = 0.7374
    cube = {"center": (0.0, 0.05), "size": (0.08, 0.05, 0.05)}
    arm = {
        "center": (0.03, -0.05),
        "size": (0.05, 0.05, 0.25),
    }  # stands in for an arm, across its right half
    world, owner = _render([cube, arm], table_z)
    robot = owner == 1
    geo, info = sight.measure(owner == 0, world, table_z, drop=robot)  # no camera position needed
    assert info["robot_px_fraction"] == 0.0 and info["hidden_share"] > sight.HIDDEN_RIM_SHARE
    assert info["note"] == sight.ROBOT_NOTE
    geo, info = sight.measure(owner == 0, world, table_z, drop=robot, eye=EYE)
    assert info["hidden_share"] > sight.HIDDEN_RIM_SHARE and info["note"] == sight.HIDDEN_NOTE
    # the arm away from it: nothing to say
    world, owner = _render([cube, {"center": (0.2, -0.15), "size": (0.05, 0.05, 0.25)}], table_z)
    for kwargs in ({"drop": owner == 1}, {"drop": owner == 1, "eye": EYE}):
        geo, info = sight.measure(owner == 0, world, table_z, **kwargs)
        assert info["hidden_share"] == 0.0 and info["note"] is None
    # the arm behind it is at its outline, but covers nothing: only the camera's position can tell
    behind = {"center": (0.0, 0.14), "size": (0.20, 0.05, 0.25)}
    world, owner = _render([cube, behind], table_z)
    geo, info = sight.measure(owner == 0, world, table_z, drop=owner == 1, eye=EYE)
    assert info["hidden_share"] == 0.0 and info["note"] is None
    geo, info = sight.measure(owner == 0, world, table_z, drop=owner == 1)
    assert info["hidden_share"] > sight.HIDDEN_RIM_SHARE and info["note"] == sight.ROBOT_NOTE


def test_a_flat_mask_over_much_of_the_picture_is_the_table():
    table_z = 0.7374
    world, owner = _render([{"center": (0.0, 0.0), "size": (0.05, 0.05, 0.05)}], table_z)
    geo, info = sight.measure(owner == -1, world, table_z)
    assert geo is None and info["error"] == "the mask covers the table, not a thing on it"


# -- single pixels -------------------------------------------------------------------------------


def test_mask_summary_is_the_floored_mean_pixel_and_the_area():
    mask = np.zeros((20, 30), dtype=bool)
    mask[3:6, 10:14] = True  # rows 3..5, cols 10..13: means 4.0 and 11.5
    assert sight.mask_summary(mask) == {"centroid_rc": [4, 11], "area_px": 12}
    assert sight.mask_summary(mask.astype(np.uint8) * 255) == {
        "centroid_rc": [4, 11],
        "area_px": 12,
    }


def test_a_pixel_gives_the_point_it_shows_and_what_it_lies_on():
    table_z, centre = 0.7263, (0.05, 0.0)
    world, owner = _render([{"center": centre, "size": (0.06, 0.06, 0.05)}], table_z)
    rows, cols = np.nonzero(owner == 0)
    row, col = int(rows.mean()), int(cols.mean())
    on_box = sight.seen_point(world, row, col, table_z)
    assert on_box["surface"] == "object" and set(on_box) == {"xyz", "surface"}
    assert on_box["xyz"] == pytest.approx(world[row, col].tolist(), abs=0.002)
    assert table_z + 0.004 < on_box["xyz"][2] <= table_z + 0.0505
    rows, cols = np.nonzero(owner == -1)
    on_table = sight.seen_point(world, int(rows[5000]), int(cols[5000]), table_z)
    assert on_table["surface"] == "table" and on_table["xyz"][2] == pytest.approx(
        table_z, abs=0.0005
    )
    # the top-left corner of the box: the pixel's own surface, not a blend with the table behind
    top = int(np.nonzero(owner == 0)[0].min())
    left = int(np.nonzero(owner[top] == 0)[0].min())
    corner = sight.seen_point(world, top, left, table_z, window=2)
    assert corner["surface"] == "object" and corner["xyz"][2] == pytest.approx(
        table_z + 0.05, abs=0.002
    )
    beside = sight.seen_point(world, top - 1, left, table_z, window=2)
    assert beside["surface"] == "table"


def test_pixels_out_of_range_without_depth_or_past_the_table():
    table_z = 0.7374
    world, owner = _render([], table_z)
    h, w = owner.shape
    assert sight.seen_point(world, h, 0, table_z) == {
        "error": f"pixel out of range: row 0..{h - 1}, col 0..{w - 1}"
    }
    assert "pixel out of range" in sight.seen_point(world, 0, -1, table_z)["error"]
    holes = world.copy()
    holes[100:110, 100:110] = np.nan
    assert sight.seen_point(holes, 105, 105, table_z) == {"error": "invalid depth at pixel: nan"}
    # a hole of one pixel is filled from its neighbours
    holes = world.copy()
    holes[200, 300] = np.nan
    filled = sight.seen_point(holes, 200, 300, table_z)
    assert filled["surface"] == "table" and filled["xyz"] == pytest.approx(
        world[200, 300].tolist(), abs=0.002
    )
    assert "invalid depth" in sight.seen_point(holes, 200, 300, table_z, window=0)["error"]
    rows, cols = np.nonzero(owner == -2)
    past = sight.seen_point(world, int(rows[0]), int(cols[0]), table_z)
    assert past["error"] == "the pixel looks past the table" and past["xyz"][2] == pytest.approx(
        0.0, abs=0.001
    )
