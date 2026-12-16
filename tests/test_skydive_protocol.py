"""Boundary cases for headless operation; no device enumeration or simulator services."""

import json

import pytest
from PIL import Image

from pyrualean.skydive.hud_canvas import HudCanvas, i420
from pyrualean.skydive.runtime import parse_call, parse_calls
from pyrualean.skydive.sim_pipe import SimPipe


def test_rectangular_and_square_cameras_use_their_actual_rendered_pixels():
    views = {
        "agent": Image.new("RGB", (256, 256), "red"),
        "nav": Image.new("RGB", (256, 256), "lime"),
        "wrist": Image.new("RGB", (320, 240), "blue"),
    }
    hud = HudCanvas(views)
    frame = hud.render(views)
    for name, region in hud.regions.items():
        for r, c in ((0, 0), (170, 43), (region.rows - 1, region.cols - 1)):
            xy = region.screen(r, c)
            assert frame.getpixel(xy) == views[name].getpixel((c, r))
            assert hud.camera_pixel(*xy) == (name, r, c)
    for x, y in ((0, 720), (1280, 0), (-1, 10)):
        with pytest.raises(ValueError):
            hud.camera_pixel(x, y)


def test_i420_plane_order_and_limited_range():
    yuv = i420(Image.new("RGB", (1280, 720), "red"))
    n = 1280 * 720
    assert len(yuv) == n * 3 // 2
    assert [yuv[0], yuv[n], yuv[n + n // 4]] == pytest.approx([81, 90, 240], abs=1)


def test_parse_call_is_one_literal_call_not_a_policy():
    tools = {"move_to": lambda xyz, *, gripper=0: None}
    method, params = parse_call("robo.move_to((1, -2, 3), gripper=-1)", tools)
    assert (method, params) == ("move_to", {"xyz": [1, -2, 3], "gripper": -1})
    for source in ("move_to(f())", "robo._move()", "move_to([1e999])", "move_to(1); move_to(2)"):
        with pytest.raises((ValueError, SyntaxError)):
            parse_call(source, tools)


def test_short_chains_bind_literal_arguments_without_splitting_strings():
    tools = {"pick": lambda label, *, force=False: None, "move": lambda xyz: None}
    assert parse_calls(
        "`pick('门;把手', force=True); robo.move((+1, -2.5, 0));\npick(None); move([1,2,3])`",
        tools,
        max_calls=4,
    ) == [
        ("pick", {"label": "门;把手", "force": True}),
        ("move", {"xyz": [1, -2.5, 0]}),
        ("pick", {"label": None}),
        ("move", {"xyz": [1, 2, 3]}),
    ]
    with pytest.raises(ValueError):
        parse_calls("pick(1); pick(2)", tools, max_calls=1)


@pytest.mark.parametrize(
    "source",
    [
        "",
        "f(1);",
        "f(1);;f(2)",
        "f(1)\nf(2)",
        "f(1);" * 4 + "f(1)",
        "f(1); x=f(2)",
        "f(1); f(x)",
        "f(1+2)",
        "f(-True)",
        "f([g()])",
        "f(1e999)",
        "f(f'{1}')",
        "f([1][0])",
        "f(robo.x)",
        "other.f(1)",
        "f(*(1,))",
        "f(**{'x': 1})",
        "f(x=1,x=2)",
        "f(1); robo.hidden()",
        "f(1); f()",
        "f('" + "a" * 4092 + "')",
    ],
)
def test_short_chains_reject_nonliteral_or_unbound_calls(source):
    with pytest.raises((SyntaxError, ValueError, TypeError)):
        parse_calls(source, {"f": lambda x: None})


def test_event_cap_is_measured_in_utf8_bytes():
    pipe = SimPipe("unused", loopback=True)
    body = {"type": "input.text.append", "text": "测" * 2500}
    assert len(json.dumps(body, ensure_ascii=False)) < 7500
    with pytest.raises(ValueError, match="7500"):
        pipe.event(body)
