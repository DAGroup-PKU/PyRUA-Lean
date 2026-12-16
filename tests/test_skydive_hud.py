"""Every pixel, including the previous footer and camera seams, belongs to a live view."""

import numpy as np
import pytest
from PIL import Image

from pyrualean.skydive.hud_canvas import HudCanvas, i420


@pytest.mark.parametrize("cameras", [(), ("eye", "eye"), ("eye", "cam_right_wrist", "eye")])
def test_empty_or_ambiguous_camera_sets_are_rejected(cameras):
    with pytest.raises(ValueError):
        HudCanvas(cameras)


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 8, 17])
def test_only_camera_pixels_and_no_gaps(count):
    images = {
        f"cam-{i}": Image.new("RGB", (65, 37) if i % 2 else (37, 65), (i, 42, 83)) for i in range(count)
    }
    hud = HudCanvas(images)
    frame = hud.render(images)
    assert frame.mode == "RGB" and frame.size == (1280, 720)
    pixels = np.asarray(frame)
    coverage = np.zeros((720, 1280), dtype=np.uint8)
    for name, source in images.items():
        region = hud.regions[name]
        x, y, w, h = region.x, region.y, region.width, region.height
        coverage[y : y + h, x : x + w] += 1
        assert np.all(pixels[y : y + h, x : x + w] == source.getpixel((0, 0)))
        for row, col in ((0, 0), (13, 29), (source.height - 1, source.width - 1)):
            assert hud.camera_pixel(*region.screen(row, col)) == (name, row, col)
    assert np.all(coverage == 1)
    for point in [(-0.1, 0), (0, -1), (1280, 10), (0, 720)]:
        with pytest.raises(ValueError):
            hud.camera_pixel(*point)


def test_three_square_views_cover_the_bottom_and_both_seams():
    images = {
        k: Image.new("RGB", (256, 256), color)
        for k, color in (("cam_head", "red"), ("cam_left_wrist", "green"), ("cam_right_wrist", "blue"))
    }
    hud = HudCanvas(images)
    hud.render(images)
    assert hud.camera_pixel(719.99, 719.99) == ("cam_head", 255, 255)
    assert hud.camera_pixel(720, 0) == ("cam_left_wrist", 0, 0)
    assert hud.camera_pixel(1279, 359) == ("cam_left_wrist", 255, 255)
    assert hud.camera_pixel(720, 360) == ("cam_right_wrist", 0, 0)
    assert hud.camera_pixel(1279, 719) == ("cam_right_wrist", 255, 255)
    assert hud.camera_pixel(360, 690) == ("cam_head", 245, 128)


@pytest.mark.parametrize("side", [256, 1024])
def test_libero_views_have_full_height_and_match_i420(side):
    images = {
        "cam_head": np.full((side, side, 3), (255, 0, 0), dtype=np.uint8),
        "cam_right_wrist": Image.new("RGB", (side, side), "blue"),
    }
    hud = HudCanvas(images)
    planes = i420(hud.render(images))
    assert hud.camera_pixel(639, 719) == ("cam_head", side - 1, side - 1)
    assert hud.camera_pixel(640, 0) == ("cam_right_wrist", 0, 0)
    assert [planes[719 * 1280 + x] for x in (639, 640)] == pytest.approx([81, 41], abs=1)
