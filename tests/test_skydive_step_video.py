"""Simulator step recordings use the same upright three-view HUD as live observations."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from pyrualean.skydive.hud_canvas import HudCanvas, i420
from pyrualean.skydive.step_video import StepVideo

needs_video = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires ffmpeg and ffprobe"
)


def _hud():
    return HudCanvas(("cam_head", "cam_left_wrist", "cam_right_wrist"))


def _views(red):
    # Deliberately reverse insertion order and distinguish top from bottom.
    images = {
        "cam_right_wrist": np.full((256, 256, 3), (20, 20, 220), np.uint8),
        "cam_left_wrist": np.full((256, 256, 3), (20, 220, 20), np.uint8),
        "cam_head": np.full((256, 256, 3), (red, 20, 20), np.uint8),
    }
    images["cam_head"][128:] = (240, 230, 10)
    return images


def _stream(path):
    data = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(data)["streams"][0]


def test_invalid_steps_never_start_an_empty_recording(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    with StepVideo(tmp_path, _hud()) as video:
        views = _views(80)
        with pytest.raises(ValueError):
            video.write({"cam_right_wrist": views["cam_right_wrist"]})
        with pytest.raises(ValueError):
            video.write({**views, "extra": views["cam_right_wrist"]})
        for bad in (views["cam_right_wrist"][0:0], views["cam_right_wrist"].astype(np.float32)):
            with pytest.raises(ValueError):
                video.write({**views, "cam_right_wrist": bad})
    assert len(video.times) == 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["skydive_steps.mp4", "live_hud.i420"])
def test_stale_output_is_not_reused(tmp_path, name):
    stale = tmp_path / name
    stale.write_bytes(b"previous episode")
    with pytest.raises(FileExistsError), StepVideo(tmp_path, _hud()):
        pytest.fail("accepted a stale recording")
    assert stale.read_bytes() == b"previous episode"


@needs_video
def test_atomic_hud_and_one_playback_frame_per_step(tmp_path):
    live = tmp_path / "live_hud.i420"
    movie = tmp_path / "skydive_steps.mp4"
    hud = _hud()
    levels = [45, 215, 215, 100]  # Equal consecutive steps must not be deduplicated.
    with StepVideo(tmp_path, _hud()) as video:
        first = _views(levels[0])
        video.write(first)
        expected = i420(hud.render(first))
        assert live.read_bytes() == expected
        with live.open("rb") as reader:
            for level in levels[1:]:
                images = _views(level)
                video.write(images)
                assert live.read_bytes() == i420(hud.render(images))
            # A reader opened before replacement still sees the first frame, not a torn write.
            assert reader.read() == expected
    assert len(video.times) == len(levels)
    assert set(tmp_path.iterdir()) == {movie, live}
    stream = _stream(movie)
    assert stream["codec_name"] == "h264"
    assert (stream["width"], stream["height"]) == (1280, 720)
    assert stream["avg_frame_rate"] == "20/1"
    assert int(stream["nb_frames"]) == len(levels)
    pixels = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-filter_threads",
            "1",
            "-threads",
            "1",
            "-i",
            str(movie),
            "-vf",
            "crop=2:2:180:100",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-threads",
            "1",
            "pipe:1",
        ]
    )
    decoded = np.frombuffer(pixels, np.uint8).reshape(-1, 2, 2, 3)[:, 0, 0]
    np.testing.assert_allclose(decoded, [(level, 20, 20) for level in levels], atol=5)


@needs_video
def test_episode_exception_still_finalizes_completed_steps(tmp_path):
    with pytest.raises(RuntimeError, match="episode stopped"), StepVideo(tmp_path, _hud()) as video:
        video.write(_views(100))
        raise RuntimeError("episode stopped")
    assert int(_stream(tmp_path / "skydive_steps.mp4")["nb_frames"]) == 1
    assert {p.name for p in tmp_path.iterdir()} == {"live_hud.i420", "skydive_steps.mp4"}


@needs_video
def test_output_appearing_during_recording_is_preserved(tmp_path):
    movie = tmp_path / "skydive_steps.mp4"
    with pytest.raises(FileExistsError), StepVideo(tmp_path, _hud()) as video:
        video.write(_views(100))
        movie.write_bytes(b"other writer")
    assert movie.read_bytes() == b"other writer"
    assert set(tmp_path.iterdir()) == {movie, tmp_path / "live_hud.i420"}
