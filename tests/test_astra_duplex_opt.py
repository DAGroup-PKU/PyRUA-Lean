"""Unit tests for Frontier LLM API (Astra / openai_tools) optimizations on PyRUA-Duplex."""

from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pyrualean import openai_runtime, play
from pyrualean.skydive.config import DuplexConfig
from pyrualean.skydive.duplex_runtime import httpx_stream_transport
from pyrualean.skydive.hooks import _feedback_fast
from pyrualean.skydive.perception import encode_image_fast


def _make_png_bytes(width: int = 128, height: int = 96) -> bytes:
    rng = np.random.default_rng(42)
    base = np.zeros((height, width, 3), dtype=np.int16)
    base[:, :, 0] = np.linspace(30, 220, width, dtype=np.int16)[None, :]
    base[:, :, 1] = np.linspace(40, 210, height, dtype=np.int16)[:, None]
    base[:, :, 2] = 120
    noise = rng.integers(-18, 19, size=(height, width, 3), dtype=np.int16)
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_openai_runtime_image_part_auto_detects_mime():
    png = _make_png_bytes()
    jpg, mime = encode_image_fast(Image.open(io.BytesIO(png)), fmt="jpeg", jpeg_quality=92, jpeg_subsampling=0)
    assert mime == "image/jpeg"
    assert jpg.startswith(b"\xff\xd8\xff")
    assert openai_runtime.image_part(png)["image_url"]["url"].startswith("data:image/png;base64,")
    assert openai_runtime.image_part(jpg)["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_openai_runtime_wire_jpeg_transcode_shrinks_payload():
    png = _make_png_bytes(512, 384)
    jpg = openai_runtime._encode_wire_image(png, fmt="jpeg", jpeg_quality=92, jpeg_subsampling=0)
    assert jpg.startswith(b"\xff\xd8\xff")
    assert len(jpg) < len(png)
    # PNG passthrough keeps bytes unchanged
    assert openai_runtime._encode_wire_image(png, fmt="png") == png


def test_duplex_config_profiles_and_env(monkeypatch):
    static_cfg = DuplexConfig.for_static_eval()
    assert static_cfg.profile_name == "static_eval"
    assert static_cfg.enable_visual_servo_reflex is False
    assert static_cfg.enable_scene_change_preempt is False
    assert static_cfg.enable_1cell_streaming is True
    assert static_cfg.enable_finish_visual_verify is True

    astra_cfg = DuplexConfig.for_astra_eval()
    assert astra_cfg.profile_name == "astra_eval"
    assert astra_cfg.image_transport_format == "jpeg"
    assert astra_cfg.jpeg_quality == 92
    assert astra_cfg.jpeg_subsampling == 0
    assert astra_cfg.enable_http2 is True
    assert astra_cfg.preempt_on_global_shift is False
    assert astra_cfg.enable_scene_change_preempt is True
    assert astra_cfg.enable_visual_servo_reflex is True
    assert astra_cfg.auto_attach_wrist_on_preempt is True

    astra_static = DuplexConfig.for_astra_eval(static=True)
    assert astra_static.profile_name == "astra_static"
    assert astra_static.image_transport_format == "jpeg"
    assert astra_static.enable_scene_change_preempt is False
    assert astra_static.enable_visual_servo_reflex is False

    assert DuplexConfig.from_profile("astra_eval").profile_name == "astra_eval"
    assert DuplexConfig.from_profile("astra_static").profile_name == "astra_static"
    assert DuplexConfig.from_profile("static_eval").profile_name == "static_eval"
    with pytest.raises(ValueError, match="Unknown DuplexConfig profile"):
        DuplexConfig.from_profile("nonexistent_profile")

    monkeypatch.setenv("PYRUALEAN_PROFILE", "astra_static")
    monkeypatch.setenv("PYRUALEAN_HTTP2", "1")
    env_cfg = DuplexConfig.from_env()
    assert env_cfg.profile_name == "astra_static"
    assert env_cfg.enable_http2 is True


def test_feedback_fast_transcodes_png_artifacts_to_jpeg():
    png = _make_png_bytes(160, 120)

    class _DummyRobo:
        def _take_show_requests(self):
            return ["cam_head"]

        def _show_artifacts(self, req):
            return ["cam_head.png"]

        def artifact(self, name):
            assert name == "cam_head.png"
            return png

    tk = SimpleNamespace(
        robo=_DummyRobo(),
        _displayed=[],
        _episode_over=lambda: False,
    )
    cfg = DuplexConfig.for_astra_eval()
    res = _feedback_fast(tk, {}, cfg)
    assert len(res.images) == 1
    assert res.images[0].startswith(b"\xff\xd8\xff")

    cfg_png = DuplexConfig()
    res_png = _feedback_fast(tk, {}, cfg_png)
    assert res_png.images[0] == png


def test_httpx_stream_transport_accepts_enable_http2():
    transport = httpx_stream_transport(api_key=None, pool_connections=2, enable_http2=True)
    assert callable(transport)


def test_play_cli_auto_selects_astra_profile_and_preserves_qwen_defaults(monkeypatch):
    for k in list(play.os.environ):
        if k.startswith("PYRUALEAN_"):
            monkeypatch.delenv(k)

    parser, host = play.build_parser("libero_xpl")
    args_astra = parser.parse_args(
        [
            "--suite",
            "libero_goal",
            "--task",
            "0",
            "--out",
            "/tmp/out-astra",
            "--model",
            "gpt-6.3-astra",
            "--api-protocol",
            "openai_tools",
            "--duplex",
        ]
    )
    opts_astra = play.episode_options(args_astra, "libero_xpl", host)
    dcfg = opts_astra["duplex_config"]
    assert dcfg.profile_name == "astra_eval"
    assert dcfg.image_transport_format == "jpeg"
    assert dcfg.jpeg_quality == 92
    assert dcfg.jpeg_subsampling == 0
    assert dcfg.enable_http2 is True
    assert opts_astra["openai_options"]["enable_http2"] is True

    args_qwen = parser.parse_args(
        [
            "--suite",
            "libero_goal",
            "--task",
            "0",
            "--out",
            "/tmp/out-qwen",
            "--duplex",
        ]
    )
    opts_qwen = play.episode_options(args_qwen, "libero_xpl", host)
    qcfg = opts_qwen["duplex_config"]
    assert qcfg.profile_name == "skydive_duplex_v1"
    assert qcfg.image_transport_format == "png"
    assert qcfg.kv_vision_hi == 14
    assert "enable_http2" not in opts_qwen["openai_options"]
