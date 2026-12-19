# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Fast perception caching, speculative SAM3 prefetch, and zero-stall async step I/O.

Eliminates three hidden latencies in the release harness:
1. Per-motion synchronous 3-camera PNG encoding (80-150 ms/motion -> <0.3 ms in-memory copy
   + async background disk PNG writer).
2. Repeated SAM3 requests on the same frame and new TCP handshakes per call (replaced by
   persistent HTTP/1.1 keep-alive + frame-keyed LRU cache).
3. Serial SAM3 waiting when Qwen3.8-27B writes multiple ``robo.locate(...)`` calls in one cell
   (replaced by speculative background prefetch triggered directly from the live SSE token stream).
"""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import io
import json
import queue
import threading
import urllib.parse
import warnings
from pathlib import Path
from typing import Any

import numpy as np


def encode_image_fast(
    image: Any,
    *,
    fmt: str = "png",
    png_compress_level: int = 1,
    jpeg_quality: int = 92,
    jpeg_subsampling: int | None = None,
) -> tuple[bytes, str]:
    """Encode an RGB array / PIL image / bytes fast, returning ``(bytes, mime_type)``."""
    if isinstance(image, (bytes, bytearray)):
        raw = bytes(image)
        if raw.startswith(b"\xff\xd8\xff"):
            return raw, "image/jpeg"
        if fmt.lower() not in ("jpg", "jpeg"):
            return raw, "image/png"
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as pil_src:
            pil_img = pil_src.convert("RGB") if pil_src.mode != "RGB" else pil_src
            buf = io.BytesIO()
            save_kw: dict[str, Any] = {"format": "JPEG", "quality": int(jpeg_quality), "optimize": True}
            if jpeg_subsampling is not None:
                save_kw["subsampling"] = int(jpeg_subsampling)
            pil_img.save(buf, **save_kw)
            return buf.getvalue(), "image/jpeg"
    from PIL import Image

    if hasattr(image, "save") and hasattr(image, "mode"):
        pil_img = image.convert("RGB") if image.mode != "RGB" else image
    else:
        arr = np.ascontiguousarray(np.asarray(image)[..., :3])
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr)
    buf = io.BytesIO()
    if fmt.lower() in ("jpg", "jpeg"):
        save_kw = {"format": "JPEG", "quality": int(jpeg_quality), "optimize": True}
        if jpeg_subsampling is not None:
            save_kw["subsampling"] = int(jpeg_subsampling)
        pil_img.save(buf, **save_kw)
        return buf.getvalue(), "image/jpeg"
    pil_img.save(buf, format="PNG", compress_level=int(png_compress_level))
    return buf.getvalue(), "image/png"


def _frame_digest(image: Any) -> str:
    """Fast content hash (<0.15 ms for 640x480 RGB) to key frame-level caches."""
    arr = np.ascontiguousarray(np.asarray(image))
    # Blake2b over shape + strided + full buffer is sub-millisecond in C
    h = hashlib.blake2b(digest_size=12)
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.data)
    return h.hexdigest()


# Process-wide lock guarding non-thread-safe local PyTorch SAM3 inference across multi-layout episodes
_LOCAL_SAM3_LOCK = threading.Lock()


class CachedSam3Client:
    """Drop-in wrapper around LocalSam3 or sam3_service.Remote with:
    - Persistent HTTP keep-alive connection (when wrapping Remote or given an endpoint)
    - Frame-content-keyed LRU result cache (0.1 ms hit on repeated locate/segment calls)
    - Single-flight deduplication (in-flight speculative prefetch joins the live call!)
    - Background speculative prefetch API (:meth:`prefetch`)
    """

    def __init__(
        self,
        inner: Any,
        *,
        max_cache: int = 64,
        enable_cache: bool = True,
        max_prefetch_workers: int = 2,
    ) -> None:
        self._inner = inner
        self._enable_cache = bool(enable_cache)
        self._max_cache = int(max_cache)
        self._lock = threading.Lock()
        self._local_gpu_lock = _LOCAL_SAM3_LOCK
        self._cache: collections.OrderedDict[tuple[str, str, float], Any] = collections.OrderedDict()
        self._inflight: dict[tuple[str, str, float], concurrent.futures.Future[Any]] = {}
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(max_prefetch_workers)),
            thread_name_prefix="skydive-sam3-prefetch",
        )
        self.closed = False
        # Persistent httpx client if wrapping sam3_service.Remote
        self._endpoint: str | None = getattr(inner, "endpoint", None)
        self._timeout_s: float = float(getattr(inner, "timeout_s", 120.0))
        self._http_client: Any = None
        self._encoded_last: tuple[str, bytes] | None = None
        if self._endpoint:
            try:
                import httpx

                self._http_client = httpx.Client(
                    timeout=self._timeout_s,
                    trust_env=False,
                    limits=httpx.Limits(max_connections=4, max_keepalive_connections=4),
                )
            except Exception:
                self._http_client = None

        # Counters
        self.calls = 0
        self.cache_hits = 0
        self.prefetch_issued = 0
        self.prefetch_hits = 0
        self._prefetched_keys: set[tuple[str, str, float]] = set()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "calls": self.calls,
                "cache_hits": self.cache_hits,
                "prefetch_issued": self.prefetch_issued,
                "prefetch_hits": self.prefetch_hits,
            }

    def peek_cached(
        self, image: Any, *, text_prompt: str, min_score: float = 0.2
    ) -> Any | None:
        """Return cached :class:`Segmented` result (with mask & box) if present, else None."""
        if not self._enable_cache:
            return None
        key = (_frame_digest(image), str(text_prompt).strip(), round(float(min_score), 4))
        with self._lock:
            return self._cache.get(key)

    @property
    def inner(self) -> Any:
        return self._inner

    def close(self) -> None:
        self.closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self._http_client is not None:
            try:
                self._http_client.close()
            except Exception:
                pass

    def _encode_png(self, digest: str, image: Any) -> bytes:
        with self._lock:
            if self._encoded_last is not None and self._encoded_last[0] == digest:
                return self._encoded_last[1]
        data, _ = encode_image_fast(image, fmt="png", png_compress_level=1)
        with self._lock:
            self._encoded_last = (digest, data)
        return data

    def _call_backend(
        self,
        digest: str,
        image: Any,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> Any:
        if self._http_client is not None and self._endpoint:
            from ..hosts.sam3_local import Segmented
            from ..hosts.sam3_service import unpack_mask

            query: dict[str, Any] = {"min_score": float(min_score)}
            if text_prompt is not None:
                query["text_prompt"] = str(text_prompt).strip()
            else:
                assert point is not None
                query["row"], query["col"] = int(point[0]), int(point[1])
            url = f"{self._endpoint}/segment?{urllib.parse.urlencode(query)}"
            body = self._encode_png(digest, image)
            resp = self._http_client.post(url, content=body, headers={"Content-Type": "image/png"})
            if resp.status_code != 200:
                raise RuntimeError(f"the SAM3 service answered {resp.status_code}: {resp.text[:300]}")
            answer = resp.json()
            mask = None
            if answer.get("found") and answer.get("mask"):
                mask = unpack_mask(answer["shape"], answer["mask"])
            return Segmented(
                found=bool(answer.get("found")),
                score=answer.get("score"),
                box=answer.get("box"),
                mask=mask,
                reason=answer.get("reason"),
            )
        with self._local_gpu_lock:
            return self._inner.segment(
                image, text_prompt=text_prompt, point=point, min_score=float(min_score)
            )

    def _cache_put(self, key: tuple[str, str, float], value: Any) -> None:
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_cache:
                self._cache.popitem(last=False)

    def prewarm_image(self, image: Any) -> None:
        """Asynchronously pre-compute SAM3's ViT image encoder backbone during LLM TTFT."""
        prewarm = getattr(self._inner, "prewarm", None)
        if not self._enable_cache or not callable(prewarm) or image is None:
            return
        arr = np.array(image, copy=True)

        def _run() -> None:
            try:
                with self._local_gpu_lock:
                    prewarm(arr)
            except Exception:
                pass

        try:
            self._executor.submit(_run)
        except Exception:
            pass

    def prefetch(self, image: Any, *, text_prompt: str, min_score: float = 0.2) -> bool:
        """Fire a non-blocking speculative SAM3 segmentation on ``image`` + ``text_prompt``."""
        if not self._enable_cache or self._inner is None:
            return False
        prompt = str(text_prompt).strip()
        if not prompt:
            return False
        digest = _frame_digest(image)
        key = (digest, prompt, round(float(min_score), 4))
        with self._lock:
            if key in self._cache or key in self._inflight:
                return False
            self.prefetch_issued += 1
            self._prefetched_keys.add(key)
            # Copy array view safely before spawning thread
            img_copy = np.array(image, copy=True)

            def _job() -> Any:
                try:
                    res = self._call_backend(
                        digest, img_copy, text_prompt=prompt, min_score=float(min_score)
                    )
                    self._cache_put(key, res)
                    return res
                finally:
                    with self._lock:
                        self._inflight.pop(key, None)

            self._inflight[key] = self._executor.submit(_job)
            return True

    def segment(
        self,
        image: Any,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> Any:
        has_text = isinstance(text_prompt, str) and bool(text_prompt.strip())
        if not self._enable_cache or not has_text or point is not None:
            return self._inner.segment(
                image, text_prompt=text_prompt, point=point, min_score=float(min_score)
            )
        prompt = str(text_prompt).strip()
        digest = _frame_digest(image)
        key = (digest, prompt, round(float(min_score), 4))
        with self._lock:
            self.calls += 1
            if key in self._cache:
                self.cache_hits += 1
                if key in self._prefetched_keys:
                    self.prefetch_hits += 1
                    self._prefetched_keys.discard(key)
                self._cache.move_to_end(key)
                return self._cache[key]
            fut = self._inflight.get(key)
            if fut is not None and key in self._prefetched_keys:
                self.prefetch_hits += 1
                self._prefetched_keys.discard(key)

        if fut is not None:
            # Join the in-flight speculative prefetch!
            return fut.result()

        res = self._call_backend(digest, image, text_prompt=prompt, min_score=float(min_score))
        self._cache_put(key, res)
        return res


class AsyncStepImageWriter:
    """Background disk PNG writer so ``Steps.record()`` never blocks the motion loop.

    Keeps the latest ``ring_size`` steps' raw RGB arrays in RAM for instant 0-ms access
    by ``robo.image()`` and ``robo.show()``, while writing lossless PNG artifacts to
    ``steps/<step:04d>/<cam>.png`` asynchronously on a daemon thread.
    """

    def __init__(self, *, png_compress_level: int = 1, ring_size: int = 32) -> None:
        self.png_compress_level = int(png_compress_level)
        self.ring_size = int(ring_size)
        self._lock = threading.Lock()
        self._ram_rgb: collections.OrderedDict[tuple[int, str], np.ndarray] = collections.OrderedDict()
        self._ram_png: collections.OrderedDict[tuple[int, str], bytes] = collections.OrderedDict()
        self._queue: queue.Queue[tuple[Path, np.ndarray] | None] = queue.Queue()
        self._writes_done = 0
        self._write_errors: list[str] = []
        self._thread = threading.Thread(
            target=self._worker, name="skydive-async-png-writer", daemon=True
        )
        self._thread.start()

    def ensure_running(self) -> None:
        """Restart the disk writer after :meth:`close` (the same steps store, a new attempt)."""
        if not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._worker, name="skydive-async-png-writer", daemon=True
            )
            self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            path, rgb = item
            try:
                data, _ = encode_image_fast(
                    rgb, fmt="png", png_compress_level=self.png_compress_level
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                self._writes_done += 1
            except Exception as exc:  # noqa: BLE001
                # the frame stays in RAM; the lost disk artifact is reported at close()
                self._write_errors.append(f"{path}: {type(exc).__name__}: {exc}")
            finally:
                self._queue.task_done()

    def put(self, step: int, name: str, path: Path, rgb: np.ndarray) -> None:
        arr = np.array(rgb[..., :3], dtype=np.uint8, copy=True)
        key = (int(step), str(name))
        with self._lock:
            self._ram_rgb[key] = arr
            self._ram_rgb.move_to_end(key)
            while len(self._ram_rgb) > self.ring_size * 3:
                old_k, _ = self._ram_rgb.popitem(last=False)
                self._ram_png.pop(old_k, None)
        self.ensure_running()  # a record after close() (episode wrap-up) still reaches the disk
        self._queue.put((path, arr))

    def get_rgb(self, step: int, name: str) -> np.ndarray | None:
        with self._lock:
            arr = self._ram_rgb.get((int(step), str(name)))
            return None if arr is None else arr.copy()

    def get_bytes(
        self,
        step: int,
        name: str,
        disk_path: Path,
        *,
        fmt: str = "png",
        jpeg_quality: int = 92,
    ) -> bytes:
        key = (int(step), str(name))
        if fmt == "png":
            with self._lock:
                cached = self._ram_png.get(key)
                if cached is not None:
                    return cached
                arr = self._ram_rgb.get(key)
            if arr is not None:
                data, _ = encode_image_fast(
                    arr, fmt="png", png_compress_level=self.png_compress_level
                )
                with self._lock:
                    self._ram_png[key] = data
                return data
        else:
            with self._lock:
                arr = self._ram_rgb.get(key)
            if arr is not None:
                data, _ = encode_image_fast(arr, fmt=fmt, jpeg_quality=jpeg_quality)
                return data
        # Fallback: flush writer if still queued, then read from disk
        self.flush()
        return disk_path.read_bytes()

    def flush(self, timeout_s: float = 10.0) -> None:
        # Wait briefly for queued disk writes to land (e.g. before dump_card or episode shutdown)
        done = threading.Event()

        def _wait() -> None:
            self._queue.join()
            done.set()

        t = threading.Thread(target=_wait, daemon=True)
        t.start()
        done.wait(timeout=timeout_s)

    def close(self) -> None:
        self.flush(timeout_s=5.0)
        self._queue.put(None)
        self._thread.join(timeout=2.0)
        if self._write_errors:
            warnings.warn(
                f"{len(self._write_errors)} step image(s) were not written to disk; first: "
                f"{self._write_errors[0]}",
                RuntimeWarning,
                stacklevel=2,
            )


def install_async_step_store(
    toolkit: Any,
    *,
    png_compress_level: int = 1,
    image_transport_format: str = "png",
    jpeg_quality: int = 92,
    ensure_vision_fn: Any = None,
    ensure_camera_fn: Any = None,
    prewarm_fn: Any = None,
) -> AsyncStepImageWriter | None:
    """Attach zero-stall in-memory + async disk recording to a ``NativeToolkit`` or ``LiberoToolkit``.

    Preserves 100% compatibility with ``Steps.record()``, ``Steps.load_bytes()``, and
    ``Steps.artifact_path()`` while removing synchronous zlib-6 PNG compression from the
    motion critical path and supporting on-demand lazy RTX vision capture.
    """
    steps = getattr(toolkit, "state", None)
    if steps is None or not hasattr(steps, "record") or not hasattr(steps, "load_bytes"):
        return None
    if getattr(steps, "_skydive_async_writer", None) is not None:
        steps._skydive_async_writer.ensure_running()
        return steps._skydive_async_writer

    from ..hosts import robodojo_tools as tools
    from ..hosts.robodojo_native import _plain

    writer = AsyncStepImageWriter(png_compress_level=png_compress_level)
    steps._skydive_async_writer = writer
    pending_vision: set[int] = set()
    populated_cams: dict[int, set[str]] = {}
    last_cameras: dict[str, Any] = {}
    if steps.records:
        last_cameras = dict(steps.records[-1].get("cameras") or {})

    def _extract_cameras(obs: dict[str, Any]) -> dict[str, Any]:
        cams: dict[str, Any] = {}
        for name, cam in (obs.get("vision") or {}).items():
            cam = cam or {}
            pose = tools.extrinsic_of(cam)
            if cam.get("intrinsic_matrix") is None and pose is None:
                continue
            cams[name] = {
                "shape": _plain(cam.get("shape")),
                "has_depth": tools.depth_image(cam) is not None,
                "intrinsic_matrix": _plain(cam.get("intrinsic_matrix")),
                "extrinsic_matrix": _plain(pose),
            }
        return cams

    def _populate_step_vision(idx: int, obs: dict[str, Any]) -> None:
        nonlocal last_cameras
        folder = steps.root / f"{idx:04d}"
        folder.mkdir(exist_ok=True)
        head_rgb = None
        for name, cam in (obs.get("vision") or {}).items():
            color = (cam or {}).get("color")
            if color is not None:
                fname = f"{name}.png"
                writer.put(idx, fname, folder / fname, color)
                if name == "cam_head":
                    head_rgb = color
        cams = _extract_cameras(obs)
        if cams:
            last_cameras = cams
            if 0 <= idx < len(steps.records):
                steps.records[idx]["cameras"] = cams
        pending_vision.discard(idx)
        if head_rgb is not None and callable(prewarm_fn):
            try:
                prewarm_fn(head_rgb)
            except Exception:
                pass

    def _populate_camera_vision(idx: int, cam_name: str, cam_view: dict[str, Any]) -> None:
        nonlocal last_cameras
        folder = steps.root / f"{idx:04d}"
        folder.mkdir(exist_ok=True)
        color = (cam_view or {}).get("color")
        if color is not None:
            fname = f"{cam_name}.png"
            writer.put(idx, fname, folder / fname, color)
        cams = _extract_cameras({"vision": {cam_name: cam_view}})
        if cams:
            last_cameras.update(cams)
            if 0 <= idx < len(steps.records):
                rec_cams = dict(steps.records[idx].get("cameras") or {})
                rec_cams.update(cams)
                steps.records[idx]["cameras"] = rec_cams
        populated_cams.setdefault(idx, set()).add(cam_name)
        if cam_name == "cam_head" and color is not None and callable(prewarm_fn):
            try:
                prewarm_fn(color)
            except Exception:
                pass

    def _materialize_if_pending(idx: int, name: str | None = None) -> None:
        if idx not in pending_vision:
            return
        if callable(ensure_camera_fn) and name:
            cam_name = name[:-4] if name.endswith(".png") else name
            if cam_name in populated_cams.get(idx, ()):
                return
            cam_view = ensure_camera_fn(cam_name)
            if isinstance(cam_view, dict) and cam_view.get("color") is not None:
                _populate_camera_vision(idx, cam_name, cam_view)
                return
        if not callable(ensure_vision_fn):
            return
        obs = ensure_vision_fn()
        if isinstance(obs, dict) and (obs.get("vision") or {}):
            _populate_step_vision(idx, obs)

    def fast_record(obs: dict[str, Any], status: dict[str, Any]) -> int:
        nonlocal last_cameras
        step = len(steps.records)
        folder = steps.root / f"{step:04d}"
        folder.mkdir(exist_ok=True)
        vision = obs.get("vision") or {}
        if vision:
            for name, cam in vision.items():
                color = (cam or {}).get("color")
                if color is not None:
                    fname = f"{name}.png"
                    writer.put(step, fname, folder / fname, color)
            cameras = _extract_cameras(obs)
            if cameras:
                last_cameras = cameras
        else:
            pending_vision.add(step)
            cameras = dict(last_cameras)
        try:
            spent = int(status.get("step", 0)) >= int(status.get("step_limit", 1 << 30))
        except (TypeError, ValueError):
            spent = False
        steps.records.append(
            {
                "state": _plain(obs.get("state") or {}),
                "instruction": str(obs.get("instruction") or obs.get("instructions") or ""),
                "truncated": bool(spent or status.get("over")),
                "cameras": cameras,
            }
        )
        return step

    def fast_load_bytes(name: str, step: int = -1) -> bytes:
        idx = steps.index(step)
        _materialize_if_pending(idx, name)
        path = steps.root / f"{idx:04d}" / name
        return writer.get_bytes(
            idx, name, path, fmt=image_transport_format, jpeg_quality=jpeg_quality
        )

    def fast_load_rgb(name: str, step: int = -1) -> np.ndarray | None:
        idx = steps.index(step)
        _materialize_if_pending(idx, name)
        return writer.get_rgb(idx, name)

    steps.record = fast_record
    steps.load_bytes = fast_load_bytes
    steps.load_rgb = fast_load_rgb
    steps._populate_step_vision = _populate_step_vision
    steps._pending_vision = pending_vision
    return writer
