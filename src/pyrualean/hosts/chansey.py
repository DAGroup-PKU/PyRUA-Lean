"""Chansey v1 client. One backend owns exactly one RoboDojo attempt."""

from __future__ import annotations

import hashlib
import io
import json
import re
import ssl
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from PIL import Image

from .._backend import ToolError
from ..prompt import TaskCard
from .robodojo_native import CAMERAS, STATEFUL

LIVE_PINS = {
    "harness",
    "robodojo",
    "xpolicylab",
    "isaaclab",
    "curobo",
    "assets",
    "sam3",
    "layout",
    "isaacsim",
}
MUJOCO_PINS = {"harness", "mujoco", "robot", "layout", "scene", "checker", "perception"}
ID = re.compile(r"[A-Za-z0-9_-]{1,96}")
SID = re.compile(r"[0-9a-f]{32}")
DIGEST = re.compile(r"[0-9a-f]{64}")


class ChanseyError(RuntimeError):
    """Infrastructure failure. Never interpret as a negative checker verdict."""


class _Rejected(ChanseyError):
    """The server explicitly rejected a request."""


def _require(condition, what):
    if not condition:
        raise ChanseyError(f"invalid Chansey {what}")


def _json(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _decode(data):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError
        return obj

    try:
        value = json.loads(data, object_pairs_hook=unique)
        _json(value)  # reject non-finite numbers
    except (ValueError, RecursionError):
        raise ChanseyError("invalid Chansey JSON") from None
    _require(isinstance(value, dict), "response")
    return value


@dataclass(frozen=True)
class Endpoint:
    """Trusted configuration. Keep the mounted token outside the episode directory."""

    url: str
    pins: Path
    credentials: Path | None = None

    def manifest(self):
        spec = _decode(self.pins.read_bytes())
        pins = spec.get("revisions")
        _require(spec.keys() == {"backend", "cell", "revisions"} and isinstance(pins, dict), "manifest")
        _require(all(isinstance(v, str) and ID.fullmatch(v) for v in pins.values()), "pins")
        if spec["backend"] == "fake":
            _require(pins == {"fixture": "depth-v1"}, "fixture pins")
        elif spec["backend"] == "mujoco":
            perception = pins.get("perception")
            required = MUJOCO_PINS | ({"sam3"} if perception == "sam3" else set())
            _require(
                pins.keys() == required
                and pins["scene"] == "dual_x5_v1"
                and pins["checker"] == "mujoco_stack_v2"
                and perception in ("rgb_palette_v1", "sam3")
                and re.fullmatch(r"[0-9]+_[0-9]+_[0-9]+", pins["mujoco"])
                and re.fullmatch(r"[a-f0-9]{40}", pins["harness"])
                and all(DIGEST.fullmatch(pins[k]) for k in required & {"robot", "layout", "sam3"}),
                "MuJoCo pins",
            )
        else:
            _require(spec["backend"] == "robodojo" and LIVE_PINS <= pins.keys(), "live pins")
            for key in LIVE_PINS - {"isaacsim"}:
                width = 64 if key in {"layout", "sam3"} else 40
                _require(
                    isinstance(pins[key], str) and re.fullmatch(rf"[a-f0-9]{{{width}}}", pins[key]),
                    f"{key} pin",
                )
        return spec

    def connect(self):
        url = urlsplit(self.url)
        _require(
            url.hostname
            and url.username is None
            and not url.query
            and not url.fragment
            and url.path in ("", "/")
            and "\\" not in self.url,
            "endpoint",
        )
        headers = {}
        verify = True
        if url.scheme == "https" and self.credentials:
            verify = ssl.create_default_context(cafile=str(self.credentials / "cert"))
            token = (self.credentials / "token").read_text().strip()
            _require(ID.fullmatch(token) and len(token) >= 32, "credential")
            headers["Authorization"] = "Bearer " + token
        elif url.scheme != "http" or url.hostname != "127.0.0.1" or self.credentials:
            raise ValueError("Chansey requires HTTPS and mounted credentials outside anonymous loopback")
        return httpx.Client(
            base_url=self.url, headers=headers, verify=verify, trust_env=False, follow_redirects=False
        )

    def health(self):
        """Authenticated readiness without reserving a slot. A full server can be ready."""
        with self.connect() as client:
            return _health(client, self.manifest())


def _health(client, spec):
    data = _request(client, "GET", "/health", timeout=15)
    _require(
        type(data.get("protocol")) is int
        and data["protocol"] == 1
        and data.get("backend") == spec["backend"]
        and isinstance(data.get("environments"), list)
        and "robodojo" in data["environments"]
        and data.get("revisions") == spec["revisions"],
        "runtime or revisions",
    )
    if data.get("ready") is not True or data.get("draining") is not False:
        raise ChanseyError("Chansey unavailable or draining")
    return data


def _request(client, method, path, body=None, *, timeout=630, pending=None, image=False):
    # Freeze the bytes once, including the request ID. A new ID after a lost
    # motion reply could apply the motion twice. Never follow redirects.
    content = None if body is None else _json(body).encode()
    if content and len(content) > 16384:
        raise ToolError("chansey", "request too large")
    until = time.monotonic() + timeout
    failures = 0
    in_progress = False
    while (left := until - time.monotonic()) > 0:
        # During cleanup the original reset may never have reached the
        # service. If this replay starts boot, allow time for a second
        # identical request to recover the reserved ID via HTTP 202.
        recovering = path == "/sessions" and pending is None
        read = min(left, 2) if recovering else left
        try:
            with client.stream(
                method,
                path,
                content=content,
                headers={"Content-Type": "application/json"},
                timeout=httpx.Timeout(left, connect=min(10, left), read=read),
            ) as response:
                status = response.status_code
                rejected_tool = status == 400 and path.endswith("/tool") and not (failures or in_progress)
                if status not in (200, 202) and not rejected_tool:
                    raise _Rejected(f"Chansey HTTP {status}")
                limit = 8 * 1024**2 if image else 256 * 1024
                data = bytearray()
                for chunk in response.iter_bytes():
                    data.extend(chunk)
                    _require(len(data) <= limit, "response size")
        except httpx.TransportError:
            failures += 1
            if client.is_closed or failures >= 3:
                raise ChanseyError("Chansey transport failed") from None
            time.sleep(0.2 * failures)
            continue
        if image:
            _require(status == 200 and data.startswith(b"\x89PNG\r\n\x1a\n"), "PNG")
            with Image.open(io.BytesIO(data), formats=["PNG"]) as png:
                png.verify()
            return bytes(data)
        reply = _decode(data)
        if rejected_tool:
            if reply.get("error") in ("invalid_arguments", "invalid_tool"):
                raise ToolError(body["name"], "invalid tool arguments")
            raise _Rejected("Chansey HTTP 400")
        if status == 200:
            return reply
        in_progress = True
        if path == "/sessions" and reply.get("status") == "booting":
            if pending is None:
                return reply
            pending(reply)
        else:
            _require(
                path.endswith(("/tool", "/conclude")) and reply.get("status") == "in_progress",
                "pending operation",
            )
        time.sleep(0.5)
    raise ChanseyError("Chansey deadline expired")


def _evidence(reply, identity, steps, backend):
    _identity(reply, identity)
    solved = reply.get("solved_at_end")
    score = reply.get("score")
    first = reply.get("first_solved_step")
    _require(
        reply.get("over") is True
        and type(reply.get("steps")) is int
        and reply["steps"] == steps
        and type(solved) is bool
        and type(score) in (int, float)
        and 0 <= score <= 1
        and "first_solved_step" in reply
        and (first is None or type(first) is int and 0 <= first <= steps)
        and (not solved or first is not None and score == 1),
        "checker evidence",
    )
    if backend == "robodojo":
        official = reply.get("official")
        _require(
            isinstance(official, dict)
            and type(official.get("layout_id")) is int
            and official["layout_id"] == identity["cell"]["layout"]
            and official.get("success") is solved
            and type(official.get("score")) in (int, float)
            and official["score"] == score,
            "official result",
        )
    elif backend == "mujoco":
        # The stack can fall after the first success. Only the final state scores.
        _require(
            "official" not in reply and score == float(solved) and (first is None or first > 0),
            "MuJoCo result",
        )
    else:
        _require(backend == "fake", "checker backend")


def _identity(reply, identity):
    _require(_json({k: reply.get(k) for k in identity}) == _json(identity), "attempt identity")


def _observation(value):
    """Fail closed if a service accidentally includes private checker fields."""
    if isinstance(value, dict):
        _require(
            value.keys().isdisjoint({"official", "first_solved_step", "solved_at_end", "success"}),
            "observation",
        )
        for item in value.values():
            _observation(item)
    elif isinstance(value, list):
        for item in value:
            _observation(item)


class RemoteBackend:
    """Single-use backend. Serialize tools and renewals, allow concurrent DELETE."""

    colour_only = False

    def __init__(self, endpoint: Endpoint, cell, layout_set: int, attempt_id: str | None = None):
        self.spec = endpoint.manifest()
        requested = {"task": cell.task, "layout_set": layout_set, "layout": cell.seed}
        _require(cell.suite == "arx_x5" and _json(requested) == _json(self.spec["cell"]), "cell")
        self.identity = dict(
            protocol=1,
            environment="robodojo",
            episode_end="finish",
            attempt_id=uuid.uuid4().hex if attempt_id is None else attempt_id,
            cell=requested,
            revisions=self.spec["revisions"],
        )
        _require(ID.fullmatch(self.identity["attempt_id"]), "attempt id")
        if attempt_id is not None:
            # A second process cannot take over an externally named, still active attempt.
            self.identity["client_id"] = uuid.uuid4().hex
        self._client = endpoint.connect()
        self._lock = threading.Lock()
        self._closing = threading.Lock()
        self._stop = threading.Event()
        self._renewal = None
        self._failure = None
        self._closed = False
        self._active = False
        self._steps = self._index = 0
        self._over = False
        self._verdict = None
        self._reset = None
        self._starting = None
        self._created = False
        self.seconds = {}
        self.metadata = {
            "backend": self.spec["backend"],
            **self.identity,
            "seconds": self.seconds,
            "closed": False,
        }

    @contextmanager
    def _operation(self, name):
        with self._lock:
            self._check()
            started = time.monotonic()
            try:
                yield
            except ToolError:
                raise
            except BaseException as exc:
                self._failure = str(exc) if isinstance(exc, ChanseyError) else "Chansey attempt interrupted"
                if self._stop.is_set() and isinstance(exc, Exception):
                    raise ChanseyError("Chansey attempt interrupted") from None
                raise
            finally:
                self.seconds[name] = self.seconds.get(name, 0) + time.monotonic() - started

    def _check(self):
        if self._failure:
            raise ChanseyError(self._failure)
        if self._stop.is_set():
            raise ChanseyError("Chansey attempt interrupted")

    def _bind(self, reply):
        sid = reply.get("session_id")
        _require(
            isinstance(sid, str) and SID.fullmatch(sid) and self.identity.get("session_id", sid) == sid,
            "session id",
        )
        self.identity["session_id"] = self.metadata["session_id"] = sid

    @property
    def _path(self):
        return "/sessions/" + self.identity["session_id"]

    def reset(self, timeout=1500):
        if self._created:
            raise ChanseyError("backend already used")
        self._created = True
        try:
            with self._operation("health"):
                _health(self._client, self.spec)
            with self._operation("reset"):
                self._starting = self.identity.copy()
                self._check()
                try:
                    reply = _request(
                        self._client,
                        "POST",
                        "/sessions",
                        self._starting,
                        timeout=timeout + 30,
                        pending=self._bind,
                    )
                except _Rejected:
                    self._starting = None
                    raise
                self._bind(reply)
                self._starting = None
                self._check()
                _identity(reply, self.identity)
                _require(
                    type(reply.get("steps")) is int and reply["steps"] == 0 and reply.get("over") is False,
                    "initial state",
                )
                self._reset = reply
                self._expiry(reply)
                _observation(reply["card"])
                if self.spec["backend"] == "mujoco":
                    card = reply["card"]
                    station = card.get("station") if isinstance(card, dict) else None
                    _require(
                        isinstance(station, dict)
                        and station.get("judging") == "sim"
                        and type(card.get("max_env_steps")) is int
                        and card["max_env_steps"] == 550,
                        "MuJoCo task card",
                    )
                for key in ("initial_state_sha256", "image_sha256"):
                    self.metadata[key] = reply[key]
                _require(DIGEST.fullmatch(reply["initial_state_sha256"]), "state digest")
                self._renewal = threading.Thread(target=self._renew, daemon=True)
                self._renewal.start()
            return self
        except BaseException:
            self.close()
            raise

    def _expiry(self, reply):
        expires = reply.get("expires_at")
        _require(type(expires) in (float, int) and expires > time.time(), "lease")
        self._interval = min(120, (expires - time.time()) / 3)

    def _renew(self):
        while not self._stop.wait(self._interval):
            try:
                with self._operation("renew"):
                    if self._verdict is not None:
                        return
                    self._expiry(_request(self._client, "POST", self._path + "/renew", timeout=15))
            except Exception:
                return  # failure latched by _operation, observed by next call or conclude

    def dump_card(self, out_dir):
        data = self._reset["card"]
        cell = self.identity["cell"]
        _require(
            data.get("robot") == "robodojo_xpl"
            and data.get("suite") == "arx_x5"
            and data.get("task") == cell["task"]
            and type(data.get("seed")) is int
            and data["seed"] == cell["layout"]
            and type(data.get("max_env_steps")) is int
            and data["max_env_steps"] > 0
            and tuple(data["images"]) == CAMERAS,
            "task card",
        )
        folder = out_dir.resolve() / "card"
        folder.mkdir(parents=True, exist_ok=True)
        images = {}
        for camera in CAMERAS:
            name = camera + ".png"
            _require(data["images"][camera] == "artifacts/0/" + name, "artifact reference")
            image = self.artifact(name, 0)
            _require(hashlib.sha256(image).hexdigest() == self._reset["image_sha256"][camera], "image digest")
            (folder / name).write_bytes(image)
            images[camera] = str(folder / name)
        card = TaskCard(**{**data, "images": images})
        if self.spec["backend"] == "mujoco" and self.spec["revisions"]["perception"] == "rgb_palette_v1":
            # Keep the shared coder prefix stable. The card describes this station's sensor.
            card.facts = dict(card.facts)
            card.facts["image segmentation"] = (
                "This station uses RGB masks in place of SAM3. For segment and locate, name a red, "
                "green or blue block. A generic 'block' or 'cube' selects the largest visible color mask."
            )
        (out_dir / "card.json").write_text(card.to_json() + "\n", encoding="utf-8")
        self.metadata["max_env_steps"] = card.max_env_steps
        return card

    def artifact(self, name, step=-1):
        if type(name) is not str or name not in {camera + ".png" for camera in CAMERAS}:
            raise FileNotFoundError("unknown RoboDojo image")
        if type(step) is not int:
            raise ToolError("artifact", "step must be an integer")
        with self._operation("artifact"):
            index = self._index + step + 1 if step < 0 else step
            if not 0 <= index <= self._index:
                raise ToolError("artifact", f"step {step} is not recorded (0 .. {self._index})")
            return _request(
                self._client, "GET", f"{self._path}/artifacts/{index}/{name}", image=True, timeout=30
            )

    def execute_tool(self, name: str, input_dict: dict[str, Any]):
        if name not in STATEFUL and name not in ("view_env_state", "segment", "back_project", "locate"):
            raise ToolError(name, "unknown RoboDojo primitive")
        body = {"request_id": uuid.uuid4().hex, "name": name, "arguments": input_dict}
        try:
            _json(body)
        except (ValueError, TypeError):
            raise ToolError(name, "expected finite JSON arguments") from None
        with self._operation(name):
            self._active = True
            try:
                reply = _request(self._client, "POST", self._path + "/tool", body)
            finally:
                self._active = False
            self._check()
            result, steps, over = reply.get("result"), reply.get("steps"), reply.get("over")
            _observation(result)
            _require(
                isinstance(result, dict)
                and type(steps) is int
                and type(over) is bool
                and self._steps <= steps <= self._reset["card"]["max_env_steps"]
                and (not self._over or over),
                "tool response",
            )
            if name not in STATEFUL or "error" in result:
                _require(steps == self._steps, "read-only steps")
            if (name in STATEFUL or name == "view_env_state") and "error" not in result:
                expected = self._index + 1 if name in STATEFUL else input_dict.get("step", -1)
                if expected < 0:
                    expected += self._index + 1
                _require(
                    type(result.get("step")) is int
                    and result["step"] == expected
                    and result.get("terminated") is False
                    and type(result.get("truncated")) is bool
                    and isinstance(result.get("state"), dict)
                    and result.get("log", {}).get("tool") == name
                    and isinstance(result["log"].get("result"), dict),
                    "observation envelope",
                )
                if name in STATEFUL:
                    self._index += 1
            self._over, self._steps = over, steps
            return result

    def env_steps(self):
        return self._steps

    def episode_over(self):
        return self._over

    def conclude(self):
        with self._operation("conclude"):
            if self._verdict is None:
                reply = _request(self._client, "POST", self._path + "/conclude")
                _evidence(reply, self.identity, self._steps, self.spec["backend"])
                self._verdict = self.metadata["evidence"] = reply
                self._over = True

    def solved(self):
        return self._verdict is not None and self._verdict["solved_at_end"]

    def episode_record(self):
        return {key: self._verdict[key] for key in ("first_solved_step", "score")}

    def robot_backend(self):
        # Keep credentials, arbitrary HTTP, cancellation and checker access off
        # the robot object. Closures expose only the robot's narrow operations.
        session = self

        class Tools:
            execute_tool = staticmethod(lambda name, input_dict: session.execute_tool(name, input_dict))
            artifact = staticmethod(lambda name, step=-1: session.artifact(name, step))
            env_steps = staticmethod(lambda: session.env_steps())
            episode_over = staticmethod(lambda: session.episode_over())

            def solved(self):
                # ArmToolkit checks this outside the generated cell's exception handler.
                session._check()
                return False

            def cancel(self):
                # An idle budget stop still needs the final checker verdict.
                if session._active:
                    session.cancel()

        return Tools()

    def cancel(self):
        self.close()

    def close(self):
        with self._closing:
            if self._closed:
                return
            self._stop.set()
            started = time.monotonic()
            try:
                # An interrupt or a lost response can precede receipt of the ID.
                # Exact replay returns it even if the worker is still booting.
                request = self._starting
                if request and "session_id" not in self.identity:
                    self._bind(_request(self._client, "POST", "/sessions", request, timeout=10))
                if "session_id" in self.identity:
                    reply = _request(self._client, "DELETE", self._path, timeout=45)
                    _require(reply.get("closed") is True, "cleanup")
                self.metadata["closed"] = True
            finally:
                self.seconds["close"] = time.monotonic() - started
                self._closed = True
                self._client.close()
                if self._renewal is not None:
                    self._renewal.join(timeout=2)
