# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Between XPolicyLab's two calls and an environment a program steps.

XPolicyLab's evaluation client owns the simulator and asks a policy for actions: it sends an
observation (``update_obs``) and asks what to do (``get_action``).  A PyRUA-Lean episode is the
other way round: a program calls a tool, the tool steps the environment and reads what came
of it.  :class:`Bridge` turns one into the other.  The policy server answers ``get_action``
with the next native action a tool has asked for; the tool's ``step`` returns when the client
has taken it and sent the observation that followed.

A model thinks for minutes between two actions, far longer than the client waits for one
answer, so ``get_action`` never holds the client longer than ``poll_s``: when no tool has
stepped by then it answers :data:`WAIT`, and the adapter's ``deploy.py`` asks again.  An empty
answer means the program has finished.  ``deploy.py`` adds the episode's step count and limit
to each observation (``additional_info["pyrualean"]``) and reports the benchmark's verdict
when the episode is over (the protocol's ``trial_end``, which the server hands to
``on_trial_end``).

An older RoboDojo client's pictures run one observation behind its state (fixed upstream
in 6e3190f).  ``deploy.py`` says which client it is, and the bridge adds to each observation
the state its pictures show (``image_state``: the previous observation's for such a client),
which is what the tools take a wrist camera's pose from; where the client sends the cameras'
matrices, a late picture gets the matrix of the observation before as well.

:class:`PolicyModel` is the object XPolicyLab's policy server serves (its ``Model``);
:func:`serve` runs that server in this process.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

#: ``get_action``'s answer while the program is still thinking.
WAIT = [{"pyrualean": "wait"}]
#: The key ``deploy.py`` puts the episode's status under, in an observation's additional_info.
STATUS_KEY = "pyrualean"


class EpisodeOver(RuntimeError):
    """The evaluation client has ended the episode: no observation will follow."""


#: The variable the adapters' client side reads for the protocol (``pyrualean.episode_end``): the
#: hosts set it for the client they start; a client XPolicyLab starts reads its own environment.
EPISODE_END_VAR = "PYRUALEAN_EPISODE_END"


def client_episode_end(status: dict[str, Any] | None) -> str:
    """The protocol a client runs, as its status says (a client that says nothing: ``evaluator``)."""

    return str((status or {}).get("episode_end") or "evaluator")


def check_client_episode_end(bridge: "Bridge", wanted: str) -> None:
    """Refuse a client that runs another protocol than ``wanted`` (its first status says which)."""

    running = client_episode_end(bridge.status())
    if running != wanted:
        raise RuntimeError(
            f"the evaluation client runs the {running!r} protocol, not {wanted!r}: start it with "
            f"{EPISODE_END_VAR}={wanted} (the adapter's client side reads it)"
        )


class Bridge:
    """One episode's meeting point of the evaluation client and the tools."""

    def __init__(self, poll_s: float = 20.0) -> None:
        self._cv = threading.Condition()
        self.poll_s = poll_s
        self._obs: dict[str, Any] | None = None
        self._serial = 0
        self._action: list[dict[str, Any]] | None = None
        self._finished = False
        self._over: dict[str, Any] | None = None
        self._status: dict[str, Any] = {}
        self._pictured: Any = None
        self._vision_stale: bool = False
        self._lazy_vision_supported: bool = False
        self.resets = 0

    # -- the evaluation client's side (the policy server calls these) -------------------------

    def reset(self) -> None:
        with self._cv:
            self.resets += 1
            self._cv.notify_all()

    def update_obs(self, obs: dict[str, Any]) -> None:
        with self._cv:
            add_info = obs.get("additional_info") or {}
            info = add_info.get(STATUS_KEY)
            if isinstance(info, dict):
                self._status = dict(info)
            if add_info.get("pyrualean_lazy_vision"):
                self._lazy_vision_supported = True
            vision_skipped = bool(add_info.get("pyrualean_vision_skipped"))
            self._vision_stale = vision_skipped
            state = obs.get("state")
            if vision_skipped:
                obs["image_state"] = state
                self._obs = obs
                self._serial += 1
                self._cv.notify_all()
                return
            poses = {
                name: cam.get(key)
                for name, cam in (obs.get("vision") or {}).items()
                for key in ("extrinsic_matrix", "extrinsics_matrix")
                if isinstance(cam, dict) and cam.get(key) is not None
            }
            behind = int(self._status.get("pictures_behind") or 0)
            if behind >= 1 and self._pictured is not None:
                # ... and so are the camera poses it sends along (RoboDojo issue 38): a wrist
                # camera's depth image belongs with the pose of the observation before
                obs["image_state"], then = self._pictured
                for name, cam in (obs.get("vision") or {}).items():
                    if name in then and isinstance(cam, dict):
                        for key in ("extrinsic_matrix", "extrinsics_matrix"):
                            if cam.get(key) is not None:
                                cam[key] = then[name]
            else:
                obs["image_state"] = state
            self._pictured = (state, poses)
            self._obs = obs
            self._serial += 1
            self._cv.notify_all()

    def get_action(self) -> list[dict[str, Any]]:
        with self._cv:
            self._cv.wait_for(lambda: self._action is not None or self._finished, self.poll_s)
            if self._action is not None:
                actions, self._action = self._action, None
                self._cv.notify_all()
                return list(actions)
            return [] if self._finished else WAIT

    def episode_end(self, info: dict[str, Any] | None) -> None:
        with self._cv:
            self._over = dict(info or {})
            self._cv.notify_all()

    # -- the tools' side ------------------------------------------------------------------------

    def first_obs(self, timeout_s: float, alive: Any = None) -> dict[str, Any]:
        """The first observation of the episode; ``alive()`` false means the client died."""

        deadline = time.monotonic() + timeout_s
        with self._cv:
            while self._obs is None:
                if self._over is not None:
                    raise EpisodeOver("the episode ended before it began")
                if alive is not None and not alive():
                    raise RuntimeError("the evaluation client exited before its first observation")
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(
                        f"no observation from the evaluation client in {timeout_s:.0f} s"
                    )
                self._cv.wait(min(left, 2.0))
            return self._obs

    def get_obs(self) -> dict[str, Any]:
        with self._cv:
            if self._obs is None:
                raise RuntimeError("no observation yet")
            return self._obs

    def status(self) -> dict[str, Any]:
        """The client's status of the latest observation.  Over once the client has reported its
        verdict, or (the ``finish`` protocol, RoboDojo's ``deploy.py``) once its status says the
        episode is over, before the verdict, which then waits for the program to finish."""

        with self._cv:
            status = dict(self._status)
            if self._over is not None or status.get("over"):
                status["over"] = True
                # nothing more can be done: the budget is what has been spent
                status["step_limit"] = status.get("step", 0)
            return status

    @property
    def over(self) -> dict[str, Any] | None:
        with self._cv:
            return None if self._over is None else dict(self._over)

    def step(self, action: dict[str, Any], timeout_s: float = 600.0) -> dict[str, Any]:
        """Have the client take one native action; returns the observation that follows."""
        return self.step_chunk([action], timeout_s=timeout_s)

    def step_chunk(
        self,
        actions: list[dict[str, Any]],
        timeout_s: float = 600.0,
        *,
        state_only: bool = False,
    ) -> dict[str, Any]:
        """Have the client execute a small chunk of native actions in one WebSocket round-trip.

        Uses ``deploy.py``'s native ``for action in actions: TASK_ENV.take_action(action)``
        loop, which checks ``is_episode_end()`` after every individual action. When ``state_only``
        is requested on a lazy-vision client, skips RTX camera capture & 10 MB transfer until
        :meth:`ensure_vision` is called.
        """
        if not actions:
            return self.get_obs()
        payload = list(actions)
        if state_only and self._lazy_vision_supported:
            payload.append({"pyrualean": "state_only"})
        deadline = time.monotonic() + timeout_s
        with self._cv:
            if self._over is not None or self._finished or self._status.get("over"):
                raise EpisodeOver("the episode is over")
            before = self._serial
            self._action = payload
            self._cv.notify_all()
            while self._serial == before and self._over is None:
                left = deadline - time.monotonic()
                if left <= 0:
                    self._action = None
                    raise TimeoutError(f"the evaluation client did not answer in {timeout_s:.0f} s")
                self._cv.wait(min(left, 2.0))
            if self._serial == before:
                raise EpisodeOver("the episode ended on this action")
            assert self._obs is not None
            return self._obs

    def ensure_vision(self, timeout_s: float = 600.0) -> dict[str, Any]:
        """Ensure ``self._obs`` holds fresh RTX RGB-D vision frames at the current physics state."""
        with self._cv:
            if self._obs is not None and not self._vision_stale:
                return self._obs
            if self._over is not None or self._finished or self._status.get("over"):
                if self._obs is not None:
                    return self._obs
                raise EpisodeOver("the episode is over")
            before = self._serial
            self._action = [{"pyrualean": "capture_obs"}]
            self._cv.notify_all()
            deadline = time.monotonic() + timeout_s
            while self._serial == before and self._over is None:
                left = deadline - time.monotonic()
                if left <= 0:
                    self._action = None
                    raise TimeoutError(f"capture_obs timed out after {timeout_s:.0f} s")
                self._cv.wait(min(left, 2.0))
            assert self._obs is not None
            return self._obs

    def finish(self) -> None:
        """The program has no more actions: the client judges the scene and ends the episode."""

        with self._cv:
            self._finished = True
            self._cv.notify_all()

    def abandon(self) -> None:
        """The client has left this episode (it reset): nothing more will come of it.

        A verdict the client has already reported stands.
        """

        with self._cv:
            self._finished = True
            if self._over is None:
                self._over = {"success": False, "abandoned": True}
            self._cv.notify_all()

    def verdict(self, timeout_s: float = 300.0, alive: Any = None) -> dict[str, Any] | None:
        """What the client reported at the end of the episode.

        ``None`` when nothing came in time or ``alive()`` turned false (the client died).
        """

        deadline = time.monotonic() + timeout_s
        with self._cv:
            while self._over is None:
                left = deadline - time.monotonic()
                if left <= 0 or (alive is not None and not alive()):
                    return None
                self._cv.wait(min(left, 2.0))
            return dict(self._over)


class BridgeEnv:
    """The environment :mod:`.robodojo_tools` steps, over a :class:`Bridge`."""

    def __init__(self, bridge: Bridge, alive: Any = None) -> None:
        self.bridge = bridge
        self.alive = alive  # false once the evaluation client's process has gone

    def get_obs(self) -> dict[str, Any]:
        return self.bridge.get_obs()

    def get_status(self) -> dict[str, Any]:
        return self.bridge.status()

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        try:
            obs = self.bridge.step(action)
            done = False
        except EpisodeOver:
            obs, done = self.bridge.get_obs(), True
        return obs, 0.0, done, {"status": self.bridge.status()}

    def step_chunk(
        self, actions: list[dict[str, Any]], *, state_only: bool = False
    ) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        try:
            obs = self.bridge.step_chunk(actions, state_only=state_only)
            done = False
        except EpisodeOver:
            obs, done = self.bridge.get_obs(), True
        return obs, 0.0, done, {"status": self.bridge.status()}

    def ensure_vision(self) -> dict[str, Any]:
        return self.bridge.ensure_vision()

    def episode_over(self) -> bool:
        """The client has ended the episode: it reported its verdict, or (the ``finish`` protocol)
        its status says so while the verdict waits for the program to finish."""

        return self.bridge.over is not None or bool(self.bridge.status().get("over"))

    def episode_record(self) -> dict[str, Any]:
        """When the client's check first held (``first_solved_step``: native actions taken then;
        None: never, or not known), and the benchmark's own score of the episode where its verdict
        gives one (``score``, 0-1).

        A ``finish`` client reports ``first_solved_step`` in its verdict and in every status.  Under
        the ``evaluator`` protocol the client ended a solved episode on the action that solved it,
        and its verdict's ``step`` is that action (RoboDojo's ``deploy.py`` reports it; RoboTwin's
        client does not).  RoboDojo's ``deploy.py`` adds ``score`` to a ``finish`` verdict (the
        partial score counts only with ``finish("success")``, :func:`pyrualean.episode_end.outcome`).
        """

        over = self.bridge.over
        record: dict[str, Any] = {"first_solved_step": None}
        if over is not None and "first_solved_step" in over:
            record["first_solved_step"] = over.get("first_solved_step")
        else:
            status = self.bridge.status()
            if "first_solved_step" in status:
                record["first_solved_step"] = status.get("first_solved_step")
            elif over is not None and over.get("success") and over.get("step") is not None:
                record["first_solved_step"] = int(over["step"])
        if over is not None and over.get("score") is not None:
            record["score"] = float(over["score"])
        return record

    def conclude(self) -> None:
        self.bridge.finish()
        self.bridge.verdict(alive=self.alive)


class PolicyModel:
    """XPolicyLab's ``Model`` for a PyRUA-Lean episode: every call goes to a :class:`Bridge`."""

    def __init__(self, bridge: Bridge) -> None:
        self.bridge = bridge

    def reset(self) -> None:
        self.bridge.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        self.bridge.update_obs(obs)

    def get_action(self) -> list[dict[str, Any]]:
        return self.bridge.get_action()

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        self.bridge.episode_end(result)
        return True

    def update_obs_batch(self, obs_list: Any) -> None:
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")

    def get_action_batch(self, env_idx_list: Any = None) -> Any:
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")


class Server:
    """XPolicyLab's websocket policy server, run in a thread of this process."""

    def __init__(self, model: Any, host: str, port: int) -> None:
        # XPolicyLab is importable once the host has put its checkout on sys.path
        from client_server.ws.model_server import PolicyServer, PolicyServerConfig

        self._loop = asyncio.new_event_loop()
        self._server = PolicyServer(model, PolicyServerConfig(host=host, port=int(port)))
        self._thread = threading.Thread(
            target=self._run, name="xpolicylab-policy-server", daemon=True
        )
        self.error: BaseException | None = None
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._server.serve_forever())
        except BaseException as exc:  # noqa: BLE001 - reported by the host
            self.error = exc

    def stop(self) -> None:
        if not self._thread.is_alive():
            return
        try:
            asyncio.run_coroutine_threadsafe(self._server.stop(), self._loop).result(timeout=10)
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=10)


def serve(bridge: Bridge, host: str, port: int) -> Server:
    """Serve ``bridge`` to an XPolicyLab evaluation client on ``host:port``."""

    return Server(PolicyModel(bridge), host, port)


__all__ = [
    "Bridge",
    "BridgeEnv",
    "EPISODE_END_VAR",
    "EpisodeOver",
    "check_client_episode_end",
    "client_episode_end",
    "PolicyModel",
    "STATUS_KEY",
    "Server",
    "WAIT",
    "serve",
]
