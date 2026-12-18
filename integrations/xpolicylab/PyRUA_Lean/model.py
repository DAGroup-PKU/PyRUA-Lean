"""The policy server's side of the PyRUA_Lean policy.

There are no weights to load here: the model is served elsewhere (an OpenAI-compatible endpoint,
``PYRUALEAN_BASE_URL``).  The "policy" is an episode of PyRUA-Lean's coder harness: the model
writes Python against the ``robo`` API, one cell at a time, and each motion call becomes native
joint actions.  XPolicyLab's two calls reach it through a bridge
(``pyrualean.hosts.xpolicylab_bridge``): ``update_obs`` hands the program its next observation,
``get_action`` answers with the next action it has asked for, or with "wait" while it is
thinking, or with nothing once it has finished.

One episode at a time: ``reset`` ends whatever is running and the first observation after it
starts the next (the observation names the task and the layout, see ``deploy.py``).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

from XPolicyLab.model_template import ModelTemplate

from pyrualean.hosts import xpolicylab_robodojo as host
from pyrualean.hosts.xpolicylab_bridge import STATUS_KEY, Bridge

#: What the kinematics behind ``robo`` drive: two six-joint arms, one gripper joint each.
ARM_DIM, EE_DIM = [6, 6], [1, 1]
#: The robot of this policy: colour images, the depth image and the camera matrices (``observation:
#: rgbd`` in deploy.yml, client_root.py), and the robot's state.
ROBOT = "robodojo_xpl"


def _hold(obs: dict[str, Any]) -> dict[str, list[float]]:
    """The native action that keeps every joint and gripper where the observation has it."""

    state = obs.get("state") or {}
    return {
        key: [float(v) for v in getattr(value, "tolist", lambda value=value: value)()]
        for key, value in state.items()
        if key.endswith(("arm_joint_state", "ee_joint_state"))
    }


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = dict(model_cfg or {})
        self.poll_s = float(self.cfg.get("poll_s") or 20.0)
        self.wrap_up_s = float(self.cfg.get("wrap_up_s") or 30.0)
        self.bridge = Bridge(poll_s=self.poll_s)
        # fixed now: an episode makes its workspace the working directory
        self.result_dir = Path(
            os.environ.get("PYRUALEAN_RESULT_DIR") or self.cfg.get("result_dir") or "results"
        ).resolve()
        self._episode: threading.Thread | None = None
        self.results: list[dict[str, Any]] = []
        #: XPolicyLab's wiring check (EVAL_ENV_TYPE=debug) has no simulator behind it and no
        #: task to do: the policy then holds the robot where the observation has it, which
        #: runs the closed loop without a model writing programs
        self.debug = str(os.environ.get("EVAL_ENV_TYPE") or "").lower() == "debug"
        self._seen: dict[str, Any] = {}
        self._check_embodiment()

    def _check_embodiment(self) -> None:
        """Joint targets for the ARX-X5 pair are all this policy sends."""

        action_type = self.cfg.get("action_type")
        if action_type not in (None, "joint"):
            raise ValueError(
                f"PyRUA_Lean sends joint targets: action_type must be 'joint', got {action_type!r}"
            )
        env_cfg_type = self.cfg.get("env_cfg_type")
        if not env_cfg_type:
            return
        from XPolicyLab.utils.process_data import get_robot_action_dim_info

        dims = get_robot_action_dim_info(env_cfg_type)
        if list(dims["arm_dim"]) != ARM_DIM or list(dims["ee_dim"]) != EE_DIM:
            raise ValueError(
                f"PyRUA_Lean drives two six-joint arms with one gripper joint each (arx_x5); "
                f"{env_cfg_type} has arm_dim {dims['arm_dim']} and ee_dim {dims['ee_dim']}"
            )

    # -- what XPolicyLab's policy server calls -------------------------------------------------

    def reset(self) -> None:
        if self.debug:
            self._seen = {}
            return
        # whatever was running belongs to an episode the client has left
        self.bridge.abandon()
        self.bridge = Bridge(poll_s=self.poll_s)
        self._episode = None
        self.bridge.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        if self.debug:
            self._seen = obs
            return
        first = self._episode is None
        robot = self._robot() if first else ""
        self.bridge.update_obs(obs)
        if first:
            info = (obs.get("additional_info") or {}).get(STATUS_KEY) or {}
            self._episode = threading.Thread(
                target=self._play,
                args=(self.bridge, dict(info), robot),
                name="pyrualean-episode",
                daemon=True,
            )
            self._episode.start()

    def get_action(self) -> list[dict[str, Any]]:
        if self.debug:
            return [_hold(self._seen)]
        return self.bridge.get_action()

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        """The benchmark's verdict, reported by ``deploy.py`` when the episode is over.

        Answered once the episode's record is on disk, or after ``wrap_up_s``: after its
        last trial the client exits, and the script that started this server stops it at
        once.  The wait must stay far below the client's request timeout (120 s): a late
        answer there is an exception in the client, and the trial is not recorded.
        """

        if self.debug:
            return True
        self.bridge.episode_end(result)
        episode = self._episode
        if episode is not None and episode is not threading.current_thread():
            episode.join(self.wrap_up_s)
        return True

    def update_obs_batch(self, obs_list: Any) -> None:
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")

    def get_action_batch(self, env_idx_list: Any = None) -> Any:
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")

    # -- the episode ---------------------------------------------------------------------------

    def _robot(self) -> str:
        """The robot the programs are written against (``robot`` of ``deploy.yml``)."""

        return str(self.cfg.get("robot") or ROBOT)

    def _play(self, bridge: Bridge, info: dict[str, Any], robot: str) -> None:
        from pyrualean.play import EVAL_OPENAI_OPTIONS, play_episode

        task = str(info.get("task_name") or self.cfg.get("task_name"))
        layout = int(info.get("layout", 0))
        gpu = self.cfg.get("gpu_id")
        cell = host.Cell(
            suite=str(self.cfg.get("env_cfg_type") or "arx_x5"),
            task=task,
            seed=layout,
            cuda_device=int(gpu) if gpu not in (None, "") else None,
        )
        out = self.result_dir / f"{task}_l{layout}_s{info.get('eval_seed', 0)}-{int(time.time())}"
        duplex = str(os.environ.get("PYRUALEAN_DUPLEX") or "").lower() in ("1", "true", "yes")
        dcfg = None
        if duplex:
            from pyrualean.skydive.config import DuplexConfig

            raw_profile = (os.environ.get("PYRUALEAN_PROFILE") or "").strip()
            if raw_profile:
                import dataclasses as _dc

                base_cfg = DuplexConfig.from_profile(raw_profile)
                dcfg = _dc.replace(
                    base_cfg,
                    transit_chunk_size=int(os.environ.get("PYRUALEAN_TRANSIT_CHUNK", "16")),
                    carry_chunk_size=int(os.environ.get("PYRUALEAN_CARRY_CHUNK", "12")),
                    enable_lazy_vision=os.environ.get("PYRUALEAN_LAZY_VISION", "1") != "0",
                    enable_stall_reflex=os.environ.get("PYRUALEAN_STALL_REFLEX", "0") == "1",
                    enable_t2_loop_guard=os.environ.get("PYRUALEAN_T2_LOOP_GUARD", "0") == "1",
                    inject_state_projection=os.environ.get("PYRUALEAN_INJECT_STATE", "0") == "1",
                )
            else:
                api_proto_env = (os.environ.get("PYRUALEAN_API_PROTOCOL") or "qwen").strip().lower()
                default_hi = "96"
                default_lo = "24"
                s3_on = os.environ.get("PYRUALEAN_DUPLEX_S3", "0") in ("1", "true", "yes")
                fv_env = os.environ.get("PYRUALEAN_FINISH_VERIFY", "").strip().lower()
                finish_verify_on = (fv_env in ("1", "true", "yes")) if fv_env else s3_on
                default_img_fmt = "jpeg" if api_proto_env == "openai_tools" else "png"
                dcfg = DuplexConfig(
                    transit_chunk_size=int(os.environ.get("PYRUALEAN_TRANSIT_CHUNK", "16")),
                    carry_chunk_size=int(os.environ.get("PYRUALEAN_CARRY_CHUNK", "12")),
                    enable_lazy_vision=os.environ.get("PYRUALEAN_LAZY_VISION", "1") != "0",
                    enable_stall_reflex=os.environ.get("PYRUALEAN_STALL_REFLEX", "0") == "1",
                    enable_t2_loop_guard=os.environ.get("PYRUALEAN_T2_LOOP_GUARD", "0") == "1",
                    enable_1cell_streaming=s3_on or os.environ.get("PYRUALEAN_DUPLEX_1CELL", "0") == "1",
                    enable_assistant_prefill=s3_on or os.environ.get("PYRUALEAN_DUPLEX_PREFILL", "0") == "1",
                    prefill_turn0_locate=False,
                    coalesce_pure_python_stmts=s3_on or os.environ.get("PYRUALEAN_DUPLEX_COALESCE", "0") == "1",
                    enable_cross_turn_lookahead=os.environ.get("PYRUALEAN_DUPLEX_LOOKAHEAD", "0") == "1",
                    preserve_completed_prefix_on_preempt=s3_on,
                    enable_finish_visual_verify=finish_verify_on,
                    kv_vision_hi=int(os.environ.get("PYRUALEAN_KV_VISION_HI", default_hi)),
                    kv_vision_lo=int(os.environ.get("PYRUALEAN_KV_VISION_LO", default_lo)),
                    kv_max_prompt_tokens=200000 if api_proto_env == "openai_tools" else 180000,
                    image_transport_format=os.environ.get("PYRUALEAN_IMAGE_FORMAT", default_img_fmt),
                    jpeg_quality=int(os.environ.get("PYRUALEAN_JPEG_QUALITY", "92")),
                    jpeg_subsampling=int(os.environ.get("PYRUALEAN_JPEG_SUBSAMPLING", "0")),
                    enable_http2=api_proto_env == "openai_tools",
                    inject_state_projection=os.environ.get("PYRUALEAN_INJECT_STATE", "0") == "1",
                )
        oai_opts = dict(EVAL_OPENAI_OPTIONS)
        if self.cfg.get("openai_options"):
            oai_opts.update(dict(self.cfg["openai_options"]))
        api_protocol = os.environ.get("PYRUALEAN_API_PROTOCOL")
        if api_protocol:
            oai_opts["api_protocol"] = api_protocol
        reasoning_effort = os.environ.get("PYRUALEAN_REASONING_EFFORT")
        if reasoning_effort:
            oai_opts["reasoning_effort"] = reasoning_effort
        max_tokens_env = os.environ.get("PYRUALEAN_MAX_TOKENS")
        if max_tokens_env and int(max_tokens_env) > 0:
            oai_opts["max_tokens"] = int(max_tokens_env)
        if not duplex:
            rel_img_fmt = (os.environ.get("PYRUALEAN_IMAGE_FORMAT") or "").strip().lower()
            if rel_img_fmt in ("png", "jpeg", "jpg"):
                oai_opts["image_transport_format"] = "jpeg" if rel_img_fmt == "jpg" else rel_img_fmt
            if (api_protocol or "").strip().lower() == "openai_tools":
                oai_opts.setdefault("enable_http2", True)
        try:
            result = play_episode(
                cell,
                out,
                model=str(os.environ.get("PYRUALEAN_MODEL") or self.cfg.get("model")),
                robot=robot,
                max_turns=int(self.cfg.get("max_turns") or 100),
                budget_s=float(self.cfg.get("budget_s") or 43200.0),
                base_url=os.environ.get("PYRUALEAN_BASE_URL"),
                api_key_env=os.environ.get("PYRUALEAN_API_KEY_ENV"),
                boot_options={"bridge": bridge},
                openai_options=oai_opts,
                # who ends the episode (pyrualean.episode_end): PYRUALEAN_EPISODE_END or deploy.yml;
                # the client reads the same two (deploy.py), and the host refuses a client that differs
                episode_end=str(
                    os.environ.get("PYRUALEAN_EPISODE_END") or self.cfg.get("episode_end") or "finish"
                ),
                duplex=duplex,
                duplex_config=dcfg,
            )
            self.results.append(
                {k: result.get(k) for k in ("status", "environment_success", "task", "robot")}
            )
            print(
                f"[Model] {task} layout {layout}: status {result.get('status')}, "
                f"success {result.get('environment_success')}  ({out})",
                flush=True,
            )
        finally:
            # whatever happened, the client must not wait for an action that will not come
            bridge.finish()
