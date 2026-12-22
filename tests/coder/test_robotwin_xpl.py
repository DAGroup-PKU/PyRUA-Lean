"""RoboTwin under its own evaluation client (XPolicyLab): the observation read as RoboDojo's, the
tools over a bridge, ``locate`` through a depth image of a rendered scene, the client wrapper's
hooks, the SAM3 service and the robot's prompt.  No simulator: a fake client renders boxes on
a table with a pinhole camera, the way RoboTwin's cameras see them."""

from __future__ import annotations

import importlib.util
import math
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

np = pytest.importorskip("numpy")

from pyrualean.coder._backend import EpisodeFinished, Ledger  # noqa: E402
from pyrualean.coder.hosts import robotwin_dojo_tools as tools  # noqa: E402
from pyrualean.coder.hosts import robotwin_kinematics as kin  # noqa: E402
from pyrualean.coder.hosts import robotwin_native as native  # noqa: E402
from pyrualean.coder.hosts import sam3_service  # noqa: E402
from pyrualean.coder.hosts.sam3_local import Segmented  # noqa: E402
from pyrualean.coder.robots import ROBOTS, get_adapter  # noqa: E402

TABLE = 0.7374
H, W = 240, 320
FY = (H / 2) / math.tan(math.radians(37.0) / 2)  # RoboTwin's D435: 37 degrees vertical
K = np.array([[FY, 0.0, W / 2], [0.0, FY, H / 2], [0.0, 0.0, 1.0]])
ADAPTER_DIR = (
    Path(__file__).resolve().parents[2]
    / "src/pyrualean/coder/integrations"
    / "xpolicylab"
    / "PyRUA_Lean_RoboTwin"
)


@pytest.fixture(autouse=True)
def _table():
    kin.configure(table_z=TABLE)
    yield
    kin.configure(table_z=0.74)


# -- a rendered scene --------------------------------------------------------------------------


def look_at(eye, target):
    """(RoboTwin's extrinsic_cv: world -> camera, OpenCV axes, 3 x 4; the camera's pose looking
    down its own -z with +y up, 4 x 4)."""

    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = (target - eye) / np.linalg.norm(target - eye)
    ref = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
    right = np.cross(f, ref)
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    r_cv = np.stack([right, down, f], axis=1)
    extrinsic = np.hstack([r_cv.T, (-r_cv.T @ eye)[:, None]])
    pose = np.eye(4)
    pose[:3, :3] = r_cv @ np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = eye
    return extrinsic, pose


class Box:
    def __init__(self, center, size, yaw_deg: float = 0.0) -> None:
        self.center = np.asarray(center, float)
        self.half = np.asarray(size, float) / 2
        a = math.radians(yaw_deg)
        self.rot = np.array(
            [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
        )

    def hit(self, eye: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        """The ray parameter of the first hit of every ray (inf for a miss)."""

        o = self.rot.T @ (eye - self.center)
        d = dirs @ self.rot
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-self.half - o) / d
            t2 = (self.half - o) / d
        near = np.nanmax(np.minimum(t1, t2), axis=1)
        far = np.nanmin(np.maximum(t1, t2), axis=1)
        return np.where((far >= near) & (near > 0), near, np.inf)


def render(extrinsic: np.ndarray, boxes: list[Box]) -> tuple[np.ndarray, np.ndarray]:
    """(z-depth in metres, index of the box each pixel shows or -1) of one camera."""

    r_cv = extrinsic[:, :3].T
    eye = -r_cv @ extrinsic[:, 3]
    cols, rows = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    rays = np.stack(
        [(cols - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1], np.ones_like(cols)], -1
    )
    dirs = rays.reshape(-1, 3) @ r_cv.T
    with np.errstate(divide="ignore"):
        t = np.where(dirs[:, 2] < 0, (TABLE - eye[2]) / dirs[:, 2], np.inf)
    which = np.full(len(t), -1)
    for index, box in enumerate(boxes):
        tb = box.hit(eye, dirs)
        closer = tb < t
        t[closer], which[closer] = tb[closer], index
    depth = np.where(np.isfinite(t), t, 0.0)  # rays of unit camera z: t is the z-depth
    return depth.reshape(H, W), which.reshape(H, W)


CAMERAS = {
    "cam_head": look_at((0.0, -0.62, 1.25), (0.0, -0.02, TABLE)),
    "cam_left_wrist": look_at((0.02, -0.05, TABLE + 0.40), (0.1, -0.05, TABLE)),
    "cam_right_wrist": look_at((0.5, 0.25, TABLE + 0.30), (0.45, 0.3, TABLE)),  # elsewhere
}
BACKGROUND = {"cam_head": 200, "cam_left_wrist": 190, "cam_right_wrist": 180}


class FakeClient:
    """RoboTwin's client behind a bridge, as the toolkit sees it (``BridgeEnv``'s interface):
    observations in XPolicyLab's format with what the adapter's client wrapper adds, ``qpos``
    actions as dicts.  Joints reach their targets in one action; a finger moves 60 % of the way
    per action and, closing, stops at ``block[arm]`` (half an object's width)."""

    def __init__(self, boxes: list[Box], depth_mm: bool = True, step_lim: int = 400) -> None:
        self.q = {arm: [0.0] * 6 for arm in kin.ARMS}
        self.grip = dict.fromkeys(kin.ARMS, 1.0)
        self.finger = {arm: [0.0442, 0.0442] for arm in kin.ARMS}
        self.block: dict[str, float] = {}
        self.count = 0
        self.step_lim = step_lim
        self.bridge = SimpleNamespace(over=None)
        self.actions: list[dict[str, Any]] = []
        self.vision: dict[str, Any] = {}
        self.masks: dict[int, np.ndarray] = {}
        for name, (extrinsic, _pose) in CAMERAS.items():
            depth, which = render(extrinsic, boxes)
            color = np.full((H, W, 3), BACKGROUND[name], np.uint8)
            color[which == 0] = (200, 30, 30)
            self.masks[BACKGROUND[name]] = which == 0
            self.vision[name] = {
                "color": color,
                "shape": (H, W),
                "depth": (depth * 1000.0).astype(np.float32) if depth_mm else depth,
                "intrinsic_matrix": K.astype(np.float32),
                "extrinsics_matrix": extrinsic.astype(np.float32),
            }
        self._obs: dict[str, Any] | None = None

    def get_obs(self) -> dict[str, Any]:
        if self._obs is None:
            state = {}
            for arm in kin.ARMS:
                state[f"{arm}_arm_joint_state"] = np.array(self.q[arm], np.float32)
                state[f"{arm}_ee_joint_state"] = np.array([self.grip[arm]], np.float32)
            measured = {}
            for arm in kin.ARMS:
                measured[f"{arm}_arm"] = list(self.q[arm])
                measured[f"{arm}_fingers"] = list(self.finger[arm])
            self._obs = {
                "instruction": "Lift the red block.",
                "state": state,
                "vision": self.vision,
                "additional_info": {
                    "frequency": 30,
                    "pyrualean": {
                        "step": self.count,
                        "step_limit": self.step_lim,
                        "task_name": "lift_block",
                        "seed": 100000,
                        "measured": measured,
                    },
                },
            }
        return self._obs

    def get_status(self) -> dict[str, Any]:
        status = {"step": self.count, "step_limit": self.step_lim}
        if self.bridge.over is not None:
            status["over"] = True
        return status

    def episode_over(self) -> bool:
        return self.bridge.over is not None

    def step(self, action: dict[str, Any]) -> tuple:
        assert set(action) == {
            "left_arm_joint_state",
            "left_ee_joint_state",
            "right_arm_joint_state",
            "right_ee_joint_state",
        }
        self.actions.append(action)
        self.count += 1
        for arm in kin.ARMS:
            self.q[arm] = [float(v) for v in action[f"{arm}_arm_joint_state"]]
            (command,) = action[f"{arm}_ee_joint_state"]
            self.grip[arm] = float(command)
            goal = tools.SCALE_LO + float(command) * (tools.SCALE_HI - tools.SCALE_LO)
            goal = min(max(goal, 0.0), 0.0442)
            for i, now in enumerate(self.finger[arm]):
                new = now + 0.6 * (goal - now)
                if abs(new - goal) < 2e-4:
                    new = goal
                if arm in self.block and goal < now:
                    new = max(new, self.block[arm])
                self.finger[arm][i] = new
        self._obs = None
        ended = self.count >= self.step_lim
        return self.get_obs(), 0.0, ended, {"status": self.get_status()}


class FakeSam3:
    """SAM3 that knows which pixels of each camera show the red block."""

    def __init__(self, masks: dict[int, np.ndarray]) -> None:
        self.masks = masks
        self.prompts: list[str] = []

    def segment(self, image, *, text_prompt=None, point=None, min_score=0.2) -> Segmented:
        self.prompts.append(text_prompt)
        mask = self.masks[int(np.asarray(image)[0, 0, 0])]
        if "red" not in str(text_prompt) or not mask.any():
            return Segmented(False, score=0.05, reason="no match")
        return Segmented(True, score=0.93, box=[0.0, 0.0, 1.0, 1.0], mask=mask)


BLOCK = Box((0.1, -0.05, TABLE + 0.025), (0.05, 0.05, 0.05), yaw_deg=30.0)


def _toolkit(tmp_path: Path, **kwargs: Any) -> tuple[native.RobotwinToolkit, FakeClient]:
    client = FakeClient([BLOCK], **kwargs)
    toolkit = native.RobotwinToolkit(client, FakeSam3(client.masks), tmp_path)
    return toolkit, client


# -- the observation ---------------------------------------------------------------------------


def test_camera_pose_and_world_map_invert_robotwins_projection():
    extrinsic, pose = CAMERAS["cam_head"]
    assert native.camera_pose(extrinsic) == pytest.approx(pose, abs=1e-9)
    depth, which = render(extrinsic, [BLOCK])
    world = native.world_map(depth, K, pose)
    table = which == -1
    assert np.nanmax(np.abs(world[table][:, 2] - TABLE)) < 1e-6
    top = world[which == 0]
    assert np.nanmax(top[:, 2]) == pytest.approx(TABLE + 0.05, abs=1e-6)
    in_mm = np.round(depth * 1000).astype(np.uint16)
    assert native.depth_metres(in_mm) == pytest.approx(depth, abs=6e-4)
    assert native.depth_metres(depth) is not None and np.allclose(native.depth_metres(depth), depth)


def test_the_observation_reads_as_robodojos():
    client = FakeClient([BLOCK])
    client.q["right"] = [0.3, 2.0, 1.5, -0.4, 0.2, 0.1]
    client.finger["left"] = [0.0, 0.0]
    obs = native.normalise(client.get_obs())
    state = obs["state"]
    assert state["right_arm_joint_state"] == pytest.approx(client.q["right"])
    pose = kin.fk("right", client.q["right"])
    assert state["right_ee_pose"][:3] == pytest.approx(pose[:3, 3])
    assert kin.rot_from_quat(state["right_ee_pose"][3:]) == pytest.approx(pose[:3, :3], abs=1e-6)
    assert state["left_ee_joint_state"] == 0.0 and state["right_ee_joint_state"] == 1.0
    assert len(state["qpos_target14"]) == 14 and state["qpos_target14"][6] == 1.0
    head = obs["vision"]["cam_head"]
    assert head["shape"] == [H, W, 3] and head["color"].dtype == np.uint8
    assert head["extrinsic_matrix"] == pytest.approx(CAMERAS["cam_head"][1], abs=1e-5)
    assert float(np.median(head["depth"])) < 2.0  # metres
    assert obs["instruction"] == "Lift the red block." and obs["status"]["step_limit"] == 400


def test_what_the_stock_client_does_not_send_is_named():
    client = FakeClient([BLOCK])
    raw = client.get_obs()
    assert native.lacking(raw) == []
    del raw["additional_info"]["pyrualean"]
    raw["vision"]["cam_head"].pop("depth")
    lacks = native.lacking(raw)
    assert "depth image" in lacks and "measured joint positions" in lacks
    assert "step count and limit" in lacks
    with pytest.raises(RuntimeError, match="robotwin_client.py"):
        native.RobotwinToolkit(SimpleNamespace(get_obs=lambda: raw), None, Path("."))


# -- the tools over the client -----------------------------------------------------------------


def test_locate_measures_the_block_through_the_depth_image(tmp_path):
    toolkit, client = _toolkit(tmp_path)
    assert toolkit.table_z == pytest.approx(TABLE, abs=5e-4) and kin.TABLE_Z == toolkit.table_z
    out = toolkit.execute_tool("locate", {"text_prompt": "red block"})
    assert out["found"] and out["camera"] == "cam_head"
    assert out["center_xyz"] == pytest.approx(BLOCK.center.tolist(), abs=0.004)
    assert out["top_z"] == pytest.approx(TABLE + 0.05, abs=0.002)
    assert out["height_m"] == pytest.approx(0.05, abs=0.003)
    assert out["length_m"] == pytest.approx(0.05, abs=0.006)
    assert out["width_m"] == pytest.approx(0.05, abs=0.006)
    assert out["views"] == 2  # the head camera and the left wrist camera see it; the right not
    near = toolkit.execute_tool("locate", {"text_prompt": "red block", "camera": "cam_left_wrist"})
    assert near["center_xyz"] == pytest.approx(BLOCK.center.tolist(), abs=0.003)
    assert toolkit.execute_tool("locate", {"text_prompt": "blue cup"})["found"] is False
    assert client.count == 0  # perception takes no action


def test_back_project_reads_the_depth_at_a_pixel(tmp_path):
    toolkit, client = _toolkit(tmp_path)
    rows, cols = np.nonzero(client.masks[BACKGROUND["cam_head"]])
    row, col = int(np.median(rows)), int(np.median(cols))
    seen = toolkit.execute_tool("back_project", {"row": row, "col": col})
    assert seen["surface"] == "object"
    assert seen["world_xyz"][2] > TABLE + 0.004
    assert seen["depth_m"] == pytest.approx(
        float(client.vision["cam_head"]["depth"][row, col]) / 1000.0, abs=1e-4
    )
    table = toolkit.execute_tool("back_project", {"row": 230, "col": 20})
    assert table["surface"] == "table" and table["world_xyz"][2] == pytest.approx(TABLE, abs=0.003)


def test_motions_are_qpos_actions_one_at_a_time_and_recorded(tmp_path):
    toolkit, client = _toolkit(tmp_path)
    out = toolkit.execute_tool(
        "move_pose", {"xyz": [0.1, -0.05, TABLE + 0.12], "arm": "right", "pitch": 90}
    )
    result = out["log"]["result"]
    assert result["reached"] and result["path"] == "line"
    assert result["steps_used"] == client.count == len(client.actions) > 1
    assert all(a["left_arm_joint_state"] == [0.0] * 6 for a in client.actions)  # held
    assert out["step"] == 1 and not out["truncated"] and not out["terminated"]
    assert (tmp_path / "steps" / "0001" / "cam_head.png").is_file()
    cameras = out["state"]["cameras"]
    assert cameras["cam_head"]["has_depth"] and len(cameras["cam_head"]["extrinsic_matrix"]) == 4
    client.block["right"] = 0.025
    grip = toolkit.execute_tool("grip", {"arm": "right", "gripper": 1})["log"]["result"]
    assert grip["holding"] and grip["width_m"] == pytest.approx(0.05, abs=0.001)
    assert grip["status"] == {"step": client.count, "step_limit": 400}
    home = toolkit.execute_tool("home", {"arm": "right"})["log"]["result"]
    assert home["reached"] and client.q["right"] == pytest.approx([0.0] * 6, abs=1e-6)


def test_the_budget_and_the_verdict_are_the_clients(tmp_path):
    toolkit, client = _toolkit(tmp_path, step_lim=3)
    out = toolkit.execute_tool(
        "move_pose", {"xyz": [0.1, -0.05, TABLE + 0.12], "arm": "right", "pitch": 90}
    )
    assert out["log"]["result"]["steps_used"] == 3 and out["truncated"]
    assert (
        toolkit.execute_tool("grip", {"arm": "right", "gripper": 1})["log"]["result"]["steps_used"]
        == 0
    )
    toolkit2, client2 = _toolkit(tmp_path / "b")
    client2.bridge.over = {"success": True}
    out = toolkit2.execute_tool("grip", {"arm": "left", "gripper": 1})
    assert out["terminated"] and not out["truncated"] and toolkit2.solved()
    assert client2.count == 0  # nothing is taken once the client has ended the episode


# -- the robot -------------------------------------------------------------------------------


def test_the_robot_reads_the_toolkit_like_robodojos(tmp_path):
    from pyrualean.coder import robodojo as dojo
    from pyrualean.coder.robotwin_xpl import RobotwinXplRobot

    toolkit, client = _toolkit(tmp_path)
    robo = RobotwinXplRobot(native.RobotwinBackend(toolkit), ledger=Ledger())
    state = robo.state()
    assert state.step == 0 and state.task == "Lift the red block." and not state.truncated
    assert state.left.tcp_pos == pytest.approx((-0.3008, -0.1688, 0.942), abs=5e-4)
    assert state.left.gripper == pytest.approx(1.0)
    meta = robo.camera_meta("cam_head")
    assert {"shape", "intrinsic_matrix", "extrinsic_matrix"} <= set(meta)
    assert robo.artifact("cam_head.png")[:4] == b"\x89PNG"
    sight = robo.locate("red block")
    assert type(sight) is dojo.ObjectPose and not hasattr(sight, "views")
    assert sight.center_xyz == pytest.approx(tuple(BLOCK.center), abs=0.004)
    move = robo.move_to([0.1, -0.05, TABLE + 0.12], arm="right", pitch=90)
    assert type(move) is dojo.Move and move.reached
    client.bridge.over = {"success": True}
    robo.set_gripper("right", robo.CLOSE)
    assert robo._reported_success()  # the host reads the client's verdict; no result says it
    with pytest.raises(EpisodeFinished) as ended:
        robo.set_gripper("right", robo.OPEN)
    assert ended.value.reason == "truncated"


def test_the_robot_is_registered_and_its_reference_is_the_coder_apis():
    from pyrualean.coder.prompt import api_reference
    from pyrualean.coder.robodojo import RobodojoRobot
    from pyrualean.coder.robotwin_xpl import RobotwinXplRobot

    assert "robotwin_xpl" in ROBOTS
    adapter = get_adapter("robotwin_xpl")
    assert (
        adapter.host == "pyrualean.coder.hosts.xpolicylab_robotwin"
        and adapter.robot_cls is RobotwinXplRobot
    )
    assert issubclass(RobotwinXplRobot, RobodojoRobot)
    text = api_reference(RobotwinXplRobot)
    assert text == api_reference(RobodojoRobot) and text.startswith("class Robot\n")
    assert "RoboTwin" not in text and "0.765" not in text
    assert "robo.done" not in text and "views" not in text


# -- the client wrapper (integrations/xpolicylab/PyRUA_Lean_RoboTwin/robotwin_client.py) -----


def _client_module():
    spec = importlib.util.spec_from_file_location(
        "pyrualean_robotwin_client", ADAPTER_DIR / "robotwin_client.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _script(calls: list) -> SimpleNamespace:
    """The functions of RoboTwin's eval_policy_xpolicylab.py the wrapper replaces."""

    def obs(observation, **kwargs):
        return {"state": {}, "additional_info": {"frequency": 30}}

    def build_policy_client(usr_args):
        answers = iter(usr_args["answers"])
        return SimpleNamespace(call=lambda func_name=None, obs=None: next(answers))

    def load_task_args(usr_args):
        return {
            "camera": {"head_camera_type": "D435", "wrist_camera_type": "D435"},
            "data_type": {"rgb": True, "depth": False},
            "task_config": "demo_randomized",
            "eval_video_log": True,
        }, "aloha-agilex"

    return SimpleNamespace(
        robotwin_obs_to_xpolicylab=obs,
        build_policy_client=build_policy_client,
        load_task_args=load_task_args,
        get_camera_config=lambda name: {
            "D435": {"h": 240, "w": 320},
            "Large_D435": {"h": 480, "w": 640},
        }[name],
        build_instruction=lambda args, info, kind, test_num, seed: f"n={test_num}",
        prepare_policy_case=lambda client, task, seed, instruction, action_type: calls.append(
            ("prepare", seed)
        ),
        eval_remote_policy=lambda task, env, args, client, st_seed, **kw: calls.append(
            ("eval", st_seed)
        ),
        class_decorator=lambda task_name: SimpleNamespace(
            play_once=lambda: {}, check_success=lambda: False, plan_success=True
        ),
    )


def _robot():
    def entity(q):
        joints = [f"j{i}" for i in range(len(q))]
        return SimpleNamespace(
            get_qpos=lambda: list(q), get_active_joints=lambda: list(joints)
        ), joints

    left, lj = entity([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.0442, 0.0441])
    right, rj = entity([0.0] * 6 + [0.0, 0.0])
    return SimpleNamespace(
        left_entity=left,
        right_entity=right,
        left_arm_joints=lj[:6],
        right_arm_joints=rj[:6],
        left_gripper=[(lj[6], 1.0, 0.0), (lj[7], 1.0, 0.0)],
        right_gripper=[(rj[6], 1.0, 0.0), (rj[7], 1.0, 0.0)],
    )


def test_the_client_wrapper_adds_what_the_program_needs(monkeypatch):
    for name in (
        "PYRUALEAN_ROBOTWIN_DEPTH",
        "PYRUALEAN_ROBOTWIN_CAMERAS",
        "PYRUALEAN_ROBOTWIN_VIDEO",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYRUALEAN_EPISODE_END", "evaluator")  # RoboTwin's own protocol
    monkeypatch.setenv("PYRUALEAN_ROBOTWIN_START_SEED", "100003")
    monkeypatch.setenv("PYRUALEAN_ROBOTWIN_INSTRUCTION_COUNT", "100")
    module = _client_module()
    calls: list = []
    script = _script(calls)
    module.install(script)

    args, _ = script.load_task_args({})
    assert args["data_type"]["depth"] is True
    assert args["camera"] == {"head_camera_type": "Large_D435", "wrist_camera_type": "Large_D435"}
    assert (args["head_camera_h"], args["head_camera_w"]) == (480, 640)
    assert script.build_instruction(args, {}, "unseen", 1, 100003) == "n=100"

    script.eval_remote_policy("click_bell", None, args, None, 100000)
    assert calls == [("eval", 100003)]
    script.prepare_policy_case(None, "click_bell", 100003, "Press the bell.", "joint")
    with pytest.raises(SystemExit) as stopped:
        script.prepare_policy_case(None, "click_bell", 100004, "Press the bell.", "joint")
    assert stopped.value.code == 3

    task_env = SimpleNamespace(take_action_cnt=7, step_lim=400, eval_success=False, robot=_robot())
    out = script.robotwin_obs_to_xpolicylab(
        {}, instruction="x", env_idx=0, frequency=30, task_env=task_env
    )
    info = out["additional_info"]["pyrualean"]
    assert (info["step"], info["step_limit"], info["seed"], info["task_name"]) == (
        7,
        400,
        100003,
        "click_bell",
    )
    assert info["task_config"] == "demo_randomized"
    assert info["measured"]["left_arm"] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert info["measured"]["left_fingers"] == pytest.approx([0.0442, 0.0441])

    # a seed RoboTwin's expert cannot solve is still evaluated; the verdict is reported
    expert = SimpleNamespace(plan_success=False, solved=False)
    expert.play_once = lambda: {"info": {"{A}": "bell"}}
    expert.check_success = lambda: expert.solved
    made = script.class_decorator("click_bell")
    assert made is not None
    kept = module.keep_pinned_seed(expert)
    assert kept.play_once() == {"info": {"{A}": "bell"}} and kept.plan_success is True
    assert kept.check_success() is True  # the expert check reads as passed, once ...
    assert kept.check_success() is False  # ... every later check is RoboTwin's own
    expert.solved = True
    assert kept.check_success() is True
    status = module.status(SimpleNamespace(take_action_cnt=0, step_lim=400, robot=_robot()))
    assert status["expert_ok"] is False
    assert "task_facts" not in status  # the evaluator protocol: the status is as it was

    wait = [{"pyrualean": "wait"}]
    action = [{"left_arm_joint_state": [0.0] * 6}]
    client = script.build_policy_client({"answers": [wait, wait, action, wait, []]})
    assert client.call(func_name="get_action") == action
    assert client.call(func_name="get_action") == [{}]  # the program has finished ...
    assert task_env.take_action_cnt == task_env.step_lim  # ... and the episode ends there


# -- the SAM3 service ------------------------------------------------------------------------


def test_the_sam3_service_answers_like_the_model_in_process():
    mask = np.zeros((48, 64), bool)
    mask[10:20, 30:41] = True

    class Model:
        def segment(self, image, *, text_prompt=None, point=None, min_score=0.2):
            if point is not None:
                return Segmented(True, score=0.5, box=None, mask=mask & (np.arange(64) > point[1]))
            if text_prompt == "nothing":
                return Segmented(False, score=0.1, reason="top score 0.100 is below min_score")
            return Segmented(True, score=0.9, box=[30.0, 10.0, 40.0, 19.0], mask=mask)

    server = sam3_service.serve(Model(), "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        remote = sam3_service.Remote(f"127.0.0.1:{server.server_address[1]}")
        assert remote.healthy()
        image = np.zeros((48, 64, 3), np.uint8)
        found = remote.segment(image, text_prompt="red block")
        assert found.found and found.score == 0.9 and found.box == [30.0, 10.0, 40.0, 19.0]
        assert np.array_equal(found.mask, mask)
        assert not remote.segment(image, text_prompt="nothing").found
        by_point = remote.segment(image, point=[15, 35])
        assert by_point.mask.sum() == mask[:, 36:].sum()
        with pytest.raises(ValueError):
            remote.segment(image, text_prompt="x", point=[1, 1])
    finally:
        server.shutdown()
        server.server_close()
    packed = sam3_service.pack_mask(mask)
    assert np.array_equal(sam3_service.unpack_mask(packed["shape"], packed["mask"]), mask)


def test_under_finish_the_client_reports_open_laptops_arm_only():
    """``task_facts``: the arm open_laptop's check measures, under finish; nothing for other
    tasks.
    """

    module = _client_module()
    module._SEEN.clear()
    module._SEEN.update(episode_end="finish", task_name="open_laptop", seed=100000)
    env = SimpleNamespace(take_action_cnt=3, step_lim=400, robot=_robot(), arm_tag="right")
    status = module.status(env)
    assert status["task_facts"] == {"arm_tag": "right"} and status["episode_end"] == "finish"
    module._SEEN["task_name"] = "lift_pot"
    assert "task_facts" not in module.status(env)
    module._SEEN.update(episode_end="evaluator", task_name="open_laptop")
    assert "task_facts" not in module.status(env)
    module._SEEN.clear()


# -- the kinematics and the table behind the tools --------------------------------------------

#: (the twelve measured arm joints, left and right reported end-effector poses [x, y, z, w, qx,
#: qy, qz]) from RoboTwin's simulator: the start and five poses far from it.
RECORDED = [
    (
        [0.0] * 12,
        [-0.2979, -0.3138, 0.942, 0.7, 0.0, 0.0, 0.7141],
        [0.3064, -0.3128, 0.941, 0.7036, 0.0, 0.0, 0.7106],
    ),
    (
        [-0.79447, 2.48029, 2.19678, -1.22513, -0.01493, -0.77392, 0.0, -0.0, 1e-05, 0.0, 0.0, 0.0],
        [0.0424, -0.06267, 0.9344, 0.51821, -0.49521, 0.47459, 0.51087],
        [0.30643, -0.3128, 0.941, 0.70356, -0.0, -1e-05, 0.71063],
    ),
    (
        [-0.67364, 1.96199, 0.92281, 1.27843, -0.98988, 0.09589]
        + [0.73347, 2.04114, 0.89555, 1.24099, 0.73316, 0.02996],
        [-0.08672, -0.09705, 0.96401, 0.56494, 0.01486, -0.07965, 0.82114],
        [0.0541, -0.11842, 0.92594, 0.69334, 0.05762, 0.00123, 0.7183],
    ),
    (
        [0.0, -0.0, 1e-05, 0.0, 0.0, 0.0, 0.73043, 2.59184, 2.68825, 0.21256, 1.70477, -0.2012],
        [-0.29792, -0.3138, 0.942, 0.7, -0.0, -1e-05, 0.71414],
        [-0.04892, 0.0028, 1.12205, 0.94779, 0.04622, 0.02985, 0.31412],
    ),
    (
        [-0.3614, 2.59581, 2.2721, -1.25237, -0.01136, -0.35246, 0.0, -0.0, 1e-05, 0.0, 0.0, 0.0],
        [-0.13547, 0.05628, 0.89896, 0.48919, -0.50083, 0.49839, 0.51134],
        [0.30643, -0.3128, 0.941, 0.70356, -0.0, -1e-05, 0.71063],
    ),
    (
        [-0.84227, 2.45253, 0.81691, 1.64816, -0.81375, 0.01497, 0.0, -0.0, 1e-05, 0.0, 0.0, 0.0],
        [-0.04998, -0.1549, 0.80136, 0.70008, -4e-05, -0.00072, 0.71406],
        [0.30643, -0.3128, 0.941, 0.70356, -0.0, -1e-05, 0.71063],
    ),
]


def _pose(xyz, pitch, yaw, roll=0.0):
    t = np.eye(4)
    t[:3, :3] = kin.orientation(pitch, yaw, roll)
    t[:3, 3] = xyz
    return t


def test_fk_reproduces_the_poses_the_simulator_reported():
    for q, left, right in RECORDED:
        for arm, joints, pose in (("left", q[:6], left), ("right", q[6:], right)):
            t = kin.fk(arm, joints)
            assert np.linalg.norm(t[:3, 3] - pose[:3]) < 0.0005, (arm, joints)
            assert kin.rotation_error(t[:3, :3], kin.rot_from_quat(pose[3:])) < 0.1, (arm, joints)
    start = kin.fk("left", [0] * 6)
    assert kin.angles(start[:3, :3]) == pytest.approx((0, 1.15, 0), abs=0.1)  # level, away
    # RoboTwin's own "TCP" is 0.12 m out; the coder API's grasp point 0.145 m (RoboDojo's)
    assert kin.tcp(start, kin.NATIVE_TCP_OFFSET) == pytest.approx(
        (-0.3003, -0.1938, 0.942), abs=5e-4
    )
    assert kin.tcp(start) == pytest.approx((-0.3008, -0.1688, 0.942), abs=5e-4)


def test_the_angles_are_robodojos_convention():
    from pyrualean.coder.robodojo import gripper_angles

    rng = np.random.default_rng(3)
    for _ in range(100):
        pitch, yaw, roll = rng.uniform(-85, 85), rng.uniform(-179, 179), rng.uniform(-179, 179)
        rot = kin.orientation(pitch, yaw, roll)
        assert kin.angles(rot) == pytest.approx((pitch, yaw, roll), abs=1e-6)
        assert gripper_angles(kin.quat_wxyz(rot)) == pytest.approx((pitch, yaw, roll), abs=1e-4)
    # measured in the simulator: quaternion [0.5, -0.5, 0.5, 0.5] points straight down with the
    # fingers along x, [0.7071, 0, 0.7071, 0] straight down with the fingers along y
    assert kin.quat_wxyz(kin.orientation(90, 0, 0)) == pytest.approx(
        (0.5, -0.5, 0.5, 0.5), abs=1e-6
    )
    side = kin.orientation(90, 90, 0)
    assert side[:, 0] == pytest.approx((0, 0, -1), abs=1e-9)
    assert abs(side[:, 1] @ (0.0, 1.0, 0.0)) == pytest.approx(1.0)


def test_ik_solves_top_grasps_where_robotwin_puts_its_objects():
    for arm, x in (("left", -0.2), ("right", 0.2)):
        for y in (-0.2, -0.08, 0.05):
            for yaw in (0.0, 45.0, 90.0):
                target = _pose((x, y, TABLE + 0.03), 90, yaw)
                res = kin.best_solution(arm, target, [0.0] * 6)
                assert res.ok and not res.collides, (arm, y, yaw, res)
                end = kin.fk(arm, res.q)
                assert np.linalg.norm(kin.tcp(end) - target[:3, 3]) < 0.002
                assert kin.rotation_error(end[:3, :3], target[:3, :3]) < 1.0


def test_line_path_keeps_the_grasp_point_on_the_line():
    above = kin.best_solution("right", _pose((0.25, -0.1, TABLE + 0.16), 90, 0), [0.0] * 6)
    q0 = above.q
    p0 = kin.tcp(kin.fk("right", q0))
    target = _pose(p0 + np.array([0.0, 0.04, -0.12]), 90, 0)
    ways, why = kin.line_path("right", q0, target)
    assert why is None and len(ways) == math.ceil(float(np.linalg.norm([0.04, 0.12])) / 0.02)
    points = [kin.tcp(kin.fk("right", q)) for q in ways]
    direction = (target[:3, 3] - p0) / np.linalg.norm(target[:3, 3] - p0)
    for prev, point in zip([p0, *points], points, strict=False):
        assert np.linalg.norm(point - prev) <= 0.0205
        off = (point - p0) - ((point - p0) @ direction) * direction
        assert np.linalg.norm(off) < 0.003
    assert np.linalg.norm(points[-1] - target[:3, 3]) < 0.002


def test_the_table_is_where_the_scene_has_it():
    low = _pose((0.25, -0.1, TABLE + 0.010), 90, 0)  # fingertips 1 mm under the table top
    res = kin.best_solution("right", low, [0.0] * 6)
    assert not res.ok or res.collides
    ok = kin.best_solution("right", _pose((0.25, -0.1, TABLE + 0.016), 90, 0), [0.0] * 6)
    assert ok.ok and not ok.collides
    kin.configure(table_z=0.71)  # a lower table: the same height is now clear of it
    assert not kin.best_solution("right", low, [0.0] * 6).collides
    with pytest.raises(ValueError):
        kin.configure(table_z=0.9)
    assert kin.clearance_violations("right", [0.0] * 6) == []


def test_the_table_height_is_the_dominant_plane_not_the_median():
    rng = np.random.default_rng(0)
    world = np.full((240, 320, 3), np.nan)
    world[..., 2] = TABLE + rng.normal(0, 0.0005, (240, 320))
    world[:150, :, 2] = 0.0  # the floor beyond the table's edge fills most of the picture
    world[150:180, 100:200, 2] = TABLE + 0.08  # an object
    assert float(np.nanmedian(world[..., 2])) < 0.1
    assert tools.table_height_of(world) == pytest.approx(TABLE, abs=0.001)


def test_on_robot_marks_the_arms_and_the_open_fingers():
    state = {
        "arm_qpos_real12": [0.0] * 12,
        "left_finger_qpos": [0.0442, 0.0442],
        "right_finger_qpos": [0.0442, 0.0442],
    }
    pose = kin.fk("left", [0.0] * 6)
    tip = pose[:3, 3] + pose[:3, 0] * 0.15 + pose[:3, 1] * (tools.FINGER_HALF_THICK_M + 0.0442)
    far = np.array([0.0, 0.1, TABLE + 0.02])
    hit = tools.on_robot(state, np.array([pose[:3, 3], tip, far]))
    assert hit.tolist() == [True, True, False]
