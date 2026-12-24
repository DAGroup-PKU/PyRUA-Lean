"""Chansey client contract and optional real HTTP tests (see eval/chansey/README.md)."""

import json
import os
import threading
import time
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from pyrualean import play
from pyrualean._backend import ToolError
from pyrualean.hosts import chansey, robodojo_native
from pyrualean.hosts import xpolicylab_robodojo as host
from pyrualean.qwen_layout import format_tool_call

PINS = Path(__file__).resolve().parents[1] / "eval/chansey/fake.json"
MUJOCO = PINS.with_name("mujoco.json")
CELL = host.Cell("arx_x5", "stack_blocks", 3)
SPEC = json.loads(PINS.read_text())
HEALTH = dict(
    protocol=1,
    environments=["robodojo"],
    backend="fake",
    ready=True,
    draining=False,
    revisions=SPEC["revisions"],
    capacity={"available": 0},
)
IDENTITY = dict(
    protocol=1,
    attempt_id="a",
    session_id="a" * 32,
    environment="robodojo",
    episode_end="finish",
    **{k: SPEC[k] for k in ("cell", "revisions")},
)
VERDICT = dict(
    **IDENTITY,
    steps=3,
    over=True,
    solved_at_end=True,
    score=1,
    first_solved_step=2,
    official={"layout_id": 3, "score": 1, "success": True},
)


@pytest.mark.parametrize(
    "change",
    [
        {"solved_at_end": None},
        {"solved_at_end": 1},
        {"first_solved_step": True},
        {"first_solved_step": 4},
        {"first_solved_step": None},
        {"score": 0.99},
        {"over": False},
        {"steps": 1},
        {"attempt_id": "other"},
        {"session_id": "b" * 32},
        {"revisions": {}},
        {"cell": dict(SPEC["cell"], layout_set=False)},
        {"official": None},
        {"official": dict(VERDICT["official"], layout_id=4)},
        {"official": dict(VERDICT["official"], success=False)},
        {"official": dict(VERDICT["official"], score=False)},
    ],
)
def test_reject_stale_or_unverified_evidence(change):
    chansey._evidence(VERDICT, IDENTITY, 3, "robodojo")
    with pytest.raises(chansey.ChanseyError):
        chansey._evidence({**VERDICT, **change}, IDENTITY, 3, "robodojo")


@pytest.mark.parametrize(
    "url",
    [
        "http://robot",
        "http://127.0.0.1@remote",
        "https://user:secret@robot",
        "https://robot/?token=x",
        "https://robot",
        "file:///tmp",
    ],
)
def test_credentials_and_endpoint(url):
    with pytest.raises((ValueError, chansey.ChanseyError)):
        chansey.Endpoint(url, PINS).connect()


@pytest.mark.parametrize(
    "change",
    [
        {"protocol": True},
        {"protocol": 2},
        {"backend": "robodojo"},
        {"ready": False},
        {"draining": True},
        {"revisions": {}},
    ],
)
def test_readiness(change):
    with httpx.Client(
        base_url="http://test",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={**HEALTH, **change})),
    ) as client:
        with pytest.raises(chansey.ChanseyError):
            chansey._health(client, SPEC)


def test_uncertain_delivery_binds_arguments_and_prevents_new_motion(monkeypatch):
    bodies = []
    args = {"arm": "left"}

    def respond(req):
        bodies.append(req.content)
        args.update(arm="right")
        raise httpx.ReadError("sensitive server message")

    monkeypatch.setattr(
        chansey.Endpoint,
        "connect",
        lambda self: httpx.Client(base_url=self.url, transport=httpx.MockTransport(respond)),
    )
    backend = chansey.RemoteBackend(chansey.Endpoint("http://127.0.0.1", PINS), CELL, 0)
    backend._bind(IDENTITY)
    for _ in range(2):
        with pytest.raises(chansey.ChanseyError, match="transport failed|interrupted"):
            backend.execute_tool("home", args)
    assert len(bodies) == 3 and len(set(bodies)) == 1
    assert json.loads(bodies[0])["arguments"] == {"arm": "left"}
    with pytest.raises(chansey.ChanseyError):
        backend.conclude()
    backend._client.close()


@pytest.fixture
def remote(tmp_path, monkeypatch):
    # The fake worker imports PyRUA test scenes from its subprocess search path.
    pytest.importorskip("chansey", reason="optional standalone Chansey checkout")
    from chansey.server import Server
    from chansey.sessions import Config, Manager

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.chdir(tmp_path)
    cfg = Config(tmp_path / "ledger", tmp_path / "workers")
    manager = Manager(cfg)
    with Server(("127.0.0.1", 0), manager) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        endpoint = chansey.Endpoint(f"http://127.0.0.1:{server.server_port}", PINS)
        try:
            yield endpoint, manager
            assert endpoint.health()["capacity"]["available"] == 1
        finally:
            server.shutdown()
            thread.join()


def test_remote_native_parity_and_lost_reply(remote, tmp_path, monkeypatch):
    import test_robodojo_xpl as scene

    endpoint, manager = remote
    world = scene.DepthScene([scene.CUBE])
    local = robodojo_native.NativeToolkit(world, scene.Segmenter(world), tmp_path)
    native = host.make_backend(local)
    backend = chansey.RemoteBackend(endpoint, CELL, 0, "parity").reset()
    try:
        assert endpoint.health()["capacity"]["available"] == 0
        with pytest.raises(chansey.ChanseyError, match="409"):
            chansey.RemoteBackend(endpoint, CELL, 0, "parity").reset()
        card = backend.dump_card(tmp_path / "remote")
        expected = host.dump_card(local, CELL, tmp_path)
        assert play.build_prompt(card) == play.build_prompt(expected)
        assert [Path(p).read_bytes() for p in card.images.values()] == [
            Path(p).read_bytes() for p in expected.images.values()
        ]
        original = backend._client.send
        lost = []

        def lose_motion_reply(request, **kwargs):
            response = original(request, **kwargs)
            if b"move_pose" in request.content and not lost:
                lost.append(request.content)
                response.close()
                raise httpx.ReadError("after delivery")
            return response

        monkeypatch.setattr(backend._client, "send", lose_motion_reply)
        for name, args in [
            ("locate", {"text_prompt": "the cube"}),
            ("segment", {"text_prompt": "the cube"}),
            ("back_project", {"row": 210, "col": 310}),
            ("move_pose", {"arm": "right", "xyz": [0.25, 0, 0.95], "pitch": 45}),
            ("view_env_state", {"step": 0}),
            ("view_env_state", {"step": -1}),
            ("view_env_state", {"step": 99}),
            ("grip", {"arm": "right", "gripper": -1}),
            ("home", {"arm": "both"}),
        ]:
            assert backend.execute_tool(name, args) == json.loads(json.dumps(native.execute_tool(name, args)))
            assert backend.env_steps() == native.env_steps()
        assert lost and backend.env_steps() > 3
        assert len(next(iter(manager.sessions.values())).calls) == 9
        for step in (-2, -1, 0, 1):
            assert backend.artifact("cam_head.png", step) == native.artifact("cam_head.png", step)
        with pytest.raises(FileNotFoundError):
            backend.artifact("../token")
        with pytest.raises(ToolError):
            backend.execute_tool("grip", {"arm": "bad"})
        backend.conclude()
        backend.conclude()
        assert not backend.solved()
    finally:
        backend.close()


def episode(endpoint, out, calls, *, attempt_id=None, **options):
    prompts = []
    replies = iter(calls)

    def post(url, body, timeout_s):
        prompts.append(json.dumps(body))
        name, arguments = next(replies)
        message = {"role": "assistant", "content": format_tool_call(name, arguments)}
        return 200, {"choices": [{"message": message, "finish_reason": "stop"}]}

    result = play.play_episode(
        CELL,
        out,
        robot="robodojo_xpl",
        model="scripted",
        base_url="http://fixture.invalid/v1",
        boot_options={"chansey": endpoint, "attempt_id": attempt_id},
        openai_options={"transport": post, "thinking": False},
        **options,
    )
    return result, prompts


@pytest.mark.parametrize(
    "verdict,claim", [(True, "failure"), (True, "success"), (False, "success"), (None, "success")]
)
def test_finish_and_checker_separation(remote, tmp_path, verdict, claim):
    endpoint, manager = remote
    manager.cfg.options["verdict"] = verdict
    code = """print(robo.locate('the cube').found, robo.move_to([.25, 0, .95], arm='right', pitch=45).reached)
robo.show()
print(hasattr(robo._backend, 'conclude'), hasattr(robo._backend, '_client'))"""
    result, prompts = episode(
        endpoint,
        tmp_path / "ep",
        [("python", {"code": code}), ("finish", {"status": claim, "summary": "done"})],
    )
    assert "True True" in prompts[-1] and "False False" in prompts[-1]
    assert "solved_at_end" not in prompts[-1] and "official" not in prompts[-1].split("True True")[-1]
    assert result["host"]["chansey"]["closed"]
    if verdict is None:
        assert result["status"] == "error" and "ending" not in result
    else:
        assert result["status"] == "completed" and result["env_steps"] > 1
        assert result["ending"]["solved_at_end"] is verdict
        assert result["ending"]["success"] is (verdict and claim == "success")


def test_call_budget_keeps_checker(remote, tmp_path):
    endpoint, manager = remote
    manager.cfg.options["verdict"] = True
    result, _ = episode(
        endpoint,
        tmp_path / "ep",
        [
            ("python", {"code": "print(1)"}),
            ("python", {"code": "print(2)"}),
            ("finish", {"status": "stuck", "summary": ""}),
        ],
        max_turns=1,
    )
    assert result["status"] == "call_budget"
    assert result["ending"]["solved_at_end"] and not result["ending"]["success"]


def test_renewal_and_cancel(remote):
    endpoint, manager = remote
    manager.cfg.idle = 1
    backend = chansey.RemoteBackend(endpoint, CELL, 0).reset()
    try:
        time.sleep(1.25)
        assert backend.seconds["renew"] > 0
        assert backend.execute_tool("view_env_state", {})["step"] == 0
        backend.cancel()
        with pytest.raises(chansey.ChanseyError):
            backend.execute_tool("home", {})
    finally:
        backend.close()


def test_interrupt_during_reset_recovers_session_id(remote):
    endpoint, manager = remote
    backend = chansey.RemoteBackend(endpoint, CELL, 0)
    errors = []

    def start():
        try:
            backend.reset()
        except chansey.ChanseyError as exc:
            errors.append(exc)

    thread = threading.Thread(target=start)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not manager.sessions:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        backend.cancel()
        thread.join(10)
        assert not thread.is_alive() and errors and backend.metadata["closed"]
    finally:
        backend.close()


def test_interrupt_before_reset_delivery(monkeypatch):
    requests = []

    def respond(req):
        if req.url.path == "/health":
            return httpx.Response(200, json=HEALTH)
        if req.method == "DELETE":
            assert req.url.path == "/sessions/" + IDENTITY["session_id"]
            return httpx.Response(200, json={"closed": True})
        requests.append(req.content)
        if len(requests) == 1:
            raise KeyboardInterrupt  # before the server reserved the attempt
        if len(requests) == 2:
            assert req.extensions["timeout"]["read"] < 10
            raise httpx.ReadTimeout("now booting")
        return httpx.Response(202, json={"status": "booting", "session_id": IDENTITY["session_id"]})

    monkeypatch.setattr(
        chansey.Endpoint,
        "connect",
        lambda self: httpx.Client(base_url=self.url, transport=httpx.MockTransport(respond)),
    )
    backend = chansey.RemoteBackend(chansey.Endpoint("http://127.0.0.1", PINS), CELL, 0)
    with pytest.raises(KeyboardInterrupt):
        backend.reset()
    assert len(requests) == 3 and len(set(requests)) == 1
    assert backend.metadata["closed"] and backend._client.is_closed


def test_cancellation_during_tool(remote, monkeypatch):
    endpoint, manager = remote
    backend = chansey.RemoteBackend(endpoint, CELL, 0).reset()
    active = threading.Event()
    released = threading.Event()
    errors = []
    worker = next(iter(manager.sessions.values())).worker
    original = worker.call

    def pause(message):
        active.set()
        released.wait(10)
        return original(message)

    def move():
        try:
            backend.execute_tool("home", {})
        except chansey.ChanseyError as exc:
            errors.append(exc)

    monkeypatch.setattr(worker, "call", pause)
    thread = threading.Thread(target=move)
    thread.start()
    try:
        assert active.wait(5)
        backend.cancel()
    finally:
        released.set()
        thread.join(10)
        backend.close()
    assert not thread.is_alive() and errors


def test_partial_card_failure_releases_session(remote, tmp_path, monkeypatch):
    endpoint, manager = remote
    monkeypatch.setattr(chansey.RemoteBackend, "artifact", lambda *args: b"corrupt")
    result, prompts = episode(endpoint, tmp_path / "ep", [])
    assert result["status"] == "boot_error" and not prompts
    assert result["host"]["chansey"]["closed"] and not manager.sessions


def test_cli_selects_remote_and_rejects_evaluator(tmp_path):
    parser, module = play.build_parser("robodojo_xpl")
    args = parser.parse_args(
        [
            "--task",
            CELL.task,
            "--seed",
            "3",
            "--out",
            str(tmp_path),
            "--chansey-url",
            "http://127.0.0.1:8090",
            "--chansey-pins",
            str(PINS),
        ]
    )
    options = module.boot_options(args)
    assert options["chansey"].manifest() == SPEC
    with pytest.raises(ValueError, match="episode_end=finish"):
        module.boot(module.cell_from_args(args), tmp_path, episode_end="evaluator", **options)


def test_cli_standalone_episode(remote, tmp_path, monkeypatch):
    from pyrualean import openai_runtime

    endpoint, manager = remote
    out = tmp_path / "standalone"
    reply = format_tool_call("finish", {"status": "success", "summary": "done"})

    def post(url, body, timeout_s):
        assert url == "http://policy.invalid/v1/chat/completions"
        message = {"role": "assistant", "content": reply}
        return 200, {"choices": [{"message": message, "finish_reason": "stop"}]}

    monkeypatch.setattr(openai_runtime, "httpx_transport", lambda key: post)
    args = [
        "--robot",
        "robodojo_xpl",
        "--task",
        CELL.task,
        "--seed",
        "3",
        "--eval-seed",
        "0",
        "--chansey-url",
        endpoint.url,
        "--chansey-pins",
        str(PINS),
        "--attempt-id",
        "standalone",
        "--out",
        str(out),
        "--base-url",
        "http://policy.invalid/v1",
    ]
    assert play.main(args) == 0
    result = json.loads((out / "result.json").read_text())
    request = json.loads((out / "host.json").read_text())
    metadata = result["host"]["chansey"]
    assert result["status"] == "completed" and result["ending"]["success"] is False
    assert result["max_episode_steps"] == metadata["max_env_steps"]
    assert metadata["closed"] and not manager.sessions
    assert request["attempt_id"] == "standalone" and "client_id" in request
    assert request.items() <= metadata["evidence"].items()


def test_tls_auth_and_revision_preflight(tmp_path, monkeypatch):
    import shutil
    import ssl
    import subprocess

    pytest.importorskip("chansey")
    from chansey.server import Server
    from chansey.sessions import Config, Manager

    openssl = shutil.which("openssl", path="/usr/bin") or shutil.which("openssl")
    if not openssl:
        pytest.skip("test certificate requires openssl")
    cert, key = tmp_path / "cert", tmp_path / "key"
    subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-keyout",
            key,
            "-out",
            cert,
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=DNS:localhost",
        ],
        check=True,
        capture_output=True,
    )
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, key)
    token = "dummy_token_" * 3
    cfg = Config(tmp_path / "ledger", tmp_path / "work")
    manager = Manager(cfg)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    with Server(("127.0.0.1", 0), manager, {"test": token}, tls) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            endpoint = chansey.Endpoint(f"https://localhost:{server.server_port}", PINS, tmp_path)
            (tmp_path / "token").write_text(token)
            assert endpoint.health()["ready"] and token not in repr(endpoint)
            cfg.revisions = {"fixture": "unknown"}
            with pytest.raises(chansey.ChanseyError, match="revisions"):
                chansey.RemoteBackend(endpoint, CELL, 0).reset()
            assert not list(cfg.ledger.iterdir())
            (tmp_path / "token").write_text("b" * 32)
            with pytest.raises(chansey.ChanseyError, match="401"):
                endpoint.health()
            with pytest.raises(chansey.ChanseyError, match="transport"):
                chansey.Endpoint(f"https://127.0.0.1:{server.server_port}", PINS, tmp_path).health()
        finally:
            server.shutdown()
            thread.join()


def test_pending_motion_and_conclusion_use_the_same_request(monkeypatch):
    sent = []
    results = iter(
        [
            (202, {"status": "in_progress"}),
            (200, {"result": {}, "steps": 0, "over": False}),
            (202, {"status": "in_progress"}),
            (200, VERDICT),
        ]
    )

    def post(request):
        sent.append((request.url.path, request.content))
        code, reply = next(results)
        return httpx.Response(code, json=reply)

    monkeypatch.setattr(chansey.time, "sleep", lambda _: None)
    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(post)) as client:
        body = {"name": "home", "arguments": {}, "request_id": "one"}
        assert chansey._request(client, "POST", "/s/tool", body)["steps"] == 0
        assert chansey._request(client, "POST", "/s/conclude") == VERDICT
    assert sent[0] == sent[1] and sent[2] == sent[3]


def test_checker_fields_never_enter_observations():
    with pytest.raises(chansey.ChanseyError):
        chansey._observation({"log": {"result": {"status": {"first_solved_step": 2}}}})
    chansey._observation({"found": True, "score": 0.9})  # SAM3 confidence


def test_live_manifest():
    pins = chansey.Endpoint("https://example", PINS.with_name("live.json")).manifest()
    assert pins["revisions"]["harness"] == "fbabc0e341b0aad39cde12dd5c49e34a112846b3"


def test_mujoco_manifest_and_readiness(tmp_path):
    spec = chansey.Endpoint("http://127.0.0.1", MUJOCO).manifest()
    assert spec["backend"] == "mujoco" and spec["cell"] == SPEC["cell"]
    pins = spec["revisions"]
    assert pins["checker"] == "mujoco_stack_v2" and pins["perception"] == "rgb_palette_v1"
    assert "sam3" not in pins and "isaacsim" not in pins
    health = dict(HEALTH, backend="mujoco", revisions=pins)
    with httpx.Client(
        base_url="http://test",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=health)),
    ) as client:
        assert chansey._health(client, spec)["ready"]
        health["revisions"] = dict(pins, layout="0" * 64)
        with pytest.raises(chansey.ChanseyError, match="revisions"):
            chansey._health(client, spec)
    sam3 = dict(pins, perception="sam3", sam3="a" * 64)
    path = tmp_path / "sam3.json"
    path.write_text(json.dumps(dict(spec, revisions=sam3)))
    assert chansey.Endpoint("http://127.0.0.1", path).manifest()["revisions"] == sam3


@pytest.mark.parametrize(
    "change",
    [
        {"robot": "bad"},
        {"layout": "z" * 64},
        {"harness": "bad"},
        {"mujoco": "unknown"},
        {"scene": "other"},
        {"checker": "mujoco_stack_v1"},
        {"isaacsim": "5_1_0"},
        {"perception": "other"},
        {"perception": "sam3"},
        {"perception": "sam3", "sam3": "bad"},
        {"sam3": "a" * 64},
    ],
)
def test_mujoco_rejects_bad_pins(tmp_path, change):
    spec = json.loads(MUJOCO.read_text())
    spec["revisions"].update(change)
    path = tmp_path / "pins.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(chansey.ChanseyError, match="MuJoCo pins"):
        chansey.Endpoint("http://127.0.0.1", path).manifest()


def test_mujoco_binary_evidence():
    identity = dict(IDENTITY, revisions=json.loads(MUJOCO.read_text())["revisions"])
    passed = dict(identity, steps=3, over=True, solved_at_end=True, score=1, first_solved_step=2)
    failed = dict(passed, solved_at_end=False, score=0)
    for valid in (passed, failed, dict(failed, first_solved_step=None)):
        chansey._evidence(valid, identity, 3, "mujoco")
    for bad in (
        dict(passed, official=VERDICT["official"]),
        dict(passed, first_solved_step=0),
        dict(passed, first_solved_step=None),
        dict(passed, revisions={}),
        dict(failed, score=1),
        dict(failed, score=0.5),
    ):
        with pytest.raises(chansey.ChanseyError):
            chansey._evidence(bad, identity, 3, "mujoco")


@pytest.mark.parametrize("judging,budget", [("robodojo", 550), ("sim", 500)])
def test_mujoco_card_mismatch_closes_session(monkeypatch, judging, budget):
    pins = json.loads(MUJOCO.read_text())["revisions"]
    closed = []

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json=dict(HEALTH, backend="mujoco", revisions=pins))
        if request.method == "DELETE":
            closed.append(request.url.path)
            return httpx.Response(200, json={"closed": True})
        card = dict(station=dict(judging=judging), max_env_steps=budget)
        reply = dict(json.loads(request.content), session_id="a" * 32, steps=0, over=False, card=card)
        return httpx.Response(200, json=dict(reply, expires_at=time.time() + 120))

    monkeypatch.setattr(
        chansey.Endpoint,
        "connect",
        lambda self: httpx.Client(base_url=self.url, transport=httpx.MockTransport(respond)),
    )
    backend = chansey.RemoteBackend(chansey.Endpoint("http://127.0.0.1", MUJOCO), CELL, 0)
    with pytest.raises(chansey.ChanseyError, match="MuJoCo task card"):
        backend.reset()
    assert closed == ["/sessions/" + "a" * 32]


@pytest.mark.parametrize("stack", [False, True])
def test_mujoco_episode(tmp_path, stack):
    """Opt-in loopback MuJoCo. Script only the model replies, using the public robot API."""
    url = os.environ.get("PYRUALEAN_CHANSEY_MUJOCO_URL")
    if not url:
        pytest.skip("set PYRUALEAN_CHANSEY_MUJOCO_URL to a private loopback service")
    endpoint = chansey.Endpoint(url, MUJOCO)
    capacity = endpoint.health()["capacity"]
    attempt = uuid4().hex
    code = """assert robo.state().step == 0
mask = robo.segment("green block")
assert mask.found and robo.back_project(*mask.centroid).depth_m > 0
robo.show()"""
    if stack:
        code += """
def go(x, y, z):
    assert robo.move_to([x, y, z], arm=arm, pitch=90, yaw=0, roll=0).reached

for level, (arm, color) in enumerate([("right", "green"), ("right", "red"), ("left", "blue")]):
    x, y, z = robo.locate(color + " block").center_xyz
    go(x, y, 0.88)
    go(x, y, z + 0.002)
    assert robo.set_gripper(arm, robo.CLOSE).holding
    go(x, y, 0.88)
    go(0, -0.17, 0.88)
    go(0, -0.17, z + 0.003 + level * 0.03)
    assert robo.set_gripper(arm, robo.OPEN).opening > 0.95
    go(0, -0.17, 0.88)
    assert robo.home(arm).reached"""
    result, prompts = episode(
        endpoint,
        tmp_path / "episode",
        [
            ("python", {"code": code}),
            ("finish", {"status": "success", "summary": "done"}),
        ],
        attempt_id=attempt,
    )
    assert result["status"] == "completed", result.get("error")
    turns = json.loads((tmp_path / "episode/tool_turns.json").read_text())
    assert turns[0]["ok"] and turns[0]["moved"] is stack
    assert not result["generation"]["errors"] and not result["generation"]["sandbox_flags"]
    assert "RGB masks" in prompts[0] and "solved_at_end" not in prompts[-1]
    assert result["ending"]["success"] is stack
    assert result["max_episode_steps"] == 550
    remote = result["host"]["chansey"]
    assert remote["closed"] and remote["backend"] == "mujoco"
    assert remote["attempt_id"] == attempt and remote["client_id"]
    assert remote["revisions"] == endpoint.manifest()["revisions"]
    assert "official" not in remote["evidence"] and remote["evidence"]["score"] == int(stack)
    assert endpoint.health()["capacity"] == capacity
