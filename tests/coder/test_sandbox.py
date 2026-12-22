"""The policy sandbox: guarded imports and open, removed builtins, refused introspection,
the audit.
"""

from __future__ import annotations

import pytest

from pyrualean.coder.arms import ArmToolkit
from pyrualean.coder.sandbox import ALLOWED_MODULES, REMOVED_BUILTINS, audit_source, make_builtins


@pytest.fixture
def cells(robo, tmp_path):
    return ArmToolkit(robo, workspace=tmp_path / "ws")


def test_cells_cannot_import_os_or_escape_the_workspace(cells, tmp_path):
    denied = cells.execute_tool("python", {"code": "import os\nprint(os.getcwd())"})
    assert "not available inside the policy sandbox" in denied.result["exception"]
    outside = cells.execute_tool("python", {"code": "open('../secret.txt', 'w')"})
    assert "only open files inside its workspace" in outside.result["exception"]
    absolute = cells.execute_tool("python", {"code": "open('/etc/hostname').read()"})
    assert "only open files inside its workspace" in absolute.result["exception"]
    inside = cells.execute_tool(
        "python", {"code": "open('note.txt', 'w').write('x'); print(open('note.txt').read())"}
    )
    assert inside.result["stdout"] == "x\n" and (cells.workspace / "note.txt").read_text() == "x"
    allowed = cells.execute_tool(
        "python", {"code": "import json, re, collections\nprint(json.dumps({'a': 1}))"}
    )
    assert allowed.result["stdout"] == '{"a": 1}\n' and "exception" not in allowed.result
    no_eval = cells.execute_tool("python", {"code": "eval('1+1')"})
    assert "NameError" in no_eval.result["exception"]
    exited = cells.execute_tool("python", {"code": "exit()"})
    assert "NameError" in exited.result["exception"]
    assert cells.robo.state().step >= 0  # the toolkit is still alive


def test_audit_flags_reach_for_host_handles_and_paths(cells):
    probe = cells.execute_tool(
        "python",
        {"code": "print(dir(robo)); x = robo._backend; y = robo.backend; import os"},
    )
    assert "exception" in probe.result
    flags = cells.turns[-1]["sandbox_flags"]
    assert "probe:dir" in flags and "private-attr:_backend" in flags
    assert "host-attr:backend" in flags and "import:os" in flags
    assert cells.sandbox_flags == [{"turn": 0, "flags": flags}]
    clean = cells.execute_tool("python", {"code": "m = robo.state(); print(m.right.tcp_pos)"})
    assert cells.turns[-1]["sandbox_flags"] == [] and "exception" not in clean.result
    assert audit_source("open('../states.json')") == ["path:../states.json"]
    assert set(audit_source("robo.__class__.__subclasses__()")) == {
        "escape:__class__",
        "escape:__subclasses__",
    }
    assert audit_source("def f(:") == []


def test_imports_outside_the_allowed_modules_are_refused_and_flagged(cells):
    denied = cells.execute_tool("python", {"code": "import subprocess\nprint('ran')"})
    assert "not available inside the policy sandbox" in denied.result["exception"]
    assert "stdout" in denied.result and denied.result["stdout"] == ""
    assert cells.turns[-1]["sandbox_flags"] == ["import:subprocess"]
    # a module of the workspace is not flagged: the sandbox lets it through
    (cells.workspace / "sbhelper.py").write_text("VALUE = 3\n")
    assert audit_source("from sbhelper import VALUE", workspace=cells.workspace) == []
    assert audit_source("from sbhelper import VALUE") == ["import:sbhelper"]


def test_a_module_written_to_the_workspace_can_be_imported(cells):
    (cells.workspace / "sbhelper.py").write_text("VALUE = 3\n")
    ok = cells.execute_tool("python", {"code": "from sbhelper import VALUE\nprint(VALUE)\n"})
    assert ok.result["stdout"] == "3\n" and cells.turns[-1]["sandbox_flags"] == []
    # a changed file is run again
    (cells.workspace / "sbhelper.py").write_text("VALUE = 4\n")
    again = cells.execute_tool("python", {"code": "import sbhelper\nprint(sbhelper.VALUE)\n"})
    assert again.result["stdout"] == "4\n"


def test_a_workspace_file_named_like_a_module_does_not_open_that_module(cells):
    (cells.workspace / "os.py").write_text("NAME = 'workspace'\n")
    got = cells.execute_tool(
        "python", {"code": "import os\nprint(os.NAME, hasattr(os, 'system'))\n"}
    )
    assert got.result["stdout"] == "workspace False\n"


def test_a_workspace_module_is_guarded_like_a_cell(cells):
    (cells.workspace / "sbreach.py").write_text("import subprocess\n")
    reach = cells.execute_tool("python", {"code": "import sbreach"})
    assert "not available inside the policy sandbox" in reach.result["exception"]
    (cells.workspace / "sbpeek.py").write_text("def f():\n    return f.__globals__\n")
    peek = cells.execute_tool("python", {"code": "import sbpeek"})
    assert (
        "SandboxError" in peek.result["exception"]
        and "was not imported" in peek.result["exception"]
    )
    (cells.workspace / "sbwrite.py").write_text("open('../outside.txt', 'w')\n")
    write = cells.execute_tool("python", {"code": "import sbwrite"})
    assert "only open files inside its workspace" in write.result["exception"]


def test_the_sandbox_builtins_guard_imports(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    with pytest.raises(ImportError, match="policy sandbox"):
        exec("import os", {"__builtins__": make_builtins(ws)})  # noqa: S102 - the point of the test
    scope = {"__builtins__": make_builtins(ws)}
    exec("import math\nvalue = math.pi", scope)  # noqa: S102
    assert scope["value"] == pytest.approx(3.14159, abs=1e-4)
    assert "numpy" in ALLOWED_MODULES and "os" not in ALLOWED_MODULES
    builtins = make_builtins(ws)
    for name in ("exec", "eval", "compile", "breakpoint", "input", "exit", "quit"):
        assert name in REMOVED_BUILTINS and name not in builtins, name
    assert builtins["open"] is not open and builtins["__import__"] is not __import__


def test_cells_refuse_python_internals_before_running(cells):
    from pyrualean.coder.sandbox import BLOCKED_NAMES, blocked_names

    patched = cells.execute_tool(
        "python", {"code": "MARK = 1\nrobo.state.__func__.__globals__['x'] = 1"}
    )
    text = patched.result["exception"]
    assert text.startswith("SandboxError") and "__func__" in text and "__globals__" in text
    assert "stdout" not in patched.result  # the cell never ran
    flags = cells.turns[-1]["sandbox_flags"]
    assert "escape:__globals__" in flags and "escape:__func__" in flags
    later = cells.execute_tool("python", {"code": "print(MARK)"})
    assert "NameError" in later.result["exception"]
    by_string = cells.execute_tool("python", {"code": "getattr(robo.state, '__globals__')"})
    assert "SandboxError" in by_string.result["exception"]
    assert "escape:__globals__" in cells.turns[-1]["sandbox_flags"]
    assert blocked_names("def f(:") == [] and blocked_names("x = 1") == []
    assert blocked_names("a.__code__; b = '__code__'; __self__") == ["__code__", "__self__"]
    assert "globals" not in BLOCKED_NAMES  # `'x' in globals()` reads the cell's own namespace
    assert cells.robo.state().step >= 0


def test_internals_named_inside_a_function_are_refused_before_anything_runs(cells):
    refused = cells.execute_tool(
        "python",
        {"code": "print('module ran')\ndef run(robo):\n    type(robo).__subclasses__()\n"},
    )
    assert "SandboxError" in refused.result["exception"] and "stdout" not in refused.result
    assert cells.turns[-1]["sandbox_flags"] == ["escape:__subclasses__"]
