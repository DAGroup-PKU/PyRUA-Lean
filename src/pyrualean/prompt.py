# Modified for PyRUA-Skydive simulation support.
# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The API reference of the prompt, rendered from the live robot class, and the task card.

The API reference is generated from the coder robot class's signatures and docstrings
(``inspect``), so the model always sees exactly the functions the host injects as ``robo``.
"""

from __future__ import annotations

import inspect
import json
import re
import textwrap
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from ._robot import RobotBase

_HOST_ONLY = frozenset({"ledger", "backend"})
_LINE = 88


def _annotation(value: Any) -> str:
    if value is inspect.Parameter.empty:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, type):
        return value.__name__
    return str(value).replace("typing.", "")


def _format_parameters(sig: inspect.Signature) -> list[str]:
    parts: list[str] = []
    seen_kw_only = False
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind is inspect.Parameter.KEYWORD_ONLY and not seen_kw_only:
            parts.append("*")
            seen_kw_only = True
        text = name
        annotation = _annotation(param.annotation)
        if annotation:
            text += f": {annotation}"
        if param.default is not inspect.Parameter.empty:
            text += f" = {param.default!r}" if annotation else f"={param.default!r}"
        parts.append(text)
    return parts


def _render_callable(owner: str, name: str, fn: Any) -> str:
    sig = inspect.signature(fn)
    params = _format_parameters(sig)
    ret = _annotation(sig.return_annotation)
    suffix = f" -> {ret}" if ret else ""
    head = f"{owner}.{name}({', '.join(params)}){suffix}"
    if len(head) > _LINE:
        joined = ",\n    ".join(params)
        head = f"{owner}.{name}(\n    {joined},\n){suffix}"
    doc = inspect.getdoc(fn) or ""
    return head + "\n" + textwrap.indent(doc, "    ") if doc else head


def _render_property(owner: str, name: str, prop: property) -> str:
    fn = prop.fget
    ret = ""
    if fn is not None:
        ret = _annotation(inspect.signature(fn).return_annotation)
    head = f"{owner}.{name}" + (f" -> {ret}" if ret else "") + "  (read-only attribute)"
    doc = inspect.getdoc(fn) if fn is not None else ""
    return head + ("\n" + textwrap.indent(doc, "    ") if doc else "")


def _render_result_type(cls: type, doc_override: str | None = None) -> str:
    parts = []
    for item in fields(cls):
        parts.append(f"{item.name}: {_annotation(item.type)}")
    head = f"class {cls.__name__}({', '.join(parts)})"
    if len(head) > _LINE:
        head = f"class {cls.__name__}(\n    " + ",\n    ".join(parts) + ",\n)"
    extra = []
    for name, member in vars(cls).items():
        if isinstance(member, property) and not name.startswith("_"):
            ret = _annotation(inspect.signature(member.fget).return_annotation)
            doc = inspect.getdoc(member.fget) or ""
            extra.append(f"    .{name} -> {ret}: {doc}")
    doc = inspect.cleandoc(doc_override) if doc_override else inspect.getdoc(cls) or ""
    body = textwrap.indent(doc, "    ") if doc else ""
    return "\n".join(part for part in [head, body, *extra] if part)


def _public_members(robot_cls: type) -> dict[str, Any]:
    """Public methods and properties in definition order, base classes first.

    An override keeps the position of the member it overrides, so a robot
    that re-documents ``image`` for its own cameras does not reorder the
    reference.  ``RobotBase``'s configuration attributes never show, and
    neither do the members the robot declares absent (``ABSENT_MEMBERS``).
    """

    absent = frozenset(getattr(robot_cls, "ABSENT_MEMBERS", ()))
    members: dict[str, Any] = {}
    for klass in reversed(robot_cls.__mro__):
        if klass is object:
            continue
        for name, member in vars(klass).items():
            if name.startswith("_") or name in _HOST_ONLY or name in absent:
                continue
            if isinstance(member, property) or inspect.isfunction(member):
                members[name] = member
    return members


def _return_type_name(member: Any) -> str | None:
    fn = member.fget if isinstance(member, property) else member
    if fn is None:
        return None
    annotation = inspect.signature(fn).return_annotation
    if annotation is inspect.Signature.empty:
        return None
    return annotation if isinstance(annotation, str) else getattr(annotation, "__name__", None)


def constants_of(robot_cls: type) -> dict[str, Any]:
    """The constants the API reference lists for ``robot_cls`` (``robo.ARMS`` ...), in order.

    Base-class configuration, ``RESULT_TYPES`` (rendered as the result-type section) and
    ``ClassVar``-annotated configuration are not constants the program needs.
    """

    hidden = set(vars(RobotBase)) | {"RESULT_TYPES"}
    # A robot class may build on another robot's (the same robot on another host): what it
    # inherits from that one is as much its API as what it defines itself.
    lineage = [cls for cls in reversed(robot_cls.__mro__) if not issubclass(RobotBase, cls)]
    defined: dict[str, Any] = {}
    for cls in lineage:
        hidden |= {
            name
            for name, annotation in inspect.get_annotations(cls).items()
            if str(annotation).replace("typing.", "").startswith("ClassVar")
        }
        defined.update(vars(cls))
    return {
        name: value
        for name, value in defined.items()
        if name.isupper() and not name.startswith("_") and name not in hidden
    }


#: ``name: ...`` at the start of a line: a parameter, a field or an exception of a docstring
#: (``xyz:``, ``pitch / yaw / roll:``, ``ToolError(RuntimeError):``).
_ITEM = re.compile(r"^(``)?[A-Za-z_][\w.]*(``)?(\s*/\s*(``)?[A-Za-z_][\w.]*(``)?)*(\([\w, ]*\))?: ")
#: A section header of a docstring (``Args:``, ``Returns:``) or of the reference.
_HEADER = re.compile(r"^[A-Z][\w `]*:$")
_CONSTANT = re.compile(r"^\w+\.\w+ = ")


def _unwrap(text: str) -> str:
    """Join the lines a docstring was wrapped at, so every paragraph or item is one line.

    Docstrings are wrapped for the source file; the model reads none of that layout.  Lines
    at column 0 (signatures, class heads, section titles), the parameters of a signature
    split over lines, constants and headers stay as they are.  A paragraph takes every next
    line with its indent, even one that happens to start with ``word:``.  An item
    (``name: ...``, a parameter, a field or an exception) takes every deeper-indented line
    and every line with its own indent until the next item.
    """

    out: list[str] = []
    block: str | None = None  # "paragraph" or "item": what the last line belongs to
    block_indent = 0
    in_signature = False
    for line in text.splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if in_signature:
            out.append(line)
            in_signature = not stripped.startswith(")")
            continue
        if not stripped:
            out.append("")
            block = None
            continue
        if indent == 0 or _HEADER.match(stripped) or _CONSTANT.match(stripped):
            out.append(line)
            block = None
            in_signature = indent == 0 and stripped.endswith("(")
            continue
        item = _ITEM.match(stripped)
        joins = (block == "paragraph" and indent == block_indent) or (
            block == "item"
            and (indent > block_indent or (indent == block_indent and not item))
        )
        if joins:
            out[-1] += " " + stripped
            continue
        out.append(line)
        block, block_indent = ("item" if item else "paragraph"), indent
    return "\n".join(out)


#: The exceptions a program may see, as the reference lists them (``{reasons}``: how an episode
#: can end while a call runs).
EXCEPTIONS = (
    "Exceptions:\n"
    "    ToolError(RuntimeError): a call was rejected or a service failed; "
    "catch it if you have a fallback.\n"
    "    ValueError: an argument was invalid - nothing was executed.\n"
    "    EpisodeFinished(BaseException): the episode is over (reason: {reasons}); return."
)


def api_reference(robot_cls: type, *, var: str = "robo") -> str:
    """Render the program-facing API of the coder harness from its live definition.

    Fixed stations share the reference class and text. For the mobile station render the
    live API, including the base and the meanings of the shared fields in its world frame.
    """

    from .harness import CODER_CLASS_NAME, _is_robocasa, check_coder_robot, coder_reference_class

    driven = check_coder_robot(robot_cls)
    robot_cls = driven if _is_robocasa(driven) else coder_reference_class()
    sections: list[str] = []
    class_doc = inspect.getdoc(robot_cls) or ""
    sections.append(f"class {CODER_CLASS_NAME}\n{textwrap.indent(class_doc, '    ')}")
    constants = [
        f"{var}.{name} = {value!r}" for name, value in constants_of(robot_cls).items()
        if name != "LEFT" or "left" in robot_cls.ARMS
    ]
    if constants:
        sections.append("Constants:\n" + "\n".join(f"    {c}" for c in constants))
    members: list[str] = []
    for name, member in _public_members(robot_cls).items():
        if isinstance(member, property):
            members.append(_render_property(var, name, member))
        else:
            members.append(_render_callable(var, name, member))
    sections.append("Methods and attributes of `robo`:\n\n" + "\n\n".join(members))
    result_docs = getattr(robot_cls, "_RESULT_DOCS", {})
    results = [
        _render_result_type(cls, result_docs.get(cls))
        for cls in getattr(robot_cls, "RESULT_TYPES", ())
        if is_dataclass(cls)
    ]
    sections.append(
        "Result types (frozen dataclasses; access fields as attributes):\n\n" + "\n\n".join(results)
    )
    # A robot without ``done`` never ends an episode as "terminated".
    absent = frozenset(getattr(robot_cls, "ABSENT_MEMBERS", ()))
    reasons = "truncated | timeout | cancelled"
    if "done" not in absent:
        reasons = "terminated | " + reasons
    sections.append(EXCEPTIONS.format(reasons=reasons))
    return _unwrap("\n\n".join(sections))


@dataclass
class TaskCard:
    """What the host tells the program about one episode (rendered by
    :func:`pyrualean.harness.render_card`).

    Nothing privileged such as object poses is included.
    """

    suite: str
    task: int | str
    seed: int
    task_language: str
    object_names: list[str]
    #: Left ``None`` by the hosts: every arm's starting pose is in ``facts``.
    eef_pos: list[float] | None = None
    eef_quat: list[float] | None = None
    gripper_opening: float | None = None
    #: The step-0 camera images attached to the first message, ``{camera: png path}``.
    images: dict[str, str] = field(default_factory=dict)
    #: The episode's native-action budget.
    max_env_steps: int = 10000
    #: Which robot the card describes (one of :data:`pyrualean.robots.ROBOTS`).
    robot: str = ""
    #: The episode's starting facts, rendered as bullets (each arm's grasp point, gripper angles
    #: and opening).
    facts: dict[str, Any] = field(default_factory=dict)
    #: The station's numbers (``pyrualean.harness.Station.to_json``): the card's embodiment block.
    station: dict[str, Any] | None = None
    #: The scene's shift into the coder harness's canonical frame
    #: (``pyrualean.harness.FrameShift.to_json``), written by hosts whose scene is not in it
    #: (RoboTwin): a judging line that names a height of this episode reads it
    #: (``pyrualean.robotwin_judging``).  ``None`` is left out of the JSON.
    frame: dict[str, Any] | None = None
    #: What the benchmark's check of this episode reads that the instruction may not say, as the
    #: evaluation client sends it (RoboTwin open_laptop under ``finish``: ``{"arm_tag": "left"}``,
    #: the arm the check measures); a judging line states it (``pyrualean.robotwin_judging``).
    #: ``None`` is left out of the JSON.
    task_facts: dict[str, Any] | None = None

    def to_json(self) -> str:
        data = dict(self.__dict__)
        for key in ("station", "frame", "task_facts"):
            if data.get(key) is None:
                data.pop(key, None)
        return json.dumps(data, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path: str | Path) -> TaskCard:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


__all__ = [
    "EXCEPTIONS",
    "TaskCard",
    "api_reference",
    "constants_of",
]
