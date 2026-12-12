"""Start SGLang's OpenAI-compatible server with the one compatibility shim PyRUA-Coder needs.

PyRUA-Coder was trained on prompts whose tools block (the ``python`` and ``finish`` definitions the
chat template renders into the system prompt) lists each function's fields in the order
``description``, ``name``, ``parameters``, with ``"strict": false`` and ``"defer_loading": null``.
Newer SGLang builds render the client's own keys instead (``name`` first, no ``strict``): the same
request then reaches the model with a system prompt about ten tokens shorter than the one it was
trained on.  This shim renders the tools block the trained way; nothing else of the server is
touched.  Arguments are those of ``python -m sglang.launch_server``.

    python launch_sglang.py --model-path <checkpoint> --port 30000 ...

``serve/check_server.py`` checks a running server against a request whose prompt-token count is
known, with or without this shim.
"""

import runpy
import sys

from sglang.srt.entrypoints.openai import protocol


def _trained_tool_dump(self, **_):
    function = self.function
    return {
        "type": self.type,
        "function": {
            "description": function.description,
            "name": function.name,
            "parameters": function.parameters,
            "strict": False if function.strict is None else function.strict,
        },
        "defer_loading": getattr(self, "defer_loading", None),
    }


protocol.Tool.model_dump = _trained_tool_dump

if __name__ == "__main__":
    print("PyRUA-Coder: tools rendered in the trained form", flush=True)
    sys.argv = ["sglang.launch_server"] + sys.argv[1:]
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)
