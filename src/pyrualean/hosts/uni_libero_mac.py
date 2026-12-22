# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Local macOS LIBERO entry point, isolated from the planner process."""


def main():
    import sys
    from importlib import import_module

    from mujoco.cgl import GLContext
    from robosuite.utils import binding_utils

    server = import_module(sys.argv.pop(1))

    # robosuite 1.4.0 selects GLFW on macOS even for MUJOCO_GL=cgl. Cocoa
    # cannot open a window on Uni's simulator thread. Use MuJoCo's offscreen
    # CGL context with the same constructor signature as robosuite's wrapper.
    class OffscreenContext(GLContext):
        def __init__(self, max_width, max_height, device_id=0):
            super().__init__(max_width, max_height)

    binding_utils.GLContext = OffscreenContext
    server.main()


if __name__ == "__main__":
    main()
