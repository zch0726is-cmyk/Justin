"""OS backends. `current()` picks the one for this machine.

Each backend is a plain class over a Runner, so any of them can be exercised in
tests on any OS by feeding a fake runner (and, for Windows, a fake registry).
"""
from __future__ import annotations

import sys

from ..providers import Runner
from .base import Platform, Task


def current(runner: Runner | None = None) -> Platform:
    runner = runner or Runner()
    if sys.platform == "win32":
        from .windows import Windows
        return Windows(runner)
    if sys.platform == "darwin":
        from .macos import MacOS
        return MacOS(runner)
    from .linux import Linux
    return Linux(runner)


__all__ = ["Platform", "Task", "current"]
