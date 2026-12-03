"""Keep cyclic collection outside an actual command-computation interval."""

from __future__ import annotations

import gc


class ControlFrameGC:
    """Reusable, exception-safe GC scope for a single-threaded control owner.

    The scope is created once by the loop owner. Automatic collection resumes
    after the command and its execution qualification have been prepared, so
    plant/oracle/trace work provides the idle interval for normal collection.
    A caller that already disabled GC retains that state on every exit.
    """

    __slots__ = ("_restore_enabled", "_active")

    def __init__(self) -> None:
        self._restore_enabled = False
        self._active = False

    def __enter__(self) -> None:
        if self._active:
            raise RuntimeError("A control-frame GC scope cannot overlap itself")
        self._restore_enabled = gc.isenabled()
        self._active = True
        if self._restore_enabled:
            gc.disable()

    def __exit__(self, exception_type, exception, traceback) -> bool:
        if self._restore_enabled:
            gc.enable()
        self._active = False
        self._restore_enabled = False
        return False
