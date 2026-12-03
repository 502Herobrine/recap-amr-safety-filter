"""The command interval owns only its local automatic-GC suppression."""

import gc

import pytest

from python_sim.core.control_frame_gc import ControlFrameGC


def test_enabled_gc_resumes_after_each_command_interval():
    enabled = gc.isenabled()
    gc.enable()
    try:
        scope = ControlFrameGC()
        for _ in range(3):
            with scope:
                assert not gc.isenabled()
            assert gc.isenabled()
    finally:
        if not enabled:
            gc.disable()


def test_exception_restores_gc_and_scope_can_be_reused():
    enabled = gc.isenabled()
    gc.enable()
    try:
        scope = ControlFrameGC()
        with pytest.raises(ValueError, match="qualified command failed"):
            with scope:
                assert not gc.isenabled()
                raise ValueError("qualified command failed")
        assert gc.isenabled()
        with scope:
            assert not gc.isenabled()
        assert gc.isenabled()
    finally:
        if not enabled:
            gc.disable()


def test_goal_break_restores_gc_before_leaving_loop():
    enabled = gc.isenabled()
    gc.enable()
    try:
        scope = ControlFrameGC()
        for _ in range(1):
            with scope:
                assert not gc.isenabled()
                break
        assert gc.isenabled()
    finally:
        if not enabled:
            gc.disable()


def test_external_disabled_gc_is_preserved_on_normal_and_exceptional_exit():
    enabled = gc.isenabled()
    gc.disable()
    try:
        scope = ControlFrameGC()
        with scope:
            assert not gc.isenabled()
        assert not gc.isenabled()
        with pytest.raises(RuntimeError, match="cannot overlap itself"):
            with scope:
                with scope:
                    pass
        assert not gc.isenabled()
    finally:
        if enabled:
            gc.enable()
