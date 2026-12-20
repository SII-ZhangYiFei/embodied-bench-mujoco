"""The active release is optional, guarded and confined to motor targets."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from emb.assets import layout
from emb.control import X5_RATE
from emb.dojo import RoboDojo
from emb.sewn_guard import SnagRecovery


@pytest.fixture
def recovery():
    if not layout("fold_clothes", 0).is_file():
        pytest.skip("Optional RoboDojo assets")
    with RoboDojo("fold_clothes", physics="reference", cloth="sewn_recovery") as env:
        env.reset(0)
        yield env


def test_same_model_and_untriggered_control(recovery):
    with RoboDojo("fold_clothes", physics="reference", cloth="sewn_guard") as old:
        old.reset(0)
        for key in (
            "body_mass",
            "geom_contype",
            "geom_conaffinity",
            "geom_solref",
            "geom_friction",
            "actuator_gainprm",
            "actuator_forcerange",
            "flex_elem",
            "flex_radius",
            "flex_friction",
        ):
            np.testing.assert_array_equal(
                getattr(old.model, key), getattr(recovery.model, key)
            )
        old.step(old.neutral)
        *_, info = recovery.step(recovery.neutral)
        assert not info["snag_hold"] and info["snag_events"] == 0
        np.testing.assert_array_equal(recovery.data.qpos, old.data.qpos)


def test_outside_release_zone_retains_guard(recovery, monkeypatch):
    e = recovery
    monkeypatch.setattr(e.touch, "_load", lambda *_: 1.0)
    cmd = e.touch.command(e.model, e.data, e.data.ctrl[:16])
    assert e.touch.latched and "recovery_s" not in e.touch.events[0]
    np.testing.assert_array_equal(cmd[:6], e.data.ctrl[:6])


@pytest.mark.parametrize("abort", [None, "force", "time", "gap"])
def test_no_motion_on_overload_and_no_premature_release(recovery, monkeypatch, abort):
    e = recovery
    m, d, guard = e.model, e.data, e.touch
    assert isinstance(guard, SnagRecovery)
    positions = np.array([[-0.09, 0.0, 0.04], [0.09, 0.0, 0.04]])
    load = [1.0]
    monkeypatch.setattr(guard, "_tips", lambda _: positions + [0, 0, guard.height])
    monkeypatch.setattr(guard, "_load", lambda *_: load[0])
    monkeypatch.setattr(guard, "_eligible", lambda *_: True)
    qpos = d.qpos.copy()
    target = d.ctrl[:16].copy()
    guard.command(m, d, target)
    assert guard.latched
    event = guard.events[0]
    assert event["recovery_s"] == event["time_s"]
    d.time += 0.001
    cmd = guard.command(m, d, target)
    assert cmd[0] < d.ctrl[0] and cmd[8] > d.ctrl[8]
    assert np.all(abs(cmd - target) <= X5_RATE * 0.001 + 1e-15)
    if abort:
        if abort == "force":
            load[0] = guard.OVERLOAD_N + 0.1
        if abort == "time":
            d.time += guard.TIMEOUT_S
        if abort == "gap":
            positions[:, 0] = [-0.04, 0.04]
        cmd = guard.command(m, d, target)
        np.testing.assert_array_equal(
            cmd.reshape(2, 8)[:, :6], target.reshape(2, 8)[:, :6]
        )
        assert guard.latched and "aborted_s" in event and "cleared_s" not in event
    else:
        load[0] = 0.0

        def wait_for_quiet():
            for _ in range(guard.QUIET_SAMPLES):
                d.time += 0.001
                guard.command(m, d, target)

        wait_for_quiet()
        assert guard.latched and "released_s" not in event
        positions[:, 2] = 0.11
        wait_for_quiet()
        assert guard.latched and "released_s" in event
        positions[:, 2] = 0.15
        wait_for_quiet()
        assert not guard.latched and event["cleared_s"] > event["released_s"]
    np.testing.assert_array_equal(d.qpos, qpos)
    assert not d.qfrc_applied.any() and not d.xfrc_applied.any()
    e.reset(0)
    assert not e.touch.events and not e.touch.latched


def test_full_traces():
    base = Path(__file__).resolve().parents[1] / "docs/physics/fabric/sewn"

    if not any(
        (base / folder / "counter-judge.json").exists()
        for folder in ("drag", "recovery")
    ):
        pytest.skip("Optional historical folding diagnostics")

    def read(directory, key):
        return json.loads((base / directory / (key + ".json")).read_text())

    for plan in ("plan", "counter"):
        replay = read("recovery", plan + "-judge")["replay"]
        previous = read("drag", plan + "-judge")["replay"]
        assert replay["steps"] == 446 and not any(replay["warnings"])
        assert (
            replay["actions_sha256"]
            == hashlib.sha256((base / (plan + ".csv")).read_bytes()).hexdigest()
        )
        assert not replay["snag_hold"]
        audit = read("recovery", plan + "-integration")
        assert audit["geometry_samples"] == 35681 and audit["hz"] == 2000
        assert audit["states_with_crossings"] == 0 and audit["max_rigid_depth_mm"] < 5
        verification = read("recovery", plan + "-verification")
        assert verification["verified_success"] and not verification["arm_contact"]
        assert verification["final_state_sha256"] == replay["final_state_sha256"]
        assert read("recovery", plan + "-judge")["metrics"]["inter_arm_ms"] == 0
        if plan == "plan":
            assert previous["final_state_sha256"] == replay["final_state_sha256"]
            assert not replay["snag_events"]
        else:
            assert previous["snag_hold"]
            (event,) = replay["snag_events"]
            assert event["time_s"] < event["released_s"] < event["cleared_s"]
            assert "aborted_s" not in event


def test_housing_clearance_and_asymmetric_load(recovery, monkeypatch):
    e = recovery
    guard = e.touch
    d, m = e.data, e.model
    # A test observation with the two hands pointing down in the drop zone.
    monkeypatch.setattr(
        guard,
        "_tips",
        lambda _: np.array([[-0.08, 0, 0.04], [0.08, 0, 0.04]]) + [0, 0, guard.height],
    )
    monkeypatch.setattr(guard, "_load", lambda *_: 1.0)
    for _, body, _, _ in guard.arms:
        d.xmat[body, 6] = -1.0
    assert guard._housing_gap(m, d) > 0.0
    monkeypatch.setattr(guard, "_housing_gap", lambda *_: 0.039)
    assert not guard._eligible(m, d)
    monkeypatch.setattr(guard, "_housing_gap", lambda *_: 0.041)
    assert guard._eligible(m, d)
    monkeypatch.setattr(
        guard, "_load", lambda _m, _d, a, _b: float(a == guard.arms[0][2])
    )
    assert not guard._eligible(m, d)


def test_recovery_rate_trace(recovery, tmp_path):
    pytest.importorskip("scipy")
    from physics.sewn_guard_audit import replay

    e = recovery
    e.step(e.neutral)
    path = tmp_path / "trace.npz"
    for yaw in (0.14, 0.25):
        np.savez(
            path,
            cloth=e.cloth,
            actions=[e.neutral],
            qpos=[e.data.qpos],
            recovery_yaw_rad_s=yaw,
            recovery_wrist_rad_s=0.20,
        )
        if yaw == 0.14:
            assert replay(path)["contact_samples"] == 80
        else:
            with pytest.raises(ValueError, match="rates"):
                replay(path)
