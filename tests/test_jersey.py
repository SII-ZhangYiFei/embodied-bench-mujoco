"""Seeded layout, paired trial identity, and independent recovery counts."""

import hashlib

import mujoco as mj
import numpy as np
import pytest

from emb import CACHE
from emb.adult import (
    RANDOMIZED,
    REFERENCE,
    fabric,
    layout_bytes,
    markers,
    pattern,
    pose,
    weights,
)
from emb.assets import layout
from emb.control import X5_MAX, X5_MIN, X5_SPEED
from emb.dojo import RoboDojo
from physics.fold_judge import Adapter, trace_layout
from physics.jersey import summarize


def test_pose_reproducible_and_isometric():
    seen = set()
    for i in range(7):
        shift, angle = pose(i)
        assert np.abs(shift).max() <= 0.015 and abs(angle) <= np.deg2rad(2)
        points, t, _, axes = pattern(REFERENCE, i)
        assert points.tobytes() not in seen
        seen.add(points.tobytes())
        np.testing.assert_allclose(
            (points[:, :2] - shift) @ axes, pattern(REFERENCE)[0][:, :2], atol=1e-12
        )
        for mode in RANDOMIZED:
            np.testing.assert_array_equal(points, pattern(mode, i)[0])
            assert weights(points, t, mode).sum() == pytest.approx(0.22655030)
            assert fabric(mode).gsm == 220 and fabric(mode).effort == 4
    for bad in (-1, True, 0.7):
        with pytest.raises(ValueError):
            pose(bad)


def test_plan_motion_envelope():
    pytest.importorskip("scipy")
    from examples.adult_fold import make_plan

    for seed in range(7):
        for motion in ("fold", "lift", "stress"):
            _, actions = make_plan(motion, seed)
            joints = actions.reshape(-1, 2, 7)
            assert (joints[:, :, :6] >= X5_MIN).all()
            assert (joints[:, :, :6] <= X5_MAX).all()
            peak = np.max(np.abs(np.diff(joints, axis=0)), axis=(0, 1)) * 25
            assert (peak[:6] <= X5_SPEED).all() and peak[-1] * 0.044 <= 0.15


def test_layout_and_controller_identity(tmp_path):
    from examples.dual_fold import replay

    for name in RANDOMIZED:
        with pytest.raises(ValueError, match="identity"):
            trace_layout({"cloth": name})
    for name in (REFERENCE, "adult_guard"):
        with pytest.raises(ValueError, match="yaw-based"):
            replay(tmp_path / "plan", tmp_path, cloth=name, recovery_rates=(0.14, 0.20))


def test_seed_aware_judge_and_grasp_points():
    if not (CACHE / "dojo/task/RoboDojo/tasks/fold_clothes.py").is_file():
        pytest.skip("Optional RoboDojo reward source")
    pytest.importorskip("scipy")
    if not layout("fold_clothes", 0).is_file():
        pytest.skip("Optional RoboDojo assets")
    from examples.adult_fold import make_plan

    with RoboDojo("fold_clothes", physics="reference", cloth=REFERENCE) as env:
        for seed in (0, 1, 4, 0):
            env.reset(seed)
            adapter = Adapter(env)
            adapter.update()
            shift, _ = pose(seed)
            for tag, local in markers().items():
                np.testing.assert_allclose(
                    adapter.position(tag)[:2], local @ env.axes.T + shift, atol=1e-8
                )
            m, d = env.model, env.data
            q = make_plan("fold", seed)[1]
            for j, k, x, y in (
                (38, 0, -0.578, -0.147),
                (151, 1, 0.578, -0.147),
                (325, 0, -0.195, -0.321),
                (325, 1, 0.195, -0.321),
            ):
                d.qpos[:16].reshape(2, 8)[:, :6] = q[j].reshape(2, 7)[:, :6]
                mj.mj_kinematics(m, d)
                tip = env.touch._tips(d)[k]
                np.testing.assert_allclose(
                    (tip[:2] - shift) @ env.axes, [x, y], atol=1e-5
                )
            digest = hashlib.sha256(
                layout_bytes("fold_clothes", seed, REFERENCE)
            ).hexdigest()
            tr = {
                "task": "fold_clothes",
                "episode": np.array(seed),
                "cloth": REFERENCE,
                "layout_sha256": digest,
            }
            assert trace_layout(tr) == ("fold_clothes", seed)
            with pytest.raises(ValueError, match="changed"):
                trace_layout({**tr, "episode": np.array(seed + 1)})


def row(mode, i):
    return {
        "cloth": mode,
        "episode": i,
        "plan": "lift",
        "actions_sha256": str(i),
        "initial_vertices_sha256": str(i),
        "guard_triggered": i != 3,
        "active_attempted": i == 1,
        "no_recontact": False,
        "coarse_only_active_verified": False,
        "active_aborted": False,
        "guard_held": i == 2,
        "lifted_both_sides": True,
        "lift_and_clear": i != 2,
        "lift_and_active_recovery": i == 1,
        "peak_extension_pct": 16 + i,
        "physical_failures": [],
        "inter_arm_ms": 0.0,
    }


def test_paired_denominators_and_identity():
    rows = [row(mode, i) for mode in ("adult_fine_220", REFERENCE) for i in (1, 2, 3)]
    metrics = summarize(rows)[REFERENCE]["lift"]
    assert metrics["trials"] == 3 and metrics["lift_and_clear"] == 2
    assert (
        metrics["triggered"] == 2
        and metrics["active_attempted"] == metrics["active_verified"] == 1
    )
    assert "verified_fold" not in metrics
    assert metrics["coarse_only_active_verified"] == 0
    for invalid in [
        rows + [rows[0]],
        rows[:-1],
        [*rows[:-1], dict(rows[-1], actions_sha256="other")],
        [row(REFERENCE, 0)],
    ]:
        with pytest.raises(ValueError):
            summarize(invalid)


def test_fold_reward_and_stage_score_can_differ():
    rows = [
        dict(
            row(REFERENCE, 1),
            plan="fold",
            score=20,
            success=True,
            verified_success=True,
        ),
        dict(
            row(REFERENCE, 2),
            plan="fold",
            score=100,
            success=False,
            verified_success=False,
        ),
        dict(
            row(REFERENCE, 3),
            plan="fold",
            score=100,
            success=True,
            verified_success=True,
        ),
    ]
    summary = summarize(rows)[REFERENCE]["fold"]
    assert summary["score_100"] == summary["reward_pass"] == 2
    assert summary["verified_full_score"] == 1 and summary["verified_fold"] == 2
