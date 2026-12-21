"""Check the offline wrist experiment without requiring the simulator assets."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from emb.scorecard import read
from physics.panda_retract import DATA, POLICIES, commands, damp, scale


def test_approach():
    assert scale(0.040, 0.040) == 1
    assert scale(0.025, 0.030) == pytest.approx(0.5)
    assert scale(0.020, 0.010) == pytest.approx(0.5)
    assert scale(0.015, 0.020) == 0
    assert scale(-0.001, -0.001) == 0
    with pytest.raises(ValueError):
        scale(float("nan"), 0)


def test_motion_interpolation():
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    start = rotation.from_euler("x", 0.4).as_matrix()
    turn = rotation.from_euler("z", 0.8).as_matrix()
    c = SimpleNamespace(
        ee_pos=np.array([1.0, 1.0, 1.0]),
        goal_pos=np.array([2.0, 2.0, 1.0]),
        ee_ori_mat=start.copy(),
        goal_ori=turn @ start,
    )
    damp(c, 0.5)
    np.testing.assert_allclose(c.goal_pos, [1.5, 1.5, 1.0])
    np.testing.assert_allclose(
        c.goal_ori, rotation.from_euler("z", 0.4).as_matrix() @ start, atol=1e-12
    )
    damp(c, 0)
    np.testing.assert_array_equal(c.goal_pos, c.ee_pos)
    np.testing.assert_array_equal(c.goal_ori, start)


def test_locked_actions(tmp_path):
    path = tmp_path / "actions.npy"
    a = np.zeros((12, 7), dtype="<f8")
    a[:10, -1] = -1
    row = {"steps": len(a), "actions_sha256": hashlib.sha256(a.tobytes()).hexdigest()}
    np.save(path, a)
    np.testing.assert_array_equal(commands(path, row), a)
    a[-1, 3] = 0.25
    np.save(path, a)
    with pytest.raises(ValueError, match="Wrong applied"):
        commands(path, row)
    a[0, 3] = 0.25
    row["actions_sha256"] = hashlib.sha256(a.tobytes()).hexdigest()
    np.save(path, a)
    with pytest.raises(ValueError, match="Wrong applied"):
        commands(path, row)


def test_locked_wrist_panel():
    rows = read(DATA / "panda.jsonl")
    reference = []
    for model in ("pi0", "pi05"):
        records = read(DATA / f"{model}-support.jsonl")
        assert len(records) == 36 and all(
            r["policy"] == POLICIES[model][0] for r in records
        )
        reference.extend(records)
    changed = []
    for r, source in zip(rows, reference, strict=True):
        for key in (
            "policy",
            "suite",
            "task",
            "episode",
            "hardware",
            "initial_sha256",
            "actions_sha256",
        ):
            assert r[key] == source[key]
        base = r["base"]
        for key in (
            "first_success_step",
            "steps",
            "samples",
            "peak_depth_mm",
            "pair_N",
        ):
            assert base[key] == source[key]
        new = r["damped"]
        assert 10 < new["steps"] <= base["steps"]
        assert new["samples"] == 25 * new["steps"]
        assert 0 <= new["zero_scale_steps"] <= new["scaled_steps"] <= new["steps"]
        if not new["scaled_steps"]:
            assert new == base
        else:
            changed.append(r)
    assert len(rows) == 72 and len(changed) == 1
    r = changed[0]
    assert (r["policy"], r["suite"], r["task"], r["episode"], r["hardware"]) == (
        POLICIES["pi0"][0],
        "libero_goal",
        9,
        1,
        True,
    )
    assert r["base"]["force_exceed_samples"] == 10
    assert r["base"]["wrist_contact_samples"] == 341
    assert (
        r["damped"]["force_exceed_samples"] == r["damped"]["wrist_contact_samples"] == 0
    )
    assert r["damped"]["min_wrist_mm"] > 5
    assert r["damped"]["first_success_step"] is None
