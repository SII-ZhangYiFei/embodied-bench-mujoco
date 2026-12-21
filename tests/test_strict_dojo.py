from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from emb import CACHE
from emb.assets import layout
from emb.dojo import RoboDojo, stacked
from emb.dojo_judge import BLOCKS, HOLD_FRAMES, StableGoal, support


def fixture():
    bodies = "".join(
        f'<body name="block_{i}" pos="0 0 {0.02 + 0.04 * i}"><freejoint name="block_{i}"/><geom type="box" size=".02 .02 .02" mass=".25"/></body>'
        for i in range(3)
    )
    # Table deliberately follows the blocks in source order. Collision pair
    # orientation is determined by MuJoCo, not by object height.
    m = mj.MjModel.from_xml_string(
        '<mujoco><option cone="elliptic" timestep=".001"/><worldbody>'
        + bodies
        + '<geom name="table" type="box" pos="0 0 -.05" size=".5 .5 .05"/></worldbody></mujoco>'
    )
    d = mj.MjData(m)
    mj.mj_step(m, d, nstep=1000)
    mj.mj_forward(m, d)
    return SimpleNamespace(model=m, data=d, task="stack_blocks")


def test_floating_stack_not_supported():
    e = fixture()
    p = [[0, 0, 1.2 + 0.2 * i] for i in range(3)]
    assert stacked(p, 0.015)
    for i in range(3):
        e.data.joint(f"block_{i}").qpos[:3] = p[i]
    e.data.qvel[:] = 0
    mj.mj_forward(e.model, e.data)
    assert e.data.ncon == 0
    assert support(e) == (False, "unsupported")
    gate = StableGoal()
    for _ in range(30):
        assert gate.step(e, True)["score"] == 0


def test_requires_contiguous_load_and_velocity_bound():
    e = fixture()
    gate = StableGoal()
    assert support(e) == (True, "supported")
    for _ in range(HOLD_FRAMES - 1):
        assert not gate.step(e, True)["success"]
    assert gate.step(e, False)["stable_frames"] == 0
    for _ in range(HOLD_FRAMES - 1):
        assert not gate.step(e, True)["success"]
    assert gate.step(e, True)["success"]
    e.data.qvel[0] = 0.025
    assert gate.step(e, True)["stable_frames"] == 0


def test_reject_unvalidated_judge():
    with pytest.raises(ValueError, match="benchmark judge"):
        RoboDojo("make_toast", benchmark=True)


def require(task):
    if not layout(task, 0).is_file():
        pytest.skip("Optional RoboDojo assets")


@pytest.mark.parametrize("task", BLOCKS)
def test_real_stack_and_reset(task):
    require(task)
    with RoboDojo(task, benchmark=True) as e:
        e.reset(0)
        m, d = e.model, e.data
        z = d.geom("table").xpos[2] + m.geom("table").size[2]
        for i in range(3):
            name = f"block_{i}"
            dz = m.geom_size[m.body(name).geomadr[0], 2]
            d.joint(name).qpos[:] = [0.4, 0, z + dz, 1, 0, 0, 0]
            z += 2 * dz
        mj.mj_forward(m, d)
        for i in range(HOLD_FRAMES):
            _, reward, done, _, info = e.step(e.neutral)
            assert info["legacy_success"] and info["legacy_score"] == 100
            assert info["stable_frames"] == i + 1
            assert e.evaluate() == done == (i + 1 == HOLD_FRAMES)
            assert info["score"] == 100 * reward == 100 * int(done)
        e.reset(0)
        assert not e.evaluate()
        for k in range(3):
            d.joint(f"block_{k}").qpos[:3] = [0.5, 0, 1.2 + 0.2 * k]
        mj.mj_forward(m, d)
        info = e.step(e.neutral)[-1]
        assert info["legacy_success"] and not info["success"] and not info["score"]
        assert info["stable_frames"] == 0


@pytest.mark.parametrize("physics", ["baseline", "published", "reference"])
def test_match_hard_stops(physics):
    require("stack_blocks")
    pairs = []
    for hw, control in [
        (False, None),
        (True, None),
        (False, "baseline"),
        (False, "reference"),
    ]:
        with RoboDojo(
            "stack_blocks",
            physics=physics,
            benchmark=True,
            control=control,
            hardware_control=hw,
        ) as e:
            e.reset()
            pairs.append(e.model.jnt_range.copy())
    for ranges in pairs[1:]:
        np.testing.assert_array_equal(ranges, pairs[0])


@pytest.mark.parametrize("task", ["fold_clothes", "fold_clothes_random"])
def test_live_fold_matches_offline(task, tmp_path):
    require(task)
    if not (CACHE / "dojo").is_dir():
        pytest.skip("Optional pinned reward sources")
    from physics.strict_dojo_fold import decisions

    with RoboDojo(task, physics="reference", benchmark=True) as e:
        e.reset()
        tr = {k: [] for k in ("qpos", "qvel", "ctrl", "time", "local_success")}
        for _ in range(6):
            info = e.step(e.neutral)[-1]
            for k in ("qpos", "qvel", "ctrl"):
                tr[k].append(getattr(e.data, k).copy())
            tr["time"].append(e.data.time)
            tr["local_success"].append(info["legacy_success"])
        src = tmp_path / "trace.npz"
        np.savez(src, **tr, task=task, episode=0, cloth="flex")
        offline, _ = decisions(src)
        assert info["judge"] == "mapped-fold-v1"
        assert info["success"] == offline["success"]
        assert info["score"] == offline["score"]
        assert info["stop"] == offline["stop"]
        previous = e._judge.adapter
        e.reset()
        assert e._judge.adapter is not previous


def test_horizon_enforced():
    require("push_T")
    with RoboDojo("push_T", benchmark=True) as e:
        e.reset()
        e.steps = e.horizon
        with pytest.raises(RuntimeError, match="horizon"):
            e.step(e.neutral)


def test_published_score_comparisons():
    """The export can check matched inputs and budgets without installing assets."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "docs/physics"

    def read(name):
        return list(map(json.loads, (root / name).read_text().splitlines()))

    def key(r):
        return r["task"], r["episode"], r["physics"], r["control"]

    old = {key(r): r for r in read("calibration/dojo-replays.jsonl")}
    rows = read("protocol/dojo-replay.jsonl")
    assert {key(r) for r in rows} == set(old)
    assert len(rows) == len(old) == 432
    scenes = {}
    for r in rows:
        b = old[key(r)]
        assert (r["original_final"], r["command_sha256"], r["frames"]) == (
            b["success"],
            b["command_sha256"],
            b["frames"],
        )
        assert scenes.setdefault(key(r)[:3], r["scene_sha256"]) == r["scene_sha256"]
        assert r["extra_frames"] == HOLD_FRAMES
        assert r["samples_with_hold"] == (r["frames"] + r["extra_frames"]) * 40
        assert not r["strict_final"] and r["strict_first"] is None
        assert r["after_dwell"] == r["original_final"]
        assert r["after_dwell"] == (r["first_with_hold"] is not None)
    assert len(scenes) == 216
    folds = read("protocol/dojo-fold.jsonl")
    assert (
        len(folds)
        == len({(r["plan"], r["episode"], r["hardware"]) for r in folds})
        == 36
    )
    assert sum(r["stop_step"] for r in folds) == 11044
    for r in folds:
        if r["plan"] == "fold" and r["episode"] == 6 and not r["hardware"]:
            assert r["success"] and not r["legacy_at_stop"] and r["verified_success"]
    probes = json.loads((root / "protocol/dojo-checks.json").read_text())
    assert len(probes["positive"]) == 4
    assert all(
        r["success"] and r["steps"] <= 550 and r["support_frames"] == 25
        for r in probes["positive"]
    )
    assert len(probes["neutral"]) == 122
    assert all(
        r["repeat_equal"] and r["first"] is None and not r["warnings"]
        for r in probes["neutral"]
    )
