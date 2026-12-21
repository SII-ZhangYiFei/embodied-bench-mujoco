"""Check pinned reward semantics. Synthetic markers are fixtures, never real rollouts."""

import mujoco as mj
import numpy as np
import pytest

from emb import CACHE
from emb.assets import layout
from emb.dojo import RoboDojo
from physics.fold_judge import Adapter, evaluate, project, upstream


@pytest.fixture
def adapter():
    if not layout("fold_clothes", 0).is_file() or not (CACHE / "dojo").is_dir():
        pytest.skip("Optional RoboDojo checkout and assets")
    with RoboDojo("fold_clothes", physics="reference") as e:
        e.reset(0)
        bridge = Adapter(e)
        bridge.update()
        yield bridge


def test_reject_unpinned(tmp_path):
    (tmp_path / "utils").mkdir()
    (tmp_path / "utils/transformer.py").write_text("raise RuntimeError")
    with pytest.raises(ValueError, match="Expected RoboDojo"):
        upstream(tmp_path)


def test_barycentric():
    triangles = np.array([[[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]])
    for p, expected in [([0.5, 0.5], [0.5, 0.5]), ([2.0, 2.0], [1.0, 1.0])]:
        i, w = project(triangles, np.array(p))
        np.testing.assert_allclose(w @ triangles[i], expected)


def set_pose(a, left=0.0, right=0.0, opened=True):
    a.e.data.qpos[[0, 8]] = left, right
    a.e.data.qpos[[6, 7, 14, 15]] = 0.044 if opened else 0.0
    mj.mj_kinematics(a.e.model, a.e.data)


def tuck_sleeves(a):
    for side, other in [("left", "right"), ("right", "left")]:
        a.vertices[a.ids[side + "_sleeve"]] = a.vertices[a.ids[other + "_chest"]].copy()


def tuck_hem(a):
    for side in ["left", "right"]:
        a.vertices[a.ids[side + "_hem"]] = a.vertices[a.ids[side + "_shoulder"]].copy()


def test_two_releases_home_and_veto_gate(adapter):
    a = adapter
    assert len(a.ids) == 8 and max(a.offset_mm.values()) < 1e-6
    assert a.step()["score"] == 0
    set_pose(a, 0.8, 0.8, opened=False)
    assert not a.step()["home"]
    tuck_sleeves(a)
    set_pose(a, 0.8, 0.8)
    assert a.step()["score"] == 20
    tuck_hem(a)
    assert a.step()["stages"] == 1  # no new opening edge
    set_pose(a, 0.8, 0.8, opened=False)
    a.step()
    set_pose(a, 0.8, 0.8)
    s = a.step()
    assert s["stages"] == 2 and s["score"] == 20 and not s["reward"]
    set_pose(a)
    s = a.step()
    assert s["gate"] and s["score"] == 100 and s["reward"] == 1 and not s["veto"]


def test_one_arm_return_before_sleeves(adapter):
    a = adapter
    set_pose(a, 0.8, 0.8, opened=False)
    assert not a.step()["veto"]
    tuck_hem(a)
    set_pose(a, 0, 0.8, opened=False)
    s = a.step()
    assert s["left_home"] and not s["right_home"]
    assert s["veto"] and not s["reward"]


def test_directed_angle_gripper_scale(adapter):
    a = adapter
    tuck_hem(a)
    i, j = a.ids["left_hem"], a.ids["right_hem"]
    a.vertices[i], a.vertices[j] = a.vertices[j], a.vertices[i]
    assert not a.diagnostics()["hem_shoulder_deg"]["passed"]
    a.e.data.qpos[6:8] = [0.022, 0.034]
    assert a.step()["open"]
    a.e.data.qpos[6:8] = [0.021, 0.034]
    assert not a.step()["open"]


def test_replay(adapter, tmp_path):
    e = adapter.e
    e.step(e.neutral)
    file = tmp_path / "trace.npz"
    states = {k: getattr(e.data, k)[None, :] for k in ("qpos", "qvel", "ctrl")}
    np.savez(file, **states, time=[0.04])
    raw = e.data.flexvert_xpos.copy()
    adapter.snapshot(file)
    np.testing.assert_allclose(e.data.flexvert_xpos, raw, atol=1e-5)
    result = evaluate(file)
    assert not result["success"] and result["score"] == 0
    assert result["events"][0]["gate"]
    np.savez(file, **states, time=[0.1])
    with pytest.raises(ValueError, match="25 Hz"):
        evaluate(file)
