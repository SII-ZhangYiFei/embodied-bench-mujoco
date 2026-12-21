"""Isolated geometry tests and consistency of the fixed action transfer panel."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from physics.scale_force import imminent, install, ratio


def fixture(free=False):
    shape = '<geom type="box" size=".01 .1 .1" pos=".03 0 0"/>'
    if free:
        shape = "<body><freejoint/>" + shape + "</body>"
    m = mj.MjModel.from_xml_string(f"""<mujoco>
        <option timestep=".002" cone="elliptic"/>
        <worldbody>
            {shape}
            <body name="robot0_base">
                <joint type="slide" axis="1 0 0"/>
                <geom size=".001" mass=".4" contype="0" conaffinity="0"/>
                <body name="gripper0_hand">
                    <geom type="sphere" size=".01" mass=".4"/>
                </body>
            </body>
        </worldbody>
    </mujoco>""")
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    ctrl = SimpleNamespace(
        interpolator_pos=None,
        interpolator_ori=None,
        ee_pos=np.zeros(3),
        ee_ori_mat=np.eye(3),
        goal_pos=np.array([0.03, 0, 0]),
        goal_ori=np.eye(3),
        set_goal=lambda: None,
    )
    return SimpleNamespace(
        model=m, data=d, env=SimpleNamespace(robots=[SimpleNamespace(controller=ctrl)])
    ), ctrl


def test_gain():
    assert ratio(0.010, 0.030) == pytest.approx(0.25)
    assert ratio(-0.001, 0.010) == pytest.approx(0.25)
    assert ratio(0.010, -0.030) == 1
    with pytest.raises(ValueError):
        ratio(0.010, np.nan)


@pytest.mark.parametrize("free", [True, False])
def test_fixture_approach(free):
    e, c = fixture(free)
    m, d = e.model, e.data
    gap = m.geom_gap.copy()
    margin = m.body_margin.copy()
    limited = install(e)
    c.set_goal()
    np.testing.assert_allclose(c.goal_pos, [0.03 if free else 0.0075, 0.0, 0.0])
    assert len(limited) == int(not free)
    c.goal_pos = np.array([-0.03, 0, 0])
    c.set_goal()
    np.testing.assert_array_equal(c.goal_pos, [-0.03, 0, 0])
    np.testing.assert_array_equal(m.geom_gap, gap)
    np.testing.assert_array_equal(m.body_margin, margin)
    assert d.ncon == 0 and d.time == 0


def test_probe_cleanup_on_failure(monkeypatch):
    e, c = fixture()
    m = e.model
    gap = m.geom_gap.copy()
    margin = m.body_margin.copy()
    install(e)

    def fail(model, data):
        assert data is not e.data
        assert model.geom_gap.max() == 0.06
        raise RuntimeError("test")

    monkeypatch.setattr(mj, "mj_collision", fail)
    with pytest.raises(RuntimeError, match="test"):
        c.set_goal()
    np.testing.assert_array_equal(m.geom_gap, gap)
    np.testing.assert_array_equal(m.body_margin, margin)


def test_transfers_match_published_episodes():
    import json
    from pathlib import Path

    from physics.scale_report import check, cohort

    root = Path(__file__).resolve().parents[1] / "docs/physics/scale"

    def read(name):
        return list(map(json.loads, (root / f"{name}.jsonl").read_text().splitlines()))

    def key(r):
        return r["model"], r["suite"], r["task"], r["episode"]

    selected = cohort("first")
    pinned = {
        key(r): r
        for r in read("launch")
        if r["profile"] == "reference" and check(r) in selected
    }
    projected = read("force-predictive")
    predicted = {key(r): r for r in projected}
    assert set(predicted) == set(pinned) and len(projected) == len(pinned)
    transfers = read("force")
    assert len(transfers) == len(pinned) == 106
    assert set(map(key, transfers)) == set(pinned)
    for r in transfers:
        job = pinned[key(r)]
        before = r["reference"]
        extra = predicted[key(r)]
        assert all(extra[k] == job[k] for k in ("initial_sha256", "actions_sha256"))
        assert all(r[k] == job[k] for k in ("initial_sha256", "actions_sha256"))
        assert all(
            before[k] == job[k]
            for k in ("steps", "pair_N", "peak_depth_mm", "force_pair")
        )
        assert before["success"] == (job["status"] == "success")
        assert not before["limited"]
        for after in (r["approach"], extra["predictive"]):
            assert 10 < after["steps"] <= before["steps"]
            assert after["steps"] == before["steps"] or after["success"]
            if not after["limited"]:
                assert before == after
        for q in (before, r["approach"], extra["predictive"]):
            assert 0 <= q["limited"] <= q["steps"]
            assert 1 <= q["sample"] <= 25 * q["steps"]
            assert (
                (q["pair_N"] > 500)
                == bool(q["high_samples"])
                == (q["first_high"] is not None)
            )
            if q["pair_N"] > 500:
                assert 1 <= q["first_high"] <= q["sample"]
                assert q["dominant_normal_N"] <= q["point_N"] and q["contacts"] > 0
    for collection, k, expected in (
        (transfers, "reference", (43, 13, 12, 4, 0)),
        (transfers, "approach", (34, 4, 6, 4, 73)),
        (projected, "predictive", (43, 8, 8, 4, 29)),
    ):
        group = [r[k] for r in collection]
        assert (
            sum(r["success"] for r in group),
            sum(r["pair_N"] > 500 for r in group),
            sum(r["point_N"] > 500 for r in group),
            sum(r["peak_depth_mm"] > 5 for r in group),
            sum(bool(r["limited"]) for r in group),
        ) == expected
    assert all(
        predicted[key(r)]["predictive"]["success"] == r["reference"]["success"]
        for r in transfers
    )
    points = read("force-points")
    only = {
        key(r): r["reference"]
        for r in transfers
        if r["reference"]["pair_N"] <= 500 < r["reference"]["point_N"]
    }
    assert len(points) == len(only) == 3 and set(only) == set(map(key, points))
    for r in points:
        assert all(r[k] == v for k, v in only[key(r)].items())
        assert r["point_N"] == max(v["normal_N"] for v in r["at_point_peak"])
        total = np.sum([v["world_N"] for v in r["at_point_peak"]], axis=0)
        assert np.linalg.norm(total) == pytest.approx(r["point_pair_N"])
        assert r["point_pair_N"] <= r["pair_N"] + 1e-8
    incidents = read("force-incidents")
    assert len(incidents) == 13
    high = {key(r): r["reference"] for r in transfers if r["reference"]["pair_N"] > 500}
    assert len(high) == 13 and set(high) == set(map(key, incidents))
    for r in incidents:
        assert all(r[k] == v for k, v in high[key(r)].items())
        assert len(r["preceding_N"]) == min(r["sample"] - 1, 25)
        assert len(r["com_speed_m_s"]) == 2


def test_imminent():
    assert imminent(0.01, 0.2)
    assert not imminent(0.01, 0.19)
    assert not imminent(0.01, -0.2)
    assert imminent(-0.0001, -0.2)
    with pytest.raises(ValueError):
        imminent(0.01, np.inf)


def test_predictive_waits_for_measured_motion():
    e, c = fixture()
    limited = install(e, predictive=True)
    c.set_goal()
    assert not limited
    e.data.qvel[0] = 0.3
    mj.mj_forward(e.model, e.data)
    c.set_goal()
    assert len(limited) == 1
    np.testing.assert_allclose(c.goal_pos, [0.0075, 0.0, 0.0])
