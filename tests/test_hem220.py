"""Unit checks for the adult hem withdrawal. Full episodes are audited separately."""

import mujoco as mj
import numpy as np
import pytest

from emb.assets import layout
from emb.control import X5_MAX, X5_MIN, X5_RATE
from emb.dojo import RoboDojo
from emb.sewn_guard import JerseyRecovery
from emb.x5_ik import inverse


@pytest.mark.parametrize(
    "feed, min_x, max_y, min_z, lift_s",
    [
        (0, 155, 55, 20, JerseyRecovery.LIFT_S),
        (30, 170, 35, 30, JerseyRecovery.NARROW_LIFT_S),
        (42, 195, 35, 30, JerseyRecovery.LIFT_S),
    ],
)
def test_cartesian_withdrawal_limits(feed, min_x, max_y, min_z, lift_s):
    # Check the unclipped path, including yaw compensation. Clipping an
    # unreachable Cartesian command would hide a joint limit violation.
    def smooth(duration):
        t = np.linspace(0, 1, round(duration * 1000) + 1)
        return t * t * (3 - 2 * t)

    slide = smooth(JerseyRecovery.INWARD_S) if feed else np.array([0.0])
    rise = smooth(lift_s)[1:]
    for x in (-270, -min_x):
        for y in (-max_y, max_y):
            for z in (min_z, 60):
                low = z - 6 if feed else z
                xs = np.r_[x + feed * slide, np.full_like(rise, x + feed)]
                zs = np.r_[z + (low - z) * slide, low + (151 - low) * rise]
                for side in (-1, 1):
                    q = np.array(
                        [
                            inverse(u, y, h, 0, np.pi / 4, 14, side)[:6]
                            for u, h in zip(xs, zs, strict=True)
                        ]
                    )
                    q[:, 5] += q[:, 0] - q[0, 0]
                    assert np.all(q >= X5_MIN) and np.all(q <= X5_MAX)
                    assert np.all(np.abs(np.diff(q, axis=0)) <= X5_RATE[:6] * 0.001)


@pytest.fixture
def bench(monkeypatch):
    if not layout("fold_clothes", 0).is_file():
        pytest.skip("Optional RoboDojo assets")
    with RoboDojo("fold_clothes", physics="reference", cloth="adult_guard") as env:
        env.reset(0)
        m, d, g = env.model, env.data, env.touch
        assert isinstance(g, JerseyRecovery)
        for i, *_ in g.arms:
            side = 1 if i else -1
            q = inverse(-195, 0, 39, 0, np.pi / 4, 44, side)
            d.ctrl[i : i + 8] = d.qpos[i : i + 8] = np.r_[q[:6], 0.044, 0.044]
        mj.mj_forward(m, d)
        loads = [0.55, 0.0]
        monkeypatch.setattr(
            g, "_load", lambda m, d, a, b: loads[int(a == g.arms[1][2])]
        )
        yield m, d, g, loads


def test_persistent_load_on_one_jaw_and_retraction(bench, monkeypatch):
    m, d, g, loads = bench
    target = d.ctrl[:16].copy()
    initial = d.qpos.copy()
    for _ in range(11):
        g.command(m, d, target)
        d.time += 0.001
    assert not g.events
    cmd = g.command(m, d, target)
    assert g.latched and g.events[-1]["side"] == "left"
    assert g.events[-1]["threshold_N"] == pytest.approx(0.1 * g.weight)
    event = g.events[-1]
    assert event["time_s"] == event["recovery_s"]
    assert np.all(np.abs(cmd - target) <= X5_RATE * 0.001 + 1e-14)
    d.time += 0.35
    cmd = g.command(m, d, target)
    assert np.all(np.abs(cmd - target) <= X5_RATE * 0.001 + 1e-14)
    assert cmd[6] < target[6]
    loads[0] = 0
    for _ in range(g.QUIET_SAMPLES):
        d.time += 0.001
        g.command(m, d, target)
    assert "released_s" not in event
    high = g._tips(d)
    high[:, 2] = g.height + 0.151
    monkeypatch.setattr(g, "_tips", lambda d: high)
    for _ in range(g.QUIET_SAMPLES):
        d.time += 0.001
        g.command(m, d, target)
    assert "released_s" in event and "cleared_s" not in event
    d.time = event["time_s"] + g.HOLD_S + 0.01
    g.command(m, d, target)
    assert "cleared_s" in event and not g.latched
    np.testing.assert_array_equal(initial, d.qpos)
    assert not d.xfrc_applied.any() and not d.qfrc_applied.any()


@pytest.mark.parametrize("condition", ("overload", "timeout", "gap"))
def test_abort_keeps_position_guard(bench, monkeypatch, condition):
    m, d, g, loads = bench
    target = d.ctrl[:16].copy()
    loads[0] = g.weight * 1.1
    g.command(m, d, target)
    assert g.latched
    if condition == "timeout":
        d.time = g.TIMEOUT_S + 0.01
    elif condition == "overload":
        loads[0] = g.OVERLOAD_N + 0.1
    else:
        monkeypatch.setattr(g, "_housing_gap", lambda m, d: 0.01)
    cmd = g.command(m, d, target)
    assert "aborted_s" in g.events[-1] and g.latched
    np.testing.assert_array_equal(cmd.reshape(2, 8)[:, :6], target.reshape(2, 8)[:, :6])


def test_no_recovery_on_pinch_or_target_close(bench):
    m, d, g, _ = bench
    target = d.ctrl[:16].copy()
    target[6:8] = 0.0
    assert not g._zone(m, d, target)
    d.qpos[14:16] = 0.005
    assert not g._zone(m, d, d.ctrl[:16])


@pytest.mark.parametrize("x, feed, lift_ms", [(224, 42, 250), (195, 30, 450)])
def test_inward_feed_preserves_clearance(bench, x, feed, lift_ms):
    m, d, g, loads = bench
    for i, *_ in g.arms:
        side = 1 if i else -1
        q = inverse(-x, 0, 39, 0, np.arctan2(210, 405 - x), 44, side)
        d.ctrl[i : i + 8] = d.qpos[i : i + 8] = np.r_[q[:6], 0.044, 0.044]
    mj.mj_forward(m, d)
    target = d.ctrl[:16].copy()
    loads[:] = [0.0, 1.2 * g.weight]
    g.command(m, d, target)
    assert g.wide == (feed == 42)
    assert g.events[-1]["inward_feed_mm"] == feed
    assert g.events[-1]["side"] == "right"
    positions = {}
    for i in range(1, 251 + lift_ms):
        command = g._rise(m, d, target, i * 0.001)
        assert np.all(np.abs(command - d.ctrl[:16]) <= X5_RATE * 0.001 + 1e-14)
        d.ctrl[:16] = command
        if i % 25 == 0:
            d.qpos[:16] = command
            mj.mj_kinematics(m, d)
            positions[i] = (g._tips(d) - [0, 0, g.height]) * 1000
    samples = np.stack(list(positions.values()))
    assert samples[:, :, 2].min() >= 32.9
    assert (samples[:, 1, 0] - samples[:, 0, 0]).min() >= 2 * (x - feed) - 0.1
    # The two recovery paths use different rise times. Both must finish
    # the inward feed before lifting and maintain their horizontal span.
    for elapsed, height in [(0, 33), (lift_ms // 2, 92), (lift_ms, 151)]:
        np.testing.assert_allclose(
            positions[250 + elapsed],
            [[feed - x, 0, height], [x - feed, 0, height]],
            atol=0.01,
        )


@pytest.mark.parametrize("axis, value", [(0, 169), (1, 36), (2, 29)])
def test_vertical_fallback_outside_inward_zone(bench, monkeypatch, axis, value):
    m, d, g, loads = bench
    tips = g._tips(d)
    tips[1, axis] = value * 0.001 + (g.height if axis == 2 else 0)
    monkeypatch.setattr(g, "_tips", lambda d: tips)
    loads[0] = 1.2 * g.weight
    target = d.ctrl[:16].copy()
    g.command(m, d, target)
    assert "recovery_s" in g.events[-1]
    assert g.inward_mm == 0 and "inward_feed_mm" not in g.events[-1]
    cmd = g._rise(m, d, target, g.FEED_S + g.LIFT_S)
    np.testing.assert_array_equal(cmd[[0, 5, 8, 13]], target[[0, 5, 8, 13]])
