"""Initial-layout command mapping and an independent loaded-strip check."""

from pathlib import Path

import numpy as np
import pytest

from examples.retarget_fold import generate, map_xy, retarget
from physics.hem_strip import measure, strip


def flat(width, sleeve):
    return {
        "left_hem": np.array([-width, -0.15]),
        "right_hem": np.array([width, -0.15]),
        "right_shoulder": np.array([width, 0.1]),
        "left_sleeve": np.array([-sleeve, -0.1]),
        "right_sleeve": np.array([sleeve, -0.1]),
    }


def test_layout_axes_and_cuff_phase():
    ref = flat(0.1, 0.27)
    dst = flat(0.08, 0.22)
    center = np.array([0.04, 0.01])
    axes = np.array([[0.0, -1.0], [1.0, 0.0]])
    src = np.zeros(2), np.eye(2), ref
    target = center, axes, dst
    for side, i in [("left", 60), ("right", 190)]:
        for part, step in [("sleeve", i), ("hem", 310)]:
            key = side + "_" + part
            out = map_xy(ref[key], src, target, step, side)
            np.testing.assert_allclose(out, center + axes @ dst[key])
            np.testing.assert_allclose(map_xy(ref[key], src, src, step, side), ref[key])


def test_reject_unknown_schedule_and_overwrite():
    source = Path("plan.csv")
    with pytest.raises(ValueError, match="separate"):
        generate(source, source, "fold_clothes_random", 0)
    with pytest.raises(ValueError, match="446"):
        retarget(None, np.zeros((400, 14)), None, None)


def test_strip_preserves_mass_and_relaxes():
    results = []
    for bound in (False, True):
        m, n = strip(bound)
        assert m.body_mass.sum() == pytest.approx(0.21386 * 0.080 * 0.180)
        with pytest.raises(ValueError):
            measure(m, n, -0.1)
        low = measure(m, n, 0.125)
        loaded = measure(m, n, 1.0)
        assert abs(loaded["residual_mean"]) < 0.005
        results.append((low, loaded))
    assert results[0][0]["peak_local"] == pytest.approx(
        results[1][0]["peak_local"], abs=1e-8
    )
    assert 0.25 < results[1][1]["peak_local"] < results[0][1]["peak_local"]


def test_near_snag_offsets_only_change_the_four_joints_during_release():
    from examples.release_offsets import perturb

    a = np.zeros((446, 14))
    shifted, deg = perturb(a, 4)
    np.testing.assert_array_equal(a, 0)
    np.testing.assert_array_equal(shifted, perturb(a, 4)[0])
    assert not np.array_equal(shifted, perturb(a, 5)[0])
    np.testing.assert_array_equal(shifted[:370], 0)
    np.testing.assert_array_equal(shifted[397:], 0)
    np.testing.assert_array_equal(shifted[:, [1, 2, 3, 5, 6, 8, 9, 10, 12, 13]], 0)
    assert np.max(np.abs(deg)) <= 0.75
    np.testing.assert_allclose(shifted[380, [0, 4, 7, 11]], np.deg2rad(deg))


def test_panel_resistance_covers_interior_and_preserves_low_load():
    hem, grid = strip(True)
    panel, grid2 = strip(True, panels=True)
    assert panel.ntendon > hem.ntendon
    np.testing.assert_array_equal(hem.body_mass, panel.body_mass)
    np.testing.assert_array_equal(grid, grid2)
    assert measure(hem, grid, 1.0) == measure(panel, grid2, 1.0)
    x = measure(hem, grid, 4.0)
    y = measure(panel, grid2, 4.0)
    assert 0.35 < y["peak_center"] < x["peak_center"]
    assert y["peak_local"] < 0.3
