"""Preserve the old X5 profile and independently check the surface geometry metric."""

import json
from pathlib import Path

import numpy as np
import pytest

from emb.assets import ROBOT, layout
from emb.dojo import RoboDojo
from physics.fold_scale import housing_context
from physics.fold_scale_audit import finger_boxes, triangle_box_depth, validate

ROOT = Path(__file__).resolve().parents[1] / "docs/physics"


def test_depth_crosses_without_enclosed_vertices():
    # The box centre lies in the first triangle though every vertex is outside.
    t = np.array([[[-3.0, -3.0, 0.0], [3.0, -3.0, 0.0], [0.0, 3.0, 0.0]]])
    triangles = np.vstack([t, t + [0, 0, 0.75], t + [0, 0, 1], t + [0, 0, 2]])
    sizes = [3, 2, 1]
    np.testing.assert_allclose(triangle_box_depth(triangles, sizes), [1, 0.25, 0, 0])
    np.testing.assert_allclose(
        triangle_box_depth(triangles[:, ::-1], sizes), [1, 0.25, 0, 0]
    )
    with pytest.raises(ValueError):
        triangle_box_depth(t, [0, 1, 1])
    with pytest.raises(ValueError):
        triangle_box_depth(t * np.nan, sizes)


def test_triangle_depth_with_linear_program():
    optimize = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(125)
    t = rng.uniform(-0.04, 0.04, (48, 3, 3))
    sizes = np.array([0.020, 0.0035, 0.009])
    expected = []
    for v in t:
        # Independent solution in barycentric coordinates: maximize the
        # minimum distance to the six faces over all points of the triangle.
        a = np.c_[np.vstack([v.T, -v.T]), np.ones(6)]
        sol = optimize.linprog(
            [0, 0, 0, -1],
            A_ub=a,
            b_ub=np.tile(sizes, 2),
            A_eq=[[1, 1, 1, 0]],
            b_eq=[1],
            bounds=[(0, None)] * 3 + [(None, None)],
        )
        assert sol.success
        expected.append(max(0.0, -sol.fun))
    np.testing.assert_allclose(
        triangle_box_depth(t, sizes), expected, atol=1e-9, rtol=0
    )


def test_profile_changes_exactly_six_housings():
    if not ((ROBOT / "X5A.urdf").is_file() and layout("fold_clothes", 0).is_file()):
        pytest.skip("Optional X5 assets")
    from emb import cotton

    original = cotton.configure
    kwargs = {"physics": "reference", "cloth": "adult_ref", "hardware_control": True}
    with housing_context(), RoboDojo("fold_clothes", **kwargs) as b:
        b.reset(13)
        fresh = b.model
    assert cotton.configure is original
    with RoboDojo("fold_clothes", **kwargs) as e:
        e.reset(13)
        old = e.model
        assert len(finger_boxes(old)) == 8
        changed = np.any(old.geom_solref != fresh.geom_solref, axis=1)
        assert changed.sum() == 6
        np.testing.assert_array_equal(
            changed, np.any(old.geom_solimp != fresh.geom_solimp, axis=1)
        )
        np.testing.assert_array_equal(
            fresh.geom_solref[changed], np.tile([0.001, 1], (6, 1))
        )
        for name in (
            "body_mass",
            "body_inertia",
            "geom_size",
            "geom_pos",
            "geom_friction",
            "geom_contype",
            "geom_conaffinity",
            "actuator_gainprm",
            "actuator_biasprm",
            "actuator_forcerange",
            "flex_radius",
            "flex_solref",
            "flex_solimp",
        ):
            np.testing.assert_array_equal(getattr(old, name), getattr(fresh, name))


def test_complete_saved_experiment():
    rows = list(map(json.loads, (ROOT / "scale/fold.jsonl").read_text().splitlines()))
    validate(rows)
    with pytest.raises(ValueError):
        validate(rows[:-1])
    with pytest.raises(ValueError):
        validate(rows + [rows[-1]])
    with pytest.raises(ValueError):
        validate(rows[:-1] + [{**rows[-1], "actions_sha256": "a" * 64}])
    with pytest.raises(ValueError, match="Repeated final state"):
        validate(
            rows[:-1]
            + [{**rows[-1], "final_state_sha256": rows[0]["final_state_sha256"]}]
        )
    with pytest.raises(ValueError, match="Incorrect seeded pose"):
        validate(rows[:-1] + [{**rows[-1], "yaw_deg": 90.0}])
    prior = {
        r["episode"]: r
        for r in map(
            json.loads, (ROOT / "revision/cloth.jsonl").read_text().splitlines()
        )
        if r["profile"] == "loft"
    }
    for r in rows:
        if r["episode"] in prior and r["profile"] == "loft":
            for k in (
                "actions_sha256",
                "initial_vertices_sha256",
                "final_state_sha256",
                "success",
                "verified_success",
                "overlap_25hz",
            ):
                assert r[k] == prior[r["episode"]][k]


def test_selected_sleeve_trajectory():
    if not (ROBOT / "X5A.urdf").is_file() or not layout("fold_clothes", 0).is_file():
        pytest.skip("Optional X5 assets")
    from examples.fold_scale_sleeve import reach
    from examples.fold_transfer import transfer

    for seed in (1, 6):
        labels, a = transfer(seed, "loft")
        phases, b = reach(seed)
        np.testing.assert_array_equal(labels, phases)
        np.testing.assert_array_equal(a[:102], b[:102])
        np.testing.assert_array_equal(a[145:], b[145:])
        np.testing.assert_array_equal(a[:, 6:], b[:, 6:])
        assert np.max(np.abs(a - b)) > 0.01


def test_wrist_peak_measurements():
    peaks = list(
        map(json.loads, (ROOT / "scale/fold-peaks.jsonl").read_text().splitlines())
    )
    assert [p["episode"] for p in peaks] == [19, 13, 15]
    peak = peaks[0]
    assert peak["element"] == 423
    assert peak["overlap_25hz"]["depth_mm"] > 17
    assert 0.68 < peak["element_gap_lower_mm"] < 0.69
    assert peak["wrist_total_normal_N"] > 0.7
    assert not peak["inside_vertices"] and peak["panel_gap_lower_mm"] is None
    assert peaks[1]["element_gap_lower_mm"] is None
    assert peaks[2]["element_gap_lower_mm"] > 6


def test_near_reset_translates_only_garment():
    if not (ROBOT / "X5A.urdf").is_file() or not layout("fold_clothes", 0).is_file():
        pytest.skip("Optional X5 assets")
    from physics.fold_scale_settle import place_near_table

    with RoboDojo(
        "fold_clothes", physics="reference", cloth="adult_ref", hardware_control=True
    ) as e:
        e.reset(13)
        d = e.data
        ctrl = d.ctrl.copy()
        positions = d.qpos.copy()
        initial = d.flexvert_xpos.copy()
        assert place_near_table(e) == pytest.approx(-10.499)
        assert d.time == 0 and not d.qvel.any()
        np.testing.assert_array_equal(d.ctrl, ctrl)
        np.testing.assert_array_equal(d.qpos[:16], positions[:16])
        np.testing.assert_allclose(
            d.flexvert_xpos, initial - [0, 0, 0.010499], atol=1e-12, rtol=0
        )
        with pytest.raises(ValueError):
            place_near_table(e)
        e.reset(13)
        np.testing.assert_array_equal(d.qpos, positions)


def test_reset_probe():
    baseline = {
        r["episode"]: r
        for r in map(json.loads, (ROOT / "scale/fold.jsonl").read_text().splitlines())
        if r["profile"] == "loft"
    }
    rows = list(
        map(json.loads, (ROOT / "scale/fold-settle.jsonl").read_text().splitlines())
    )
    assert len(rows) == len({r["initial_vertices_sha256"] for r in rows}) == 40
    pairs = {(r["episode"], r["profile"]): r for r in rows}
    for i in range(13, 33):
        a, b = pairs[i, "loft"], pairs[i, "near"]
        assert a["initial_vertices_sha256"] == baseline[i]["initial_vertices_sha256"]
        assert a["table_peak_N"] == baseline[i]["peak_N"]["table"]
        assert a["initial_gap_mm"] == pytest.approx(10.5)
        assert b["initial_gap_mm"] == pytest.approx(0.001)
        assert 0 < b["max_overlap_mm"] < a["max_overlap_mm"]
        assert 0 < b["table_peak_N"] < 10 < a["table_peak_N"]
        for r in (a, b):
            assert r["min_center_height_mm"] > 0
            assert r["final_20ms_N"] == pytest.approx(r["weight_N"], rel=0.001)


def test_sleeve_evidence():
    from physics.fold_scale_audit import strict

    baseline = {
        r["episode"]: r
        for r in map(json.loads, (ROOT / "scale/fold.jsonl").read_text().splitlines())
        if r["profile"] == "housing"
    }
    cases = list(
        map(json.loads, (ROOT / "scale/fold-sleeve.jsonl").read_text().splitlines())
    )
    assert [r["episode"] for r in cases] == [1, 6]
    for r in cases:
        a = baseline[r["episode"]]
        assert a["failed_criteria_at_stop"] == ["left_sleeve_x_m"]
        assert r["housing_offset_mm"] < -125
        assert r["profile"] == "sleeve" and r["strict"] == strict(r)
        for k in (
            "initial_vertices_sha256",
            "mass_g",
            "gsm",
            "per_slide_limit_N",
            "steps",
            "samples",
            "hardware_control",
        ):
            assert a[k] == r[k]
        assert a["actions_sha256"] != r["actions_sha256"]
        assert a["final_state_sha256"] != r["final_state_sha256"]
