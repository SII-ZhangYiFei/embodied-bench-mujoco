"""Hardware transfer is a motion experiment only. Preserve the 481-step input panel."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from emb.assets import layout
from emb.control import X5_SPEED

pytest.importorskip("scipy")

from examples.adult_fold import make_plan
from examples.dual_fold import read_plan
from examples.fold_transfer import OPENINGS, damping_delay, transfer, write
from physics.fold_transfer import validate


def test_release_and_place():
    for seed in range(1, 7):
        phase, baseline = make_plan("fold", seed)
        release_phase, release = transfer(seed, "release")
        place_phase, place = transfer(seed, "place")
        np.testing.assert_array_equal(phase, release_phase)
        np.testing.assert_array_equal(phase, place_phase)
        np.testing.assert_array_equal(
            np.delete(release, [6, 13], axis=1), np.delete(baseline, [6, 13], axis=1)
        )
        np.testing.assert_array_equal(place[:, [6, 13]], release[:, [6, 13]])
        for j in (0, 7):
            mask = np.zeros(len(phase), dtype=bool)
            for start, side in OPENINGS:
                if (j == 0) != (side == -1):
                    continue
                mask[start - 15 : start + 26] = True
                assert release[start + 10, j + 6] == pytest.approx(15 / 44)
                assert release[start + 26, j + 6] == baseline[start + 26, j + 6]
                assert (
                    np.linalg.norm(place[start, j : j + 6] - release[start, j : j + 6])
                    > 0
                )
            np.testing.assert_array_equal(
                place[~mask, j : j + 7], baseline[~mask, j : j + 7]
            )
            peak = np.abs(np.diff(place[:, j : j + 7], axis=0)).max(axis=0) * 25
            assert (peak[:6] <= X5_SPEED).all() and peak[6] * 0.044 <= 0.15
    with pytest.raises(ValueError):
        transfer(0, "unknown")


def test_velocity_compensation():
    if not layout("fold_clothes", 0).is_file():
        pytest.skip("Optional X5 and garment assets")
    delay = damping_delay()
    assert delay[2] == pytest.approx(0.058, abs=0.0001)
    _, baseline = make_plan("fold", 2)
    _, lead = transfer(2, "lead")
    np.testing.assert_array_equal(lead[:, [6, 13]], baseline[:, [6, 13]])
    assert np.max(np.abs(lead - baseline)) > 0.005
    _, loft = transfer(2, "loft")
    np.testing.assert_array_equal(lead[:386], loft[:386])
    np.testing.assert_array_equal(lead[430:], loft[430:])
    np.testing.assert_array_equal(lead[:, [6, 13]], loft[:, [6, 13]])
    assert np.max(np.abs(lead[400] - loft[400])) > 0.01
    _, edge = transfer(2, "edge")
    np.testing.assert_array_equal(edge[:299], loft[:299])
    np.testing.assert_array_equal(edge[362:], loft[362:])
    np.testing.assert_array_equal(edge[:, [6, 13]], lead[:, [6, 13]])
    assert np.max(np.abs(edge[340] - loft[340])) > 0.005


def test_saved_panel(tmp_path):
    root = Path(__file__).resolve().parents[1] / "docs/physics"
    rows = list(
        map(json.loads, (root / "revision/cloth.jsonl").read_text().splitlines())
    )
    validate(rows)
    with pytest.raises(ValueError):
        validate(rows[:-1] + [rows[0]])
    original = {
        (r["episode"], r["hardware"]): r
        for r in map(
            json.loads, (root / "protocol/dojo-fold.jsonl").read_text().splitlines()
        )
        if r["plan"] == "fold"
    }
    lifts = {
        r["episode"]: r
        for r in map(
            json.loads, (root / "protocol/dojo-fold.jsonl").read_text().splitlines()
        )
        if r["plan"] == "lift" and r["hardware"]
    }
    for r in rows:
        assert r["final_highest_vertex_mm"] > 0
        assert isinstance(r["local_folded"], bool) and isinstance(
            r["local_folded_final"], bool
        )
        if r["profile"] == "lead" and r["episode"] == 5:
            assert r["verified_success"] and not r["local_folded"]
            assert r["mapped_offsets_at_stop_m"]["right_hem_y_m"] > -0.095
            assert r["local_offsets_xy_at_stop_mm"]["right_hem"][1] < -95
        old = original.get((r["episode"], r["hardware_control"]), lifts[r["episode"]])
        assert old["initial_vertices_sha256"] == r["initial_vertices_sha256"]
        if r["profile"] in ("old", "hw"):
            for k in (
                "success",
                "score",
                "verified_success",
                "actions_sha256",
                "final_state_sha256",
            ):
                assert r[k] == old[k]
        elif (
            r["profile"] not in ("lead", "loft", "edge")
            or layout("fold_clothes", 0).is_file()
        ):
            write(tmp_path, r["episode"], r["profile"])
            path = tmp_path / r["profile"] / "plans" / str(r["episode"]) / "fold.csv"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == r["actions_sha256"]
            np.testing.assert_array_equal(
                read_plan(path)[1],
                np.load(path.with_suffix(".npy"), allow_pickle=False),
            )


def test_wrist_geometry():
    from physics.fold_wrist import boundary_distance, closed_faces, measure, winding

    v = np.array([[0.0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    tetra = closed_faces(v, faces)
    for p, dist in [
        ([0.01, 0.02, 0.03], 0.01),
        ([-0.004, -0.003, 0.01], 0.005),
        ([-0.004, -0.003, -0.012], 0.013),
    ]:
        assert boundary_distance(tetra, np.array(p)) == pytest.approx(dist)
    assert abs(winding(tetra, np.array([0.01, 0.02, 0.03]))) == pytest.approx(1)
    outside = np.array(
        [[[0.01, 0.01, -0.005], [0.02, 0.01, -0.005], [0.01, 0.02, -0.005]]]
    )
    record = measure(tetra, outside, 0, 0.001)
    assert record["element_gap_lower_mm"] == pytest.approx(4.0, abs=1e-5)
    assert record["panel_gap_lower_mm"] == record["element_gap_lower_mm"]
    # A triangle inside the solid can have a positive shell separation.
    # Winding must still reject it, and another face cannot prove the entire panel clear.
    inside = outside + [0, 0, 0.02]
    assert measure(tetra, inside, 0, 0.001)["element_gap_lower_mm"] is None
    crossing = outside.copy()
    crossing[0, 0, 2] = 0.005
    assert measure(tetra, crossing, 0, 0.001)["element_gap_lower_mm"] is None
    assert (
        measure(tetra, np.vstack([outside, inside]), 0, 0.001)["panel_gap_lower_mm"]
        is None
    )
    with pytest.raises(ValueError):
        closed_faces(v, faces[:3])


def test_wrist_evidence():
    root = Path(__file__).resolve().parents[1] / "docs/physics/revision"
    rows = list(map(json.loads, (root / "cloth.jsonl").read_text().splitlines()))
    review = list(
        map(json.loads, (root / "cloth-wrist.jsonl").read_text().splitlines())
    )
    stable_loft = []
    for ref, actual in zip(rows, review, strict=True):
        if (
            ref["profile"] == "loft"
            and ref["verified_success"]
            and ref["local_folded"]
            and not actual["inside_vertices"]
            and ref["overlap_25hz"]["depth_mm"] <= 5
        ):
            stable_loft.append(ref["episode"])
        for k in ("profile", "episode", "overlap_25hz"):
            assert ref[k] == actual[k]
        assert actual["frames"] == 481 and actual["vertices"] == 420
        for hit in actual["inside_vertices"]:
            assert hit["depth_mm"] > 0 and abs(hit["turns"]) == 1
            assert 0 <= hit["vertex"] < 420 and 1 <= hit["frame"] <= 481
        if ref["profile"] == "lead" and ref["episode"] == 5:
            assert [(v["frame"], v["vertex"]) for v in actual["inside_vertices"]] == [
                (i, 32) for i in range(401, 408)
            ]
            assert (
                actual["element_gap_lower_mm"] > 2.5
                and actual["panel_gap_lower_mm"] is None
            )
            assert {
                a["element"] for a in actual["peak_contacts"] if a["gap_lower_mm"]
            } == {19, 438}
        links = ref["overlap_25hz"]["pair"]
        wrist = next((i for i in links if i.endswith("_link6")), None)
        if wrist:
            assert (
                actual["wrist_peak_normal_N"]
                == ref["peak_N"][wrist.split("_")[0] + "_wrist"]
            )
            assert 0 <= actual["wrist_total_normal_N"] <= actual["wrist_peak_normal_N"]
            if actual["element_gap_lower_mm"] is not None:
                assert actual["element_gap_lower_mm"] > 0
                assert abs(actual["winding_at_centroid"]) < 1e-6
    assert stable_loft == [1, 4]
