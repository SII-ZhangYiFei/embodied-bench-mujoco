"""Regression tests for split X5 wrist collisions and their comparison protocol."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from emb import dojo
from emb.assets import ROBOT, layout
from physics.fold_hull import check_pair, components, partition, split_scene

DATA = Path(__file__).resolve().parents[1] / "docs/physics/revision"


def test_slab_cuts_keep_crossings_even_without_original_vertices():
    tri = np.array([[[-2.0, 0, 1], [2.0, 0, 1], [2.0, 4, 1]]])
    left, middle, right = list(partition(tri, 0, (-1, 1)))
    np.testing.assert_array_equal(
        middle, [[-1, 0, 1], [-1, 1, 1], [1, 0, 1], [1, 3, 1]]
    )
    np.testing.assert_array_equal(left[1:], middle[:2])
    np.testing.assert_array_equal(right[:2], middle[2:])
    assert {tuple(x) for x in tri[0]} <= {tuple(x) for x in np.vstack([left, right])}


def test_unexpected_assets_rejected(tmp_path):
    pytest.importorskip("scipy")
    f = tmp_path / "wrong.stl"
    f.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="pinned"):
        list(components(f))


@pytest.mark.skipif(
    not layout("fold_clothes", 0).is_file(), reason="local RoboDojo assets"
)
def test_split_wrist_coverage_and_calibration():
    ConvexHull = pytest.importorskip("scipy.spatial").ConvexHull
    path = ROBOT / "meshes/link6.STL"
    parts = list(components(path))
    tri = np.fromfile(path, dtype="(3,)<f4,(3,3)<f4,<u2", offset=84)["f1"].astype(float)
    v = np.unique(tri.reshape(-1, 3), axis=0)
    assert len(parts) == 12
    assert {tuple(x) for x in v} <= {tuple(x) for x in np.vstack(parts)}
    assert ConvexHull(v).volume * 1e6 == pytest.approx(412.216, abs=0.001)
    assert sum(ConvexHull(p).volume for p in parts) * 1e6 == pytest.approx(
        219.241, abs=0.001
    )

    def create():
        return dojo.RoboDojo(
            "fold_clothes",
            physics="reference",
            cloth="adult_ref",
            hardware_control=True,
        )

    original = dojo.scene
    with create() as old:
        old.reset(5)
        with patch.object(dojo, "scene", split_scene), create() as new:
            new.reset(5)
            check_pair(old.model, new.model)
            np.testing.assert_array_equal(old.data.qpos, new.data.qpos)
    assert dojo.scene is original


def test_geometry_rows():
    data = [
        json.loads(line)
        for line in (DATA / "hull.geometry.jsonl").read_text().splitlines()
    ]
    assert [r["episode"] for r in data] == list(range(1, 7))
    for mode, touching, excess in [("single", 205, 38), ("pieces", 50, 15)]:
        assert sum(r[mode]["touching"] for r in data) == touching
        assert sum(r[mode]["over_5mm"] for r in data) == excess
        assert all(r[mode]["frames"] == 481 for r in data)
    assert data[4]["single"]["peak"]["frame"] == 403
    assert data[4]["single"]["peak"]["element"] == 19
    assert data[4]["pieces"]["peak"]["depth_mm"] == pytest.approx(5.269, abs=0.001)


def test_dynamics_pairing():
    def load(name):
        return list(map(json.loads, (DATA / name).read_text().splitlines()))

    geometry = load("hull.geometry.jsonl")
    dynamic = load("hull.dynamics.jsonl")
    assert len(dynamic) == 6
    for a, b in zip(geometry, dynamic, strict=True):
        assert a["episode"] == b["episode"]
        assert a["actions_sha256"] == b["actions_sha256"]
        assert b["hardware_control"] and b["gsm"] == 220 and b["per_slide_limit_N"] == 4
        assert b["steps"] == 481 and b["samples"] == 38480
        assert b["pieces"]["frames"] == 481
        if b["verified_success"]:
            assert (
                b["success"]
                and not b["physical_failures"]
                and not b["release_failures"]
            )
    winner = dynamic[4]
    assert winner["score"] == 100 and winner["stop_step"] == 461
    assert winner["verified_success"] and winner["local_folded"]
    assert winner["peak_wrist_N"] == winner["pieces"]["touching"] == 0
    assert winner["overlap_25hz"]["depth_mm"] == pytest.approx(4.185, abs=0.001)
    assert winner["peak_extension_pct"] == pytest.approx(20.703, abs=0.001)
    assert sum(r["pieces"]["over_5mm"] for r in dynamic) == 42
    assert sum(r["pieces"]["touching"] for r in dynamic) == 85
    assert [r["episode"] for r in dynamic if r["verified_success"]] == [1, 5]
    assert [
        r["episode"]
        for r in dynamic
        if r["verified_success"] and r["overlap_25hz"]["depth_mm"] <= 5
    ] == [5]
