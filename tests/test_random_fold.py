"""Regression checks for the random shirt judge and conditional rates."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from emb import CACHE
from emb.assets import layout
from emb.dojo import RoboDojo
from physics.fold_judge import Adapter, trace_layout
from physics.random_fold import outcomes, paired_contacts, summarize
from physics.random_fold_strain import EdgePeak


def test_layout_metadata_is_not_silently_dropped():
    assert trace_layout({}) == ("fold_clothes", 0)
    tr = {"task": np.array("fold_clothes_random"), "episode": np.array(2)}
    assert trace_layout(tr) == ("fold_clothes_random", 2)
    for bad in (
        {"task": tr["task"]},
        {"episode": tr["episode"]},
        {**tr, "task": "stack_blocks"},
        {**tr, "episode": np.array(1.2)},
    ):
        with pytest.raises(ValueError):
            trace_layout(bad)
    with pytest.raises(IndexError):
        trace_layout({**tr, "episode": np.array(30)})


def test_layout_digest_must_match(tmp_path, monkeypatch):
    source = tmp_path / "layout.json"
    original = b"{}"
    source.write_bytes(original)
    tr = {
        "task": np.array("fold_clothes_random"),
        "episode": np.array(2),
        "layout_sha256": np.array(hashlib.sha256(original).hexdigest()),
    }
    monkeypatch.setattr("physics.fold_judge.layout", lambda task, index: source)
    assert trace_layout(tr) == ("fold_clothes_random", 2)
    source.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Layout has changed"):
        trace_layout(tr)


def test_trigger_and_recovery_denominators():
    def run(i, events, held=False, free=True, physical=True):
        return {
            "initial_vertices_sha256": str(i),
            "success": False,
            "verified_success": False,
            **outcomes(events, held, free, physical, 10),
        }

    none = run(0, [])
    rates = summarize([none])
    assert rates["unload_rate"] is rates["active_recovery_rate"] is None
    with pytest.raises(ValueError):
        summarize([none, none])
    passive = {"time_s": 1, "released_s": 2}
    active = {**passive, "recovery_s": 1, "cleared_s": 3}
    rows = [
        none,
        run(1, [passive]),
        run(2, [active]),
        run(3, [{"time_s": 1}], True),
        run(4, [{**active, "aborted_s": 1.5}]),
        run(5, [active], physical=False),
        run(6, [active], free=False),
        run(7, [{**active, "cleared_s": 10.2}]),
        run(8, [active, {"time_s": 4}], True),
    ]
    stats = summarize(rows)
    assert stats["trials"] == 9 and stats["success"] == 0
    assert stats["guard_triggered"] == 8 and stats["guard_held"] == 2
    assert stats["active_attempted"] == 6 and stats["active_aborted"] == 1
    assert stats["active_recovery_verified"] == 1
    assert stats["active_recovery_rate"] == pytest.approx(1 / 6)
    assert stats["unloaded_after_guard"] == 4


def test_streaming_peak_retains_earlier_maximum():
    p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    env = SimpleNamespace(
        model=SimpleNamespace(
            flex_vertnum=[3],
            flex_elemnum=[1],
            flex_elem=np.arange(3),
            opt=SimpleNamespace(timestep=0.001),
        ),
        data=SimpleNamespace(flexvert_xpos=p),
    )
    edge = EdgePeak(env)
    edge.sample()
    p[1, 0] = 1.5
    edge.sample()
    p[1, 0] = 1.0
    summary = edge.finish(0.002)
    assert summary["geometry_samples"] == 3
    assert summary["vertices"] == [0, 1]
    assert summary["time_s"] == 0.001 and summary["max_extension"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        edge.finish(0.1)


def test_both_shoulder_landmarks_are_projected_then_averaged():
    pytest.importorskip("pxr")
    if (
        not layout("fold_clothes_random", 2).is_file()
        or not (CACHE / "dojo/task/RoboDojo/tasks/fold_clothes_random.py").is_file()
    ):
        pytest.skip("Requires official RoboDojo random layouts and reward source")
    with RoboDojo(
        "fold_clothes_random", physics="reference", cloth="sewn_recovery"
    ) as e:
        e.reset(2)
        a = Adapter(e)
        a.update()
        i, j = a.landmarks["left_shoulder"]
        assert a.offset_mm["left_shoulder"] == pytest.approx(13.8690224, abs=1e-4)
        assert not np.array_equal(a.vertices[i], a.vertices[j])
        np.testing.assert_array_equal(
            a.position("left_shoulder"), 0.5 * (a.vertices[i] + a.vertices[j])
        )
        assert not a.step()["veto"]


def test_guard_trigger_side_is_not_a_two_hand_label():
    from physics.random_fold import trigger_loads

    loads = {
        "left_fingers_N": np.array([0.3, 1.0, 1.0, 0.9]),
        "right_fingers_N": np.array([0.0, 0.0, 0.66, 0.3]),
    }
    events = [
        {"time_s": t, "side": "left", "normal_N": 1.0} for t in (0.001, 0.0015, 0.0025)
    ]
    a, b, c = trigger_loads(events, loads, 0.34, 0.0005)
    assert not a["both_over_weight"] and b["both_over_weight"]
    assert c is None


def test_both_hem_requires_simultaneous_pairs():
    stages = [
        "left_cross",
        "right_lift",
        "lower_raise",
        "lower_raise",
        "lower_roll",
        "home",
    ]
    contacts = np.array(
        [
            [1, 1, 0, 0],
            [0, 0, 2, 1],
            [1, 1, 1, 0],
            [0, 0, 1, 2],
            [1, 1, 1, 2],
            [1, 1, 1, 1],
        ]
    )
    assert paired_contacts(stages, contacts) == {
        "left_sleeve": 1,
        "right_sleeve": 1,
        "both_hem": 1,
    }


def test_separation_bound_uses_world_rotation_and_shell():
    from physics.fold_verify import clearance_bound

    m = SimpleNamespace(
        geom_aabb=np.array([[0.0, 0.1, 0.0, 0.08, 0.04, 0.02]]),
        flex_radius=np.array([0.003, 0.001]),
    )
    d = SimpleNamespace(
        geom_xpos=np.array([[0.3, 0, 0]]),
        geom_xmat=np.array([[0, -1, 0, 1, 0, 0, 0, 0, 1]]),
        flexvert_xpos=np.array([[0.01, 0.0, 0.0], [-0.01, 0.01, 0.0]]),
    )
    assert clearance_bound(m, d, [0]) == pytest.approx(0.147)
    d.geom_xpos[0, 0] = 0.152
    assert clearance_bound(m, d, [0]) == 0


def test_boundary_snapshot_beats_both_adjacent_solver_samples():
    from physics.random_fold import trigger_loads

    event = {"time_s": 0.04, "side": "right", "normal_N": 1.1}
    samples = {"left_fingers_N": np.zeros(100), "right_fingers_N": np.ones(100)}
    assert trigger_loads([event], samples, 0.34, 0.0005) == [None]
    event["finger_loads_N"] = [1.2, 1.1]
    (loads,) = trigger_loads([event], samples, 0.34, 0.0005)
    assert loads["source"] == "controller" and loads["both_over_weight"]
    event["finger_loads_N"] = [1.1, 1.2]
    with pytest.raises(ValueError, match="guard load"):
        trigger_loads([event], samples, 0.34, 0.0005)


def test_binding_prevents_changing_guard_or_load_summary():
    from examples.dual_fold import audit_digest
    from physics.random_fold import bindings

    record = {"snag_hold": False, "snag_events": [{"side": "left"}]}
    metrics = {"samples": 80, "peak_N": {"left_fingers": 0.5}}
    trace = {"audit_sha256": audit_digest(record, metrics), "metrics_sha256": "abc"}
    assert bindings({}, record, metrics) == "legacy_unbound"
    assert bindings(trace, record, metrics) == "bound"
    for data, rec, loads in (
        (trace, {**record, "snag_hold": True}, metrics),
        (trace, {**record, "snag_events": []}, metrics),
        (trace, record, {**metrics, "samples": 79}),
        ({"metrics_sha256": "abc"}, record, metrics),
    ):
        with pytest.raises(ValueError, match="does not match trace"):
            bindings(data, rec, loads)


def test_verify_rejects_swapped_metrics_before_scoring(tmp_path):
    from physics.fold_verify import verify

    np.savez(
        tmp_path / "trace.npz", metrics_sha256=hashlib.sha256(b"original").hexdigest()
    )
    (tmp_path / "metrics.npz").write_bytes(b"swapped")
    with pytest.raises(ValueError, match="channels do not match"):
        verify(tmp_path)


def test_paired_reports_use_the_same_input_and_distinct_layouts():
    folder = Path(__file__).resolve().parents[1] / "docs/physics/fabric/sewn/random"
    if not folder.is_dir():
        pytest.skip("Optional paired random-layout reports")
    by_variant = {}
    for name, variant in [("recovery", "sewn_recovery"), ("strain", "sewn_strain")]:
        report = json.loads((folder / (name + ".json")).read_text())
        assert report["task"] == "fold_clothes_random"
        for action, expected in report["summary"].items():
            rows = [r for r in report["rows"] if r["plan"] == action]
            assert summarize(rows) == expected
            assert sorted(r["episode"] for r in rows) == list(range(10))
            digest = hashlib.sha256(
                (folder.parent / (action + ".csv")).read_bytes()
            ).hexdigest()
            for row in rows:
                assert row["cloth"] == variant
                assert row["actions_sha256"] == digest
                assert row["steps"] == 446 and row["samples"] == 35680
                assert row["dt_s"] == 0.0005
                if variant == "sewn_strain":
                    peak = row["integration_strain"]
                    assert peak["geometry_samples"] == row["samples"] + 1
                    assert peak["max_extension"] + 1e-7 >= row["max_extension_at_25hz"]
            by_variant[variant, action] = {
                r["episode"]: (r["layout_sha256"], r["initial_vertices_sha256"])
                for r in rows
            }
    assert all(
        layouts == by_variant["sewn_recovery", "plan"]
        for layouts in by_variant.values()
    )
