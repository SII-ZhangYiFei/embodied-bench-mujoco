"""Check that the X5 table-height intervention keeps the paired evidence intact."""

import copy
import json

import numpy as np
import pytest

from physics.fold_near_audit import SCALE, loads, opened_frame, validate


def test_open_requires_four_slides_after_hem_release():
    q = np.zeros((481, 16))
    q[:404, [6, 7, 14, 15]] = 0.04
    q[404:, [6, 7, 14]] = 0.038
    assert opened_frame(q) is None
    q[412:, 15] = 0.035
    assert opened_frame(q) == 413


def test_substep_window_includes_first_open_instant():
    n = 481 * 80
    start = 413 * 80
    z = np.zeros(n)
    table = z.copy()
    table[0] = 77
    table[start - 1] = 99
    table[start] = 11
    height = z.copy()
    height[start - 5 : start + 2] = -0.125
    data = {
        "time_s": np.arange(n) * 0.0005,
        "table_N": table,
        "table_penetration_mm": 1.2 - height,
        "min_z_mm": height,
    }
    all_steps = loads(data, 0)
    tail = loads(data, 413)
    assert all_steps["peak_N"]["table"] == 99
    assert all_steps["below_table_ms"] == 3.5
    assert tail["samples"] == 5440
    assert tail["peak_N"]["table"] == 11
    assert tail["table_peak_ms"] == pytest.approx(16520)
    assert tail["table_over_10N_ms"] == 0.5
    assert tail["below_table_ms"] == 1.0


def test_frozen_pairs_and_rejected_edits():
    rows = list(map(json.loads, (SCALE / "near.jsonl").read_text().splitlines()))
    validate(rows)
    with pytest.raises(ValueError):
        validate(rows[:-1])
    with pytest.raises(ValueError):
        validate(rows + [rows[0]])
    case = next(
        i for i, r in enumerate(rows) if r["profile"] == "near" and r["after_open"]
    )
    for k, v in (
        ("actions_sha256", "0" * 64),
        ("prefix_metrics_sha256", "0" * 64),
        ("prefix_qpos_sha256", "0" * 64),
        ("initial_gap_mm", 10.5),
        ("per_slide_limit_N", 8.0),
        ("strict", not rows[case]["strict"]),
    ):
        edited = copy.deepcopy(rows)
        edited[case][k] = v
        with pytest.raises(ValueError):
            validate(edited)
    edited = copy.deepcopy(rows)
    edited[case]["after_open"]["samples"] -= 80
    with pytest.raises(ValueError):
        validate(edited)
    edited = copy.deepcopy(rows)
    edited[case]["after_open"]["peak_N"]["table"] = 1e8
    with pytest.raises(ValueError):
        validate(edited)
