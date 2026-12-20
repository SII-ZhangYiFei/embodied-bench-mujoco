"""Panel seams and model-specific captions in the dual X5 fold comparison."""

import json

import numpy as np
import pytest

from emb.blender import panel_finish
from examples.compare_fold import Clip


def test_joined_edge_and_independent_hems():
    # Front is shorter. Its free edge lies directly above the back's centre.
    vertices = np.array(
        [
            [-0.03, 0.00, 0.0],
            [0.03, 0.00, 0.0],
            [0.03, 0.03, 0.001],
            [-0.03, 0.03, 0.001],
            [0.03, 0.06, -0.001],
            [-0.03, 0.06, -0.001],
            [0, 0.03, -0.001],
        ]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 6, 1], [1, 6, 4], [4, 6, 5], [5, 6, 0]])
    hem, sewn = panel_finish(vertices, faces)
    np.testing.assert_array_equal(sewn, [[0, 1]])
    np.testing.assert_allclose(hem[:6], 0, atol=1e-9)
    assert hem[6] == pytest.approx(0.03)
    with pytest.raises(ValueError, match="joined panels"):
        panel_finish(vertices, faces[:2])


def test_compared_garment_and_score(tmp_path):
    report = {
        "cloth": "sewn",
        "events": [],
        "success": False,
        "score": 20,
        "evaluated_steps": 1,
        "ignored_tail_steps": 0,
    }
    np.savez(
        tmp_path / "trace.npz",
        cloth="sewn",
        time=[0.04],
        actions=np.zeros((1, 14)),
        stage=["home"],
        contacts=np.zeros((1, 4), dtype=int),
    )
    (tmp_path / "0000.png").touch()
    record = tmp_path / "judge.json"
    record.write_text(json.dumps(report))
    clip = Clip.read(tmp_path, tmp_path)
    labels = list(clip.captions(1, 2, True))
    for value in ("双层缝合棉布", "同一组指令", "原版未通过", "20 / 100", "末帧定格"):
        assert any(value in line for line in labels)
    record.write_text(json.dumps(dict(report, cloth="cotton")))
    with pytest.raises(ValueError, match="Inconsistent garment"):
        Clip.read(tmp_path, tmp_path)


def test_wrist_load_at_end_of_frame(tmp_path):
    clip = Clip(tmp_path, None, np.array(["home", "home"]), np.zeros(2), {})
    table = np.zeros(160)
    right = table.copy()
    right[79] = 0.27456
    np.savez(
        tmp_path / "metrics.npz",
        time_s=np.arange(160) * 0.0005,
        left_fingers_N=table,
        right_fingers_N=table,
        left_wrist_N=table,
        right_wrist_N=right,
    )
    labels = clip.loads(tmp_path)
    assert "腕部 0.27 N" in labels[0] and "腕部 0.00 N" in labels[1]


def test_recovery_keeps_negative_verdict(tmp_path):
    report = {
        "cloth": "sewn_recovery",
        "evaluated_steps": 4,
        "score": 20,
        "events": [],
        "success": False,
        "replay": {
            "snag_hold": False,
            "snag_events": [
                {
                    "time_s": 0.07,
                    "recovery_s": 0.07,
                    "released_s": 0.11,
                    "cleared_s": 0.15,
                }
            ],
        },
    }
    clip = Clip(tmp_path, None, np.array(["withdraw"] * 4), np.zeros(4), report)
    lines = list(clip.captions(1, 4, True, guarded=True))
    for label in (
        "收回夹爪",
        "双臂解套中",
        "卸载后撤离",
        "撤离完成",
        "原版未通过",
        "20 / 100",
    ):
        assert sum(label in x for x in lines) == 1
