"""Regression tests for the public panels and the environment / policy boundary."""

import hashlib
import io
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from emb import mw_panel, scorecard, trash_goal
from emb.observations import packet
from emb.policy_runner import send


def test_worker_contract():
    env = SimpleNamespace(
        instruction="pick",
        task="hidden",
        cameras=["eye"],
        render=lambda *_: np.zeros((2, 2, 3), dtype=np.uint8),
    )
    obs = {
        "robot0_eef_quat": [0, 0, 0, 1],
        "robot0_eef_pos": [0.0, 1.0, 2.0],
        "robot0_gripper_qpos": [0.0, 0.0],
        "hidden": [1],
    }
    for track in ("rgb", "rgb_proprio", "state"):
        x = packet(env, obs, track, reset=True, seed=0)
        assert ("state.hidden" in x) == (track == "state")
        assert ("eye" in x) == (track != "state")
        assert ("proprio" in x) == (track == "rgb_proprio")
        assert x["seed"] == 0 and str(x["instruction"]) == "pick"
        assert "episode" not in x
    for response in ([[0] * 6], [[0] * 7] * 11, [[float("nan")] * 7]):
        worker = SimpleNamespace(
            stdin=io.BytesIO(),
            stdout=io.BytesIO((json.dumps(response) + "\n").encode()),
        )
        with pytest.raises(ValueError):
            send(worker, x)


def test_published_panels():
    all_rows = scorecard.read(scorecard.REFERENCE)
    ref = scorecard.references(all_rows)
    assert len(ref) == 42 and len(all_rows) == 84
    for expected in json.loads(
        scorecard.REFERENCE.with_name("smolvla-summary.json").read_text()
    ):
        name = expected["panel"]
        roster = scorecard.roster(name)
        rows = [r for r in all_rows if (r["suite"], r["task"], r["episode"]) in roster]
        assert scorecard.summarize(rows, name, ref) == expected
        for bad in (
            rows[1:],
            rows + [rows[0]],
            *[
                rows[1:] + [dict(rows[0], **change)]
                for change in (
                    {"policy": "other"},
                    {"initial_sha256": "1" * 64},
                    {"policy_seed": 1},
                    {"samples": 1},
                    {"first_success_step": 2, "ever_success": True},
                )
            ],
        ):
            with pytest.raises(ValueError):
                scorecard.summarize(bad, name, ref)


def test_published_house():
    rows = scorecard.read(mw_panel.DATA / "house.jsonl")
    prior = json.loads((mw_panel.DATA.parent / "calibration/r1.json").read_text())[
        "house"
    ]
    assert len(rows) == len(prior) == 25
    assert len({(r["load"], r["mode"]) for r in rows}) == 25
    for r, x in zip(rows, prior, strict=True):
        assert r["positions_sha256"] == x["positions_sha256"]
        assert r["strict"] == (r["contained"] and r["hold_steps"] >= 20)
        assert r["legacy"] == all(x["inside"])


def test_mw_paired():
    expected = json.loads((mw_panel.DATA / "mw-results.json").read_text())
    rows = scorecard.read(mw_panel.DATA / "mw-test.jsonl")
    ref = {(r["task"], r["seed"]): r["initial_sha256"] for r in rows}
    seen = set()
    for i, suffix in enumerate(
        ("test", "neutral", "random", "hardware", "repaired", "train", "validation")
    ):
        x = scorecard.read(mw_panel.DATA / f"mw-{suffix}.jsonl")
        partition = expected[i]["partition"]
        assert (
            mw_panel.evaluate(x, partition, ref if partition == "test" else None)
            == expected[i]
        )
        if suffix in ("test", "train", "validation"):
            start = {r["initial_sha256"] for r in x}
            assert not start.intersection(seen)
            seen.update(start)
        elif suffix == "repaired":
            after = {(r["task"], r["seed"]): r["rollout_sha256"] for r in x}
            assert sum(r["initial_sha256"] != r["rollout_sha256"] for r in x) == 17
            with pytest.raises(ValueError, match="Unpaired repair"):
                mw_panel.evaluate(x, partition, ref, ref)
            assert mw_panel.evaluate(x, partition, ref, after) == expected[i]
    for invalid in (
        rows[1:],
        rows[1:] + [rows[-1]],
        rows[1:] + [dict(rows[0], track="rgb")],
        rows[1:] + [dict(rows[0], initial_sha256="a" * 64)],
    ):
        with pytest.raises(ValueError):
            mw_panel.evaluate(invalid, "test", ref)


def test_hold_requires_uninterrupted_intervals(monkeypatch):
    judge = trash_goal.TrashGoal.__new__(trash_goal.TrashGoal)
    judge.names = ("a", "b", "c")
    judge.last = -1
    judge.since = None
    judge.robot = 0
    judge.cans = {1}
    env = SimpleNamespace(
        steps=0,
        data=SimpleNamespace(contact=[]),
        model=SimpleNamespace(body_rootid=np.arange(2), geom_bodyid=np.arange(2)),
    )
    monkeypatch.setattr(trash_goal, "inside", lambda *_: True)
    for i in range(21):
        env.steps = i
        assert judge.update(env)["released_inside"] == (i == 20)
    env.data.contact = [SimpleNamespace(efc_address=0, geom=np.arange(2))]
    assert not judge.update(env)["released_inside"]
    env.data.contact = []
    env.steps = 50
    assert judge.update(env)["released_inside_steps"] == 0


def test_cli_budget(monkeypatch, tmp_path):
    pytest.importorskip("gymnasium_robotics")
    from emb.__main__ import main

    path = tmp_path / "actions.npy"
    np.save(path, np.zeros((3, 4)))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "emb",
            "fetch",
            "FetchReach-v4",
            "--actions",
            str(path),
            "--steps",
            "2",
            "--size",
            "0",
            "--benchmark",
            "--out",
            str(tmp_path),
        ],
    )
    main()
    main()
    results = list(tmp_path.glob("*/result.json"))
    assert len(results) == 2
    for f in results:
        row = json.loads(f.read_text())
        assert row["steps"] == 2
        assert row["protocol"] == "v1"
        assert row["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert row["integration_contacts"]


def test_paired_differences_and_attribution():
    from physics.paired_protocol import contrast, outcomes

    with pytest.raises(ValueError):
        contrast({("task", 1, "a"): True}, {("task", 1, "b"): False})
    data = mw_panel.DATA
    assert list(outcomes()) == json.loads((data / "paired.json").read_text())
    rows = scorecard.read(data / "mw-repaired.jsonl")
    expected = {
        (r["task"], r["seed"]): r
        for r in rows
        if r["depth_mm"] > 5 or max(r["pair_N"], r["point_N"]) > 500
    }
    for r in scorecard.read(data / "mw-residuals.jsonl"):
        contact = r.pop("contacts")
        assert r == expected.pop((r["task"], r["seed"]))
        assert contact["peaks"]["pair_resultant_N"]["value"] == r["pair_N"]
    assert not expected


def test_recorded_garments():
    data = mw_panel.DATA
    traces = scorecard.read(data / "garment-dynamics.jsonl")
    scores = scorecard.read(data / "dojo-fold.jsonl")
    assert len(traces) == 36
    assert len({(r["episode"], r["hardware"], r["plan"]) for r in traces}) == 36
    for i, j in zip(traces, scores, strict=True):
        assert all(i[k] == j[k] for k in ("episode", "hardware", "plan", "steps"))
        assert i["samples"] == 80 * j["steps"]
        assert len(i["dynamics_sha256"]) == len(i["measurements_sha256"]) == 64


@pytest.mark.parametrize("policy", ["neutral", "random"])
def test_negative_controls(policy):
    rows = scorecard.read(mw_panel.DATA / f"libero-{policy}.jsonl")
    result = scorecard.summarize(
        rows, "test", scorecard.references(scorecard.read(scorecard.REFERENCE))
    )
    assert result["policy"] == policy and result["track"] == "rgb_proprio"
    assert all(
        v["episodes"] == 18 and not v["passive"] and not v["ever"]
        for v in result["groups"].values()
    )
    neutral = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    x = np.tile(neutral, (280, 1))
    if policy == "random":
        x[10:] = np.random.default_rng(0).uniform(-1.0, 1.0, (270, 7))
    assert {r["actions_sha256"] for r in rows} == {
        hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()
    }


def test_clearance_accounting():
    source = {
        (r["source"], r["episode"], r["hardware"]): r
        for r in scorecard.read(scorecard.REFERENCE)
        if r["split"] == "test"
    }
    rows = scorecard.read(mw_panel.DATA / "libero-clearance.jsonl")
    for row in rows:
        original = source.pop((row["source"], row["episode"], row["hardware"]))
        assert row["actions_sha256"] == original["actions_sha256"]
        assert row["original"]["initial_sha256"] == original["initial_sha256"]
        assert row["original"]["peak_depth_mm"] == original["peak_depth_mm"]
        assert row["original"]["success"] == original["ever_success"]
        strict = row["strict"]
        if strict["rejected"]:
            assert strict["reason"] and not strict["success"]
        else:
            assert strict["entry"].get("depth_mm", 0) <= 5
            assert strict["samples"] == strict["steps"] * 25
    assert not source
