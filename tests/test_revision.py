"""Public regression checks for policy observations and corrected panel boundaries."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from emb import scorecard
from examples import openpi_worker
from physics import vision_revision as report


def test_two_view_conversion():
    def resize(x, w, h):
        assert w == h == 224 and x.flags.c_contiguous
        return x

    tools = SimpleNamespace(convert_to_uint8=lambda x: x, resize_with_pad=resize)
    packet = {
        "proprio": np.arange(8, dtype=np.float32),
        "agentview": np.zeros((256, 256, 3), np.uint8),
        "robot0_eye_in_hand": np.zeros((256, 256, 3), np.uint8),
        "seed": np.asarray(0),
        "reset": np.asarray(True),
        "instruction": np.asarray("pick the bowl"),
    }
    packet["agentview"][0, 0] = 5
    packet["robot0_eye_in_hand"][255, 255] = 11
    view = openpi_worker.observation(packet, tools)
    assert set(view) == {
        "observation/image",
        "observation/wrist_image",
        "observation/state",
        "prompt",
    }
    assert (
        view["prompt"] == "pick the bowl"
        and (view["observation/image"][0, 255] == 5).all()
    )
    assert (view["observation/wrist_image"][255, 0] == 11).all()
    assert np.array_equal(view["observation/state"], packet["proprio"])
    with pytest.raises(ValueError):
        openpi_worker.observation({**packet, "episode": 4}, tools)


def test_checkpoint_mismatch(tmp_path, monkeypatch):
    (tmp_path / "params").write_bytes(b"abc")
    model = openpi_worker.MODELS[0]
    manifest = tmp_path / "hash.json"
    manifest.write_text(
        json.dumps({model: {"params": hashlib.sha256(b"abc").hexdigest()}})
    )
    monkeypatch.setattr(openpi_worker, "MANIFEST", manifest)
    openpi_worker.verify(model, tmp_path)
    (tmp_path / "model.safetensors").touch()
    with pytest.raises(ValueError):
        openpi_worker.verify(model, tmp_path)
    (tmp_path / "params").write_bytes(b"other")
    with pytest.raises(ValueError, match="checkpoint file"):
        openpi_worker.verify(model, tmp_path)


def test_frozen_starts():
    original = scorecard.frozen(False)
    new = scorecard.frozen(True)
    rows = scorecard.read(report.DATA / "libero-support.jsonl")
    for mode, expected in [("original", original), ("support_v2", new)]:
        part = [row for row in rows if row["mode"] == mode and row["episode"] < 3]
        assert len(part) == 36
        assert scorecard.references(part) == {
            k: expected[k] for k in scorecard.roster("test")
        }
    assert original != new
    baseline = [x for x in scorecard.read(scorecard.REFERENCE) if x["split"] == "test"]
    with pytest.raises(ValueError):
        scorecard.summarize(baseline, "test", new, protocol="libero-support-v2")
    with pytest.raises(ValueError):
        scorecard.summarize(baseline, "diagnostic", new, protocol="libero-support-v2")


def test_published_vision():
    summary = json.loads((report.DATA / "vision.json").read_text())
    rebuilt = {model: report.compare(model) for model in report.POLICIES}
    assert json.loads(json.dumps(rebuilt, allow_nan=False)) == summary
    for model in summary.values():
        for variant in ("original", "support"):
            groups = model[variant]["groups"]
            for g in groups.values():
                assert g["episodes"] == 18 and g["passive"] == 0
                assert len(g["by_task"]) == 6
                assert 0 <= g["screened_ever"] <= g["ever"] <= 18

    spec = json.loads(openpi_worker.MANIFEST.read_text())
    assert set(spec) == set(openpi_worker.MODELS)
    assert sum(map(len, spec.values())) == 35
    for files in spec.values():
        assert "assets/physical-intelligence/libero/norm_stats.json" in files
        for name, sha in files.items():
            assert name.startswith(("assets/", "params/")) and ".." not in name
            assert len(bytes.fromhex(sha)) == 32


def test_openpi_impedance_pairs():
    rows = scorecard.read(report.DATA / "openpi-impedance.jsonl")
    assert len(rows) == 144

    def key(r):
        return r["policy"], r["suite"], r["task"], r["episode"], r["hardware"]

    fixed = {
        key(r): r
        for model in ("pi0", "pi05")
        for r in scorecard.read(report.DATA / f"{model}-support.jsonl")
    }
    assert len(fixed) == 72
    assert {(key(r), r["progressive"]) for r in rows} == {
        (k, v) for k in fixed for v in (False, True)
    }
    for r in rows:
        orig = fixed[key(r)]
        assert all(r[t] == orig[t] for t in ("actions_sha256", "initial_sha256"))
        assert r["steps"] <= orig["steps"] and r["samples"] == r["steps"] * 25
        if not r["progressive"]:
            assert all(r[t] == orig[t] for t in ("steps", "pair_N", "peak_depth_mm"))
            assert r["success"] == orig["ever_success"]
