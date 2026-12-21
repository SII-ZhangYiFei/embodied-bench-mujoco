"""LIBERO reproducibility and source-disjoint assignment checks."""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from emb import CACHE, libero_rng
from emb.libero_split import MANIFEST, generate, source_id, split
from physics.fair_libero import rng_fingerprint


class Toy:
    @libero_rng.isolate_constructor
    def __init__(self, *, benchmark=False, fail=False):
        self.benchmark = benchmark
        random.seed(11)
        np.random.seed(11)
        if fail:
            raise RuntimeError("constructor error")

    @libero_rng.isolated
    def step(self, fail=False):
        v = (random.random(), np.random.rand())
        if fail:
            raise ValueError("action error")
        return v


def test_policy_rng_isolation():
    initial = rng_fingerprint()
    a, b = Toy(benchmark=True), Toy(benchmark=True)
    assert a.step() == b.step()
    with pytest.raises(RuntimeError):
        Toy(benchmark=True, fail=True)
    with pytest.raises(ValueError):
        a.step(fail=True)
    assert a.step() == b.step()
    assert rng_fingerprint() == initial


def test_frozen_source_parents():
    data = json.loads(MANIFEST.read_text())
    assert not data["blind"] and data["seen_demonstrations"]
    assert len(data["sources"]) == 130
    groups = {}
    total = 0
    for suite, ids in data["indices"].items():
        for i, src in enumerate(ids):
            assert source_id(suite, i) == src
            assigned = split(suite, i)
            assert assigned in ("train", "validation", "test")
            group = data["sources"][src]["group"]
            assert groups.setdefault(group, assigned) == assigned
            total += 1
    assert total == 10640
    assert len(groups) == 50
    assert source_id("pro_goal_lan", 0) == "libero_goal/0"
    assert split("libero_90", 50) == split("libero_10", 0)
    assert split("plus_goal", -1) == split("unknown", 0) == "unverified"


@pytest.mark.skipif(
    not all((CACHE / d).exists() for d in ["runtime", "runtime-pro", "runtime-plus"]),
    reason="Optional LIBERO variants",
)
def test_local_lineage():
    assert generate() == json.loads(MANIFEST.read_text())


@pytest.mark.skipif(
    not (CACHE / "runtime/libero").is_dir(), reason="Optional LIBERO model"
)
@pytest.mark.parametrize("hardware", [True, False])
def test_shuffle_and_policy_rng(hardware):
    # Avoid mixing imported family packages in a pytest worker.
    code = """
from emb.libero import Libero
from physics.fair_libero import sample,rng_fingerprint
import random,numpy as np,sys
hardware=sys.argv[1]=="True"
before=rng_fingerprint()
with Libero("libero_90",26,benchmark=True,hardware_control=hardware) as env:
    a=sample(env,0)
    assert before==rng_fingerprint()
    random.random()
    np.random.uniform(size=512)
    before=rng_fingerprint()
    sample(env,1)
    b=sample(env,0)
    assert before==rng_fingerprint()
    assert a[0]==b[0] and a[3:]==b[3:]
    np.testing.assert_array_equal(a[2],b[2])
"""
    subprocess.run(
        [sys.executable, "-c", code, str(hardware)],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
    )


def test_reset_and_camera_evidence():
    rows = list(
        map(
            json.loads,
            (MANIFEST.parent / "libero-reset.jsonl").read_text().splitlines(),
        )
    )
    assert len(rows) == 412
    for old, new in zip(rows[::2], rows[1::2], strict=True):
        assert old["benchmark"] is False and new["benchmark"] is True
        assert (old["suite"], old["task"]) == (new["suite"], new["task"])
        assert old["start"] == new["start"]
        assert all(
            new[k]
            for k in (
                "same_reset",
                "same_after_other",
                "same_as_fresh",
                "caller_rng_preserved",
            )
        )
    rgb = list(
        map(
            json.loads,
            (MANIFEST.parent / "libero-camera.jsonl").read_text().splitlines(),
        )
    )
    assert len(rgb) == 4
    assert rgb[1]["pixel_diff_pct"] > 0
    assert rgb[2]["img_hash"] == rgb[3]["img_hash"]


def test_all_reachability_rows_recompute():
    from physics.libero_evidence import evidence

    result = evidence()
    assert result == json.loads((MANIFEST.parent / "libero-eligible.json").read_text())
    prior = [r for r in result["positive_episodes"] if not r["hardware"]]
    assert len(prior) == 130 and all(r["xml_final"] for r in prior)
    assert sum(bool(r["online_280"]) for r in prior) == 62
    assert sum(bool(r["online_280_screened"]) for r in prior) == 38
