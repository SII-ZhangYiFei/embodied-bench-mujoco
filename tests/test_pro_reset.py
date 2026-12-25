"""Check projected Pro poses separately from the frozen v3 denominator."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from emb import CACHE
from physics.libero_reset_recovery import rejected, stable
from physics.pro_reset import drawer_support, offsets, reset

ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / "docs/physics/pro/reset.jsonl"


def test_candidates_are_opt_in_and_preserve_open_surface_magnitude():
    with pytest.raises(ValueError):
        reset(SimpleNamespace(reset_v3=False))
    d = np.array([0.17, -0.06])
    candidates = list(offsets(d, False))
    assert len(candidates) == 12
    np.testing.assert_allclose(np.linalg.norm(candidates, axis=1), np.linalg.norm(d))
    assert all(0 < np.linalg.norm(x) < np.linalg.norm(d) for x in offsets(d, True))
    np.testing.assert_array_equal(d, [0.17, -0.06])


@pytest.mark.parametrize(
    "axis,within,allowed",
    [("1 0 0", True, True), ("0 0 1", True, False), ("1 0 0", False, False)],
)
def test_only_loaded_horizontal_drawer_counts_as_support(axis, within, allowed):
    m = mj.MjModel.from_xml_string(f"""
        <mujoco><worldbody>
        <body name="cabinet">
         <body name="drawer"><joint type="slide" axis="{axis}"/>
          <geom type="box" size=".15 .15 .01"/>
         </body>
        </body>
        <body name="box" pos="0 0 .019"><freejoint/><geom type="box" size=".02 .02 .01"/></body>
        </worldbody></mujoco>""")
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    base = SimpleNamespace(
        parsed_problem={"initial_state": [("in", "box", "region")]},
        obj_body_id={n: m.body(n).id for n in ("box", "cabinet")},
        object_states_dict={"region": SimpleNamespace(parent_name="cabinet")},
        _eval_predicate=lambda a: within,
    )
    e = SimpleNamespace(model=m, data=d, env=SimpleNamespace(env=base))
    assert drawer_support(e, "box") is allowed
    d.qpos[3] = 0.04
    mj.mj_forward(m, d)
    assert not drawer_support(e, "box")


def test_paired_records():
    rows = list(map(json.loads, ROWS.read_text().splitlines()))
    expected = {(s, t, i) for s, t, ids in rejected() for i in ids}
    keys = [(r["suite"], r["task"], r["episode"]) for r in rows]
    assert len(rows) == len(expected) == 489 and set(keys) == expected
    assert Counter(r["mode"] for r in rows) == {"offset": 450, "region": 39}
    assert [k for k, r in zip(keys, rows, strict=True) if r["source_passive"]] == [
        ("pro_goal_07", 8, 1)
    ]
    assert (
        len({(*k[:2], r["initial_sha256"]) for k, r in zip(keys, rows, strict=True)})
        == 489
    )
    for r in rows:
        assert r["goal_failed_after"]
        if not r["source_passive"]:
            assert r["source_goal_failed"] == r["goal_failed_after"]
        assert stable(r["settling"]) and not r["settling"]["missing"]
        assert r["entry_mm"] <= 5 and r["shift_mm"]
        if r["requested_xy_mm"] is not None:
            assert r["requested_xy_mm"] == [170, -60]
            assert r["yaw_rad"] == pytest.approx(np.pi / 4)
            assert (r["mode"] == "region") == (
                r["requested_xy_mm"] == r["applied_xy_mm"]
            )
            assert np.linalg.norm(r["applied_xy_mm"]) > 0
            if r["suite"] == "pro_goal_07":
                assert np.linalg.norm(r["applied_xy_mm"]) >= 180
    assert sum(bool(r["settling"]["drawer_support"]) for r in rows) == 50
    assert sum(bool(r["literal_initial_failed"]) for r in rows) == 210
    translated = [r for r in rows if r["requested_xy_mm"] is not None]
    assert len(translated) == 460
    assert sum(np.linalg.norm(r["applied_xy_mm"]) >= 180 for r in translated) == 210
    assert sum(np.linalg.norm(r["realized_xy_mm"]) >= 180 for r in translated) == 180
    assert sum(r["settling"]["samples"] for r in rows) == 122250
    assert sum("flat_stove_1_main" in r["shift_mm"] for r in rows) == 8


@pytest.mark.parametrize(
    "suite,task,episode",
    [("pro_goal_07", 8, 1), ("pro_goal_swap", 6, 4), ("pro_spatial_07", 4, 40)],
)
def test_live_repeated_reset_does_not_write_back(suite, task, episode):
    if not (CACHE / "runtime-pro/libero").is_dir():
        pytest.skip("Optional Pro runtime")
    code = f"""
import json
import numpy as np
from emb.libero import Libero
from emb.libero_clearance import ClearanceRejected
from physics.pro_reset import reset
from physics.libero_demo import pose_hash
with Libero({suite!r},{task},benchmark=True,reset_v3=True,hardware_control=True) as e:
    cfg, states = e.cfg, e.states.copy()
    row = next(x for x in map(json.loads, open({str(ROWS)!r})) if (x["suite"],x["task"],x["episode"])==({suite!r},{task},{episode}))
    for _ in range(2):
        reset(e,{episode})
        assert e.steps == 0 and not e.env.check_success()
        assert pose_hash(e)==row["initial_sha256"]
        assert not e.clearance["strict"]["initial_failed"]
        assert e.cfg is cfg and np.array_equal(e.states,states)
        e.step(e.neutral)
        try:
            e.reset({episode})
        except ClearanceRejected:
            assert pose_hash(e)==row["v3_sha256"]
        else:
            raise AssertionError("Baseline changed")
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
