import numpy as np
import pytest

from emb.bddl_scene import BDDLScene
from emb.behavior import BDDL, CACHE
from examples.trash import TASK, Trial
from physics.trash_verify import verify


def test_rejects_changed_actions_before_loading_assets(tmp_path):
    a = np.zeros((1, 25))
    np.savez(tmp_path / "trace.npz", actions=a)
    np.save(tmp_path / "actions.npy", a + 0.1)
    with pytest.raises(AssertionError):
        verify(tmp_path)


@pytest.mark.skipif(
    not (CACHE / "r1pro.xml").is_file()
    or not (BDDL / "activity_definitions" / TASK / "problem0.bddl").is_file(),
    reason="Optional BDDL and R1 Pro",
)
def test_pickup_and_independent_replay(tmp_path):
    with BDDLScene(TASK, physics="reference", r1_fingers="split") as e:
        e.reset(0)
        t = Trial(e)
        t.run()
        t.save(tmp_path)
    result = verify(tmp_path)
    assert result["terminal_success"] and result["warnings"] == 0
    assert result["frames"] == result["actions"] + 1 == 2222
    assert result["contacts"]["samples"] == result["actions"] * 25
    assert [c["hand"] for c in result["cans"]] == ["left", "left", "right"]
    assert all(c["last_second_drift_mm"] < 1 for c in result["cans"])
    assert result["seconds"] - result["first_success_s"] > 4
