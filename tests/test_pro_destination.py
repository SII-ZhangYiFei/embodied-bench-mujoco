from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from emb.libero_clearance import ClearanceRejected
from emb.pro import check_destination
from physics.libero_firm import bound_target, configure


@pytest.mark.parametrize("fixed", [True, False])
def test_guard_keeps_original_pose(fixed):
    joint = "" if fixed else "<freejoint/>"
    m = mj.MjModel.from_xml_string(f"""<mujoco><worldbody>
    <body name="target_main">{joint}<geom type="sphere" size=".02"/></body>
    <body name="other" pos=".1 0 0"><freejoint/><geom type="sphere" size=".02"/></body>
    </worldbody></mujoco>""")
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    e = SimpleNamespace(
        data=d, model=m, steps=0, fixed={"target_main": True} if fixed else {}
    )
    positions = m.body_pos.copy(), d.qpos.copy(), d.xpos.copy()
    with pytest.raises(ClearanceRejected):
        check_destination(e, "target", np.array([0.08, 0]))
    assert e.runtime_move_check["depth_mm"] == pytest.approx(20)
    check_destination(e, "target", np.array([0.01, 0]))
    assert not e.runtime_move_check["rejected"]
    for before, after in zip(positions, (m.body_pos, d.qpos, d.xpos), strict=True):
        np.testing.assert_array_equal(before, after)


def test_firm_control_only_changes_pose_command():
    action = np.ones(7)
    bounded = bound_target(action)
    assert np.linalg.norm(bounded[:3]) == pytest.approx(0.25)
    assert np.linalg.norm(bounded[3:6]) == pytest.approx(0.15)
    assert bounded[6] == 1 and np.all(action == 1)
    m = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><geom size=".01"/><geom size=".01" solref=".003 1"/></worldbody></mujoco>'
    )
    assert configure(m) == 1
    np.testing.assert_allclose(m.geom_solref[:, 0], [0.004, 0.003])
