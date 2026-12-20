"""Cylinder geometry, legacy box convention and house replay checks."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from emb.bddl_scene import BDDLScene
from examples.house_trash import BIN, cylinder_inside, rotation

CAN = "can__of__soda.n.01_1"


@pytest.mark.parametrize(
    "x, z, expected",
    [(0, 0.042, True), (0.122, 0.042, False), (0, 0.041, False), (0, 0.488, False)],
)
def test_horizontal_can(x, z, expected):
    # Cylinder lies on +X. A 45 degree spin around its own axis makes
    # the proxy box extend below the floor without altering the cylinder.
    m = mj.MjModel.from_xml_string(f"""
    <mujoco><compiler angle="radian"/><worldbody>
      <body name="{BIN}" pos="0 0 .26"><geom type="box" size=".19 .19 .0045" pos="0 0 -.2555"/></body>
      <body name="{CAN}" pos="{x} 0 {z}" euler="0 1.57079632679 .78539816339">
      <freejoint/><geom type="cylinder" size=".033 .061"/></body>
    </worldbody></mujoco>""")
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    e = SimpleNamespace(
        model=m,
        data=d,
        process=None,
        specs={
            CAN: {"size": np.array([0.066, 0.066, 0.122])},
            BIN: {"size": np.array([0.38, 0.38, 0.52])},
        },
    )
    np.testing.assert_allclose(
        d.body(CAN).xmat.reshape(3, 3)[:, 2], [1, 0, 0], atol=1e-9
    )
    assert bool(cylinder_inside(e, CAN)) is expected
    if expected:
        assert not BDDLScene.test(e, "inside", CAN, BIN)


def test_local_to_world_heading():
    np.testing.assert_allclose(rotation(np.pi / 2) @ [0.72, 0.252], [-0.252, 0.72])
