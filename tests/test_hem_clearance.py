"""Sampled clearance proofs, including disjoint garments and proxy shells."""

import mujoco as mj
import numpy as np
import pytest

from physics.fold_verify import clearance_bound
from physics.hem_clearance import triangle_gap_m


def _scene(arm, mesh=""):
    m = mj.MjModel.from_xml_string(f"""
    <mujoco>
      <asset>{mesh}</asset>
      <worldbody>
        {arm}
        <flexcomp name="panel" type="direct" dim="2" radius=".01"
            point="-2 0 0 -3 0 0 -2 1 0 2 0 0 3 0 0 2 1 0"
            element="0 1 2 3 4 5"/>
        <flexcomp name="wire" type="direct" dim="1" radius=".02"
            point="4 0 0 4 1 0" element="0 1"/>
      </worldbody>
    </mujoco>
    """)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    return m, d


def test_disjoint_boxes_and_rotated_arm():
    m, d = _scene('<geom type="box" euler="0 0 90" size=".1 .2 .3"/>')
    assert clearance_bound(m, d, [0]) == 0
    assert triangle_gap_m(m, d, [0]) == pytest.approx(2 - 0.2 - 0.01)


def test_proxy_radius_and_vertex_offset():
    m, d = _scene('<geom type="sphere" pos="4.5 0 0" size=".1"/>')
    assert triangle_gap_m(m, d, [0]) == pytest.approx(0.5 - 0.1 - 0.02)
    d.flexvert_xpos[m.flex_vertadr[1], 0] = 4.381
    assert triangle_gap_m(m, d, [0]) == 0


def test_separating_axis_on_mesh_link():
    m, d = _scene(
        '<geom type="mesh" mesh="link"/>',
        '<mesh name="link" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>',
    )
    d.flexvert_xpos[:3] = [[0.6, 0.6, 0], [0.7, 0.6, 0], [0.6, 0.7, 0]]
    # The shell is outside x+y=1, inside the broad-phase box.
    assert clearance_bound(m, d, [0]) == 0
    assert 0 < triangle_gap_m(m, d, [0]) <= 0.2 / np.sqrt(2) - 0.01 + 1e-6
    d.flexvert_xpos[0] = [0.502, 0.502, 0]
    assert triangle_gap_m(m, d, [0]) == 0
    d.flexvert_xpos[0] = [0.1, 0.1, 0.1]
    assert triangle_gap_m(m, d, [0]) == 0


def test_nonfinite_sample_cannot_certify_separation():
    m, d = _scene('<geom type="sphere" size=".1"/>')
    d.flexvert_xpos[0] = np.nan
    assert triangle_gap_m(m, d, [0]) == 0
