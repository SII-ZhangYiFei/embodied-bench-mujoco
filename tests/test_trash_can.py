"""Regression checks for physical quantities, independent of BDDL data."""

import xml.etree.ElementTree as et
from math import exp, pi, sqrt

import mujoco as mj
import numpy as np
import pytest

from emb.trash_can import DAMPING_RATIO, PROFILES, configure, parameters
from physics.trash_can import NAME, drop, fixture, oscillator


@pytest.mark.parametrize(
    "profile,grams,com_mm,ixx,izz",
    [
        ("empty", 13, 61, 2.931516, 1.264996),
        ("10", 23, 36.89315, 4.925930, 1.776996),
        ("50", 63, 21.92955, 6.812576, 3.824996),
        ("165", 178, 31.93505, 11.957431, 9.712996),
        ("baseline", 353, 61, 53.394192, 19.220850),
    ],
)
def test_can_inertia(profile, grams, com_mm, ixx, izz):
    m, d = fixture(profile, 0.001)
    total = m.body_subtreemass[m.body(NAME).id]
    com = d.body(NAME).subtree_com
    assert 1000 * total == pytest.approx(grams)
    assert 1000 * (com[2] - 0.63) == pytest.approx(com_mm)
    # Sum principal moments at locked equilibrium plus parallel-axis increments.
    moment = np.zeros(3)
    for i in range(1, m.nbody):
        r = d.xipos[i] - com
        rotation = d.ximat[i].reshape(3, 3)
        moment += rotation**2 @ m.body_inertia[i] + m.body_mass[i] * (r @ r - r**2)
    np.testing.assert_allclose(moment * 1e5, [ixx, ixx, izz], rtol=1e-6)
    assert m.ngeom == 2
    assert m.nu == 0
    assert m.nq == (9 if profile in ("10", "50", "165") else 7)


@pytest.mark.parametrize("profile", ["10", "50", "165"])
def test_can_ringdown_and_coupling(profile):
    r = oscillator(profile, 0.001)
    assert r["damped_Hz"] == pytest.approx(r["expected_Hz"], rel=0.002)
    z = DAMPING_RATIO
    assert r["amplitude_ratio"] == pytest.approx(
        exp(-2 * pi * z / sqrt(1 - z * z)), rel=0.002
    )
    assert r["cross_axis_mm"] < 1e-9
    m, d = fixture(profile, 0.001)
    d.joint("slosh_1_x").qpos[0] = 0.002
    mj.mj_forward(m, d)
    x0 = d.body(NAME).subtree_com[0]
    mj.mj_step(m, d, nstep=40)
    mj.mj_forward(m, d)
    assert d.body(NAME).xpos[0] > 0
    assert d.body(NAME).subtree_com[0] == pytest.approx(x0, abs=1e-6)


@pytest.mark.parametrize("profile", PROFILES)
def test_can_drop(profile):
    r = drop(profile, 0.001, 0)
    assert r["peak_depth_mm"] < 4
    assert r["final_speed_m_s"] < 0.001
    assert r["final_deg"] < 0.1
    # Larger angles and different step sizes are diagnostic, not success labels.
    assert drop(profile, 0.001, 10)["peak_depth_mm"] < 4


def test_can_validation():
    with pytest.raises(ValueError):
        parameters("1000")
    root = et.fromstring("<mujoco><worldbody/></mujoco>")
    with pytest.raises(ValueError):
        configure(root, "50")
    with pytest.raises(ValueError, match="time constant"):
        configure(root, "50", solref=-1)


def test_three_cans_and_robot_positions():
    root = et.fromstring("""<mujoco>
    <worldbody><body name="base">
    <joint type="slide" name="robot_x"/>
    <geom size=".2" type="sphere" mass="50"/>
    </body></worldbody></mujoco>""")
    w = root.find("worldbody")
    for i in range(1, 4):
        n = f"can__of__soda.n.01_{i}"
        b = et.SubElement(w, "body", name=n, pos=f"{i} 0 .061")
        et.SubElement(b, "freejoint", name=n)
        et.SubElement(b, "geom", type="cylinder", size=".033 .061", mass=".013")
    configure(root, "50", solref=0.002)
    m = mj.MjModel.from_xml_string(et.tostring(root, encoding="unicode"))
    assert m.joint("robot_x").qposadr[0] == 0
    assert m.nq == 28 and m.nv == 25
    np.testing.assert_allclose(m.geom_solref[1:, 0], 0.002)
    assert m.body_mass.sum() == pytest.approx(50.189)
    with pytest.raises(ValueError, match="fresh"):
        configure(root, "10")
