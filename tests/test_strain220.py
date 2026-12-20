"""Exercise the adult panel strain profile without RoboDojo assets."""

import mujoco as mj
import numpy as np
import pytest

from emb import adult, sewn, sewn_strain
from physics.strain_audit import edge_probe


@pytest.fixture(scope="module")
def shirts():
    name = "adult_fine_220"
    p, t, _, _ = adult.pattern(name)
    mass = adult.weights(p, t, name).sum()
    xyz = " ".join(map(str, p.ravel()))
    tri = " ".join(map(str, t.ravel()))
    xml = f"""<mujoco><option gravity="0 0 0" timestep=".0005"/>
    <worldbody><flexcomp name="shirt" dim="2" type="direct"
    point="{xyz}" element="{tri}" mass="{mass}" radius=".0012">
    <contact selfcollide="none"/>
    <edge equality="true" solref=".003 1" solimp=".85 .85 .003"/>
    </flexcomp></worldbody></mujoco>"""
    return sewn.contact_model(xml, panels=True), sewn.contact_model(xml, jersey=True)


def test_jersey_changes_only_tension_travel(shirts):
    ref, jersey = shirts
    for key in (
        "body_mass",
        "body_inertia",
        "body_pos",
        "flex_edge",
        "flex_elem",
        "flex_radius",
        "eq_solimp",
        "eq_solref",
        "tendon_solimp_lim",
        "tendon_solref_lim",
    ):
        np.testing.assert_array_equal(getattr(ref, key), getattr(jersey, key))
    for model, hem, panel in [
        (ref, 0.26, 0.35),
        (jersey, sewn_strain.JERSEY_BINDING_EASE, sewn_strain.JERSEY_EASE),
    ]:
        d = mj.MjData(model)
        mj.mj_forward(model, d)
        ease = model.tendon_range[:, 1] / d.ten_length - 1
        assert np.isclose(ease, hem).sum() == 188
        assert np.isclose(ease, panel).sum() == 1034
        # The peak edge in the unmodified 220 g/m² fold lies inside the left sleeve.
        assert ease[model.tendon("hem_175_180").id] == pytest.approx(panel)
        assert ease[model.tendon("hem_9_10").id] == pytest.approx(hem)


@pytest.mark.parametrize("fraction", [0.08, 0.30])
def test_sleeve_edge_load_does_not_clamp_readout(shirts, fraction):
    edge = (175, 180)
    forces = []
    for m in shirts:
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        a, b = edge
        delta = d.flexvert_xpos[b] - d.flexvert_xpos[a]
        rest = np.linalg.norm(delta)
        adr = m.jnt_qposadr[m.body_jntadr[m.flex_vertbodyid[b]]]
        d.qpos[adr : adr + 3] += fraction * delta
        q0 = d.qpos.copy()
        mj.mj_forward(m, d)
        probe = edge_probe(m, d, edge, rest)
        assert probe["extension"] == pytest.approx(fraction)
        forces.append(probe["limit_force_N"])
        np.testing.assert_array_equal(d.qpos, q0)
        assert not d.qfrc_applied.any() and not d.xfrc_applied.any()
    assert forces[0] == 0
    if fraction > sewn_strain.JERSEY_EASE:
        assert forces[1] > 0
    else:
        assert forces[1] == 0


def test_strip_low_load_and_local_tension():
    from physics.hem_strip import measure, strip

    old, nodes = strip(True, panels=True, adult_profile="adult_fine_220")
    new, nodes2 = strip(True, panels=True, adult_profile="adult_strain")
    np.testing.assert_array_equal(nodes, nodes2)
    np.testing.assert_array_equal(old.body_mass, new.body_mass)
    assert old.body_mass.sum() == pytest.approx(0.21386 * 0.08 * 0.220)
    low = measure(old, nodes, 0.5)
    assert low == pytest.approx(measure(new, nodes, 0.5), abs=1e-10)
    for load, corners, key in [(2.0, False, "peak_center"), (4.0, True, "peak_local")]:
        baseline = measure(old, nodes, load, corners=corners)
        result = measure(new, nodes, load, corners=corners)
        assert result[key] < baseline[key]
        assert abs(result["residual_mean"]) < 1e-3
        if corners:
            assert result[key] > sewn_strain.JERSEY_BINDING_EASE
