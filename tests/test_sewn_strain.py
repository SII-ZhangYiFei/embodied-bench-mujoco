"""Inspect binding mechanics on a small mesh independent of robot assets."""

import mujoco as mj
import numpy as np
import pytest

from emb.sewn import contact_model
from emb.sewn_strain import EASE
from physics.strain_audit import StrainAudit

XML = """<mujoco><option gravity="0 0 0" timestep=".0005"/>
<worldbody><flexcomp name="shirt" dim="2" type="direct"
point="0 0 0 .02 0 0 .02 .02 0 0 .02 0" element="0 1 2 0 2 3" mass=".001" radius=".001">
<contact selfcollide="auto" solref=".001 1"/>
<edge equality="true" solref=".003 1" solimp=".85 .85 .003"/>
</flexcomp></worldbody></mujoco>"""


def model(strain=False):
    m = contact_model(XML, strain=strain)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    return m, d


def test_no_extra_mass_or_collision_surfaces():
    ref, _ = model()
    m, d = model(True)
    assert m.ntendon == 5 and ref.ntendon == 0
    for name in (
        "flex_elem",
        "flex_edge",
        "body_mass",
        "body_inertia",
        "flex_friction",
        "flex_radius",
        "geom_size",
        "eq_solimp",
        "eq_solref",
    ):
        np.testing.assert_array_equal(getattr(m, name), getattr(ref, name))
    np.testing.assert_allclose(m.tendon_range[:, 1], d.ten_length * (1 + EASE))


@pytest.mark.parametrize("factor", [-0.25, 0, 0.10])
def test_slack_dynamics(factor):
    states = []
    for switch in (False, True):
        m, d = model(switch)
        d.qpos[[3, 6]] = factor * 0.02
        mj.mj_step(m, d)
        states.append((d.qpos.copy(), d.qvel.copy()))
    np.testing.assert_array_equal(*states)


def test_overstretch_resists_separation():
    accel = []
    for switch in (False, True):
        m, d = model(switch)
        d.qpos[[3, 6]] = 0.008
        q = d.qpos.copy()
        mj.mj_forward(m, d)
        limited = d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_TENDON
        if switch:
            assert limited.any() and np.any(d.efc_force[limited] > 0)
        else:
            assert not limited.any()
        np.testing.assert_array_equal(q, d.qpos)
        accel.append(float(d.qacc[3] - d.qacc[0]))
        assert not d.qfrc_applied.any() and not d.xfrc_applied.any()
    assert accel[1] < accel[0] < 0


def test_peak_audit_counts_geometry_and_openings():
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    edges = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]])
    audit = StrainAudit(faces, edges, np.full(5, 0.02), 0.0005)
    with pytest.raises(ValueError, match="No mesh"):
        audit.summary()
    audit.sample(np.zeros(5))
    audit.sample(np.array([0.12, 0.4, 0, 0, 0.3]))
    row = audit.summary()
    assert row["states_above"] == {"0.2": 1, "0.3": 1, "0.4": 0, "0.5": 0}
    assert row["peaks"]["open_rims"]["edge"] == [2, 3]
    assert row["peaks"]["all"]["time_s"] == 0.0005
    assert row["peaks"]["inside_binding"]["peak_mm"] == pytest.approx(28)
    assert row["top_edges"][0]["edge"] == [0, 2]


def test_four_openings_have_one_layer_of_adjacent_stitches():
    from emb.sewn import panels
    from emb.sewn_strain import binding_mask

    markers = {
        "left_sleeve": np.array([-0.30, -0.06]),
        "right_sleeve": np.array([0.30, -0.06]),
    }
    xyz, faces = panels(markers, 0.105, -0.15, 0.15)
    edges, counts = np.unique(
        np.sort(np.vstack([faces[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1),
        axis=0,
        return_counts=True,
    )
    mask = binding_mask(edges, counts)
    assert len(xyz) == 420 and len(edges) == 1222
    assert mask[counts == 1].all()
    assert int(mask.sum()) == 188
    assert int((counts == 1).sum()) == 44
    protected = set(map(tuple, edges[mask]))
    assert (9, 10) in protected and (21, 260) in protected
    assert (228, 229) not in protected


def test_probe_reads_the_selected_tendon_only():
    from physics.strain_audit import edge_probe

    m, d = model(True)
    d.qpos[[3, 6]] = 0.008
    mj.mj_step(m, d)
    over = edge_probe(m, d, (1, 0), 0.02)
    assert over["time_s"] == 0
    assert over["extension"] == pytest.approx(0.4)
    assert over["limit_force_N"] > 0
    assert edge_probe(m, d, (1, 2), 0.02)["limit_force_N"] == 0
    m, d = model()
    mj.mj_step(m, d)
    assert edge_probe(m, d, (0, 1), 0.02)["limit_force_N"] is None


@pytest.mark.parametrize("variant", ["sewn_strain", "sewn_panel"])
def test_shirt_replays_with_strain_and_probe(tmp_path, variant):
    pytest.importorskip("scipy")
    from emb.assets import layout
    from emb.dojo import RoboDojo
    from physics.sewn_guard_audit import replay

    if not layout("fold_clothes", 0).is_file():
        pytest.skip("Optional RoboDojo assets")
    with RoboDojo("fold_clothes", physics="reference", cloth=variant) as env:
        env.reset(0)
        from emb.sewn_strain import PANEL_EASE

        limits = env.model.tendon_range[:, 1] / env.data.ten_length - 1
        assert env.model.ntendon == (188 if variant == "sewn_strain" else 1222)
        assert np.isclose(limits, EASE).sum() == 188
        if variant == "sewn_panel":
            assert np.isclose(limits, PANEL_EASE).sum() == 1034
            assert env.model.tendon("hem_22_261").id >= 0
        env.step(env.neutral)
        trace = tmp_path / "trace.npz"
        np.savez(trace, cloth=env.cloth, actions=[env.neutral], qpos=[env.data.qpos])
    report = replay(trace, strain=True, probe=("0.0395", "9", "10"))
    assert report["probe"]["limit_force_N"] == 0
    assert report["probe"]["time_s"] == 0.0395
    assert report["strain"]["geometry_samples"] == 81
    assert report["strain"]["peaks"]["all"]["edges"] == 1222
    assert (
        report["strain"]["peaks"]["all"]["max_extension"]
        == report["max_relative_extension"]
    )
    with pytest.raises(ValueError, match="integration grid"):
        replay(trace, probe=(0.0001, 9, 10))
    with pytest.raises(ValueError, match="edge"):
        replay(trace, probe=(0, 0, 99))


@pytest.mark.parametrize("name", ["plan", "counter"])
def test_fixed_commands_and_complete_integration_reports(name):
    import hashlib
    import json
    from pathlib import Path

    base = Path(__file__).resolve().parents[1] / "docs/physics/fabric/sewn"

    if not (base / "strain").is_dir():
        pytest.skip("Optional archived integration measurements")

    def report(key, folder="strain"):
        return json.loads((base / folder / f"{name}-{key}.json").read_text())

    judge = report("judge")
    old = report("judge", "recovery")
    verify = report("verification")
    r = judge["replay"]
    assert r["actions_sha256"] == old["replay"]["actions_sha256"]
    assert (
        r["actions_sha256"]
        == hashlib.sha256((base / f"{name}.csv").read_bytes()).hexdigest()
    )
    assert r["final_state_sha256"] == verify["final_state_sha256"]
    assert judge["cloth"] == verify["cloth"] == "sewn_strain"
    assert judge["score"] == verify["upstream_score"] == 100
    assert verify["verified_success"] and judge["evaluated_steps"] == 429
    assert not any(r["warnings"])
    integrated = report("integration")
    before = report("before")
    after = integrated["strain"]
    assert integrated["contact_samples"] == 80 * r["steps"] == 35680
    assert (
        integrated["geometry_samples"]
        == before["geometry_samples"]
        == after["geometry_samples"]
        == 35681
    )
    assert integrated["hz"] == 2000
    assert (
        integrated["states_with_crossings"]
        == report("audit")["frames_with_crossings"]
        == 0
    )
    assert (
        integrated["max_relative_extension"] == after["peaks"]["all"]["max_extension"]
    )
    assert after["states_above"]["0.4"] == 0
    if name == "plan":
        assert before == after
        assert r["final_state_sha256"] == old["replay"]["final_state_sha256"]
    else:
        a, b = report("probe-before"), report("probe-after")
        peak = before["peaks"]["all"]
        assert a["edge"] == b["edge"] == peak["edge"]
        assert a["time_s"] == b["time_s"] == peak["time_s"]
        assert a["extension"] == peak["max_extension"] > 0.5
        assert b["extension"] < after["peaks"]["open_rims"]["max_extension"] < 0.28
        assert b["limit_force_N"] > 0
        assert (
            integrated["max_rigid_depth_mm"]
            < report("integration", "recovery")["max_rigid_depth_mm"]
        )
