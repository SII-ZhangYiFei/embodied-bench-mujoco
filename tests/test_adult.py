import numpy as np
import pytest

from emb import CACHE, adult, cotton, sewn
from emb.dojo import RoboDojo
from physics.sewn_audit import topology


def test_size_and_seams():
    points, faces, tags, axes = adult.pattern()
    report = topology(points, faces)
    assert report["open_rim_edge_counts"] == [8, 8, 8, 20]
    assert report["shared_seam_vertices"] == 66
    assert len(tags) == 8
    np.testing.assert_array_equal(axes, np.eye(2))
    assert np.ptp(points[:, 0]) == pytest.approx(1.30)
    assert np.ptp(points[:, 1]) == pytest.approx(0.69)
    assert np.linalg.norm(np.array(adult.CUFF_OUT) - [0.2475, 0.345]) == pytest.approx(
        0.63
    )
    extra = adult.allowances(points, faces)
    assert extra.min() == 0
    assert extra.sum() == pytest.approx(0.06930941)
    for name in adult.ADULT:
        weights = adult.weights(points, faces, name)
        assert weights.min() > 0
        assert 1000 * weights.sum() == pytest.approx(
            (report["area_m2"] + extra.sum()) * adult.fabric(name).gsm
        )
    assert adult.weights(points, faces, "adult").sum() == pytest.approx(0.18535934)


def test_controls_and_material():
    p, t, *_ = adult.pattern()
    for name in ("small_2n", "small_4n"):
        np.testing.assert_array_equal(
            adult.weights(p, t, name), cotton.masses(p, t, layers=1)
        )
        assert adult.fabric(name).THICKNESS == pytest.approx(sewn.THICKNESS)
        assert adult.fabric(name).BENDING == sewn.BENDING
    assert {
        n: adult.fabric(n).effort for n in adult.ADULT if adult.fabric(n).effort != 4
    } == {"adult_fine_2n": 2, "adult_fine_8n": 8}
    for gsm in (220, 260, 320):
        assert adult.fabric(f"small_{gsm}").effort == 8
        assert adult.fabric(f"adult_fine_{gsm}").BENDING == pytest.approx(
            sewn.BENDING * (gsm / 180) ** 3
        )
        np.testing.assert_allclose(
            adult.weights(p, t, f"small_{gsm}"),
            cotton.masses(p, t, layers=1) * gsm / 180,
        )
    with pytest.raises(ValueError):
        adult.fabric("sewn_panel")


def test_adult_rejects_other_layouts():
    for task, episode in [("fold_clothes_random", 0), ("fold_clothes", 1)]:
        with (
            RoboDojo(task, physics="reference", cloth="adult") as env,
            pytest.raises(ValueError, match="fixed folding"),
        ):
            env.reset(episode)


def test_compiled_controls_and_loads():
    from emb.assets import layout
    from physics.fold_judge import Adapter

    if not layout("fold_clothes", 0).is_file():
        pytest.skip("Optional RoboDojo assets")

    def snapshot(mode, limit):
        with RoboDojo("fold_clothes", physics="reference", cloth=mode) as env:
            env.reset(0)
            m = env.model
            grips = np.array([6, 7, 14, 15])
            np.testing.assert_array_equal(
                m.actuator_forcerange[grips], np.tile([-limit, limit], (4, 1))
            )
            assert m.ntendon == 1222
            if mode in adult.ADULT:
                if (CACHE / "dojo/task/RoboDojo/tasks/fold_clothes.py").is_file():
                    adapter = Adapter(env)
                    assert max(adapter.offset_mm.values()) < 1e-6
                assert env.touch.weight < env.touch.OVERLOAD_N <= min(4.0, limit)
                points, triangles, *_ = adult.pattern(mode)
                assert env.touch.weight == pytest.approx(
                    9.81 * adult.weights(points, triangles, mode).sum()
                )
                np.testing.assert_allclose(2 * m.geom("table").size[:2], adult.TABLE)
            else:
                assert env.touch.weight == pytest.approx(9.81 * 0.03439410009)
                assert env.touch.OVERLOAD_N == 2.0
            return [
                getattr(m, key).copy()
                for key in (
                    "body_mass",
                    "body_inertia",
                    "body_pos",
                    "geom_size",
                    "actuator_gainprm",
                    "actuator_biasprm",
                    "flex_elem",
                    "tendon_range",
                    "geom_friction",
                    "flex_stiffness",
                    "flex_bending",
                )
            ]

    for a, b in zip(snapshot("sewn_panel", 8), snapshot("small_4n", 4), strict=True):
        np.testing.assert_array_equal(a, b)
    snapshot("adult", 4)
    for a, b in zip(
        snapshot("adult_fine", 4), snapshot("adult_release", 4), strict=True
    ):
        np.testing.assert_array_equal(a, b)
    snapshot("adult_fine_2n", 2)
    snapshot("adult_fine_320", 4)


def test_carry_includes_both_arms_during_overlap():
    from physics.adult_report import carry_stages

    pytest.importorskip("scipy")
    from examples.adult_fold import make_plan

    for name in ("plan", "counter", "fold", "stress"):
        stages = make_plan(name)[0]
        result = carry_stages(stages, True)
        assert stages[113] == "right_approach"
        for side in ("left", "right"):
            mask = np.isin(result, [side + "_" + s for s in ("lift", "cross", "tuck")])
            assert mask.sum() == 67
    for name in ("probe", "lift"):
        stages = make_plan(name)[0]
        np.testing.assert_array_equal(carry_stages(stages, True), stages)


def test_shared_trigger_waits_for_sustained_two_hand_contact(monkeypatch):
    from emb.assets import layout

    if not layout("fold_clothes", 0).is_file():
        pytest.skip("Optional RoboDojo assets")
    with RoboDojo("fold_clothes", physics="reference", cloth="adult_release") as env:
        env.reset(0)
        g, m, d = env.touch, env.model, env.data
        loads = [0.6, 0.0]
        tips = np.array([[-0.19, 0, 0.04], [0.19, 0, 0.04]]) + [0, 0, g.height]
        monkeypatch.setattr(g, "_tips", lambda _: tips)
        monkeypatch.setattr(
            g, "_load", lambda m, d, a, b: loads[int(a == g.arms[1][2])]
        )
        monkeypatch.setattr(g, "_eligible", lambda *_: True)
        q = d.qpos.copy()
        target = d.ctrl[:16].copy()
        for _ in range(30):
            g.command(m, d, target)
        assert not g.events
        loads[1] = 0.75
        for _ in range(19):
            g.command(m, d, target)
        assert not g.events
        g.command(m, d, target)
        assert g.latched and g.events[0]["threshold_N"] == pytest.approx(
            g.weight * 0.25
        )
        assert "recovery_s" in g.events[0]
        np.testing.assert_array_equal(d.qpos, q)
        env.reset(0)
        assert not env.touch.events and env.touch.shared_samples == 0
