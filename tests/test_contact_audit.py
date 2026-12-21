"""Distinguish solver contacts from the total force between two bodies."""

import importlib.util
import json
import sys

import mujoco as mj
import numpy as np
import pytest

from emb.contact_audit import ContactAudit
from emb.metaworld_setup import RUNTIME


def test_batch_multicontact_and_trajectory():
    m = mj.MjModel.from_xml_string("""<mujoco><worldbody>
      <geom type="plane" size="1 1 .1"/>
      <body name="load" pos="0 0 .049"><freejoint/>
        <geom type="box" mass="100" size=".05 .05 .05"/>
      </body></worldbody></mujoco>""")
    d, ref = mj.MjData(m), mj.MjData(m)
    a = ContactAudit(m, d)
    orig = mj.mj_step
    with a.observe():
        mj.mj_step(m, d, nstep=6)
    assert mj.mj_step is orig
    mj.mj_step(m, ref, nstep=6)
    np.testing.assert_array_equal(ref.qpos, d.qpos)
    np.testing.assert_array_equal(ref.qvel, d.qvel)
    assert a.samples == 6
    assert a.peaks["pair_resultant_N"]["value"] == pytest.approx(
        4 * a.peaks["point_normal_N"]["value"]
    )
    assert a.exceed["point_normal_N"] == 0 < a.exceed["pair_resultant_N"]
    assert a.peaks["depth_mm"]["value"] == pytest.approx(1)


def test_opposed_normals_cancel_and_restore():
    m = mj.MjModel.from_xml_string("""<mujoco><worldbody>
        <geom type="box" size=".05 .1 .1" pos="-.099 0 0"/>
        <geom type="box" size=".05 .1 .1" pos=".099 0 0"/>
        <body><freejoint/><geom type="sphere" mass="1" size=".05" friction="0 0 0" condim="1"/></body>
    </worldbody><option gravity="0 0 0"/></mujoco>""")
    d = mj.MjData(m)
    a = ContactAudit(m, d)
    orig = mj.mj_step
    with pytest.raises(RuntimeError, match="Incomplete"), a.observe():
        orig(m, d)
    assert mj.mj_step is orig
    a.sample()
    assert a.peaks["point_normal_N"]["value"] > 0
    assert a.peaks.get("pair_resultant_N", {}).get("value", 0) < 1e-8


@pytest.mark.parametrize(
    "flag", ["--contact-guard", "--light-grasp", "--force-control"]
)
def test_cli_rejects_unsupported(flag, monkeypatch, capsys):
    from emb.__main__ import main

    monkeypatch.setattr(sys, "argv", ["emb", "fetch", "FetchReach-v4", flag])
    with pytest.raises(SystemExit) as rejected:
        main()
    assert rejected.value.code == 2
    assert flag + " requires" in capsys.readouterr().err


@pytest.mark.skipif(
    not (RUNTIME / "metaworld").is_dir() or not importlib.util.find_spec("gymnasium"),
    reason="Requires local Meta-World",
)
def test_cli_profiles(tmp_path, monkeypatch):
    from emb.__main__ import main

    for flag, mode in (
        ([], "baseline"),
        (["--repair-metaworld"], "contact_repair"),
        (["--force-control"], "force_control"),
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "emb",
                "metaworld",
                "plate-slide-side-v3",
                "--audit-contacts",
                "--size",
                "0",
                "--steps",
                "3",
                "--out",
                str(tmp_path),
                *flag,
            ],
        )
        main()
        matches = [json.loads(f.read_text()) for f in tmp_path.glob("*/result.json")]
        (report,) = [x for x in matches if x["physics"] == mode]
        assert report["control"] == mode
        assert report["integration_contacts"]["samples"] == 15
    assert len(matches) == 3


def test_split_integrator_and_entry_depth():
    m = mj.MjModel.from_xml_string("""<mujoco><worldbody>
      <geom type="plane" size="1 1 .1"/>
      <body name="leftclaw" pos="0 0 .043"><freejoint/>
        <geom type="sphere" mass="1" size=".05"/>
      </body></worldbody></mujoco>""")
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    audit = ContactAudit(m, d)
    old = mj.mj_step2
    for _ in range(2):
        with audit.observe():
            mj.mj_step1(m, d)
            mj.mj_step2(m, d)
            mj.mj_step(m, d, nstep=3)
    assert mj.mj_step2 is old
    assert audit.samples == 8
    assert audit.entry["depth_mm"] == pytest.approx(7.0)
    assert audit.phase_peaks["first_substep"]["depth_mm"]["roles"] == [
        "support",
        "hand",
    ]
    assert audit.phase_peaks["later_substeps"]["depth_mm"]["sample"] > 1
    assert audit.exceeds_depth(5, {"depth_mm": 3.0})
    assert audit.exceeds_depth(9, {"depth_mm": 10.0})
    assert not audit.exceeds_depth(None)
    assert not audit.exceeds_depth(audit.peak_depth_mm())
    for bad in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            audit.exceeds_depth(bad)


@pytest.mark.skipif(
    not (RUNTIME / "metaworld").is_dir() or not importlib.util.find_spec("gymnasium"),
    reason="Requires local Meta-World",
)
@pytest.mark.parametrize("extra", [[], ["--audit-contacts"]])
def test_depth_gate_rejects_overlooked_substep(tmp_path, monkeypatch, extra):
    from emb.__main__ import main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "emb",
            "metaworld",
            "push-back-v3",
            "--episode",
            "2",
            "--steps",
            "500",
            "--hardware-control",
            "--scripted",
            "--max-penetration-mm",
            "5",
            "--out",
            str(tmp_path),
            "--size",
            "0",
            *extra,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    result = json.loads(next(tmp_path.glob("*/result.json")).read_text())
    assert result["depth_limit_exceeded"]
    assert (
        result["deepest_sampled_contact"]["depth_mm"]
        < 5
        < result["max_observed_depth_mm"]
    )
    assert result["integration_contacts"]["samples"] == 2500


def test_fetch_slew_envelope_and_restore():
    pytest.importorskip("gymnasium_robotics")
    from emb.fetch_slew import install
    from emb.native_tasks import make

    with make("fetch", "FetchPickAndPlace-v4", hardware_control=True) as env:
        env.reset(0)
        original = env.base._set_action
        with install(env) as stats:
            for i in range(16):
                prev = env.data.mocap_pos.copy()
                finger = env.data.ctrl.copy()
                env.step((-1) ** i * np.array([1, 0, 0, 1]))
                if i:
                    assert (
                        np.linalg.norm(env.data.mocap_pos - prev)
                        <= 0.30 * env.base.dt + 1e-10
                    )
                assert (
                    np.abs(env.data.ctrl - finger).max() <= 0.05 * env.base.dt + 1e-10
                )
        assert env.base._set_action == original and stats["calls"] == 16
        assert stats["peak_arm_m_s"] <= 0.30 + 1e-10
        assert stats["peak_finger_m_s"] <= 0.05 + 1e-10
        env.reset(0)
        with install(env, limit=False) as previous:
            for i in range(6):
                env.step((-1) ** i * np.array([1, 0, 0, 1]))
        assert previous["peak_arm_m_s"] > 0.30 and previous["peak_finger_m_s"] > 0.05


def test_native_probe_retains_history():
    pytest.importorskip("gymnasium_robotics")
    from physics.native_probes import run

    result = run(("franka", "FrankaKitchen-v1", 0))
    previous, hardware = result["pair"]
    assert previous["depth_mm"] < 5
    assert previous["integration_contacts"]["peaks"]["depth_mm"]["value"] > 5
    assert hardware["pair_resultant_N"] < 500
    assert hardware["integration_contacts"]["peaks"]["pair_resultant_N"]["value"] > 500


def test_dmc_substeps_match_clock():
    pytest.importorskip("dm_control")
    from emb.native_tasks import make

    with make("dmc", "cartpole-balance") as e:
        e.reset(0)
        a = ContactAudit(e.model, e.data)
        with a.observe():
            for _ in range(3):
                e.step(e.neutral)
        assert a.samples * a.dt == pytest.approx(3 * e.control_timestep)


def test_stale_control_frame_never_reads_force(monkeypatch):
    from types import SimpleNamespace

    from emb.diagnostics import deepest

    m = mj.MjModel.from_xml_string("""<mujoco><worldbody>
      <geom type="plane" size="1 1 .1"/>
      <body pos="0 0 .049"><freejoint/><geom size=".05"/></body>
    </worldbody></mujoco>""")
    d = mj.MjData(m)
    mj.mj_step1(m, d)
    e = SimpleNamespace(model=m, data=d, steps=0, stale_contact_forces=True)
    monkeypatch.setattr(
        mj, "mj_contactForce", lambda *a: pytest.fail("stale force read")
    )
    result = deepest(e)
    assert result["depth_mm"] > 0 and "normal_N" not in result


@pytest.mark.skipif(
    not (RUNTIME / "metaworld").is_dir() or not importlib.util.find_spec("gymnasium"),
    reason="Requires local Meta-World",
)
def test_socket_reset_uses_repaired_geometry():
    from emb.metaworld import make

    with make("peg-unplug-side-v3", repair=True) as env:
        env.reset(0)
        a = ContactAudit(env.model, env.data)
        with a.observe():
            env.step(env.neutral)
        assert a.entry.get("depth_mm", 0) < 5


def test_integrated_probe_data_preserve_original_measurements():
    from pathlib import Path

    docs = Path(__file__).parents[1] / "docs/physics"

    def table(path):
        rows = list(map(json.loads, path.read_text().splitlines()))
        result = {(r["task"], r["seed"]): r for r in rows}
        assert len(rows) == len(result) == 98
        return result

    legacy = table(docs / "calibration/native-probes.jsonl")
    measured = table(docs / "protocol/contacts-probes.jsonl")
    for r in measured.values():
        for p in r["pair"]:
            audit = p.pop("integration_contacts")
            assert audit["samples"] >= p["steps"] > 0
    assert legacy == measured


def test_contact_reachability_index():
    from pathlib import Path

    data = json.loads(
        (
            Path(__file__).parents[1] / "docs/physics/protocol/contacts-mw.json"
        ).read_text()
    )
    assert len(data["tasks"]) == len({r["task"] for r in data["tasks"]}) == 50
    assert data["legacy_records_matched"] == 2700
    for p in ("original", "hardware", "repair_hardware"):
        for task in data["tasks"]:
            v = task["profiles"][p]
            assert (
                set(v["clean_final"])
                <= set(v["final"])
                <= set(v["ever"])
                <= set(data["scripted_seeds"])
            )
        for metric in ("clean_final", "final", "ever"):
            assert (
                sum(len(t["profiles"][p][metric]) for t in data["tasks"])
                == data["summary"][p][metric]
            )
