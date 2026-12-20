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
    "flag", ["--contact-guard", "--light-grasp", "--force-control", "--audit-contacts"]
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
