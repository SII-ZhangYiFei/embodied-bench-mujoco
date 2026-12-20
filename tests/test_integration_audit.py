import importlib.util

import mujoco as mj
import pytest

from emb.metaworld_setup import RUNTIME
from physics.integration_audit import Contacts, run


def test_counts_all_substeps_and_limits():
    m = mj.MjModel.from_xml_string("""<mujoco><worldbody>
    <body name="slider"><joint type="slide" axis="1 0 0" range="-0.01 0.01"/>
    <geom type="sphere" size=".01"/></body></worldbody></mujoco>""")
    d = mj.MjData(m)
    d.qpos[0] = 0.025
    c = Contacts(m, d)
    c.advance([], 5)
    assert c.count == 5 and d.time == pytest.approx(5 * m.opt.timestep)
    assert c.summary()["slide_excess_mm"]["value"] > 10
    assert c.summary()["loaded_deep_steps"] == 0


@pytest.mark.skipif(
    not (RUNTIME / "metaworld").is_dir() or not importlib.util.find_spec("gymnasium"),
    reason="Needs Meta-World",
)
def test_upstream_and_repaired_match_uninstrumented():
    a = run(("plate-slide-side-v3", 0, False))
    b = run(("plate-slide-side-v3", 0, True))
    assert a["full"]["samples"] == b["full"]["samples"] == 2500
    assert a["full"]["slide_excess_mm"]["value"] > 50
    assert b["full"]["slide_excess_mm"]["value"] < 5
    assert b["first"] is not None and b["full"]["loaded_deep_steps"] == 0
    assert b["until_first_or_end"]["samples"] == 5 * b["first"]
