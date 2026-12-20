"""Fixture-assisted positive and negative controls; no success values are injected."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.bddl_fabric import flex_id, points
from emb.bddl_scene import BDDLScene


def cloth_indices(e, n):
    i = flex_id(e.model, n)
    if i < 0:
        raise ValueError(n)
    m = e.model
    j = m.flex_vertadr[i]
    bodies = m.flex_vertbodyid[j : j + m.flex_vertnum[i]]
    return (
        m.jnt_qposadr[m.body_jntadr[bodies, None] + np.arange(3)],
        m.body_dofadr[bodies, None] + np.arange(3),
    )


def place_cloth(e, n, pos):
    q, v = cloth_indices(e, n)
    d = e.data
    d.qpos[q] = 0
    d.qvel[v] = 0
    mj.mj_forward(e.model, d)
    d.qpos[q] += pos - points(e.model, d, flex_id(e.model, n)).mean(0)
    mj.mj_forward(e.model, d)


def fixture(e, item, target, inside=False, tilt=False, dz=0.001):
    i = flex_id(e.model, target)
    pos = (
        points(e.model, e.data, i).mean(0)
        if i >= 0
        else e.data.body(target).xpos.copy()
    )
    h = e.specs[target]["size"][2] / 2
    pos[2] += (0.01 - h if inside else h) + e.specs[item]["size"][2] / 2 + dz
    if flex_id(e.model, item) >= 0:
        if tilt:
            raise ValueError("Tilt only rigid containers")
        place_cloth(e, item, pos)
        return
    joint = e.data.joint(item)
    joint.qpos[:] = np.r_[pos, [0, 1, 0, 0] if tilt else [1, 0, 0, 0]]
    joint.qvel[:] = 0
    mj.mj_forward(e.model, e.data)


def advance(e, n):
    for _ in range(n):
        info = e.step(e.neutral)[-1]
        if e.data.warning.number.any() or not np.isfinite(e.data.qacc).all():
            raise RuntimeError("solver")
    return info


def press(e, n):
    j = e.data.joint(n + "_switch")
    j.qpos[0] = 0.004
    mj.mj_forward(e.model, e.data)
    e.outcome()
    assert e.switches[n]
    j.qpos[0] = 0
    e.outcome()


def transfer(e):
    bottle = "chlorine__bottle.n.01_1"
    tub = "hot_tub.n.02_1"
    fixture(e, bottle, tub, dz=0.28)
    assert not advance(e, 2)["success"]
    fixture(e, bottle, tub, tilt=True, dz=0.28)
    info = advance(e, 2)
    assert info["success"]
    s = e.scope["chlorine.n.01_1"]
    assert (
        abs(sum(c[s] for c in e.process.contents.values()) + e.process.spilled[s] - 1)
        < 1.0e-8
    )
    return info


def boil(e):
    stove = "stove.n.01_1"
    fixture(e, "kettle.n.01_1", stove)
    assert not advance(e, 30)["success"]
    press(e, stove)
    info = advance(e, 30)
    assert info["success"]
    return info


def ice(e):
    sink = "sink.n.01_1"
    tray = "icetray.n.02_1"
    cold = "deep-freeze.n.02_1"
    fixture(e, tray, sink, inside=True)
    assert not advance(e, 12)["success"]
    assert not e.test("contains", tray, "water.n.06_1")
    press(e, sink)
    assert not advance(e, 16)["success"]
    assert e.test("filled", tray, "water.n.06_1")
    fixture(e, tray, cold, inside=True)
    info = advance(e, 40)
    assert info["success"]
    for k in range(1, 7):
        x = f"ice_cube.n.01_{k}"
        assert e.test("real", x) and e.test("inside", x, tray)
    return info


def wash(e):
    item = "necktie.n.01_1"
    machine = "washer.n.03_1"
    dryer = "clothes_dryer.n.01_1"
    fixture(e, item, machine, inside=True)
    press(e, machine)
    assert not advance(e, 42)["success"]
    assert e.test("covered", item, "stain.n.01_1")
    # Hold the door open during a measured pour, then close it before washing.
    joint = e.data.joint(machine + "_lid")
    joint.qpos[0] = 1.55
    fixture(e, "detergent__bottle.n.01_1", machine, tilt=True, dz=0.21)
    assert not advance(e, 3)["success"]
    fixture(e, "detergent__bottle.n.01_1", dryer)
    joint.qpos[0] = 0
    joint.qvel[:] = 0
    assert not advance(e, 45)["success"]
    assert not e.test("covered", item, "stain.n.01_1")
    assert e.test("saturated", item, "water.n.06_1")
    fixture(e, item, dryer, inside=True)
    press(e, dryer)
    info = advance(e, 44)
    assert info["success"]
    return info


DISH = "clean_a_stainless_steel_dishwasher"


def dishwasher(e):
    item = "rag.n.01_1"
    appliance = "dishwasher.n.01_1"
    bottle = "detergent__bottle.n.01_1"

    def stroke():
        fixture(e, item, appliance, dz=0.012)
        q, v = cloth_indices(e, item)
        e.data.qpos[q[:, 0]] -= 0.15
        for _ in range(10):
            e.data.qvel[v[:, 0]] = 0.53
            info = advance(e, 1)
        return info

    assert not stroke()["success"]
    assert e.process.coatings[appliance]["stain.n.01"] == 1.0
    # Hold a tipped bottle over the rag. Do not change the process inventory.
    fixture(e, item, "countertop.n.01_1")
    for _ in range(21):
        fixture(e, bottle, item, tilt=True, dz=0.21)
        assert not advance(e, 1)["success"]
    assert e.test("saturated", item, "detergent.n.02_1")
    fixture(e, bottle, "countertop.n.01_1")
    for _ in range(6):
        info = stroke()
        if info["success"]:
            break
    assert info["success"]
    return info


TRIALS = {
    DISH: dishwasher,
    "adding_chemicals_to_hot_tub": transfer,
    "boil_water": boil,
    "make_ice": ice,
    "clean_a_tie": wash,
}


def check(task, profile):
    with BDDLScene(task, physics=profile, repair_dishwasher=(task == DISH)) as e:
        e.reset()
        assert e.outcome()[-1]["success"] is False
        info = TRIALS[task](e)
        steps = e.steps
        e.reset()
        assert e.outcome()[-1]["success"] is False and not e.process.events
        return {
            "task": task,
            "physics": profile,
            "steps": steps,
            "success": info["success"],
            "events": info["process"]["events"],
            "post_reset": False,
            "goal_source": info["goal_source"],
        }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with a.output.open("x") as f:
        for t in TRIALS:
            for profile in ["baseline", "reference"]:
                print(json.dumps(check(t, profile)), file=f, flush=True)
