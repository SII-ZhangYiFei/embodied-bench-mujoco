"""House reconstruction, local-to-world geometry and initial contact audits."""

import json
import math
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from emb.behavior import BDDL, CACHE, CHALLENGE
from emb.trash_house import SCENE, STEM, collision_boxes, layout
from examples.house_trash import PROFILES, make_env

DIRECTORY = CHALLENGE / "scenes" / SCENE / "json"
TEMPLATE = DIRECTORY / f"{STEM}_0_0_template.json"
requires_scene = pytest.mark.skipif(
    not TEMPLATE.is_file()
    or not (CACHE / "r1pro.xml").is_file()
    or not (
        BDDL / "activity_definitions" / "picking_up_trash" / "problem0.bddl"
    ).is_file(),
    reason="Optional challenge JSON, R1 Pro and BDDL",
)


def test_rotated_chair_has_open_underside():
    chair = {
        "name": "chair",
        "kind": "straight_chair",
        "pos": [2.0, -1.0, 0.5],
        "size": [0.48, 0.45, 1.0],
        "yaw": math.pi / 2,
    }
    legs = collision_boxes(chair)
    assert len(legs) == 6
    np.testing.assert_allclose(
        [x["pos"][0] for x in legs[:4]], [2.18, 1.82, 2.18, 1.82]
    )
    assert legs[-1]["pos"][1] < -1
    for p in legs:
        assert p["yaw"] == chair["yaw"]
        assert p["pos"][2] >= p["size"][2] / 2 - 1e-9
        assert min(p["size"]) > 0
    assert len({p["name"] for p in legs}) == 6


@pytest.mark.parametrize("episode", [-1, 1.5, "2", True])
def test_invalid_episode(episode):
    with pytest.raises(ValueError):
        layout(episode)


@pytest.mark.skipif(not TEMPLATE.is_file(), reason="Optional challenge JSON")
def test_layout_uses_instance_and_template_poses():
    p = layout(0)
    assert json.loads(json.dumps(p, allow_nan=False)) == p
    template = json.loads(TEMPLATE.read_text())
    registry = template["state"]["registry"]["object_registry"]
    for o in p["obstacles"]:
        if o["kind"] != "walls":
            assert o["pos"][:2] == registry[o["name"]]["root_link"]["pos"][:2]
    assert len(p["obstacles"]) == 45
    assert sum(len(collision_boxes(o)) for o in p["obstacles"]) == 93
    state = json.loads(
        (
            DIRECTORY / f"{STEM}_instances" / f"{STEM}_0_0_template-tro_state.json"
        ).read_text()
    )
    assert state["robot_poses"]["R1Pro"][0]["position"][:2] == p["base"][:2]
    assert state["ashcan.n.01_1"]["root_link"]["pos"][:2] == p["bin"][:2]
    for j, c in enumerate(p["cans"], 1):
        assert c[:2] == state[f"can__of__soda.n.01_{j}"]["root_link"]["pos"][:2]
    assert p["base"][1] < p["bin"][1] < min(c[1] for c in p["cans"])


@requires_scene
@pytest.mark.parametrize("profile", PROFILES)
def test_instance_zero(profile):
    with make_env(profile) as e:
        e.reset()
        m, d = e.model, e.data
        assert d.ncon == 0
        assert not e.outcome()[2]
        room = [g for g in range(m.ngeom) if m.geom(g).name.startswith("room_")]
        assert len(room) == 93
        assert all(m.geom_contype[g] and m.geom_conaffinity[g] for g in room)
        dynamic = np.flatnonzero((m.geom_bodyid != 0) & (m.geom_contype != 0))
        distance = min(
            mj.mj_geomDistance(m, d, i, j, 1.0, None) for i in room for j in dynamic
        )
        assert distance > 0.14
        for _ in range(10):
            e.step(e.neutral)
        assert not d.warning.number.any()
        assert not set(room).intersection(d.contact.geom.ravel())


@requires_scene
def test_reset_survey():
    """Check initial poses only. Reuse fixed room geometry across all instances."""
    if len(list((DIRECTORY / f"{STEM}_instances").glob("*_state.json"))) < 300:
        pytest.skip("Requires the complete set of 300 picking_up_trash instances")
    room, other = {}, {}
    with make_env("empty") as e:
        e.reset()
        m, d = e.model, e.data
        for i in range(300):
            scene = layout(i)
            assert scene["obstacles"] == e.house["obstacles"]
            d.qpos[:3] = scene["base"]
            for name, xyz, angle in zip(
                ["ashcan.n.01_1", *[f"can__of__soda.n.01_{j}" for j in range(1, 4)]],
                [scene["bin"], *scene["cans"]],
                [scene["bin_yaw"], *scene["can_yaws"]],
                strict=True,
            ):
                d.joint(name).qpos[:] = [
                    *xyz,
                    math.cos(angle / 2),
                    0,
                    0,
                    math.sin(angle / 2),
                ]
            mj.mj_forward(m, d)
            for contact in d.contact:
                hits = (
                    room
                    if any(m.geom(g).name.startswith("room_") for g in contact.geom)
                    else other
                )
                hits[i] = max(hits.get(i, 0.0), round(-contact.dist * 1000, 3))
    print("Initial penetration mm", room, other)
    assert set(room) <= {88, 94, 117, 136, 195}
    assert set(other) <= {31, 37, 127, 181, 206, 249, 263}


@requires_scene
@pytest.mark.skipif(
    "HOUSE_TRACES" not in os.environ, reason="Optional full-route traces"
)
@pytest.mark.parametrize("profile", PROFILES)
def test_route_furniture_clearance(profile):
    """Exact collision-geometry distances at control frames with AABB pruning."""
    filename = Path(os.environ["HOUSE_TRACES"]) / profile / "trace.npz"
    with make_env(profile) as e, np.load(filename) as trace:
        e.reset()
        m, d = e.model, e.data
        room = np.array(
            [g for g in range(m.ngeom) if m.geom(g).name.startswith("room_")]
        )
        moving = np.flatnonzero((m.geom_bodyid != 0) & (m.geom_contype != 0))
        best = 0.5
        closest = None
        for t, q in zip(trace["time"], trace["qpos"], strict=True):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            rotation = d.geom_xmat.reshape(-1, 3, 3)
            center = d.geom_xpos + (rotation @ m.geom_aabb[:, :3, None]).squeeze(-1)
            extent = (np.abs(rotation) @ m.geom_aabb[:, 3:, None]).squeeze(-1)
            # Any world-axis separation is a lower bound on Euclidean distance.
            gap = (
                np.abs(center[moving, None, :] - center[None, room, :])
                - extent[moving, None, :]
                - extent[None, room, :]
            )
            for j, k in np.argwhere((gap < best).all(axis=2)):
                dist = mj.mj_geomDistance(m, d, moving[j], room[k], best, None)
                assert dist > 0, (t, moving[j], room[k])
                if dist < best:
                    best = dist
                    closest = (
                        float(t),
                        m.body(m.geom_bodyid[moving[j]]).name,
                        m.geom(room[k]).name,
                    )
        print(profile, best, closest)
        assert closest and best > 0.03
