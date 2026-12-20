"""Franka Emika Panda finish for LIBERO and RoboDojo's support arm."""

from functools import cache

import mujoco as mj
import numpy as np

from . import CACHE

ROOT = CACHE / "runtime/robosuite/models/assets/robots/panda"

# sRGB, roughness, metallic. Visual estimates under neutral illumination.
WHITE = (0.927, 0.932, 0.930, 0.36, 0.025)
COVER = (0.174, 0.186, 0.199, 0.46, 0.055)
SOCKET = (0.089, 0.096, 0.102, 0.52, 0.03)
ALLOY = (0.742, 0.765, 0.784, 0.29, 0.75)
CABLE = (0.127, 0.135, 0.147, 0.51, 0.01)
RUBBER = (0.125, 0.134, 0.143, 0.72, 0.0)
BUTTONS = {
    "link6_vis_7": (0.05, 0.52, 0.76, 0.36, 0.0),
    "link6_vis_8": (0.05, 0.52, 0.76, 0.36, 0.0),
    "link6_vis_12": (0.10, 0.66, 0.28, 0.36, 0.0),
    "link6_vis_13": (0.82, 0.14, 0.11, 0.36, 0.0),
}


def _finish(m, gid):
    if m.geom_group[gid] != 1 or m.geom_type[gid] != mj.mjtGeom.mjGEOM_MESH:
        return None
    name = m.mesh(m.geom_dataid[gid]).name
    if name == "gripper0_hand_vis":
        return WHITE
    if name == "gripper0_finger_vis":
        return ALLOY
    if not name.startswith("robot0_link") or "_vis" not in name:
        return None
    return _link(name.removeprefix("robot0_"), m.mat_rgba[m.geom_matid[gid]])


def _link(name, rgba):
    # Keep the original component boundaries from robosuite 1.4.1's robot.xml.
    if name in BUTTONS:
        return BUTTONS[name]
    if rgba[0] < 0.4:
        return SOCKET if name.startswith("link0_") else COVER
    return ALLOY if rgba[0] < 0.95 else WHITE


def apply(model):
    """Recolour only visual meshes, leaving all shared material tables alone."""
    for gid in np.flatnonzero(model.geom_group == 1):
        finish = _finish(model, gid)
        if finish:
            model.geom_rgba[gid, :3] = finish[:3]


def _rotation(q):
    a = np.empty(9)
    mj.mju_quat2Mat(a, q)
    return a.reshape(3, 3)


@cache
def _gripper(part):
    # The STL used by robosuite merges the materials. The matching OBJ has
    # the same triangles, tagged with the original per-component usemtl.
    palette = [WHITE, ALLOY, CABLE, RUBBER]
    keys = {
        "Part__Feature005_001_005_001.001": ALLOY,
        "Part__Feature001_008_005.001": CABLE,
        "Part__Feature_009_005.001": CABLE,
        "Part__Feature005_001_005.001": WHITE,
        "Part__Feature002_005_005.001": ALLOY,
        "Part__Feature001_006.001": ALLOY,
        "Part__Feature_007.001": RUBBER,
    }
    vertices, faces, labels = [], [], []
    path = ROOT / "obj_meshes" / f"{part}.obj"
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(x) for x in line.split()[1:]])
        elif line.startswith("usemtl "):
            code = palette.index(keys[line.split()[1]])
        elif line.startswith("f "):
            faces.append([int(c.split("/")[0]) - 1 for c in line.split()[1:]])
            labels.append(code)
    return (
        np.array(vertices),
        np.array(faces, np.int32),
        palette,
        np.array(labels, np.int32),
    )


def _paint(item, finish):
    item["rgba"] = [*finish[:3], 1]
    item["surface"] = list(finish[3:])


def _hand_mesh(item, meshes, part, model=None):
    i = item["mesh"]
    vertices, faces, palette, labels = _gripper(part)
    if model is not None:
        # MuJoCo recentres each STL in its principal inertia frame.
        vertices = (vertices - model.mesh_pos[i]) @ _rotation(model.mesh_quat[i])
    meshes[f"v{i}"] = vertices.astype(np.float32)
    meshes[f"f{i}"] = faces
    meshes.pop(f"normal{i}", None)
    item["palette"] = palette
    meshes[f"palette{i}"] = labels


def _normals(model, i, meshes, index):
    start = model.mesh_normaladr[i]
    f = model.mesh_faceadr[i]
    ids = model.mesh_facenormal[f : f + model.mesh_facenum[i]]
    if start >= 0 and ids.min() >= 0 and ids.max() < model.mesh_normalnum[i]:
        meshes[f"normal{index}"] = model.mesh_normal[start + ids].reshape(-1, 3)


def decorate(model, data, item, geom_id, meshes):
    """Add Cycles-specific materials to the compiled LIBERO robot."""
    finish = _finish(model, geom_id)
    if not finish:
        return
    _paint(item, finish)
    i = item["mesh"]
    name = model.mesh(i).name
    if name.startswith("gripper0_"):
        _hand_mesh(item, meshes, name.split("_")[1], model)
    else:
        _normals(model, i, meshes, i)


@cache
def _arm():
    source = ROOT / "robot.xml"
    if not source.is_file():
        raise FileNotFoundError(
            "Blender support Panda requires robosuite assets. Run ./run emb.prepare "
            "or choose appearance='legacy'."
        )
    return mj.MjModel.from_xml_path(str(source))


def add_peer(model, data, objects, meshes):
    """Use the simulated support arm's link frames, not a second simulation."""
    if "support_hand" not in {o["name"] for o in objects}:
        return
    arm = _arm()
    names = ["support", *(f"peer{i}" for i in range(7))]
    targets = names + ["support_hand", "pf0", "pf1"]
    objects[:] = [o for o in objects if o["name"] not in targets]

    # The peer base lies beyond RoboDojo's table edge. This illustrative
    # pedestal is visual only, extending from the floor to the fixed mount.
    base = data.body("support")
    center = base.xpos + base.xmat.reshape(3, 3) @ [-0.041, 0, 0]
    top = float(center[2])
    for label, radius, lo, hi in (
        ("foot", 0.154, 0, 0.020),
        ("column", 0.082, 0.020, top - 0.018),
        ("plate", 0.139, top - 0.018, top),
    ):
        stand = {
            "name": f"illustrative_pedestal_{label}",
            "kind": "CYLINDER",
            "size": [radius, radius, (hi - lo) / 2],
            "pos": [*center[:2].tolist(), (lo + hi) / 2],
            "rot": np.eye(3).tolist(),
        }
        _paint(stand, (0.199, 0.208, 0.222, 0.39, 0.53))
        objects.append(stand)

    def add(body, position, rotation, finish):
        i = model.nmesh + len(objects)
        frame = data.body(body)
        R = frame.xmat.reshape(3, 3)
        item = {
            "name": body,
            "kind": "MESH",
            "mesh": i,
            "size": [1, 1, 1],
            "pos": (frame.xpos + R @ position).tolist(),
            "rot": (R @ rotation).tolist(),
        }
        _paint(item, finish)
        objects.append(item)
        return item

    for gid in np.flatnonzero(arm.geom_group == 1):
        j = arm.geom_dataid[gid]
        name = arm.mesh(j).name
        finish = _link(name, arm.mat_rgba[arm.geom_matid[gid]])
        item = add(
            names[int(name[4])],
            arm.geom_pos[gid],
            _rotation(arm.geom_quat[gid]),
            finish,
        )
        i = item["mesh"]
        v, f = arm.mesh_vertadr[j], arm.mesh_faceadr[j]
        meshes[f"v{i}"] = arm.mesh_vert[v : v + arm.mesh_vertnum[j]]
        meshes[f"f{i}"] = arm.mesh_face[f : f + arm.mesh_facenum[j]]
        _normals(arm, j, meshes, i)

    hand = add("support_hand", np.zeros(3), np.eye(3), WHITE)
    _hand_mesh(hand, meshes, "hand")
    for body, sign in (("pf0", -1), ("pf1", 1)):
        finger = add(body, [0, 0, 0.0584], np.diag([sign, sign, 1]), ALLOY)
        _hand_mesh(finger, meshes, "finger")
