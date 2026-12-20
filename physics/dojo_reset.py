"""Opt-in X5 scene repairs. Compare source and repaired scenes in independent models."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from emb.assets import layout, layout_count
from emb.control import configure_x5
from emb.diagnostics import deepest
from emb.dojo import RoboDojo
from emb.materials import apply
from emb.x5 import scene, vec

TOAST = ("make_toast", "make_toast_random")
AFFECTED = {
    "general_pickup": [14],
    "make_toast": [36, 51],
    "make_toast_random": [5, 16],
    "organize_table": [16],
}


def _rack(root, dy):
    """Split the solid shelf proxy into the four openings present in USD."""
    shelf = root.find(".//body[@name='bread_shelf']")
    boxes = shelf.findall('geom[@type="box"]')
    if len(boxes) != 3:
        raise ValueError("unexpected shelf geometry")
    attrs = boxes[0].attrib.copy()
    # Measured shelf-local rail centers and half widths in metres.
    for i, (x, hw) in enumerate(
        [
            (0, 0.0036),
            (-0.0253, 0.00385),
            (0.0253, 0.00385),
            (-0.0517, 0.0048),
            (0.0517, 0.0048),
        ]
    ):
        g = boxes[i] if i < 3 else ET.SubElement(shelf, "geom", **attrs)
        g.set("size", vec([hw, 0.035, 0.004]))
        g.set("pos", vec([x, 0, 0.034]))
        for s in (-1, 1):
            g = ET.SubElement(shelf, "geom", **attrs)
            g.set("size", vec([hw, 0.003, 0.024]))
            g.set("pos", vec([x, 0.034 * s, 0.006]))
    for s in (-1, 1):
        g = ET.SubElement(shelf, "geom", **attrs)
        g.set("size", vec([0.0565, 0.004, 0.010]))
        g.set("pos", vec([0, 0.037 * s, -0.028]))
    p = np.fromstring(shelf.get("pos"), sep=" ")
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, np.fromstring(shelf.get("quat"), sep=" "))
    rot = mat.reshape(3, 3)
    delta = [0, dy, 0]
    shelf.set("pos", vec(p + delta))
    shifts = {}
    for i, x in enumerate([0.038, 0.0125, -0.0126, -0.0381]):
        n = f"bread_{i}"
        body = root.find(f".//body[@name='{n}']")
        loc = rot.T @ (np.fromstring(body.get("pos"), sep=" ") - p)
        # The bread mesh's thickness midpoint lies 5.6 mm from its origin.
        shifts[n] = round(1000 * (x - 0.0056 - loc[0]), 3)
        loc[0] = x - 0.0056
        body.set("pos", vec(p + rot @ loc + delta))
    return {"shelf_dy_mm": round(dy * 1000), "local_dx_mm": shifts}


def _recompile(e, xml):
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    if e.hardware_control:
        from emb.x5_control import configure

        configure(m)
    elif e.control == "reference":
        configure_x5(m)
    e.close_renderer()
    e.model = m
    e.data = mj.MjData(m)
    if e.physics == "reference":
        e.changes = apply(m, e.data, e.targets)
    e.reset(e.episode)


def _desk(e):
    # Only a robot/figurine conflict permits an xy search within the source limits.
    m, d = e.model, e.data
    b = m.body("garage").id

    def others():
        for c in d.contact:
            a, z = m.geom_bodyid[c.geom]
            # XY displacement does not change the vertical support contact.
            # It remains enabled and is included in all penetration reports.
            if m.geom("table").id in c.geom:
                continue
            if b in (a, z) and c.dist < 0 and c.efc_address >= 0:
                yield m.body(z if a == b else a).name

    if not any(n.startswith(("left_", "right_")) for n in others()):
        return {}
    obj = e.targets["garage"]
    lo, hi = np.asarray([obj["xlim"], obj["ylim"]]).T
    q = d.joint("garage").qpos
    origin = q[:2].copy()
    # 5 mm radial grid. Preserve height, orientation and every other body.
    for mm in range(5, 151, 5):
        for a in np.arange(32) * np.pi / 16:
            delta = mm * 0.001 * np.array([np.cos(a), np.sin(a)])
            xy = origin + delta
            if np.any(xy < lo) or np.any(xy > hi):
                continue
            q[:2] = xy
            mj.mj_forward(m, d)
            if not list(others()):
                e.initial["garage"] = e.pose("garage")
                e.previous["garage"] = e.pose("garage")[:3].copy()
                return {"garage_dxy_mm": np.round(1000 * delta, 3).tolist()}
    q[:2] = origin
    mj.mj_forward(m, d)
    return {"unresolved": "no collision-free point within the permitted search"}


@contextmanager
def repaired(
    task,
    index,
    *,
    physics="baseline",
    control=None,
    hardware_control=False,
    historical_usb=False,
    appearance="hardware",
):
    """Create a fresh episode, yielding (env, changes). Re-enter for a new reset."""
    if task not in AFFECTED:
        raise ValueError(task)
    if historical_usb and (task != "general_pickup" or index != 14):
        raise ValueError("historical mesh contrast is for general_pickup 14 only")
    with RoboDojo(
        task,
        physics=physics,
        control=control,
        appearance=appearance,
        hardware_control=hardware_control,
    ) as e:
        e.reset(index)
        report = {}
        if task == "organize_table":
            report = _desk(e)
        elif task in TOAST or historical_usb:
            desc = json.loads(layout(task, index).read_text())
            xml, _ = scene(
                desc,
                published=e.physics == "published",
                reference=e.physics == "reference",
            )
            if historical_usb:
                root = ET.fromstring(xml)
                mesh = root.find(".//mesh[@name='usb_multip0']")
                mesh.set("file", mesh.get("file").replace("compact.obj", "visual.obj"))
                _recompile(e, root)
                report = {"mesh": "visual.obj"}
            else:
                obj = desc["Geometry"]["bread_shelf"][0]
                if obj["category_idx"] != 0 or obj["scale"] != [1, 1, 1]:
                    raise ValueError(obj["label"])
                for mm in range(0, 81, 5):
                    if obj["default_pos"][1] + mm * 0.001 > obj["ylim"][1]:
                        raise RuntimeError("rack outside sampling bounds")
                    root = ET.fromstring(xml)
                    report = _rack(root, mm * 0.001)
                    _recompile(e, root)
                    # Only move the rack for a conflict involving it or its contents.
                    rack_ids = {e.model.body(n).id for n in ("bread_shelf", *e.targets)}
                    if not any(
                        c.dist < -1e-6
                        and c.efc_address >= 0
                        and rack_ids.intersection(e.model.geom_bodyid[c.geom])
                        for c in e.data.contact
                    ):
                        break
                else:
                    raise RuntimeError("rack blocked by the arm")
        elif index == 14:
            report = {"mesh": "compact.obj"}
        yield e, report


def _audit(e):
    first = deepest(e)
    row = {"initial": first, "success": bool(e.evaluate())}
    peak = first.get("depth_mm", 0)
    for step in range(1, 26):
        e.step(e.neutral)
        c = deepest(e)
        peak = max(peak, c.get("depth_mm", 0))
        if step in (10, 25):
            row[f"step_{step}"] = c
    row["peak_mm_25Hz"] = peak
    row["warnings"] = int(e.data.warning.number.sum())
    if e.task in TOAST:
        b = e.data.body("bread_shelf")
        positions = np.array([e.pose(f"bread_{i}")[:3] for i in range(4)])
        local = (positions - b.xpos) @ b.xmat.reshape(3, 3)
        row["shelf_count"] = int(
            np.sum(
                np.all(
                    (
                        abs(local[:, 0]) < 0.08,
                        abs(local[:, 1]) < 0.042,
                        local[:, 2] > 0.025,
                        local[:, 2] < 0.11,
                    ),
                    axis=0,
                )
            )
        )
    return row


def compare(job):
    task, i, profile = job
    row = {"task": task, "case": i, "physics": profile}
    with RoboDojo(task, physics=profile) as e:
        e.reset(i)
        row["current"] = _audit(e)
    if task == "general_pickup":
        with repaired(task, i, physics=profile, historical_usb=True) as (e, _):
            row["historical"] = _audit(e)
    with repaired(task, i, physics=profile) as (e, changes):
        row["changes"] = changes
        row["optional"] = _audit(e)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [
        (t, i, p)
        for t, ids in AFFECTED.items()
        for i in (range(layout_count(t)) if args.all and t != "general_pickup" else ids)
        for p in ("baseline", "reference")
    ]
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as pool:
        for result in pool.map(compare, jobs):
            print(json.dumps(result, allow_nan=False), flush=True)
