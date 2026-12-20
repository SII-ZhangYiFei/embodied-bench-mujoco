"""Export standalone, robot-free MJCF for the procedural object layouts."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from . import bddl_cloth, bddl_fixture, bddl_layout
from .bddl_scene import assemble, compile_task, layout, names
from .x5 import vec


def export(task, episode=0, reference=False, *, cloth="auto"):
    specs, _, _, parent, children, positive, _, _, patches = compile_task(task)
    selected = bddl_cloth.mode(task, cloth, specs)
    xyz = layout(specs, parent, children, episode)
    root, _ = assemble(
        specs,
        xyz,
        reference,
        patches,
        "hull",
        objects_only=True,
        flex=selected == "flex",
    )
    root.set("model", task)
    w = root.find("worldbody")
    pts = np.vstack([p for p in xyz.values()])
    eye = (pts.min(0) + pts.max(0)) / 2
    eye[2] = max(3, np.ptp(pts, axis=0).max() * 1.3 + 1.4)
    ET.SubElement(w, "camera", name="overhead", pos=vec(eye), fovy="60")
    for op, n, *args in positive:
        if op in ("filled", "covered", "saturated") and n in specs:
            site = w.find(
                f"body[@name='{n}']/site[@name='{n}_"
                + ("level" if op == "filled" else "film")
                + "']"
            )
            if site is not None and not (op == "covered" and patches):
                rgb = ".13 .55 .83" if op in ("filled", "saturated") else ".39 .23 .12"
                site.set("rgba", rgb + " .75")
                if op == "filled":
                    site.set(
                        "pos", vec([0, 0, (specs[n]["size"][2] / 2 - 0.01) * 0.85])
                    )
    if any(
        any(k in node.attrib for k in ("file", "mesh", "url")) for node in root.iter()
    ):
        raise ValueError("external asset reference")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(model)
    env = SimpleNamespace(specs=specs, model=model, data=d)
    bddl_fixture.reset(env)
    bddl_layout.reset(env)
    for op, n, *args in positive:
        if op == "open" and n in specs:
            d.joint(n + "_lid").qpos[0] = 1.55
    if model.nq:
        ET.SubElement(
            ET.SubElement(root, "keyframe"), "key", name="start", qpos=vec(d.qpos)
        )
    ET.indent(root)
    xml = ET.tostring(root, encoding="unicode")
    model = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(model)
    if model.nkey:
        mj.mj_resetDataKeyframe(model, d, 0)
    mj.mj_forward(model, d)
    depth = round(-1000 * min([0.0] + [c.dist for c in d.contact]), 5)
    mj.mj_step(model, d, nstep=10)
    if d.warning.number.any() or not np.isfinite(d.qacc).all():
        raise ValueError(task)
    return xml, {
        "task": task,
        "episode": episode,
        "profile": "reference" if reference else "baseline",
        "cloth": selected,
        "flexes": model.nflex,
        "flex_vertices": model.nflexvert,
        "time_step_s": model.opt.timestep,
        "bodies": model.nbody - 1,
        "geoms": model.ngeom,
        "joints": model.njnt,
        "keyframes": model.nkey,
        "initial_mm": depth,
        "sha256": hashlib.sha256(xml.encode()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--cloth", choices=["auto", "panels", "flex"], default="auto")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--tasks", nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = args.tasks or names()
    if args.cloth == "flex" and not args.tasks:
        tasks = [task for task in tasks if bddl_cloth.mode(task, "auto") == "flex"]
    with (args.output / "manifest.jsonl").open("w") as index:
        for task in tasks:
            xml, row = export(task, args.episode, args.reference, cloth=args.cloth)
            (args.output / (task + ".xml")).write_text(xml)
            print(json.dumps(row), file=index, flush=True)
