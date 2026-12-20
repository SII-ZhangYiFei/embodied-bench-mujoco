"""Inspect compiled rigid bodies and live contacts, with one row per free body."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.assets import ROOT, TASKS, fetch, layout, layout_count
from emb.dojo import RoboDojo
from emb.libero import Libero, suites


def surface_contacts(m, d):
    contacts = defaultdict(set)
    for c in d.contact:
        if c.exclude or c.efc_address < 0:
            continue
        for a, b in (c.geom, c.geom[::-1]):
            other = m.body(m.geom_bodyid[b]).name
            if m.geom(b).name == "table" or other in {
                "table",
                "floor",
                "living_room_table",
                "kitchen_table",
                "study_table",
                "coffee_table",
            }:
                contacts[m.body_rootid[m.geom_bodyid[a]]].add(float(c.friction[0]))
    return contacts


def collision_boxes(m, bid):
    ids = np.flatnonzero(
        (m.geom_bodyid == bid) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
    )
    if not len(ids) or np.any(m.geom_type[ids] != mj.mjtGeom.mjGEOM_BOX):
        return None
    return 8 * np.prod(m.geom_size[ids], axis=1)


def rows(job):
    suite, index, episode = job
    dojo = suite == "robodojo"
    result = []
    with RoboDojo(index) if dojo else Libero(suite, index) as env:
        env.reset(episode)
        for _ in range(10):
            env.step(env.neutral)
        m, d = env.model, env.data
        contacts = surface_contacts(m, d)
        for bid in m.jnt_bodyid[m.jnt_type == mj.mjtJoint.mjJNT_FREE]:
            b = m.body(bid)
            volumes = collision_boxes(m, bid)
            mass = float(m.body_subtreemass[bid])
            simple_root = np.count_nonzero(m.body_rootid == bid) == 1
            if mass <= 0:
                raise ValueError((job, b.name, mass))
            # A sum of overlapping boxes is not a closed-shell volume.
            measurable = (
                simple_root and volumes is not None and (dojo or len(volumes) == 1)
            )
            volume = float(volumes.sum()) if measurable else None
            o = env.targets[b.name] if dojo else {}
            settings = o.get("physics", {})
            if dojo:
                np.testing.assert_allclose(settings["mass"], mass, rtol=1e-8)
                if o["category"] not in ("cube", "block", "t"):
                    volume = None
            result.append(
                {
                    "suite": suite,
                    "task": index,
                    "episode": episode,
                    "body": b.name,
                    "asset": f"{o['category']}/{o['category_idx']:05d}" if dojo else "",
                    "mass_g": round(mass * 1000, 5),
                    "volume_cm3": round(volume * 1e6, 5) if volume else "",
                    "density_kg_m3": round(mass / volume, 3) if volume else "",
                    "layout_static_mu": settings.get("static_friction", ""),
                    "layout_dynamic_mu": settings.get("dynamic_friction", ""),
                    "support_contact_mu": "|".join(map(str, sorted(contacts[bid]))),
                    "ixx_principal": float(b.inertia[0]) if simple_root else "",
                    "iyy_principal": float(b.inertia[1]) if simple_root else "",
                    "izz_principal": float(b.inertia[2]) if simple_root else "",
                }
            )
    return result


def verify_assets(rows):
    dimensions = {}
    for row in rows:
        key = row["asset"]
        if not key or not row["volume_cm3"]:
            continue
        if key not in dimensions:
            meta = json.loads(
                fetch(
                    ROOT / "Object/RoboDojo/Rigid" / key / "metadata.json"
                ).read_text()
            )
            dimensions[key] = meta["geometry"]["aligned_bbox"]["extents"]
        size = dimensions[key]
        if key.startswith("t/"):
            np.testing.assert_allclose(size, [0.08, 0.06, 0.015])
            volume = (0.02 * 0.06 + 0.06 * 0.02) * 0.015
        else:
            volume = np.prod(size)
        np.testing.assert_allclose(row["volume_cm3"], volume * 1e6, rtol=1e-5)
    return len(dimensions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("artifacts/inventory.csv"))
    args = p.parse_args()
    jobs = [(s, i, 0) for s, tasks in suites().items() for i in range(len(tasks))]
    for task in TASKS:
        for i in range(layout_count(task)):
            if not layout(task, i).exists():
                raise FileNotFoundError("Run ./run emb.assets --count 55")
            jobs.append(("robodojo", task, i))
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        records = [r for group in pool.map(rows, jobs) for r in group]
    count = verify_assets(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(
        len(jobs),
        "scenes,",
        len(records),
        "bodies,",
        count,
        "RoboDojo asset dimensions checked",
    )


if __name__ == "__main__":
    main()
