"""Open-loop playback from the original low-dimensional state and controller inputs."""

import argparse
import ctypes
import gc
import hashlib
import json
import multiprocessing as mp
import random
import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from emb import CACHE
from emb.control import configure_panda, limit_osc
from emb.diagnostics import deepest
from emb.libero import Libero, suites
from emb.materials import apply
from emb.variants import catalogue

from .libero_demo_fetch import destination, manifest


def remap(xml):
    root = ET.fromstring(xml)
    for node in root.iter():
        if node.tag in ("include", "plugin", "extension"):
            raise ValueError("untrusted XML expansion")
        filename = node.get("file")
        if filename is None:
            continue
        if node.tag not in ("mesh", "texture"):
            raise ValueError(node.tag)
        if "/chiliocosm/assets/" in filename:
            base = CACHE / "runtime/libero/libero/assets"
            rel = filename.split("/chiliocosm/assets/")[-1]
        elif "/robosuite/models/assets/" in filename:
            base = CACHE / "runtime/robosuite/models/assets"
            rel = filename.rsplit("/robosuite/models/assets/", 1)[-1]
        else:
            raise ValueError("unexpected source asset")
        path = (base / rel).resolve(strict=True)
        if not path.is_relative_to(base.resolve()):
            raise ValueError("asset path escapes runtime")
        node.set("file", str(path))
    return root


def restore(e, xml, x, episode):
    root = remap(xml)
    e.origin = "recorded_xml"
    if e.family == "libero":
        if any(
            m.name.startswith("new_salad_dressing_1_")
            for m in [e.model.joint(i) for i in range(e.model.njnt)]
        ):
            # The release BDDL uses the renamed object. Preserve every mesh
            # path, dimension and inertia from the demonstration XML.
            for node in root.iter():
                for key, value in list(node.attrib.items()):
                    if key != "file" and value.startswith("salad_dressing_1_"):
                        node.set(key, "new_" + value)
        e.env.reset_from_xml_string(ET.tostring(root, encoding="unicode"))
        e.model = e.env.sim.model._model
        e.data = e.env.sim.data._data
        if e.appearance == "hardware":
            from emb import panda_appearance

            panda_appearance.apply(e.model)
        if e.physics == "reference":
            e.changes = apply(e.model, e.data)
        if e.hardware_control:
            from emb.panda_control import install

            install(e.model, e.data, e.env.robots[0])
        if e.control == "reference":
            configure_panda(e.model)
            limit_osc(e.env.robots[0].controller, e.model.opt.timestep)
    else:
        category = e.task.category
        # Changed object inventories, target layout and remapped tasks cannot
        # be re-created by writing the original task's qpos into that model.
        if category in {"Objects Layout", "object", "task", "swap", "env"}:
            e.reset(0)
            e.origin = "generated_target_0" if e.states is None else "released_target_0"
            return deepest(e).get("depth_mm", 0.0)
        e.reset()
        e.origin = "source_state_on_variant"
        for b in root.findall("worldbody/body"):
            n = b.get("name", "")
            if not n.endswith("_main") or b.find("joint") is not None:
                continue
            body = e.model.body(n)
            body.pos[:] = np.fromstring(b.get("pos", "0 0 0"), sep=" ")
            body.quat[:] = np.fromstring(b.get("quat", "1 0 0 0"), sep=" ")
            body.quat[:] /= np.linalg.norm(body.quat)
            if n in getattr(e, "fixed", {}):
                e.fixed[n] = (body.pos.copy(), body.quat.copy())
        if category == "Robot Initial States":
            e.origin = "variant_arm_source_objects"
            x = x.copy()
            x[1:8] = e.data.qpos[:7]
            x[1 + e.model.nq : 8 + e.model.nq] = e.data.qvel[:7]
    m, d = e.model, e.data
    joint_names = [j.get("name") for j in root.find("worldbody").iter("joint")]
    names = [m.joint(i).name for i in range(m.njnt)]
    if "object_placement" in e.cfg:
        from emb.pro import address

        addr, _ = address(m, e.cfg["object_placement"]["targets"][0] + "_main")
        names.pop(list(m.jnt_qposadr).index(addr))
    if joint_names != names:
        raise ValueError("joint order differs")
    if e.cfg:
        from emb.pro import initialize

        x = initialize(e, x.copy())
        e.origin = "source_state_plus_perturbation"
    if len(x) != 1 + m.nq + m.nv:
        raise ValueError("state length differs")
    e.steps = 0
    e.episode = episode
    mj.mj_resetData(m, d)
    e.env.set_init_state(x.copy())
    np.testing.assert_allclose(e.env.get_sim_state(), x, rtol=0, atol=1e-10)
    return deepest(e).get("depth_mm", 0.0)


def pose_hash(e):
    restored = hashlib.sha256()
    for field in (e.data.qpos, e.data.qvel, e.model.body_pos, e.model.body_quat):
        restored.update(field.tobytes())
    return restored.hexdigest()


def replay(e, trace, episode):
    a, x = trace["actions"], trace["states"]
    initial = restore(e, trace["model"].item(), x[0], episode)
    _m, d = e.model, e.data
    restored = pose_hash(e)
    initial_success = bool(e.env.check_success())
    first = None
    final = False
    peak = initial
    err = []
    joint_max = 0.0
    early = None
    warning = None
    for step, action in enumerate(a, 1):
        _, _, final, truncated, _ = e.step(action)
        if final and first is None:
            first = step
        if truncated and step < len(a) and early is None:
            early = step
        peak = max(peak, deepest(e).get("depth_mm", 0))
        if not np.isfinite(d.qacc).all() or d.warning.number.any():
            warning = step
            break
        if step < len(a):
            err.append(float(np.max(np.abs(d.qpos[:7] - x[step, 1:8]))))
            joint_max = max(joint_max, err[-1])
    return {
        "n": len(a),
        "origin": e.origin,
        "restored_sha256": restored,
        "steps": step,
        "initial_success": initial_success,
        "first_success": first,
        "ever_success": first is not None,
        "final_success": bool(final) if step == len(a) and warning is None else None,
        "early_timeout": early,
        "solver_warning": warning,
        "initial_mm": round(initial, 5),
        "peak_control_mm": round(peak, 5),
        "arm_error_first_rad": round(err[0], 7) if err else None,
        "arm_error_max_rad": round(joint_max, 7),
    }


def release_models():
    """Drop sim/controller cycles and return large native allocations on glibc."""
    gc.collect()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim is not None:
        trim(0)


def run(job):
    try:
        return run_pair(job)
    finally:
        release_models()


def run_pair(job):
    path, suite, index, eps = job
    out = []
    for profile in ("baseline", "reference"):
        try:
            with Libero(suite, index, physics=profile) as e:
                for ep in eps:
                    r = {
                        "suite": suite,
                        "index": index,
                        "episode": ep,
                        "profile": profile,
                        "source": path.name,
                    }
                    try:
                        with np.load(path / f"{ep}.npz", allow_pickle=False) as f:
                            trace = dict(f)
                        r.update(
                            n=len(trace["actions"]),
                            action_sha256=hashlib.sha256(
                                trace["actions"].tobytes()
                            ).hexdigest(),
                            state_sha256=hashlib.sha256(
                                trace["states"][0].tobytes()
                            ).hexdigest(),
                            model_sha256=hashlib.sha256(
                                trace["model"].item().encode()
                            ).hexdigest(),
                            source_done=int(trace["terminal_done"]),
                            source_reward=float(trace["terminal_reward"]),
                        )
                        r.update(replay(e, trace, ep))
                    except Exception as ex:  # noqa: BLE001 - report independent episode failures
                        r["error"] = str(ex)[:300]
                    out.append(r)
        except Exception as ex:  # noqa: BLE001 - report independent episode failures
            for ep in eps:
                out.append(
                    {
                        "suite": suite,
                        "index": index,
                        "episode": ep,
                        "profile": profile,
                        "source": path.name,
                        "error": str(ex)[:300],
                    }
                )
    return out


def task_map(family, all_variants=False):
    result = defaultdict(list)
    if family == "libero":
        for s, group in suites().items():
            for i, n in enumerate(group):
                result[f"{s}/{n}_demo.hdf5"].append((s, i))
        return result
    seen = set()
    for s, group in catalogue(family).items():
        for i, t in enumerate(group):
            name = t.name
            if family == "plus":
                name = t.init.name.removesuffix(".pruned_init")
                name = re.split(r"_(?:add_|moved_level|level)", name)[0]
            path = f"libero_{s.split('_')[1]}/{name}_demo.hdf5"
            key = path, s, t.category
            if all_variants or key not in seen:
                result[path].append((s, i))
                seen.add(key)
    return result


def main():
    from .libero_demo_fetch import FULL

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("family", choices=["libero", "pro", "plus"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=1)
    p.add_argument("--full-sample", action="store_true")
    p.add_argument(
        "--all-variants",
        action="store_true",
        help="include every Plus index, not only the first per source/category",
    )
    p.add_argument("--tasks", nargs="+", help="suite:index entries")
    p.add_argument("--resume", nargs="*", type=Path, default=[])
    a = p.parse_args()
    if not 0 <= a.start < a.stop <= 50:
        p.error("expected 0 <= start < stop <= 50")
    if a.full_sample and a.family != "libero":
        p.error("--full-sample is only for original LIBERO")
    if a.all_variants and a.family != "plus":
        p.error("--all-variants is only for Plus")
    done = defaultdict(set)
    for log in a.resume:
        with log.open() as f:
            for line in f:
                if not line.endswith("\n"):
                    continue
                r = json.loads(line)
                if "error" not in r:
                    done[r["suite"], r["index"], r["episode"]].add(r["profile"])
    jobs = []
    tasks = task_map(a.family, a.all_variants)
    rows = manifest(a.cache)
    missing = tasks.keys() - {r["path"] for r in rows}
    if missing:
        raise ValueError(f"unmapped HDF5 paths: {sorted(missing)}")
    selected = set()
    unavailable = []
    for row in rows:
        for suite, index in tasks.get(row["path"], []):
            if a.tasks and f"{suite}:{index}" not in a.tasks:
                continue
            if a.full_sample and index not in FULL[suite]:
                continue
            selected.add(f"{suite}:{index}")
            path = destination(a.cache, row, 0).parent
            for ep in range(a.start, a.stop):
                if (
                    not (path / f"{ep}.npz").exists()
                    and len(done[suite, index, ep]) != 2
                ):
                    unavailable.append((suite, index, ep))
            available = [
                ep
                for ep in range(a.start, a.stop)
                if (path / f"{ep}.npz").exists() and len(done[suite, index, ep]) != 2
            ]
            for i in range(0, len(available), 3):
                jobs.append((path, suite, index, available[i : i + 3]))
    if a.tasks and set(a.tasks) - selected:
        p.error(f"unknown or excluded tasks: {sorted(set(a.tasks) - selected)}")
    if unavailable:
        raise FileNotFoundError(
            f"{len(unavailable)} missing episodes, first: {unavailable[0]}, run physics.libero_demo_fetch"
        )
    if not jobs:
        return
    # Interleave suite tails and long tasks across workers.
    random.Random(0).shuffle(jobs)
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=24) as pool:
        for rows in pool.imap_unordered(run, jobs):
            for r in rows:
                print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
