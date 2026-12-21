"""Evaluate a 25 Hz MuJoCo fold_clothes trace with pinned RoboDojo reward code."""

import __future__

import argparse
import ast
import copy
import hashlib
import json
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from emb import CACHE, cloth
from emb.adult import ADULT, RANDOMIZED, SIZED, layout_bytes, pose
from emb.assets import REV, layout
from emb.dojo import RoboDojo
from emb.dojo_assets import folder, rotation

UPSTREAM = "d419d611ff7c5541be986c43e63420fa70e792c8"
FILES = {
    "utils/transformer.py": "73de4f5e1e0ff60d4f2e1aaf6104368e8f919269facb68b4fa0344d35bc08cbe",
    "env/reward_manager/func_parser.py": "6bc6f99c067b1ecab668071937745e0ef7b76be0afcb1ba4ee50f25ca3ab510e",
    "env/reward_manager/reward_manager.py": "ab7376b905bef9f9a9b556b22f9081827a7480d8eb21ad4597a358912007f6ba",
    "task/RoboDojo/tasks/fold_clothes.py": "35a1875bd1f9ef71ed63b755923e10be207542c1725313dc4b0eb4b6b04ffb57",
}


def _qmult(a, b):
    result = np.empty(4)
    mj.mju_mulQuat(result, a, b)
    return result


@lru_cache
def upstream(root=CACHE / "dojo", task="fold_clothes"):
    """Only import hash-verified definitions, skipping the Isaac Lab import graph."""
    quats = SimpleNamespace(
        qinverse=lambda q: q * [1, -1, -1, -1] / np.dot(q, q),
        qmult=_qmult,
        qnorm=np.linalg.norm,
    )
    scope = {
        "np": np,
        "copy": copy,
        "deepcopy": copy.deepcopy,
        "contextmanager": contextmanager,
        "List": list,
        "Tuple": tuple,
        "t3d": SimpleNamespace(quaternions=quats),
        "torch": SimpleNamespace(Tensor=()),
    }  # ndarray path only
    names = {
        "cal_two_axis_angle",
        "cal_quat_dis",
        "safe_deepcopy_keep_callable",
        "Func_Parser",
        "RewardManager",
        "FoldClothesCommon",
    }
    for filename, digest in FILES.items():
        if task == "fold_clothes_random" and filename.endswith("/fold_clothes.py"):
            filename = "task/RoboDojo/tasks/fold_clothes_random.py"
            digest = "8dc8a1147df216ee265e331a6379450b6a244c7fc79dd152584ad214d177a4e1"
        path = root / filename
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"Expected RoboDojo {UPSTREAM} for {path}")
        tree = ast.parse(source, filename=str(path))
        tree.body = [
            n
            for n in tree.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names
        ]
        exec(  # noqa: S102 - only the four SHA-256-pinned modules above
            compile(
                tree, str(path), "exec", flags=__future__.annotations.compiler_flag
            ),
            scope,
        )
    return SimpleNamespace(**{key: scope[key] for key in names})


def project(triangles, p):
    """Barycentric weights at the closest point on a flat triangle mesh."""
    edges = triangles[:, 1:] - triangles[:, :1]
    uv = np.linalg.solve(edges.transpose(0, 2, 1), (p - triangles[:, 0])[..., None])[
        ..., 0
    ]
    weights = np.column_stack((1 - uv.sum(1), uv))
    i = weights.min(1).argmax()
    if weights[i].min() >= -1e-10:
        return i, weights[i]
    diff = np.roll(triangles, -1, axis=1) - triangles
    u = np.clip(((p - triangles) * diff).sum(2) / (diff**2).sum(2), 0, 1)
    dist = np.linalg.norm(triangles + u[..., None] * diff - p, axis=2)
    i, j = np.unravel_index(dist.argmin(), dist.shape)
    return i, np.roll([1 - u[i, j], u[i, j], 0], j)


def project_landmarks(path, tags, o, points, faces, axes, variant, episode=0):
    """Map each upstream vertex to the initial front panel before averaging."""
    mapping = {}
    first_ids = {}
    offset_mm = {}
    landmarks = {}
    # Asset 00007 has two widely separated left-shoulder vertex IDs.
    # Project each separately. Upstream averages them *after* deformation.
    sources = None
    from emb.adult import markers

    positions = markers() if variant in ADULT else cloth.markers(path)
    for name, xy in positions.items():
        if name.rsplit("_", 1)[-1] not in {"sleeve", "chest", "hem", "shoulder"}:
            continue
        ids = tuple(tags[name]["id"])
        first_ids[name] = ids[0]
        landmarks[name] = ids
        if len(ids) > 1 and sources is None:
            from pxr import Usd, UsdGeom

            stage = Usd.Stage.Open(str(path / "object.usdz"))
            (mesh,) = (
                UsdGeom.Mesh(o) for o in stage.Traverse() if o.GetTypeName() == "Mesh"
            )
            sources = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        front = (
            faces[: len(faces) // 2]
            if variant
            in (
                "sewn",
                "sewn_contact",
                "sewn_guard",
                "sewn_recovery",
                "sewn_strain",
                "sewn_panel",
                *SIZED,
            )
            else faces
        )
        offsets = []
        for idx in ids:
            position = xy if len(ids) == 1 else sources[idx, :2]
            p = (
                position @ axes.T + pose(episode)[0]
                if variant in ADULT
                else (position * o["scale"][:2]) @ axes.T + o["default_pos"][:2]
            )
            i, w = project(points[front, :2], p)
            mapping[idx] = (front[i], w)
            offsets.append(float(1000 * np.linalg.norm(w @ points[front[i], :2] - p)))
        offset_mm[name] = max(offsets)
    return mapping, first_ids, landmarks, offset_mm


class Adapter:
    """One environment, original functional IDs, zero world origin, reset X5 wrists."""

    num_envs = 1

    def __init__(self, e):
        self.e = e
        self.success = [True]
        self.scene_manager = SimpleNamespace(
            layout_manager=self, env_origins=[np.zeros(3)]
        )
        self.robot_manager = self
        # Robots/x5/robot_config.yml in asset revision REV
        self.robot_list = [
            SimpleNamespace(
                arm_name=side + "_arm",
                link=side + "_link6",
                type="target",
                gripper_scale=(-0.01, 0.044),
                start=i,
            )
            for side, i in (("left", 6), ("right", 14))
        ]
        desc = json.loads(layout_bytes(e.task, e.episode, e.cloth))
        o = desc["Garment"]["Top_Long"][0]

        angle = pose(e.episode)[1] if e.cloth in ADULT else 0.0
        self.ori = (
            np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])
            if e.cloth in ADULT
            else np.asarray(o["default_ori"])
        )
        path = folder("Garment", o)
        self.metadata = json.loads((path / "metadata.json").read_text())
        tags = self.metadata["passive"]["functional"]
        points, faces, _, axes = cloth.pattern(desc, e.cloth)
        np.testing.assert_allclose(
            e.data.flexvert_xpos[: len(points)], points, atol=1e-8
        )
        self.vertices = {}
        self.mapping, self.ids, self.landmarks, self.offset_mm = project_landmarks(
            path, tags, o, points, faces, axes, e.cloth, e.episode
        )
        self.api = upstream(task=e.task)
        rm = self.reward_manager = self.api.RewardManager(1)
        rm.initialize(self)
        rm.init_state()
        self.api.FoldClothesCommon.run_reward(self)
        self.api.FoldClothesCommon.get_score(self)
        self.gate, self.checks, *_ = rm.trigger_check_list[0][0]
        self.homes = [c[0][0] for c in rm.trigger_query_list[0]]

    def get_layout_records(self, env_idx, kind):
        return []  # Only the robot origins from init_state are used by fold_clothes.

    def get_instance_name(self, label, env_idx):
        assert label == "target"
        return label

    def get_scene_object(self, inst_name, env_idx):
        return self

    def get_instance_metadata(self, inst_name, env_idx):
        return self.metadata

    def get_robot_by_arm_name(self, arm_tag):
        return next(r for r in self.robot_list if r.arm_name == arm_tag)

    def get_real_endpose(self, robot):
        return {0: self.e.pose(robot.link)}

    def get_end_effector_real_val(self, robot, env_idx_list):
        return {0: self.e.data.qpos[robot.start : robot.start + 2]}

    def sample_mesh_vertices(self):
        return self.vertices, None, None, self.ori

    def update(self):
        for idx, (face, w) in self.mapping.items():
            self.vertices[idx] = w @ self.e.data.flexvert_xpos[face]

    def position(self, name):
        return np.mean([self.vertices[i] for i in self.landmarks[name]], axis=0)

    def snapshot(self, trace, index=-1):
        """Return upstream static predicates and world points, without changing trigger history."""
        with np.load(trace, allow_pickle=False) as data:
            self.e.data.qpos[:] = data["qpos"][index]
        mj.mj_kinematics(self.e.model, self.e.data)
        mj.mj_flex(self.e.model, self.e.data)
        self.update()
        return self.diagnostics(), {name: self.position(name) for name in self.ids}

    def diagnostics(self):
        rm = self.reward_manager
        cols = {}
        for check in self.checks:
            args = check[1]
            if "point_A" in args:
                axis = "x" if "x_upper" in args else "y"
                a, b = (self.position(args[k]) for k in ("point_A", "point_B"))
                value = (a - b) @ rotation(self.ori)[:, int(axis == "y")] / (1 + 1e-8)
                key = args["point_A"] + "_" + axis + "_m"
            else:

                def vec(line, args=args):
                    a, b = [self.position(n) for n in args[line]]
                    return (b - a)[:2]

                value = self.api.cal_two_axis_angle(vec("line_A"), vec("line_B"))
                key = "hem_shoulder_deg"
            cols[key] = {
                "value": float(value) if np.isfinite(value) else None,
                "passed": bool(rm.check_once(check, 0)),
            }
        return cols

    def advance(self, frame, *, last=False):
        """Exactly one reward transition per control frame, for live and offline use."""
        self.update()
        state = self.step()
        stop = "trace_end"
        if state["reward"] > 1 - 1e-3:
            stop = "success"
        elif state["veto"]:
            stop = "veto"
        elif frame >= 500:
            stop = "step_limit"
        if stop != "trace_end" or last:
            state = dict(state)
            state["reward"] = self.reward_manager.get_reward(final_check=True)[0]
            state["score"] = self.reward_manager.get_score()[0]
        return state, stop

    def step(self):
        rm = self.reward_manager
        rm.step()
        reward = rm.get_reward(final_check=False)[0]
        opened, home, left, right = [
            bool(rm.check_once(c, 0)) for c in (*self.gate, *self.homes)
        ]
        return {
            "reward": reward,
            "score": rm.get_score()[0],
            "stages": int(rm.score_completed_count[0]),
            "veto": not self.success[0],
            "open": opened,
            "home": home,
            "gate": opened and home,
            "left_home": left,
            "right_home": right,
        }


def trace_layout(tr):
    variant = str(tr["cloth"]) if "cloth" in tr else ""
    if not any(k in tr for k in ("task", "episode", "layout_sha256")):
        if variant in RANDOMIZED:
            raise ValueError("Missing adult layout identity")
        return "fold_clothes", 0
    if "task" not in tr or "episode" not in tr:
        raise ValueError("Incomplete fold layout")
    task, episode = str(tr["task"]), tr["episode"].item()
    if task not in ("fold_clothes", "fold_clothes_random") or type(episode) is not int:
        raise ValueError("Invalid fold layout")
    if variant in RANDOMIZED:
        if task != "fold_clothes" or episode < 0 or "layout_sha256" not in tr:
            raise ValueError("Invalid or missing adult layout identity")
        raw = layout_bytes(task, episode, variant)
    else:
        path = layout(task, episode)
        if "layout_sha256" not in tr:
            return task, episode
        raw = path.read_bytes()
    if str(tr["layout_sha256"]) != hashlib.sha256(raw).hexdigest():
        raise ValueError("Layout has changed since replay")
    return task, episode


def evaluate(trace, *, on_frame=None):
    with np.load(trace, allow_pickle=False) as data:
        variant = str(data["cloth"]) if "cloth" in data else "flex"
        task, episode = trace_layout(data)
        hardware_control = bool(data.get("hardware_control", False))
    with RoboDojo(
        task, physics="reference", cloth=variant, hardware_control=hardware_control
    ) as e:
        e.reset(episode)
        adapter = Adapter(e)
        m, d = e.model, e.data
        with np.load(trace, allow_pickle=False) as raw:
            times = raw["time"]
            if (
                times.ndim != 1
                or not len(times)
                or not np.allclose(
                    times, (1 + np.arange(len(times))) / 25, atol=1e-5, rtol=0
                )
            ):
                raise ValueError(
                    "Expected 25 Hz samples starting at 0.04 s after reset"
                )
            series = {}
            for key in ("qpos", "qvel", "ctrl"):
                array = raw[key]
                if (
                    array.shape != (len(times), len(getattr(d, key)))
                    or not np.isfinite(array).all()
                ):
                    raise ValueError(f"Invalid shape or nonfinite values in {key}")
                series[key] = array
        events = []
        prev = {}
        stop = "trace_end"
        for i, t in enumerate(times[:500]):
            for key, array in series.items():
                getattr(d, key)[:] = array[i]
            d.time = float(t)
            mj.mj_kinematics(m, d)
            mj.mj_flex(m, d)
            state, stop = adapter.advance(i + 1, last=i + 1 == len(times))
            if on_frame is not None:
                on_frame(i + 1, state.copy(), stop)
            rising = [
                k
                for k in ("open", "gate", "left_home", "right_home")
                if state[k] and not prev.get(k)
            ]
            if rising or stop != "trace_end" or i + 1 == len(times):
                events.append(
                    dict(
                        step=i + 1,
                        time=float(t),
                        rising=rising,
                        **state,
                        geometry=adapter.diagnostics(),
                    )
                )
            if stop != "trace_end":
                break
            prev = state
        reward = state["reward"]
        return {
            "task": e.task,
            "episode": episode,
            "physics": e.physics,
            "cloth": variant,
            "upstream": UPSTREAM,
            "asset_revision": REV,
            "mapping": "adult S xy barycentric on MuJoCo flex (off-benchmark)"
            if variant in ADULT
            else "USD xy barycentric on MuJoCo flex",
            "mapping_offset_mm": adapter.offset_mm,
            "evaluated_steps": i + 1,
            "ignored_tail_steps": len(times) - i - 1,
            "stop": stop,
            "success": reward > 1 - 1e-3,
            "reward": reward,
            "score": state["score"],
            "local_folded": bool(cloth.folded(e)),
            "events": events,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate(args.trace)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(payload + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "events"}))
    else:
        print(payload)


if __name__ == "__main__":
    main()
