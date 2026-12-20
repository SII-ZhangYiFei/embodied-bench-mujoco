"""Inspect sewn panel topology and sample strict nonincident edge/face crossings."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.adult import SIZED
from emb.dojo import RoboDojo
from physics.fold_judge import trace_layout


def topology(points, faces):
    """Require one oriented surface, joined at the seams, with four open rims."""
    directed = Counter(
        (int(a), int(b)) for face in faces for a, b in zip(face, np.roll(face, -1))
    )
    if max(directed.values()) != 1:
        raise ValueError("Overlapping or inconsistently wound edges")
    edges = {tuple(sorted(edge)) for edge in directed}
    boundary = defaultdict(set)
    adj = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
        if (a, b) not in directed or (b, a) not in directed:
            boundary[a].add(b)
            boundary[b].add(a)

    def components(graph):
        remaining = set(graph)
        counts = []
        while remaining:
            old = len(remaining)
            stack = [remaining.pop()]
            while stack:
                for neighbor in graph[stack.pop()]:
                    if neighbor in remaining:
                        stack.append(neighbor)
                        remaining.remove(neighbor)
            counts.append(old - len(remaining))
        return sorted(counts)

    if components(adj) != [len(points)] or any(len(n) != 2 for n in boundary.values()):
        raise ValueError("Disconnected vertices or broken rim")
    rims = components(boundary)
    chi = len(points) - len(edges) + len(faces)
    if len(rims) != 4 or chi != -2:
        raise ValueError("Expected a genus-zero shirt with four openings")
    upper, lower = np.split(faces, 2)
    sewn = np.intersect1d(upper, lower)
    normals = np.cross(
        points[faces[:, 1]] - points[faces[:, 0]],
        points[faces[:, 2]] - points[faces[:, 0]],
    )
    a, b = np.split(normals[:, 2], 2)
    if np.any(a <= 0) or np.any(b >= 0):
        raise ValueError("Unexpected panel orientation")
    return {
        "vertices": len(points),
        "triangles": len(faces),
        "edges": len(edges),
        "euler_characteristic": chi,
        "open_rim_edge_counts": rims,
        "shared_seam_vertices": len(sewn),
        "area_m2": float(np.linalg.norm(normals, axis=1).sum() / 2),
    }


def edges_of(faces):
    return np.unique(
        np.sort(np.vstack([faces[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1),
        axis=0,
    )


def crossings(points, edges, faces, *, hits=None):
    """Strict segment-triangle crossings only. Coplanar overlaps and touches excluded."""
    from scipy.spatial import cKDTree

    e = points[edges]
    f = points[faces]
    c = e.mean(axis=1)
    center = f.mean(axis=1)
    r = (
        np.linalg.norm(e[:, 0] - c, axis=1).max()
        + np.linalg.norm(f - center[:, None], axis=2).max()
    )
    pairs = cKDTree(c).sparse_distance_matrix(
        cKDTree(center), r, output_type="coo_matrix"
    )
    i, j = pairs.row, pairs.col
    inside = (
        (e.min(axis=1)[i] < f.max(axis=1)[j]) & (e.max(axis=1)[i] > f.min(axis=1)[j])
    ).all(axis=1)
    i, j = i[inside], j[inside]
    separated = ~(edges[i, :, None] == faces[j, None, :]).any(axis=(1, 2))
    start, end = e[i[separated]].transpose(1, 0, 2)
    a, b, c = f[j[separated]].transpose(1, 0, 2)
    direction = end - start
    h = np.cross(direction, c - a)
    q = np.cross(start - a, b - a)

    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    det = dot(b - a, h)
    good = np.abs(det) > 1e-15
    u, v, t = (
        x[good] / det[good]
        for x in (dot(start - a, h), dot(direction, q), dot(c - a, q))
    )
    eps = 1e-7
    mask = (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)
    if hits is not None and mask.any():
        hits.extend(
            {"edge": edges[a].tolist(), "triangle": faces[b].tolist()}
            for a, b in zip(
                i[separated][good][mask], j[separated][good][mask], strict=True
            )
        )
    return int(mask.sum())


def audit(source):
    with np.load(source, allow_pickle=False) as tr:
        task, episode = trace_layout(tr)
        mode = str(tr["cloth"])
        if mode not in (
            "sewn",
            "sewn_contact",
            "sewn_guard",
            "sewn_recovery",
            "sewn_strain",
            "sewn_panel",
            *SIZED,
        ):
            raise ValueError("Expected a sewn trace")
        qpos = tr["qpos"]
    with RoboDojo(task, physics="reference", cloth=mode) as env:
        env.reset(episode)
        m, d = env.model, env.data
        p = d.flexvert_xpos[: m.flex_vertnum[0]]
        faces = m.flex_elem[: 3 * m.flex_elemnum[0]].reshape(-1, 3)
        edges = edges_of(faces)
        result = topology(p, faces)
        result["mass_g"] = float(
            m.body_mass[m.flex_vertbodyid[: m.flex_vertnum[0]]].sum() * 1000
        )

        def lengths():
            return np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1)

        rest = lengths()
        count = []
        strain = []
        details = []
        for step, q in enumerate(qpos, 1):
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            mj.mj_flex(m, d)
            hits = []
            count.append(crossings(p, edges, faces, hits=hits))
            if hits:
                details.append({"step": step, "pairs": hits})
            strain.append(lengths() / rest - 1)
        return {
            **result,
            "samples_25hz": len(count),
            "strict_crossings_per_frame": count,
            "crossing_pairs": details,
            "frames_with_crossings": int(np.count_nonzero(count)),
            "p99_absolute_edge_strain": float(np.percentile(np.abs(strain), 99)),
            "max_absolute_edge_strain": float(np.max(np.abs(strain))),
            "max_relative_extension": float(np.max(strain)),
            "max_relative_shortening": float(-np.min(strain)),
        }


class Window:
    """Sample at each integration-step start and once more at the window end."""

    def __init__(self, env):
        m, d = env.model, env.data
        self.points = d.flexvert_xpos[: m.flex_vertnum[0]]
        self.faces = m.flex_elem[: 3 * m.flex_elemnum[0]].reshape(-1, 3)
        self.edges = edges_of(self.faces)
        self.dt = float(m.opt.timestep)
        self.start = float(d.time)
        self.counts = []
        self.first = None
        self.last = None

    def sample(self):
        hits = []
        count = crossings(self.points, self.edges, self.faces, hits=hits)
        if count:
            self.last = [len(self.counts), hits]
            if self.first is None:
                self.first = self.last
        self.counts.append(count)

    def finish(self, end):
        n = round((end - self.start) / self.dt)
        if n != len(self.counts):
            raise ValueError("Missing substeps in mesh audit")
        self.sample()
        indices = np.flatnonzero(self.counts)
        ranges = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
        return {
            "first_s": round(self.start, 9),
            "last_s": round(end, 9),
            "samples": len(self.counts),
            "hz": round(1 / self.dt),
            "nonempty": len(indices),
            "pair_count": sum(self.counts),
            "first": [self.first] if self.first is not None else [],
            "last": [self.last] if self.last is not None else [],
            "intervals": [[int(r[0]), int(r[-1])] for r in ranges if len(r)],
        }


def replay_window(source, start, stop):
    """Reintegrate commands on the traced layout; never interpolate projected vertices."""
    with np.load(source, allow_pickle=False) as tr:
        task, episode = trace_layout(tr)
        mode = str(tr["cloth"])
        commands = tr["actions"]
        expected = tr["qpos"]
    if mode not in (
        "sewn",
        "sewn_contact",
        "sewn_guard",
        "sewn_recovery",
        "sewn_strain",
        "sewn_panel",
        *SIZED,
    ) or not (0 <= start < stop <= len(commands) == len(expected)):
        raise ValueError("Invalid sewn trace or integration window")
    with RoboDojo(task, physics="reference", cloth=mode) as env:
        env.reset(episode)
        for i in range(stop):
            if i == start:
                window = Window(env)
                env.observer = window.sample
            env.step(commands[i])
            if env.data.warning.number.any():
                raise RuntimeError(f"Simulation warning at step {i + 1}")
            np.testing.assert_array_equal(
                env.data.qpos, expected[i], err_msg=f"Changed replay at step {i + 1}"
            )
        return window.finish(env.data.time)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--integration-window",
        type=int,
        nargs=2,
        metavar=("START", "STOP"),
        help="Replay from reset and inspect every integration state between two completed command counts, including both endpoints",
    )
    args = parser.parse_args()
    result = (
        audit(args.trace)
        if args.integration_window is None
        else replay_window(args.trace, *args.integration_window)
    )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
