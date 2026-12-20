"""Optional USD geometry cross-check. Run after inventory, with usd-core installed."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

from emb.assets import ROOT, fetch


def inspect(path):
    stage = Usd.Stage.Open(str(path))
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    collision = [
        obj
        for obj in stage.Traverse()
        if obj.IsA(UsdGeom.Mesh) and "collision" in str(obj.GetPath()).lower()
    ]
    if len(collision) != 1:
        raise ValueError((path, collision))
    mesh = UsdGeom.Mesh(collision[0])
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    transform = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    xyz = (points @ transform[:3, :3] + transform[3, :3]) * scale
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    if not np.all(counts == 3):
        raise ValueError("expected triangular faces")
    tri = faces.reshape(-1, 3)
    # Merge coincident vertices for the edge test only. Verify paired opposite half-edges.
    _, ids = np.unique(np.round(xyz, 8), axis=0, return_inverse=True)
    topo = ids[tri]
    edges = np.column_stack((topo.ravel(), np.roll(topo, -1, axis=1).ravel()))
    directed, counts = np.unique(edges, axis=0, return_counts=True)
    opposite = np.unique(edges[:, ::-1], axis=0)
    paired = bool(np.all(counts == 1) and np.array_equal(directed, opposite))
    a, b, c = xyz[tri].transpose(1, 0, 2)
    signed = float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)
    return {
        "asset": str(path.parent.relative_to(ROOT / "Object/RoboDojo/Rigid")),
        "meters_per_unit": scale,
        "extents_mm": " ".join(f"{v:.4f}" for v in np.ptp(xyz, axis=0) * 1000),
        "paired_edges": paired,
        "mesh_volume_cm3": round(abs(signed) * 1e6, 5) if paired else "",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("artifacts/meshes.csv"))
    args = parser.parse_args()
    meta = sorted((ROOT / "Object/RoboDojo/Rigid").glob("*/*/metadata.json"))
    if len(meta) != 32:
        raise ValueError("Run physics.inventory first to fetch 32 metadata files")
    with ThreadPoolExecutor(4) as pool:
        rows = [
            inspect(p)
            for p in pool.map(fetch, [p.with_name("object.usdz") for p in meta])
        ]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
