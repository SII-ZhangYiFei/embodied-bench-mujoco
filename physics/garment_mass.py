"""Derive the per-point input to Isaac Sim 5.1's cloth constructor."""

import copy
import math


def point_count(usd):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd.resolve()))
    (mesh,) = (UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
    return len(mesh.GetPointsAttr().Get())


def mass_config(cfg, points, *, earth=False):
    """Return a private configuration for the upstream GarmentObject, in SI units."""
    if type(points) is not int or points <= 0:
        raise ValueError("Expected a positive USD point count")
    out = copy.deepcopy(cfg)
    props = out["physics"]
    kg = float(props["mass"])
    if not math.isfinite(kg) or kg <= 0:
        raise ValueError("Invalid layout mass")
    props["garment_config"]["particle_mass"] = kg / points
    if earth:
        props["particle_material"]["gravity_scale"] = 1.0
    return out
