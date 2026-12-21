"""Separate, opt-in support and workpiece probes for pick-place and coffee-button."""

import mujoco as mj
import numpy as np

from .metaworld_cushion import configure_fixture

# Approximately the density of red oak at 12% moisture, an example material.
# The original model only names a wood visual, not a species or a density.
WOOD_KG_PER_M3 = 700.0
TABLE_CONTACT_S = 0.005
BUTTON_CONTACT_S = 0.010
FRICTION_IMPEDANCE_RATIO = 10.0


def cylinder(model, density):
    """Use a centered solid cylinder without altering friction or collision geometry."""
    geom = model.geom("objGeom")
    body = model.body("obj")
    if not (
        geom.bodyid[0] == body.id
        and geom.type[0] == mj.mjtGeom.mjGEOM_CYLINDER
        and body.geomnum[0] == 1
        and np.array_equal(body.ipos, geom.pos)
        and np.array_equal(body.iquat, geom.quat)
        and np.allclose(geom.size, [0.02, 0.02, 0])
    ):
        raise ValueError("Expected a single centered pick-place cylinder")
    r, h_half = geom.size[:2]
    h = 2 * h_half
    volume = np.pi * r * r * h
    if not np.isfinite(density) or density <= 0:
        raise ValueError("Expected a positive finite cylinder density")
    mass = float(density * volume)
    side = mass * (3 * r * r + h * h) / 12
    body.mass[0] = mass
    body.inertia[:] = [side, side, mass * r * r / 2]
    # Re-derive all mass-dependent constants, retaining the Sawyer runtime weld.
    weld = model.eq_data.copy()
    mj.mj_setConst(model, mj.MjData(model))
    model.eq_data[:] = weld
    return {"cylinder_kg": mass, "inertia_kg_m2": body.inertia.tolist()}


def table_response(model, seconds):
    """Adjust only the active table surface, preserving all gripper settings."""
    active = (model.geom_bodyid == model.body("tablelink").id) & (
        (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    )
    if active.sum() != 1 or not np.allclose(model.geom_solref[active, 0], 0.008):
        raise ValueError("Unexpected pick-place support")
    if not np.isfinite(seconds) or seconds < 2 * model.opt.timestep:
        raise ValueError("Time constant below two integration steps")
    model.geom_solref[active, 0] = seconds
    return {"table_geom": int(np.flatnonzero(active)[0]), "table_contact_s": seconds}


def configure(e, obs, profile):
    """Task-level configuration. Never branch on seed, action, success or contact."""
    if profile not in ("tabletop", "wood", "support"):
        raise ValueError(profile)
    obs = configure_fixture(e, obs)
    if e.task == "pick-place-v3" and profile != "support":
        settings = (
            table_response(e.model, TABLE_CONTACT_S)
            if profile == "tabletop"
            else cylinder(e.model, WOOD_KG_PER_M3)
        )
        e.changes[0].update(settings)
    if e.task == "pick-place-v3" and profile == "support":
        opt = e.model.opt
        if opt.cone != mj.mjtCone.mjCONE_ELLIPTIC or opt.impratio != 1.0:
            raise ValueError("Expected the original elliptic friction setting")
        opt.impratio = FRICTION_IMPEDANCE_RATIO
        e.changes[0]["impratio"] = FRICTION_IMPEDANCE_RATIO
    if e.task == "coffee-button-v3" and profile == "support":
        m = e.model
        active = (m.geom_bodyid == m.body("cmbutton").id) & (
            (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        )
        if not active.any() or not np.allclose(m.geom_solref[active, 0], 0.006):
            raise ValueError("Unexpected button contact surfaces")
        m.geom_solref[active, 0] = BUTTON_CONTACT_S
        e.changes[0].update(
            button_geoms=np.flatnonzero(active).tolist(),
            button_contact_s=BUTTON_CONTACT_S,
        )
    e.control = e.physics = profile
    return obs
