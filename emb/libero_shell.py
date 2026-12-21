"""Experimental collision response for the Panda exterior and anchored fixtures."""

import mujoco as mj
import numpy as np


def configure(model):
    if not np.isclose(model.opt.timestep, 0.002):
        raise ValueError("Expected the LIBERO 2 ms integration step")
    active = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    arm = model.body_rootid[model.geom_bodyid] == model.body("robot0_base").id
    shell = (
        active
        & arm
        & (model.geom_type == mj.mjtGeom.mjGEOM_MESH)
        & (model.geom_solref[:, 0] > 0.004)
    )
    fixed = (
        active
        & ~arm
        & (model.body_weldid[model.geom_bodyid] == 0)
        & (model.geom_type != mj.mjtGeom.mjGEOM_PLANE)
    )
    if np.any(model.geom_solref[fixed, 0] <= 0):
        raise ValueError("This experiment assumes positive time constants")
    model.geom_solref[shell, 0] = 0.004
    model.geom_solimp[shell, :] = [0.05, 0.99, 0.0037, 0.5, 2.0]
    model.geom_solref[fixed, 0] = 0.006
    model.geom_solimp[fixed, :] = [0.06, 0.99, 0.0016, 0.5, 2.0]
    return {"meshes": int(shell.sum()), "fixtures": int(fixed.sum())}
