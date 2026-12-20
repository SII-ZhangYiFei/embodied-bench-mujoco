"""Hard stops for workpieces in the opt-in Sawyer contact model."""

import numpy as np


def workpiece_limits(task, model):
    if (
        not task.startswith(
            (
                "plate-slide",
                "handle-",
                "drawer-open-",
                "coffee-button-",
                "button-press-",
                "door-unlock-",
            )
        )
        or task == "button-press-v3"
    ):
        return {}
    # First nine joints belong to Sawyer. Never stiffen the robot itself here.
    ids = np.flatnonzero(model.jnt_limited & (np.arange(model.njnt) >= 9))
    if not ids.size:
        raise ValueError(f"Missing workpiece limits in {task}")
    model.jnt_solref[ids] = [0.005, 1.0]
    model.jnt_solimp[ids, :3] = [0.995, 0.995, 0.001]
    if task == "plate-slide-side-v3":
        # The generator samples x in [-.30,-.25], y in [.54,.66].
        # Coordinates are relative to (0,.6). Do not adapt to an individual target.
        model.joint("goal_slidex").range[0] = -0.32
        model.joint("goal_slidey").range[0] = -0.08
    if task.startswith("button-press-"):
        # Face to hole is 93 mm with 20-24 mm tolerance vs a 60 mm travel stop.
        model.joint("btnbox_joint").range[0] = -0.08
    return {
        "stop_ids": ids.tolist(),
        "stop_ranges": model.jnt_range[ids].tolist(),
        "stop_time_s": 0.005,
        "stop_impedance": 0.995,
    }
