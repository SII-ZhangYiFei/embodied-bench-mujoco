"""Policy packets for evaluation. Never expose the simulator or the goal checker."""

import numpy as np

TRACKS = ("rgb", "rgbd", "rgb_proprio", "state")


def arm_state(obs):
    quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
    w = np.clip(quat[3], -1, 1)
    den = np.sqrt(max(0, 1 - w * w))
    axis = quat[:3] * (2 * np.arccos(w) / den) if den > 1e-7 else np.zeros(3)
    return np.concatenate(
        [obs["robot0_eef_pos"], axis, obs["robot0_gripper_qpos"]]
    ).astype(np.float32)


def packet(env, obs, track, *, reset, seed, size=256):
    if track not in TRACKS:
        raise ValueError(track)
    packet = {
        "instruction": np.asarray(getattr(env, "instruction", None) or str(env.task)),
        "reset": np.asarray(reset),
        "seed": np.asarray(seed),
    }
    if track == "state":
        for key, x in obs.items() if isinstance(obs, dict) else [("observation", obs)]:
            a = np.asarray(x)
            if a.dtype.kind in "fibu" and a.ndim <= 1:
                packet["state." + key] = a.copy()
        if len(packet) == 3:
            raise ValueError("No numeric state")
        return packet
    if track == "rgb_proprio":
        packet["proprio"] = arm_state(obs)
    for camera in env.cameras:
        packet[camera] = env.render(camera, size).copy()
        if track == "rgbd":
            # Render metric depth with the very same scene and camera. No simulation step.
            renderer = env.renderer
            renderer.enable_depth_rendering()
            try:
                packet[camera + ".depth_m"] = renderer.render().copy()
            finally:
                renderer.disable_depth_rendering()
    return packet
