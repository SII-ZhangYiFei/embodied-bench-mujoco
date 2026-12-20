"""Lazy task registry for optional upstream MuJoCo suites."""

from . import gym_tasks

SUITES = ("dmc", "mamujoco", "metaworld", "robosuite", "gym", *gym_tasks.FAMILIES)


def module(suite):
    if suite == "dmc":
        from . import dmc

        return dmc
    if suite == "mamujoco":
        from . import mamujoco

        return mamujoco
    if suite == "metaworld":
        from . import metaworld

        return metaworld
    if suite == "robosuite":
        from . import suite_tasks

        return suite_tasks
    if suite not in SUITES:
        raise KeyError(suite)
    return gym_tasks


def names(suite):
    adapter = module(suite)
    return adapter.names(suite) if adapter is gym_tasks else adapter.names()


def make(suite, task, *, hardware_control=False):
    if task not in names(suite):
        raise ValueError(f"Unknown {suite} task. See ./run emb list {suite}")
    if hardware_control:
        if suite == "mamujoco":
            raise ValueError("No matching physical robot for MaMuJoCo")
        return module(suite).make(task, hardware_control=True)
    return module(suite).make(task)


def camera(suite, env, name):
    if suite in ("dmc", "mamujoco") or isinstance(env, gym_tasks.Robotics):
        return env.camera(name)
    if suite != "metaworld" or name != "overview":
        return name
    import mujoco as mj

    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(env.model, cam)
    cam.lookat[:] = [0, 0.61, 0.19]
    cam.azimuth = 126
    cam.elevation = -27
    cam.distance = 1.38
    return cam
