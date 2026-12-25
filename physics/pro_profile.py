"""Experimental Pro profile. Never replace the LP50 controls in place."""

from contextlib import contextmanager

VERSION = "pro-v4"


def start(env, episode):
    from physics.pro_reset import reset

    if env.family != "pro" or not env.reset_v3 or not env.hardware_control:
        raise ValueError("Use a fresh Pro benchmark with reset_v3 and hardware_control")
    return reset(env, episode)


@contextmanager
def guards(env):
    """Install after the reference shell and wrist. Use one fresh env per reset."""
    from physics.pro_arm import install as arm_guard
    from physics.pro_force import install as force_guard
    from physics.pro_motion import install as move_guard

    force = force_guard(env)
    arm = arm_guard(env)
    motion = move_guard(env) if "runtime_move" in env.cfg else None

    def diagnostics(done):
        return {
            "pro_force": force.summary(),
            "pro_arm": arm.copy(),
            "pro_motion": motion.report(bool(done)) if motion else None,
        }

    try:
        yield diagnostics
    finally:
        if motion:
            motion.close()
