"""Smoke-test integration accounting. Use a fresh process for each adapter."""

import argparse
import json

from emb import native_tasks
from emb.contact_audit import ContactAudit


def cases(suite):
    if suite in ("mamujoco", "dmc", "robosuite"):
        for name in native_tasks.names(suite):
            if not name.startswith("manipulation-"):
                yield name, native_tasks.make(suite, name)
    elif suite in ("robocasa", "robocasa365"):
        if suite == "robocasa":
            from emb.casa import Casa
        else:
            from emb.casa365 import Casa365 as Casa
        yield "OpenDrawer", Casa("OpenDrawer", hardware_control=True)
    elif suite == "robodojo":
        from emb.dojo import RoboDojo

        yield "stack_blocks", RoboDojo("stack_blocks", hardware_control=True)
    elif suite == "bddl":
        from emb.bddl_scene import BDDLScene

        yield "picking_up_trash", BDDLScene("picking_up_trash", hardware_control=True)
    else:
        from emb.libero import Libero

        task = {"libero_goal": 6, "plus_goal": 151, "pro_goal_02": 6}[suite]
        yield task, Libero(suite, task, hardware_control=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("suite")
    s = p.parse_args().suite
    for task, e in cases(s):
        with e:
            e.reset(0)
            a = ContactAudit(e.model, e.data)
            with a.observe():
                for _ in range(3):
                    _, _, done, trunc, _ = e.step(e.neutral)
                    if done or trunc:
                        break
            print(
                json.dumps(
                    {
                        "suite": s,
                        "task": task,
                        "steps": e.steps,
                        "samples": a.samples,
                        "dt_s": a.dt,
                    }
                ),
                flush=True,
            )
