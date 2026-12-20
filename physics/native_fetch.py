"""Pair the existing Fetch feedback tasks with the new fixed drive limits."""

import json

import numpy as np

from emb.contact_audit import ContactAudit
from emb.native_tasks import make
from examples.fetch import TASKS, feedback


def run(task, seed, hardware):
    with make("fetch", task, hardware_control=hardware) as e:
        obs = e.reset(seed)
        first = None
        opening = 0.0
        max_lift = 0.0
        initial = obs["achieved_goal"][2]
        audit = ContactAudit(e.model, e.data)
        with audit.observe():
            for k in range(e.horizon):
                action = feedback(task, obs, k)
                obs, _, term, trunc, info = e.step(action)
                if first is None and info["success"]:
                    first = k + 1
                if task == "FetchPickAndPlace-v4":
                    opening = max(opening, float(sum(obs["observation"][9:11])))
                    max_lift = max(max_lift, float(obs["achieved_goal"][2] - initial))
                if term or trunc:
                    break
        return {
            "task": task,
            "seed": seed,
            "hardware": hardware,
            "steps": k + 1,
            "first_success": first,
            "final": info["success"],
            "distance_m": float(
                np.linalg.norm(obs["desired_goal"] - obs["achieved_goal"])
            ),
            "max_slide_sum_m": opening,
            "max_lift_m": max_lift,
            "samples": audit.samples,
            **{k: v["value"] for k, v in audit.peaks.items()},
        }


if __name__ == "__main__":
    for task in TASKS:
        for seed in range(20):
            for hardware in (False, True):
                print(
                    json.dumps(run(task, seed, hardware), allow_nan=False), flush=True
                )
