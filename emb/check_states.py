"""Verify restoration of every LIBERO state, independently of camera tests."""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from .libero import Libero, suites


def verify(job):
    suite, index = job
    with Libero(suite, index) as env:
        for i, state in enumerate(env.states):
            env.reset(i)
            actual = env.env.get_sim_state()
            np.testing.assert_allclose(
                actual, state, rtol=0, atol=1e-10, err_msg=f"{job} {i}"
            )
        return {"suite": suite, "task": index, "restored": len(env.states)}


if __name__ == "__main__":
    jobs = [(suite, i) for suite, tasks in suites().items() for i in range(len(tasks))]
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        for row in pool.map(verify, jobs):
            print(json.dumps(row), flush=True)
