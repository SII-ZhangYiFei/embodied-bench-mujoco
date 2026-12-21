"""Isolate upstream LIBERO's global Python/NumPy RNGs in process workers.

This restores caller state, including on exceptions. A policy using global
RNGs concurrently in another thread must run in a different process.
"""

import random
from functools import wraps

import numpy as np


def snapshot():
    return random.getstate(), np.random.get_state()


def restore(state):
    random.setstate(state[0])
    np.random.set_state(state[1])


def isolate_constructor(init):
    @wraps(init)
    def build(env, *args, **kwargs):
        if not kwargs.get("benchmark", False):
            return init(env, *args, **kwargs)
        caller = snapshot()
        try:
            # Bound import-time randomness too. Libero reseeds before building
            # the upstream simulator using the explicit environment seed.
            random.seed(0)
            np.random.seed(0)
            init(env, *args, **kwargs)
            env._reset_rng = env._env_rng = snapshot()
        finally:
            restore(caller)

    return build


def isolated(method):
    @wraps(method)
    def call(env, *args, **kwargs):
        if not getattr(env, "benchmark", False):
            return method(env, *args, **kwargs)
        caller = snapshot()
        try:
            restore(env._env_rng)
            result = method(env, *args, **kwargs)
            env._env_rng = snapshot()
            return result
        finally:
            restore(caller)

    return call
