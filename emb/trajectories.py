"""Read the pinned recording fields as data. Never execute pickle instructions."""

import pickletools
from functools import lru_cache

import numpy as np

from .assets import ROOT


def path(task, key):
    return (
        ROOT
        / "Traj/RoboDojo"
        / task
        / ("0" if task == "imitate_sorting_sequence" else "")
        / f"{key}.pkl"
    )


@lru_cache(maxsize=8)
def read(task, key):
    file = path(task, key)
    if file.stat().st_size > 16_000_000:
        raise ValueError("oversize trajectory")
    rows = []
    order = []
    state = None
    for op, arg, _ in pickletools.genops(file.read_bytes()):
        if op.name == "SHORT_BINUNICODE":
            if arg == "support_arm0_joint_state":
                state = []
            elif arg == "support_ee0_joint_state":
                state = "fingers"
            elif arg == "target_label":
                state = "labels"
            elif state == "labels":
                if arg == "aim_label":
                    break
                order.append(arg)
        elif op.name == "BYTEARRAY8" and isinstance(state, list):
            if len(arg) not in (28, 56):
                raise ValueError("expected seven floating point joints")
            rows.append(
                np.frombuffer(arg, dtype="<f4" if len(arg) == 28 else "<f8").tolist()
            )
            state = None
        elif op.name == "BINFLOAT" and state == "fingers":
            rows[-1].append(arg)
            if len(rows[-1]) == 9:
                state = None
    q = np.asarray(rows)
    if q.ndim != 2 or q.shape[1] != 9 or not np.isfinite(q).all() or abs(q).max() > 7:
        raise ValueError("invalid recording")
    if task == "imitate_sorting_sequence" and sorted(order) != [
        f"t{i}" for i in range(5)
    ]:
        raise ValueError(order)
    return q, order
