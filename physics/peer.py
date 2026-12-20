"""Run original support recordings through contact with X5 arms at rest."""

import concurrent.futures
import itertools
import json

import numpy as np

from emb.dojo import RoboDojo
from emb.peer import CELLS, start


def audit(args):
    task, idx, physics = args
    tic = task == "play_tic_tac_toe"
    with RoboDojo(task, physics=physics) as e:
        e.reset(0 if tic else idx)
        if tic:
            i, j = divmod(idx, 9)
            start(e, f"{i}_{j}")
            e.turns = i + 1
            e.pending = (f"opponent_piece{i}", j)
        steps = (len(e.commands) + 9) // 10 + 10
        for _ in range(steps):
            e.step(e.neutral)
        ok = not e.support_failed and not e.data.warning.number.any()
        row = {"task": task, "case": idx, "physics": physics, "steps": steps, "ok": ok}
        if tic:
            pos = e.pose(f"opponent_piece{i}")[:2] - e.pose("checkerboard")[:2]
            row["error_mm"] = round(1000 * np.linalg.norm(pos - CELLS[j]), 3)
        return row


if __name__ == "__main__":
    jobs = [
        (t, i, p)
        for t, n in [
            ("make_kong", 55),
            ("play_tic_tac_toe", 36),
            ("imitate_sorting_sequence", 55),
        ]
        for i, p in itertools.product(range(n), ("baseline", "reference"))
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
        for x in pool.map(audit, jobs):
            print(json.dumps(x), flush=True)
