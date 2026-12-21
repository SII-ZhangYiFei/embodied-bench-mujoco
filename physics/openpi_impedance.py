"""Apply the fixed contact variant to the same OpenPI commands, without re-inference."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from emb.scorecard import read
from physics.libero_impedance import ROOT, trial
from physics.vision_revision import panel


def jobs(actions):
    for model in ("pi0", "pi05"):
        panel(model, True)
        name = f"{model}-support"
        for r in read(ROOT / f"{name}.jsonl"):
            for variant in (False, True):
                yield r, actions / name, variant


def run(job):
    return dict(policy=job[0]["policy"], **trial(job))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for out in pool.map(run, jobs(args.actions)):
            print(json.dumps(out, allow_nan=False), flush=True)
