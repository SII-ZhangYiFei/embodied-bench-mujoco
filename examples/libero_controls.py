"""Neutral and fixed-seed random controls for the LIBERO RGB + proprioception panel."""

import argparse
import json
import sys

import numpy as np
from smolvla_worker import request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("neutral", "random"))
    args = parser.parse_args()
    while (o := request(sys.stdin.buffer)) is not None:
        if bool(o["reset"]):
            rng = np.random.default_rng(int(o["seed"]))
        if args.mode == "neutral":
            actions = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], (10, 1))
        else:
            actions = rng.uniform(-1, 1, (10, 7))
        print(json.dumps(actions.tolist()), flush=True)


if __name__ == "__main__":
    main()
