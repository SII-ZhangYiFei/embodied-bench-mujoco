"""Freeze paired LIBERO corrected starts independently of the policy."""

import json

from emb.libero import Libero
from emb.scorecard import frozen, roster
from physics.libero_demo import pose_hash


def starts():
    prior = frozen(False)
    for suite, index, episode in sorted(roster("test")):
        paired = []
        for support, hw in [(False, False), (True, False), (True, True)]:
            with Libero(
                suite, index, benchmark=True, support_v2=support, hardware_control=hw
            ) as env:
                env.reset(episode)
                if env.env.check_success() or env.data.warning.number.any():
                    raise ValueError("Invalid or passive initial state")
                paired.append(pose_hash(env))
        if paired[0] != prior[suite, index, episode] or paired[1] != paired[2]:
            raise ValueError("Changed v1 or unpaired v2 start")
        yield {
            "suite": suite,
            "task": index,
            "episode": episode,
            "original_sha256": paired[0],
            "initial_sha256": paired[1],
        }


if __name__ == "__main__":
    for row in starts():
        print(json.dumps(row), flush=True)
