"""Dynamics check for table friction using actual task geometry."""

import json

from physics.probes import bench

if __name__ == "__main__":
    print(
        json.dumps(
            [
                {"physics": p, **bench(t, dt, physics=p)}
                for t in ("stack_blocks", "swap_T")
                for p in ("baseline", "published", "reference")
                for dt in (0.001, 0.0005)
            ],
            indent=2,
        )
    )
