"""Measure actual table contacts for three material profiles with the robot at rest."""

import json

import numpy as np

from emb.assets import TASKS
from emb.dojo import RoboDojo


def measure(task, profile):
    with RoboDojo(task, physics=profile) as e:
        e.reset()
        m, d = e.model, e.data
        table = m.geom("table").id
        measured = {n: set() for n in e.targets}
        for _ in range(10):
            e.step(e.neutral)
            for c in d.contact:
                if table not in c.geom or c.efc_address < 0:
                    continue
                idx = c.geom[0] if c.geom[0] != table else c.geom[1]
                n = m.body(m.geom_bodyid[idx]).name
                if n not in measured:
                    continue
                mu = float(c.friction[0])
                if profile == "published":
                    expected = (
                        0.8 + e.targets[n]["physics"].get("dynamic_friction", 0.5)
                    ) / 2
                    np.testing.assert_allclose(mu, expected)
                measured[n].add(round(mu, 6))
        return {
            n: {
                "mass_g": round(1000 * m.body(n).mass[0], 5),
                "contact_mu": sorted(measured[n]),
            }
            for n in e.targets
        }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                t: {p: measure(t, p) for p in ("baseline", "published", "reference")}
                for t in sorted(TASKS)
            },
            indent=2,
        )
    )
