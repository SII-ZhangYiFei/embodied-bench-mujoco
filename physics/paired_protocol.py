"""Paired v1 outcomes, retaining task clusters in the bootstrap."""

import json

import numpy as np

from emb import mw_panel, scorecard


def contrast(base, changed):
    """Keys include the task, episode and pre-treatment initial-state hash."""
    if not base or base.keys() != changed.keys():
        raise ValueError("Require identical task, episode and initial-state keys")
    records = {}
    gain = loss = 0
    for k in sorted(base):
        d = int(changed[k]) - int(base[k])
        records.setdefault(k[0], []).append(d)
        gain += int(d > 0)
        loss += int(d < 0)
    task_effects = [float(np.mean(x)) for x in records.values()]
    draws = (
        np.random.default_rng(0)
        .choice(task_effects, (10000, len(task_effects)))
        .mean(axis=1)
    )
    return {
        "pairs": len(base),
        "tasks": len(task_effects),
        "gained": gain,
        "lost": loss,
        "task_macro_delta": float(np.mean(task_effects)),
        "paired_task_bootstrap_95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def outcomes():
    data = mw_panel.DATA
    rows = scorecard.read(scorecard.REFERENCE)
    subset = scorecard.roster("test")
    rows = [r for r in rows if (r["suite"], r["task"], r["episode"]) in subset]
    scorecard.summarize(
        rows, "test", scorecard.references(scorecard.read(scorecard.REFERENCE))
    )
    groups = {"libero": {}, "mw": {}}
    for r in rows:
        key = r["source"], r["episode"], r["initial_sha256"]
        ok = r["ever_success"] and not r["warnings"] and not r["passive"]
        groups["libero"].setdefault("hardware" if r["hardware"] else "original", {})[
            key
        ] = (ok, ok and r["pair_N"] <= 500 and r["peak_depth_mm"] <= 5)
    for profile in mw_panel.PROFILES:
        name = "test" if profile == "original" else profile
        rows = scorecard.read(data / f"mw-{name}.jsonl")
        mw_panel.evaluate(rows, "test")
        g = groups["mw"][profile] = {}
        for r in rows:
            if r["policy"] != "upstream" or r["profile"] != profile:
                raise ValueError("Wrong comparison")
            ok = r["ever"] and not r["warnings"]
            g[r["task"], r["seed"], r["initial_sha256"]] = (
                ok,
                ok and r["depth_mm"] <= 5 and max(r["pair_N"], r["point_N"]) <= 500,
            )
    for suite, profiles in groups.items():
        for a, b in [
            ("original", "hardware"),
            ("original", "repaired"),
            ("hardware", "repaired"),
        ]:
            if b not in profiles:
                continue
            for i, metric in enumerate(("ever", "screened_ever")):
                result = contrast(
                    {k: v[i] for k, v in profiles[a].items()},
                    {k: v[i] for k, v in profiles[b].items()},
                )
                yield {
                    "suite": suite,
                    "base": a,
                    "changed": b,
                    "metric": metric,
                    **result,
                }


if __name__ == "__main__":
    print(json.dumps(list(outcomes()), indent=2, allow_nan=False))
