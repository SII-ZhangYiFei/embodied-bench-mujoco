"""Recompute paired vision policy measurements from complete public LIBERO panels."""

import json

from emb import scorecard
from physics.paired_protocol import contrast

DATA = scorecard.REFERENCE.parent.parent / "revision"
POLICIES = {
    "smolvla": ("smolvla_libero-1611e7b", 10),
    "pi0": ("pi0_libero-215abfb", 5),
    "pi05": ("pi05_libero-215abfb", 5),
}


def panel(model, corrected):
    if model == "smolvla" and not corrected:
        roster = scorecard.roster("test")
        rows = [
            r
            for r in scorecard.read(scorecard.REFERENCE)
            if (r["suite"], r["task"], r["episode"]) in roster
        ]
    else:
        suffix = "support" if corrected else "v1"
        rows = scorecard.read(DATA / f"{model}-{suffix}.jsonl")
    stats = scorecard.summarize(
        rows,
        "test",
        scorecard.frozen(corrected),
        protocol="libero-support-v2" if corrected else "libero-v1",
    )
    policy, chunk = POLICIES[model]
    if stats["policy"] != policy or stats["track"] != "rgb_proprio":
        raise ValueError("Wrong checkpoint label or observation track")
    for r in rows:
        if r["queries"] != (max(r["steps"] - 10, 0) + chunk - 1) // chunk:
            raise ValueError("Unexpected replanning interval")
    stats["chunk"] = chunk
    outcomes = {}
    for hw, control in [(False, "baseline"), (True, "hardware")]:
        group = stats["groups"][control]
        sub = [r for r in rows if r["hardware"] == hw]
        group.update(
            steps=sum(r["steps"] for r in sub),
            queries=sum(r["queries"] for r in sub),
            clipped_steps=sum(r["clipped_steps"] for r in sub),
            over_5mm=sum(r["peak_depth_mm"] > 5 for r in sub),
            over_500N=sum(r["pair_N"] > 500 for r in sub),
            peak_depth_mm=max(r["peak_depth_mm"] for r in sub),
            peak_pair_N=max(r["pair_N"] for r in sub),
        )
        for r in sub:
            success = r["ever_success"] and not r["warnings"] and not r["passive"]
            clean = success and r["peak_depth_mm"] <= 5 and r["pair_N"] <= 500
            outcomes.setdefault(control, {})[r["source"], r["episode"]] = (
                success,
                clean,
            )
    return stats, outcomes


def compare(model):
    original, previous = panel(model, False)
    support, changed = panel(model, True)
    delta = {}
    for control in previous:
        delta[control] = {}
        for i, key in enumerate(("ever", "screened_ever")):
            delta[control][key] = contrast(
                {k: x[i] for k, x in previous[control].items()},
                {k: x[i] for k, x in changed[control].items()},
            )
    return {"original": original, "support": support, "by_source_and_episode": delta}


if __name__ == "__main__":
    print(json.dumps({k: compare(k) for k in POLICIES}, indent=2, allow_nan=False))
