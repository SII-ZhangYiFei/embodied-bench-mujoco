"""List measured reset candidates without replacing the official sampling order."""

import argparse
import gzip
import json
import math
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/physics/sweeps"


@cache
def _support():
    rows = {}
    with gzip.open(ROOT.parent / "libero-support/support.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            key = row["suite"], row["model"], row["pose"], row["profile"]
            rows[key] = {int(i): result[-1] for i, result in row["checks"].items()}
    return rows


def candidates(
    suite,
    task,
    profile="baseline",
    repair_support=False,
    generated=False,
    max_translation_mm=None,
):
    if max_translation_mm is not None and (
        not generated or not math.isfinite(max_translation_mm) or max_translation_mm < 0
    ):
        raise ValueError(
            "translation bound requires --generated and a finite nonnegative limit"
        )
    if generated:
        if not suite.startswith("pro_") or not suite.endswith("_env"):
            raise ValueError("generated seed audits apply to PRO env only")
        name = "generated-repaired.jsonl" if repair_support else "generated.jsonl"
        with (ROOT.parent / "libero-support" / name).open() as f:
            rows = [
                r
                for r in map(json.loads, f)
                if r["suite"] == suite and r["task"] == int(task)
            ]
        if len(rows) != 50 or {r["episode"] for r in rows} != set(range(50)):
            raise ValueError("no complete generated seed audit")
        if profile not in ("baseline", "reference"):
            raise ValueError("unknown profile")
        return sorted(
            r["episode"]
            for r in rows
            if r[profile]["eligible"]
            and (
                max_translation_mm is None
                or r[profile]["max_translation_mm"] <= max_translation_mm
            )
        )
    if repair_support and not suite.startswith(("libero_", "pro_", "plus_")):
        raise ValueError("support repair applies only to LIBERO family release states")
    if suite == "behavior":
        with (ROOT / "initial-behavior.jsonl").open() as f:
            row = next(
                (
                    r
                    for r in map(json.loads, f)
                    if r["task"] == task and r["profile"] == profile
                ),
                None,
            )
        if row is None:
            raise ValueError("no reset audit")
        bad = set(row["over_5mm"] + row["initial_success"] + row["solver_errors"])
        return sorted(set(range(row["states"])) - bad)
    family = suite.split("_", 1)[0]
    if family not in ("libero", "pro", "plus"):
        raise ValueError("no reset audit for this family")
    if profile not in ("baseline", "reference"):
        raise ValueError("unknown profile")
    task = int(task)
    with (
        gzip.open(ROOT / "initial-plus.jsonl.gz", "rt")
        if family == "plus"
        else (ROOT / f"initial-{family}.jsonl").open()
    ) as f:
        for row in map(json.loads, f):
            if row["suite"] != suite or task not in row.get(
                "task_indices", [row.get("task")]
            ):
                continue
            if row.get("generated"):
                raise ValueError("no published initial states")
            excluded = set(row["over_5mm"])
            if repair_support and excluded:
                key = (
                    suite,
                    row.get("representative", task),
                    row.get("pose", 0),
                    profile,
                )
                results = _support().get(key, {})
                if results.keys() != excluded:
                    raise ValueError(f"incomplete support audit: {key}")
                excluded = {i for i, residual in results.items() if residual}
            return sorted(set(range(row["restored"])) - excluded)
    raise ValueError("no reset audit")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite")
    p.add_argument("task")
    p.add_argument("--profile", choices=["baseline", "reference"], default="baseline")
    p.add_argument("--repair-support", action="store_true")
    p.add_argument(
        "--generated",
        action="store_true",
        help="PRO env local seed screening including ten neutral steps",
    )
    p.add_argument(
        "--max-translation-mm",
        type=float,
        help="optional maximum free object translation during the ten-step generated seed audit",
    )
    print(json.dumps(candidates(**vars(p.parse_args()))))
