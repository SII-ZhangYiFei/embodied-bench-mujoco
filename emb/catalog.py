"""Search runnable task identifiers without mixing incompatible upstream imports."""

import argparse
import json
import shlex
import subprocess
import sys

FAMILIES = {
    "libero": "LIBERO · task",
    "pro": "LIBERO-Pro · perturbation",
    "plus": "LIBERO-plus · perturbation",
    "robodojo": "RoboDojo · task or random variant",
    "bddl": "BEHAVIOR-1K · independent problem0 scene",
    "robocasa": "RoboCasa · task class",
    "robocasa365": "RoboCasa365 · task class",
    "gym": "Gymnasium-Robotics · registered environment (fetch, shadow, adroit, franka)",
    "metaworld": "Meta-World · single task",
    "robosuite": "robosuite · configuration",
    "mamujoco": "MaMuJoCo · agent partition",
    "dmc": "DeepMind Control Suite · domain and task",
}


def records(family):
    # Use one interpreter per family: RoboCasa and LIBERO stage incompatible
    # versions of robosuite. Ignore library banners, never guess identifiers.
    child = subprocess.run(
        [sys.executable, "-m", "emb", "list", family],
        check=False,
        capture_output=True,
        text=True,
    )
    if child.returncode:
        lines = (child.stderr or child.stdout).strip().splitlines()
        raise RuntimeError(lines[-1] if lines else f"exit {child.returncode}")
    result = []
    indexed = family in ("libero", "pro", "plus")
    seen = set()
    for line in child.stdout.splitlines():
        parts = line.split(maxsplit=2)
        if len(parts) < 2:
            continue
        suite, task = parts[:2]
        if indexed:
            if not suite.startswith(family + "_") or not task.isdecimal():
                continue
        elif suite != family:
            continue
        if (suite, task) in seen:
            raise ValueError(f"Duplicate entry {suite} {task}")
        seen.add((suite, task))
        result.append(
            {
                "family": family,
                "suite": suite,
                "task": task,
                "description": parts[2] if len(parts) > 2 else "",
                "command": shlex.join(["./run", "emb", suite, task]),
            }
        )
    if not result:
        raise RuntimeError("No entries. Check the optional runtime or assets")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "query",
        nargs="?",
        default="",
        help="Case-insensitive substring in the name or description",
    )
    p.add_argument("--family", nargs="+", choices=FAMILIES)
    p.add_argument(
        "--json",
        action="store_true",
        help="Print JSON with matches, counts and unavailable families",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any selected family is unavailable",
    )
    args = p.parse_args()
    matches = []
    counts = {}
    missing = {}
    for family in dict.fromkeys(args.family or FAMILIES):
        try:
            rows = records(family)
        except RuntimeError as exc:
            missing[family] = str(exc)
            continue
        counts[family] = len(rows)
        matches.extend(
            r
            for r in rows
            if args.query.casefold()
            in " ".join((r["suite"], r["task"], r["description"])).casefold()
        )
    if args.json:
        print(
            json.dumps(
                {"counts": counts, "unavailable": missing, "matches": matches},
                ensure_ascii=False,
            )
        )
    else:
        for family, n in counts.items():
            print(f"{family:14s} {n:6d}  {FAMILIES[family]}")
        for family, error in missing.items():
            print(f"{family}: {error}", file=sys.stderr)
        if args.query or args.family:
            for row in matches:
                print(
                    row["command"],
                    "# " + row["description"] if row["description"] else "",
                )
    if missing and (args.strict or not counts):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
