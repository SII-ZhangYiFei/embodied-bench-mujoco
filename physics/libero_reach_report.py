"""Align open-loop, independent gripper probes and strict checks with all residual cases."""

import argparse
import gzip
import json
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs/physics/libero-support"
FAMILIES = ("libero", "pro", "plus")


def key(row):
    return row["suite"], row["task"], row["episode"]


def collect(paths):
    rows = {}
    for path in paths:
        with path.open() as f:
            for item in map(json.loads, f):
                if key(item) in rows or item["profile"] != "baseline":
                    raise ValueError((path, key(item)))
                rows[key(item)] = item
    return rows


def summary(rows):
    accepted = [r for r in rows if r["accepted"]]

    def all_ok(trials):
        return bool(trials) and all(a["clean"] for a in trials)

    return {
        "count": len(rows),
        "arm": sum(r["arm"] for r in rows),
        "actions": sum(r["transfer"]["steps"] for r in rows),
        "complete": sum(r["transfer"]["steps"] == r["transfer"]["n"] for r in rows),
        "warning": sum(r["transfer"]["warning"] for r in rows),
        "initial_success": sum(r["transfer"]["initial"] for r in rows),
        "ever": sum(r["transfer"]["first"] is not None for r in rows),
        "final": sum(r["transfer"]["final"] for r in rows),
        "final_clean": sum(
            r["transfer"]["final"] and r["transfer"]["peak_mm"] <= 5 for r in rows
        ),
        "transfer_over_5mm": sum(r["transfer"]["peak_mm"] > 5 for r in rows),
        "vertical_probes": sum(len(r["vertical"]) for r in rows),
        "first_pass": sum(all_ok(r["vertical"]) for r in rows),
        "retry_probes": sum(len(r["retry"]) for r in rows),
        "after_retry": sum(all_ok(r["vertical"]) or all_ok(r["retry"]) for r in rows),
        "literal_initial_invalid": sum(bool(r["literal_before"]) for r in rows),
        "literal_projected_invalid": sum(bool(r["literal_after"]) for r in rows),
        "placement_invalid_before": sum(
            bool(r["audit"]["original_failed"]) for r in rows
        ),
        "placement_invalid_after": sum(
            bool(r["audit"]["pre_adjustment_failed"]) for r in rows
        ),
        "placement_new_violation": sum(
            bool(
                set(r["audit"]["pre_adjustment_failed"])
                - set(r["audit"]["original_failed"])
            )
            for r in rows
        ),
        "strict_accepted": len(accepted),
        "strict_arm": sum(r["arm"] for r in accepted),
        "strict_goal_change_rejected": sum(
            r["audit"]["goal_failed_before"] != r["audit"]["goal_failed_after"]
            for r in rows
        ),
        "strict_recovered": sum(
            bool(r["audit"]["pre_adjustment_failed"]) for r in accepted
        ),
        "strict_probes": sum(len(r["approaches"]) for r in accepted),
        "strict_over_5mm": sum(
            a["peak_mm"] > 5 for r in accepted for a in r["approaches"]
        ),
        "strict_warnings": sum(a["warning"] for r in accepted for a in r["approaches"]),
        "strict_approached": sum(
            all(a["hit"] for a in r["approaches"]) for r in accepted
        ),
        "strict_clean": sum(all_ok(r["approaches"]) for r in accepted),
        "strict_arm_clean": sum(r["arm"] and all_ok(r["approaches"]) for r in accepted),
    }


def validate(rows):
    with gzip.open(DOCS / "clearance.jsonl.gz", "rt") as f:
        source = {
            key(r): bool(r["corrections"]["arm_rad"])
            for r in map(json.loads, f)
            if r["profile"] == "baseline" and r["mode"] == "clearance"
        }
    with gzip.open(DOCS.parent / "libero-demo/full/episodes.jsonl.gz", "rt") as f:
        actions = {
            (r["source_path"], r["episode"]): (r["n"], r["action_sha256"])
            for r in map(json.loads, f)
            if r["suite"].startswith("libero_") and r["profile"] == "baseline"
        }
    if len(source) != len(rows) or source.keys() != {key(r) for r in rows}:
        raise ValueError("missing or duplicate residual cases")
    for r in rows:
        x = r["transfer"]
        obs = {g for atom in r["goals"] for g in atom[1:]}
        names = [a["target"] for a in r["vertical"]]
        if (
            r["arm"] != source[key(r)]
            or len(names) != len(obs)
            or set(names) != obs
            or (r["accepted"] and {a["target"] for a in r["approaches"]} != obs)
            or (not r["accepted"] and r["approaches"])
            or r["accepted"] == bool(r["audit"]["reasons"])
            or {a["target"] for a in r["vertical"] if not a["clean"]}
            != {a["target"] for a in r["retry"]}
            or actions[x["source"], r["episode"]] != (x["n"], x["action_sha256"])
        ):
            raise ValueError(f"Mismatched evidence at {key(r)}")


def generate(root):
    transfer = collect(root / f"{family}-baseline.jsonl" for family in FAMILIES)
    probe = collect(root.glob("try-*.jsonl"))
    strict = collect(root / f"strict-{family}-baseline.jsonl" for family in FAMILIES)
    if not transfer.keys() == probe.keys() == strict.keys():
        raise ValueError(("mismatched cases", len(transfer), len(probe), len(strict)))
    result = []
    for k, row in sorted(strict.items()):
        x, p = transfer[k], probe[k]
        if not row["arm"] == x["arm"] == p["arm"] or row["goals"] != p["goals"]:
            raise ValueError(k)
        row.update(
            transfer={n: v for n, v in x.items() if n not in row},
            vertical=p["approaches"],
            retry=p["retry"],
            literal_before=p["initial_before"],
            literal_after=p["initial_after"],
        )
        result.append(row)
    validate(result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=DOCS)
    args = p.parse_args()
    rows = generate(args.root)
    report = {
        f: summary([r for r in rows if r["suite"].startswith(f + "_")])
        for f in FAMILIES
    }
    report["total"] = summary(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    data = "".join(
        json.dumps(r, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
        for r in rows
    )
    (args.out / "reachability.jsonl.gz").write_bytes(
        gzip.compress(data.encode(), mtime=0)
    )
    (args.out / "reachability.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["total"])
