"""Prepare and audit a fresh BDDL workspace without the challenge or scene datasets."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

INPUTS = (
    "bddl3/bddl/activity_definitions/*/problem0.bddl",
    "bddl3/bddl/generated_data/category_mapping.csv",
    "bddl3/bddl/generated_data/propagated_annots_params.json",
    "bddl3/bddl/generated_data/transition_map/tm_jsons/*.json",
    "datasets/omnigibson-robot-assets/models/r1pro/**/*",
)


def inventory(root):
    files = set()
    for pattern in INPUTS:
        group = {p.relative_to(root) for p in root.glob(pattern) if p.is_file()}
        if not group:
            raise FileNotFoundError(pattern)
        files.update(group)
    if sum(p.name == "problem0.bddl" for p in files) != 1016:
        raise ValueError("Expected the pinned 1,016 tasks")
    return sorted(files)


def stage(source, target):
    inputs = inventory(source)
    target.mkdir(parents=True, exist_ok=False)
    for rel in inputs:
        dst = target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / rel, dst)


def summarize(root, log):
    files = inventory(root)
    if set(files) != {
        p.relative_to(root) for p in root.rglob("*") if p.is_file()
    } or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("Unexpected input or symlink")
    digest = hashlib.sha256()
    for path in files:
        digest.update(
            str(path).encode()
            + b"\0"
            + hashlib.sha256((root / path).read_bytes()).digest()
        )
    rows = list(map(json.loads, log.read_text().splitlines()))
    idx = {(r["task"], r["profile"]): r for r in rows}
    tasks = {p.parent.name for p in files if p.name == "problem0.bddl"}
    if len(idx) != len(rows) or set(idx) != {
        (t, p) for t in tasks for p in ("baseline", "reference")
    }:
        raise ValueError("Expected each profile once for each task")
    if any(
        not r["ok"] or r["steps"] != 5 or r["seed"] or r["size"] or r["extra_tools"]
        for r in rows
    ):
        raise ValueError("Incomplete or mixed trial")
    return {
        "input_files": len(files),
        "inputs_sha256": digest.hexdigest(),
        "tasks": len(tasks),
        "trials": len(rows),
        "neutral_steps": 5,
        "seed": 0,
        "reset_differences": sum(
            idx[t, "baseline"]["reset_sha256"] != idx[t, "reference"]["reset_sha256"]
            for t in tasks
        ),
        "scored_tasks": sum(
            all(idx[t, p]["scored"] for p in ("baseline", "reference")) for t in tasks
        ),
        "passive_success": sum(r["passive_success"] for r in rows),
        "initial_mismatches": sum(len(r["mismatch"]) for r in rows),
        "peak_mm": max(r["peak_mm"] for r in rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--from-source", type=Path)
    command.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.from_source:
        stage(args.from_source, args.root)
    else:
        print(json.dumps(summarize(args.root, args.log), indent=2))
