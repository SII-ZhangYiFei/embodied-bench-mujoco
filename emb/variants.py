"""Resolve pinned upstream task lists without importing their conflicting packages."""

import ast
import json
import re
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from . import CACHE


@dataclass(frozen=True)
class Task:
    name: str
    path: Path
    init: Path | None
    category: str
    level: int | None = None


def activate(family):
    path = CACHE / ("runtime" if family == "libero" else "runtime-" + family)
    if not path.exists():
        raise RuntimeError(
            f"Missing {path}. Run emb.prepare and emb.prepare_variants first"
        )
    if (
        "libero" in sys.modules
        and Path(sys.modules["libero"].__file__).parent.parent != path
    ):
        raise RuntimeError("Use a fresh process to switch LIBERO families")
    for folder in (CACHE / "runtime", path):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    return path / "libero/libero"


def mapping(root):
    return ast.literal_eval(
        ast.parse((root / "benchmark/libero_suite_task_map.py").read_text())
        .body[0]
        .value
    )


@cache
def catalogue(family):
    root = CACHE / ("runtime-" + family) / "libero/libero"
    tasks = {}
    files = root / "bddl_files"
    init = root / "init_files"
    names = mapping(root)
    if family == "plus":
        for suite, entries in json.loads(
            (root / "benchmark/task_classification.json").read_text()
        ).items():
            rows = tasks[suite.replace("libero_", "plus_")] = []
            if names[suite] != [x["name"] for x in entries]:
                raise ValueError(suite)
            for x in entries:
                n = x["name"]
                base = re.split("_language_|_view_", n)[0]
                base = re.sub(r"_(?:table|tb|light)_\d+$", "", base)
                d = init / "libero_newobj" if "_add_" in n or "_level" in n else init
                rows.append(
                    Task(
                        n,
                        files / suite / (n + ".bddl"),
                        d / suite / (base + ".pruned_init"),
                        x["category"],
                        x["difficulty_level"],
                    )
                )
    elif family == "pro":
        for key in ("spatial", "goal", "object", "10"):
            suite = "libero_" + key
            for cat in ("lan", "object", "swap", "task", "env"):
                group = suite + "_" + cat
                tasks[f"pro_{key}_{cat}"] = [
                    Task(
                        n,
                        files / group / (n + ".bddl"),
                        None if cat == "env" else init / group / (n + ".pruned_init"),
                        cat,
                    )
                    for n in names[group]
                ]
            for path in sorted(files.glob("0*")):
                tasks[f"pro_{key}_{path.name[:2]}"] = [
                    Task(
                        n,
                        path / "bddl" / suite / (n + ".bddl"),
                        init / suite / (n + ".pruned_init"),
                        path.name,
                    )
                    for n in names[suite]
                ]
    else:
        raise ValueError(family)
    return tasks
