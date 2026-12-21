"""Frozen source-task split. Public rollouts are seen development examples."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from functools import cache
from pathlib import Path

MANIFEST = (
    Path(__file__).resolve().parents[1] / "docs/physics/protocol/libero-split.json"
)
VERSION = "libero-source-v1"


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def generate():
    from emb import CACHE
    from emb.variants import catalogue, mapping

    original = mapping(CACHE / "runtime/libero/libero")
    scenes10 = {re.match(r".+?SCENE\d+", n)[0] for n in original["libero_10"]}
    groups = defaultdict(set)
    sources = {}
    indices = {}
    lookup = {}
    for suite, names in sorted(original.items()):
        indices[suite] = []
        for i, name in enumerate(names):
            source = f"{suite}/{i}"
            scene = re.match(r".+?SCENE\d+", name)
            group = scene[0] if scene else source
            stratum = ("long10" if group in scenes10 else "long90") if scene else suite
            group_hash = digest(VERSION + "/" + group)
            groups[stratum].add(group_hash)
            indices[suite].append(source)
            sources[source] = {
                "task_sha256": digest(suite + "/" + name),
                "group": group_hash,
            }
            lookup[(suite, name)] = source
    assignments = {}
    for ids in groups.values():
        # Three strata of 10 short tasks and two of 9/11 shared long scenes.
        # Group sizes differ. Hold two groups for test and one for validation.
        for i, g in enumerate(sorted(ids)):
            assignments[g] = "test" if i < 2 else "validation" if i == 2 else "train"
    for info in sources.values():
        info["split"] = assignments[info["group"]]
    for family in ("pro", "plus"):
        for suite, items in sorted(catalogue(family).items()):
            target = "libero_" + suite.split("_")[1]
            indices[suite] = []
            for item in items:
                name = item.name
                if family == "plus":
                    name = item.init.name.removesuffix(".pruned_init")
                    name = re.split(r"_(?:add_|moved_level|level)", name)[0]
                indices[suite].append(lookup.get((target, name)))
    return {
        "version": VERSION,
        "blind": False,
        "seen_demonstrations": True,
        "sources": sources,
        "indices": indices,
    }


@cache
def _manifest():
    data = json.loads(MANIFEST.read_text())
    if data["version"] != VERSION:
        raise ValueError("Unexpected LIBERO split version")
    return data


def indices(suite):
    return list(range(len(_manifest()["indices"].get(suite, ()))))


def source_id(suite: str, index: int) -> str | None:
    entries = _manifest()["indices"].get(suite, ())
    if type(index) is not int or not 0 <= index < len(entries):
        return None
    return entries[index]


def split(suite: str, index: int) -> str:
    """Unknown or unmapped IDs cannot silently enter any scored partition."""
    key = source_id(suite, index)
    if key is None:
        return "unverified"
    return _manifest()["sources"][key]["split"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = generate()
    if args.check:
        if data != _manifest():
            raise SystemExit("Local task mapping differs from the frozen manifest")
    else:
        print(json.dumps(data, indent=2, sort_keys=True))
