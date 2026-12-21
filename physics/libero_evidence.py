"""Validate public source/replay pairings and identify positive examples. No assets needed."""

import json
from collections import defaultdict

from emb.libero_split import MANIFEST, source_id, split


def read(stem):
    file = MANIFEST.parent / f"libero-{stem}.jsonl"
    return list(map(json.loads, file.read_text().splitlines()))


def verified(row):
    b = row["at_most_280"]
    return (
        b["ever"]
        and b["peak_depth_mm"] <= 5
        and b["peak_pair_N"] <= 500
        and b["warnings"] == 0
    )


def key(r):
    return r["suite"], r["task"], r["episode"], r["hardware"]


def evidence():
    replay = read("replay")
    extra = read("witness")
    online = read("online")
    timed = read("timed")
    source = {key(r): r for r in replay + extra if not r["neutral"]}
    if len(replay) != 870 or len(extra) != 78 or len(source) != 658:
        raise ValueError("Missing source replays")
    if (
        len({key(r) for r in online}) != 338
        or len(online) != 338
        or len({key(r) for r in timed}) != 30
        or len(timed) != 30
    ):
        raise ValueError("Missing online trajectories")
    expected = {(s, t, 0, False) for s, t, e, h in source if e == 0}
    controls = [r for r in replay if r["neutral"]]
    if len(controls) != 290 or {key(r) for r in controls} != expected:
        raise ValueError("Missing neutral controls")
    if any(r["warnings"] or r["changed_metrics"] for r in replay):
        raise ValueError("Review archived metrics or warnings")
    for r in replay + extra:
        s, t, episode, hw = key(r)
        old = source[s, t, episode, False]
        if (
            r["start_hash"] != old["start_hash"]
            or r["steps"] != old["steps"]
            or (not r["neutral"] and r["action_hash"] != old["action_hash"])
        ):
            raise ValueError("Unpaired replay")
        if source_id(s, t) is None:
            raise ValueError("Unverified assignment")
    by_id = defaultdict(list)
    default = {key(r): r for r in online}
    for r in online + timed:
        s, t, ep, hw = key(r)
        if (
            r["split"] != split(s, t)
            or r["initial"] != default[s, t, ep, False]["initial"]
        ):
            raise ValueError("Unpaired online reset")
        if (
            not r.get("wait_steps")
            and r["action_hash"] != source[key(r)]["action_hash"]
        ):
            raise ValueError("Different input")
        b = r["at_most_280"]
        if b["steps"] != min(r["steps"], r["first_success_step"] or 280, 280) or b[
            "ever"
        ] != (not r["passive"] and (r["first_success_step"] or 281) <= 280):
            raise ValueError("Invalid stopping rule")
        by_id[source_id(s, t), hw].append(r)
    if len(by_id) != 260:
        raise ValueError("Incomplete coverage")
    table = []
    for (task, hw), rows in sorted(by_id.items()):

        def successes(items):
            return sorted(r["episode"] for r in items if r["at_most_280"]["ever"])

        original = [r for r in rows if not r.get("wait_steps")]
        table.append(
            {
                "id": task,
                "split": rows[0]["split"],
                "hardware": hw,
                "xml_final": [
                    r["episode"] for r in original if source[key(r)]["final"]
                ],
                "online_280": successes(original),
                "online_280_screened": successes([r for r in original if verified(r)]),
                "timed_280": [
                    r["episode"]
                    for r in rows
                    if r.get("wait_steps") and r["at_most_280"]["ever"]
                ],
                "timed_280_screened": [
                    r["episode"] for r in rows if r.get("wait_steps") and verified(r)
                ],
            }
        )
    return {
        "seen_demonstrations": True,
        "use_for_ranking": False,
        "positive_episodes": table,
    }


if __name__ == "__main__":
    print(json.dumps(evidence(), indent=2, allow_nan=False))
