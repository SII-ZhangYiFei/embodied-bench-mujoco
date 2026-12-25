"""Episode contract for the LIBERO and Pro 50-start campaign. No Plus tasks."""

import hashlib
import json
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from functools import cache

import numpy as np

from emb.libero_split import MANIFEST
from physics import pro_profile

BUDGETS = {"spatial": 220, "object": 280, "goal": 300, "10": 520, "90": 400}
MODELS = ("pi0", "pi05")
PROFILES = ("original", "reference")
VERSION = "lp50-v1"


@dataclass(frozen=True)
class Job:
    suite: str
    task: int
    episode: int
    profile: str

    @property
    def key(self):
        return (self.suite, self.task, self.episode, self.profile)

    @property
    def budget(self):
        return 10 + BUDGETS[self.suite.split("_")[1]]


@cache
def sizes():
    suites = json.loads(MANIFEST.read_text())["indices"]
    out = {s: len(v) for s, v in suites.items() if s.startswith(("libero_", "pro_"))}
    if Counter(s.split("_")[0] for s, n in out.items() for _ in range(n)) != Counter(
        libero=130, pro=480
    ):
        raise ValueError("Unexpected family inventory")
    return out


def pilot(suite):
    return 2 if suite.split("_")[1] == "goal" else 0


def schedule(family, profiles=PROFILES):
    if family not in ("libero", "pro"):
        raise ValueError("Family outside the LP50 protocol")
    suites = [s for s in sizes() if s.startswith(family + "_")]
    suites.sort(
        key=lambda s: (
            ["goal", "object", "spatial", "10", "90"].index(s.split("_")[1]),
            s,
        )
    )

    # Send one item from each suite first. Prioritise paired 50-start
    # runs of one short task per family before filling the other tasks.
    def pairs():
        for s in suites:
            yield s, pilot(s), 0
        first = family + "_goal" + ("_lan" if family == "pro" else "")
        for e in range(1, 50):
            yield first, pilot(first), e
        for e in range(50):
            for t in range(max(sizes().values())):
                for s in suites:
                    if t < sizes()[s] and not (
                        t == pilot(s) and (e == 0 or s == first)
                    ):
                        yield s, t, e

    for s, t, e in pairs():
        for p in profiles:
            yield Job(s, t, e, p)


def input_hash(digest, packet):
    for k, v in sorted(packet.items()):
        digest.update(k.encode())
        digest.update(v.tobytes())


def trial(job, predict):
    from emb.contact_audit import ContactAudit
    from emb.libero import Libero
    from emb.libero_clearance import ClearanceRejected
    from emb.libero_shell import configure
    from emb.observations import packet
    from physics.libero_demo import pose_hash
    from physics.panda_retract import WristAudit

    revised = job.profile == pro_profile.VERSION and job.suite.startswith("pro_")
    if (
        (job.profile not in PROFILES and not revised)
        or job.suite not in sizes()
        or not 0 <= job.task < sizes()[job.suite]
        or not 0 <= job.episode < 50
    ):
        raise ValueError("Job outside protocol")
    hw = revised or job.profile == "reference"
    row = {
        **asdict(job),
        "protocol": pro_profile.VERSION if revised else VERSION,
        "budget": job.budget,
        "seed": 0,
        "generated": job.suite.startswith("pro_") and job.suite.endswith("_env"),
    }
    opts = {"reset_v3": True} if hw else {}
    with Libero(
        job.suite, job.task, hardware_control=hw, benchmark=True, **opts
    ) as env:
        if (env.states is None) != row["generated"] or (
            env.states is not None and len(env.states) != 50
        ):
            raise ValueError("Unexpected number of starts")
        try:
            obs = (
                pro_profile.start(env, job.episode)
                if revised
                else env.reset(job.episode)
            )
            if revised:
                row["reset_v4"] = env.clearance["reset_v4"]
        except ClearanceRejected as err:
            if not hw:
                raise
            return {
                **row,
                "status": "rejected",
                "reason": str(err),
                **({"reset_v4": env.clearance["reset_v4"]} if revised else {}),
                "initial_sha256": pose_hash(env),
            }, b""
        row["initial_sha256"] = pose_hash(env)
        row["prompt_sha256"] = hashlib.sha256(env.instruction.encode()).hexdigest()
        if env.env.check_success():
            return {**row, "status": "passive_reset"}, b""
        audit = ContactAudit(env.model, env.data)
        if hw:
            row["shell"] = configure(env.model)
            row["literal_initial_failed"] = len(
                env.clearance["strict"]["literal_initial_failed"]
            )
            guard = WristAudit(env)
            guard.install(env.env.robots[0].controller)
        digest = hashlib.sha256()
        actions = []
        n = clipped = 0
        done = False
        hooks = pro_profile.guards(env) if revised else nullcontext()
        with hooks as report, audit.observe():
            while not done and len(actions) < job.budget:
                if not actions:
                    chunk = [env.neutral] * 10
                else:
                    v = packet(env, obs, "rgb_proprio", reset=n == 0, seed=0)
                    input_hash(digest, v)
                    chunk = np.asarray(predict(n, v), dtype=np.float64)
                    if chunk.shape != (5, 7) or not np.all(np.isfinite(chunk)):
                        raise ValueError("Invalid action block")
                    n += 1
                for a in chunk:
                    clipped += int(np.any(np.abs(a) > 1))
                    actions.append(np.clip(a, -1, 1))
                    obs, _, done, trunc, info = env.step(actions[-1])
                    if done != bool(info["success"]) or trunc:
                        raise ValueError("Unexpected termination")
                    if done or env.steps >= job.budget:
                        break
            if report:
                row.update(report(done))
                row["point_N"] = audit.peaks.get("point_normal_N", {}).get("value", 0.0)
                row["point_pair"] = audit.peaks.get("point_normal_N", {}).get("pair")
                row["peak_samples"] = {k: v["sample"] for k, v in audit.peaks.items()}
                row["over_samples"] = audit.exceed.copy()
        raw = np.asarray(actions, dtype="<f8").tobytes()
        if (
            audit.samples != 25 * len(actions)
            or env.steps != len(actions)
            or env.data.warning.number.any()
        ):
            raise RuntimeError("Invalid integration trace")
        row.update(
            status="passive_settle" if not n else "success" if done else "timeout",
            steps=env.steps,
            queries=n,
            clipped=clipped,
            samples=audit.samples,
            inputs_sha256=digest.hexdigest(),
            actions_sha256=hashlib.sha256(raw).hexdigest(),
            peak_depth_mm=audit.peak_depth_mm(),
            entry_mm=audit.entry.get("depth_mm", 0.0),
            pair_N=audit.peaks.get("pair_resultant_N", {}).get("value", 0.0),
            depth_pair=audit.peaks.get("depth_mm", {}).get("pair"),
            force_pair=audit.peaks.get("pair_resultant_N", {}).get("pair"),
            guarded=sum(g < 1 for _, g in guard.goals) if hw else 0,
        )
        return row, raw
