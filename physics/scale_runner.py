"""Resumable local batched evaluation. One trusted JAX process per campaign file."""

import argparse
import hashlib
import json
import multiprocessing as mp
import socket
import sqlite3
import subprocess
import time
import traceback
import zlib
from multiprocessing.connection import Connection, wait
from pathlib import Path

from physics import pro_profile
from physics.scale_panel import MODELS, VERSION, schedule, trial


def actor(pipe):
    from physics.libero_demo import release_models

    def predict(index, obs):
        pipe.send(("predict", (index, obs)))
        return pipe.recv()

    with pipe:
        while (job := pipe.recv()) is not None:
            try:
                result = trial(job, predict)
                release_models()
            except Exception:  # noqa: BLE001 - forward the complete failure to the supervisor
                pipe.send(("error", traceback.format_exc()))
                return
            pipe.send(("result", result))


def open_db(path, model, width, version=VERSION):
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS config (k TEXT PRIMARY KEY, v TEXT)")
    db.execute(
        "CREATE TABLE IF NOT EXISTS results (suite TEXT, task INTEGER, episode INTEGER, profile TEXT, record TEXT NOT NULL, data BLOB NOT NULL, PRIMARY KEY(suite,task,episode,profile))"
    )
    cfg = {"model": model, "width": str(width), "version": version}
    with db:
        db.executemany("INSERT OR IGNORE INTO config VALUES (?,?)", cfg.items())
        if dict(db.execute("SELECT k,v FROM config")) != cfg:
            raise ValueError("Different protocol or model in campaign file")
    return db


def save(db, job, row, raw):
    if tuple(row[k] for k in ("suite", "task", "episode", "profile")) != job.key:
        raise ValueError("Wrong episode")
    if raw and (
        "steps" not in row
        or len(raw) != row["steps"] * 56
        or hashlib.sha256(raw).hexdigest() != row["actions_sha256"]
    ):
        raise ValueError("Unexpected action trace")
    if not raw and row["status"] not in ("rejected", "passive_reset"):
        raise ValueError("Missing actions")
    with db:
        db.execute(
            "INSERT INTO results VALUES (?,?,?,?,?,?)",
            (
                *job.key,
                json.dumps(row, sort_keys=True, allow_nan=False),
                zlib.compress(raw, 1),
            ),
        )


def remaining(db, family, stage):
    existing = set(
        db.execute(
            "SELECT suite,task,episode,profile FROM results WHERE suite LIKE ?",
            (family + "_%",),
        )
    )
    if stage == pro_profile.VERSION:
        if family != "pro":
            return
        for job in schedule("pro", profiles=(pro_profile.VERSION,)):
            if job.key not in existing:
                yield job
        return
    for job in schedule(family):
        if stage == "original" and job.profile != "original":
            continue
        if stage == "sample" and job.episode > 0:
            continue
        if job.key not in existing:
            yield job


def campaign(db, args, channel):
    queues = {f: iter(remaining(db, f, args.stage)) for f in ("libero", "pro")}
    ctx = mp.get_context("spawn")
    running = {}
    pending = {}
    processes = {}
    assigned = {}
    cycles = {}
    tick = time.monotonic()
    started = tick
    count = 0
    sent = 0

    def submit(conn, family):
        nonlocal sent
        job = (
            None if (args.limit and sent >= args.limit) else next(queues[family], None)
        )
        if job is None:
            conn.send(None)
            running.pop(conn, None)
            return
        sent += 1
        running[conn] = job
        assigned[conn] = time.monotonic()
        conn.send(job)

    def start(family):
        conn, peer = ctx.Pipe()
        worker = ctx.Process(target=actor, args=(peer,), daemon=True)
        worker.start()
        peer.close()
        processes[conn] = worker
        cycles[conn] = 0
        submit(conn, family)

    try:
        for i in range(args.actors):
            start(
                "libero" if i % 4 == 0 and args.stage != pro_profile.VERSION else "pro"
            )
        while running:
            # Do not block ready actors behind long episodes or expensive resets.
            ready = wait(
                [c for c in running if c not in pending],
                timeout=0.05 if pending else 30,
            )
            for c in ready:
                kind, msg = c.recv()
                job = running[c]
                if kind == "error":
                    raise RuntimeError(f"{job}: {msg}")
                if kind == "predict":
                    pending[c] = msg
                elif kind == "result":
                    row, raw = msg
                    save(db, job, row, raw)
                    count += 1
                    print(
                        count,
                        job.key,
                        row["status"],
                        row.get("steps", 0),
                        round(time.monotonic() - started, 2),
                        flush=True,
                    )
                    family = job.suite.split("_")[0]
                    cycles[c] += 1
                    if cycles[c] >= 24:
                        c.send(None)
                        running.pop(c)
                        assigned.pop(c)
                        cycles.pop(c)
                        proc = processes.pop(c)
                        c.close()
                        proc.join(10)
                        if proc.is_alive():
                            proc.kill()
                            proc.join()
                        start(family)
                    else:
                        submit(c, family)
                else:
                    raise RuntimeError(kind)
            for conn, active in running.items():
                if time.monotonic() - assigned[conn] > 1800:
                    raise TimeoutError(f"No result after 1800 seconds: {active}")
            if ready:
                tick = time.monotonic()
            if time.monotonic() - tick > 600:
                raise TimeoutError("No simulator progress for 600 seconds")
            if pending and (
                len(pending) >= args.width or not ready or len(pending) == len(running)
            ):
                picked = list(pending)[: args.width]
                channel.send([pending.pop(c) for c in picked])
                if not channel.poll(600):
                    raise TimeoutError("Model did not respond")
                outputs = channel.recv()
                for c, actions in zip(picked, outputs, strict=True):
                    c.send(actions)
    finally:
        for c, proc in processes.items():
            if c in running and proc.is_alive():
                proc.terminate()
            c.close()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("output", type=Path)
    p.add_argument("--python", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--actors", type=int, default=12)
    p.add_argument(
        "--stage",
        choices=("full", "sample", "original", pro_profile.VERSION),
        default="full",
    )
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if (
        not 2 <= args.actors <= 128
        or not 1 <= args.width <= args.actors
        or (args.limit is not None and args.limit < 1)
    ):
        p.error("Invalid number of workers or limit")
    revised = args.stage == pro_profile.VERSION
    if revised and args.width != 8:
        p.error("Paired Pro inference uses batch width 8")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / (args.model + ".sqlite")
    import fcntl

    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = open_db(
            path, args.model, args.width, pro_profile.VERSION if revised else VERSION
        )
        a, b = socket.socketpair()
        fd = b.fileno()
        checkpoint = args.model + "_libero"
        cmd = [
            str(args.python),
            "examples/openpi_batch.py",
            checkpoint,
            str(args.checkpoints / checkpoint),
            "--width",
            str(args.width),
            "--fd",
            str(fd),
        ]
        proc = subprocess.Popen(cmd, pass_fds=(fd,))
        b.close()
        try:
            with Connection(a.detach()) as channel:
                campaign(db, args, channel)
                channel.send(None)
                if proc.wait(timeout=60):
                    raise RuntimeError("Model process failed")
        finally:
            db.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()
