import argparse
import hashlib
import json
import uuid
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from emb.adult import SIZED

from . import native_tasks
from .assets import TASKS
from .casa import Casa, kitchens
from .diagnostics import deepest
from .dojo import RoboDojo
from .libero import Libero, suites
from .r1_appearance import PROFILES


def main():
    parser = argparse.ArgumentParser(
        description="Run an open-gripper smoke rollout or replay an action array"
    )
    parser.add_argument(
        "suite",
        help="list, libero_*, pro_*, plus_*, robodojo, bddl, behavior, robocasa, robocasa365, "
        + ", ".join(native_tasks.SUITES),
    )
    parser.add_argument("task", nargs="?")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument(
        "--steps",
        type=int,
        help="Total action budget including holds. Default: all file rows or 10 steps",
    )
    parser.add_argument(
        "--hold-last",
        type=int,
        default=0,
        help="Explicitly repeat the last replay command within the step budget",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Enable versioned scoring for supported tasks and audit all integration steps",
    )
    parser.add_argument(
        "--actions", type=Path, help="NumPy .npy with one action per row"
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--size", type=int, default=256, help="0 skips rendering")
    parser.add_argument(
        "--renderer",
        choices=["mujoco", "blender"],
        default="mujoco",
        help="Render the final state with Blender Cycles on CPU",
    )
    parser.add_argument(
        "--samples", type=int, help="Blender Cycles samples per pixel (default 16)"
    )
    parser.add_argument(
        "--save-blend",
        action="store_true",
        help="Save a standalone Blender snapshot alongside the images",
    )
    parser.add_argument(
        "--camera",
        action="append",
        help="Environment camera to render, repeat to select multiple",
    )
    parser.add_argument(
        "--appearance",
        choices=["hardware", "legacy"],
        help="Visual finish for Panda and X5",
    )
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--control", choices=["baseline", "reference", "hardware"])
    controls.add_argument(
        "--hardware-control",
        action="store_true",
        help="Use fixed robot-specific simulation references (alias for --control hardware)",
    )
    parser.add_argument(
        "--physics", choices=["baseline", "reference", "published"], default="baseline"
    )
    parser.add_argument(
        "--max-penetration-mm",
        type=float,
        help="Fail after saving diagnostic results if an active contact exceeds this depth",
    )
    parser.add_argument(
        "--repair-support",
        action="store_true",
        help="Project LIBERO free objects out of deep floor/table overlaps",
    )
    parser.add_argument(
        "--repair-occlusion",
        action="store_true",
        help="Try planar clearance on PRO group 05",
    )
    parser.add_argument("--peer-fingers", choices=["box", "usd"], default="box")
    parser.add_argument(
        "--r1-appearance",
        choices=PROFILES,
        help="BDDL R1 Pro visual finish (default hardware)",
    )
    parser.add_argument(
        "--cloth",
        choices=[
            "auto",
            "panels",
            "flex",
            "legacy",
            "cotton",
            "sewn",
            "sewn_contact",
            "sewn_guard",
            "sewn_recovery",
            "sewn_strain",
            "sewn_panel",
            *SIZED,
        ],
        help="BDDL or RoboDojo garment model",
    )
    parser.add_argument("--r1-fingers", choices=["hull", "split"], default="hull")
    parser.add_argument(
        "--repair-dojo",
        action="store_true",
        help="Use audited X5 shelf or desk corrections",
    )
    parser.add_argument(
        "--extra-tools",
        action="store_true",
        help="Supplement missing equipment in independent BDDL scenes",
    )
    parser.add_argument(
        "--repair-dishwasher",
        action="store_true",
        help="Use explicit local dishwasher cleaning goal, independent scenes only",
    )
    parser.add_argument(
        "--compliant",
        action="store_true",
        help="Use soft contacts for selected kitchen sponges or flexible packages",
    )
    parser.add_argument(
        "--audit-contacts",
        action="store_true",
        help="Measure contact depth, single-point and body-pair force peaks at each integration step",
    )
    parser.add_argument(
        "--light-grasp",
        action="store_true",
        help="Enable LIBERO contact protection with a less restrictive light fingertip approach",
    )
    parser.add_argument(
        "--contact-guard",
        action="store_true",
        help="Use optional Panda contact control for LIBERO and guard PRO runtime moves",
    )
    parser.add_argument(
        "--force-control",
        action="store_true",
        help="Use Meta-World contact-force control and the repaired geometry",
    )
    parser.add_argument(
        "--guard-runtime-move",
        action="store_true",
        help="Refuse PRO runtime changes that would cause a deep overlap at the destination",
    )
    parser.add_argument(
        "--strict-clearance",
        action="store_true",
        help="Apply LIBERO clearance, rejecting invalid starts without substituting another episode",
    )
    parser.add_argument(
        "--repair-clearance",
        action="store_true",
        help="Correct LIBERO support and residual object / arm overlaps",
    )
    parser.add_argument(
        "--repair-metaworld",
        action="store_true",
        help="Apply the optional Meta-World geometry and contact corrections",
    )
    parser.add_argument(
        "--repair-casa",
        action="store_true",
        help="Apply RoboCasa365 layout and fixture repairs",
    )
    parser.add_argument(
        "--scripted",
        action="store_true",
        help="Use the upstream Meta-World policy for up to --steps actions",
    )
    parser.add_argument(
        "--support-v2",
        action="store_true",
        help="Opt into LIBERO v2 support and strict startup checks",
    )
    parser.add_argument(
        "--reset-v3",
        action="store_true",
        help="Enable the experimental LIBERO and Pro reset checks",
    )
    parser.add_argument(
        "--lp50-reference",
        action="store_true",
        help="Use the full LP50 reference profile, with reset, contact and control changes",
    )
    parser.add_argument(
        "--runtime-repair",
        choices=("lift", "rotate", "shorten"),
        help="Unscored Pro endpoint diagnostic. Reject if no candidate is available.",
    )
    parser.add_argument(
        "--pro-v4",
        action="store_true",
        help="Experimental Pro reset recovery, force guard and controlled disturbance",
    )
    args = parser.parse_args()
    if args.pro_v4:
        if (
            not args.suite.startswith("pro_")
            or args.lp50_reference
            or args.guard_runtime_move
            or args.runtime_repair
        ):
            parser.error(
                "--pro-v4 requires a Pro suite without another runtime profile"
            )
        args.lp50_reference = True
    if args.runtime_repair:
        if (
            not (args.suite.startswith("pro_") and args.suite.endswith("_03"))
            or args.contact_guard
            or args.light_grasp
        ):
            parser.error(
                "Endpoint diagnostics require a Pro runtime move without a separate contact guard"
            )
        args.guard_runtime_move = True
    move_change = None
    if args.lp50_reference:
        if (
            args.physics != "baseline"
            or args.appearance not in (None, "hardware")
            or args.compliant
            or args.control not in (None, "hardware")
            or args.repair_occlusion
            or args.repair_support
        ):
            parser.error("LP50 requires its frozen physics, appearance and controllers")
        if args.guard_runtime_move and not (
            args.suite.startswith("pro_") and args.suite.endswith("_03")
        ):
            parser.error("Guarded LP50 replays require a Pro runtime move suite")
        args.hardware_control = True
        args.reset_v3 = True
    if args.reset_v3:
        if not args.suite.startswith(("libero_", "pro_")):
            parser.error("--reset-v3 requires LIBERO or Pro")
        args.support_v2 = True
    if args.support_v2:
        if args.contact_guard or args.light_grasp:
            parser.error("--support-v2 cannot stack contact controllers")
        args.benchmark = True
        args.strict_clearance = True
    native = args.suite in native_tasks.SUITES
    hw = args.hardware_control or args.control == "hardware"
    if hw:
        if args.suite in ("mamujoco", "list") or (
            args.suite == "dmc" and not (args.task or "").startswith("manipulation-")
        ):
            parser.error("No hardware controller for this task")
        if (
            args.contact_guard
            or args.light_grasp
            or args.force_control
            or args.repair_metaworld
        ):
            parser.error(
                "Select hardware control separately from contact guards and Meta-World repairs"
            )
        args.control = None
    if args.max_penetration_mm is not None and (
        not np.isfinite(args.max_penetration_mm) or args.max_penetration_mm < 0
    ):
        parser.error("Depth threshold must be finite and nonnegative")
    if args.hold_last < 0 or (args.hold_last and not args.actions):
        parser.error("--hold-last requires a replay and a nonnegative count")
    if args.benchmark and (
        args.repair_dojo
        or (
            not native
            and args.suite not in ("bddl", "robodojo")
            and not args.suite.startswith(("libero_", "pro_", "plus_"))
        )
    ):
        parser.error("Unsupported benchmark task or repair")
    if args.benchmark and args.suite == "bddl" and args.task != "picking_up_trash":
        parser.error("Only picking_up_trash has strict BDDL scoring")
    if args.benchmark and args.episode < 0:
        parser.error("Expected nonnegative episode")
    if args.light_grasp:
        if not args.suite.startswith(("libero_", "pro_", "plus_")):
            parser.error("--light-grasp requires LIBERO, Pro or Plus")
        args.contact_guard = True
    if args.contact_guard and not args.suite.startswith(("libero_", "pro_", "plus_")):
        parser.error("--contact-guard requires LIBERO, Pro or Plus")
    if args.force_control:
        if args.suite != "metaworld":
            parser.error("--force-control requires metaworld")
        args.repair_metaworld = True
    if args.guard_runtime_move and not args.suite.startswith("pro_"):
        parser.error("--guard-runtime-move requires PRO")
    if args.strict_clearance:
        if not args.suite.startswith(("libero_", "pro_", "plus_")):
            parser.error("--strict-clearance requires LIBERO, Pro or Plus")
        args.repair_clearance = True
    if args.repair_metaworld and args.suite != "metaworld":
        parser.error("--repair-metaworld requires metaworld")
    if args.repair_casa and args.suite != "robocasa365":
        parser.error("--repair-casa requires robocasa365")
    if (
        args.repair_clearance
        and args.suite != "robosuite"
        and not args.suite.startswith(("libero_", "pro_", "plus_"))
    ):
        parser.error("--repair-clearance requires LIBERO, Pro, Plus or robosuite")
    if native and (args.control == "reference" or args.physics != "baseline"):
        parser.error(
            "Native suites require baseline physics and do not support --control reference"
        )
    if args.scripted and (args.actions or args.suite != "metaworld"):
        parser.error("--scripted requires metaworld without --actions")
    if args.size < 0:
        parser.error("--size must be nonnegative")
    arms = args.suite == "robodojo" or args.suite.startswith(
        ("libero_", "pro_", "plus_")
    )
    if (
        args.compliant
        and args.suite not in ("robocasa", "robocasa365")
        and not args.suite.startswith(("libero_", "plus_", "pro_"))
    ):
        parser.error("Use --compliant with LIBERO, Pro, Plus or RoboCasa")
    if args.appearance and not arms:
        parser.error("--appearance requires LIBERO, PRO, Plus or RoboDojo")
    if (
        args.suite != "bddl"
        and not native
        and not arms
        and (args.renderer == "blender" or args.camera)
    ):
        parser.error("Renderer or camera selection unavailable for this suite")
    if args.renderer != "blender" and (args.save_blend or args.samples is not None):
        parser.error("--save-blend and --samples require --renderer blender")
    if args.samples is not None and args.samples < 1:
        parser.error("--samples must be positive")
    if args.size == 0 and args.save_blend:
        parser.error("--save-blend requires rendering")
    if args.renderer == "blender" and 0 < args.size < 4:
        parser.error("Blender needs at least 4 pixels per side")
    if args.repair_dishwasher and (
        args.suite != "bddl" or args.task != "clean_a_stainless_steel_dishwasher"
    ):
        parser.error("Dishwasher cleaning only")
    if args.extra_tools and args.suite != "bddl":
        parser.error("--extra-tools requires bddl")
    if args.repair_dojo and (
        args.suite != "robodojo"
        or args.task not in ("make_toast", "make_toast_random", "organize_table")
    ):
        parser.error(
            "--repair-dojo requires make_toast, make_toast_random, or organize_table"
        )
    if args.cloth in (
        "cotton",
        "sewn",
        "sewn_contact",
        "sewn_guard",
        "sewn_recovery",
        "sewn_strain",
        "sewn_panel",
        *SIZED,
    ) and (
        args.suite != "robodojo"
        or args.physics != "reference"
        or args.control not in (None, "reference")
    ):
        parser.error(
            f"{args.cloth} requires robodojo --physics reference and reference or hardware control"
        )
    if args.cloth:
        if args.suite == "behavior":
            from .behavior_rigid import PAPER_TASKS

            if args.task not in PAPER_TASKS or args.cloth == "legacy":
                parser.error("Use --cloth with a newspaper task (auto/flex/panels)")
        elif args.suite == "bddl":
            from .bddl_cloth import mode

            try:
                mode(args.task, args.cloth)
            except (ValueError, KeyError) as exc:
                parser.error(str(exc))
        elif (
            args.suite != "robodojo"
            or not (args.task or "").startswith("fold_clothes")
            or args.cloth == "panels"
        ):
            parser.error(
                "Use --cloth with bddl (auto/flex/panels) or robodojo fold_clothes[_random] (adult variants require fold_clothes, use adult_ref with a nonnegative layout seed)"
            )
    if args.r1_appearance is not None and args.suite != "bddl":
        parser.error("--r1-appearance requires bddl")
    if args.r1_fingers == "split" and args.suite != "bddl":
        parser.error("split R1Pro fingers apply to bddl only")
    if args.peer_fingers == "usd" and (
        args.suite != "robodojo"
        or args.task
        not in ("make_kong", "play_tic_tac_toe", "imitate_sorting_sequence")
    ):
        parser.error("only supported for X5 interaction tasks")
    if args.physics == "published" and args.suite != "robodojo":
        parser.error("published table contact parameters only available for RoboDojo")
    if args.control is None:
        args.control = "reference" if args.physics == "reference" else "baseline"
    if args.suite == "list":
        if args.task == "suites":
            from .catalog import FAMILIES

            for family, label in FAMILIES.items():
                print(f"{family:14s} {label}")
            return
        if args.task in native_tasks.SUITES:
            for name in native_tasks.names(args.task):
                print(args.task, name)
            return
        if args.task == "robocasa365":
            from .casa365 import kitchens as kitchens365

            for name in kitchens365():
                print(args.task, name)
            return
        if args.task == "bddl":
            from .bddl_scene import names

            for n in names():
                print("bddl", n)
            return
        if args.task == "behavior":
            from .behavior_rigid import tasks

            for name in tasks():
                print("behavior", name, "(reduced scene)")
            return
        if args.task == "robocasa":
            for n in kitchens():
                print("robocasa", n)
            return
        if args.task in ("plus", "pro"):
            from .variants import catalogue

            for suite, tasks in catalogue(args.task).items():
                for i, t in enumerate(tasks):
                    print(suite, i, t.category, t.level, t.name)
            return
        if args.task not in (None, "robodojo", "libero"):
            parser.error("Unknown family. Run ./run emb list suites")
        if args.task != "robodojo":
            for suite, tasks in suites().items():
                for i, t in enumerate(tasks.values()):
                    print(suite, i, t.language)
            if args.task == "libero":
                return
        for t in TASKS:
            print("robodojo", t)
        return
    if args.task is None or (args.steps is not None and args.steps < 1):
        parser.error("provide a task and positive steps")
    options = {"control": args.control, "physics": args.physics}
    if hw:
        options.update(control=None, hardware_control=True)
        args.control = "hardware"
    if args.benchmark and not native:
        options["benchmark"] = True
    if args.compliant:
        options["compliant"] = True
    if (
        args.suite == "robodojo"
        and args.task.startswith("fold_clothes")
        and args.cloth
        in (
            "legacy",
            "flex",
            "cotton",
            "sewn",
            "sewn_contact",
            "sewn_guard",
            "sewn_recovery",
            "sewn_strain",
            "sewn_panel",
            *SIZED,
        )
    ):
        options["cloth"] = args.cloth
    if arms:
        options["appearance"] = args.appearance or "hardware"
    if native:
        env = native_tasks.make(args.suite, args.task, hardware_control=hw)
        if args.repair_metaworld:
            env.repair = True
        if args.force_control:
            env.force_control = True
        if args.repair_clearance:
            env.repair_clearance = True
    elif args.suite == "robocasa365":
        from .casa365 import Casa365

        env = Casa365(args.task, repair=args.repair_casa, **options)
    elif args.suite == "bddl":
        from .bddl_scene import BDDLScene

        env = BDDLScene(
            args.task,
            r1_fingers=args.r1_fingers,
            cloth=args.cloth or "auto",
            r1_appearance=args.r1_appearance or "hardware",
            extra_tools=args.extra_tools,
            repair_dishwasher=args.repair_dishwasher,
            **options,
        )
    elif args.suite == "behavior":
        from .behavior_rigid import make

        if args.cloth:
            options["cloth"] = args.cloth
        env = make(args.task, **options)
    elif args.suite == "robocasa":
        env = Casa(args.task, **options)
    elif args.suite == "robodojo":
        if args.repair_dojo:
            from physics.dojo_reset import repaired

            env = repaired(args.task, args.episode, **options)
        else:
            env = RoboDojo(args.task, peer_fingers=args.peer_fingers, **options)
    else:
        env = Libero(
            args.suite,
            int(args.task),
            repair_clearance=args.repair_clearance,
            strict_clearance=args.strict_clearance,
            support_v2=args.support_v2,
            reset_v3=args.reset_v3,
            guard_runtime_move=args.guard_runtime_move,
            contact_guard=args.contact_guard,
            light_grasp=args.light_grasp,
            **options,
        )
    if args.repair_support:
        if not isinstance(env, Libero) or env.states is None:
            parser.error("requires a released LIBERO state")
        env.repair_support = True
    if args.repair_occlusion:
        if not isinstance(env, Libero) or "object_placement" not in env.cfg:
            parser.error("requires PRO group 05")
        env.repair_occlusion = True
    with env as current:
        if args.repair_dojo:
            e, repair = current
        else:
            e = current
            from .libero_clearance import ClearanceRejected

            try:
                if args.pro_v4:
                    from physics import pro_profile

                    obs = pro_profile.start(e, args.episode)
                else:
                    obs = e.reset(args.episode)
            except ClearanceRejected as exc:
                rejection = {
                    "suite": args.suite,
                    "task": args.task,
                    "episode": args.episode,
                    "physics": args.physics,
                    "steps": 0,
                    "rejected": True,
                    "reason": str(exc),
                    "clearance": e.clearance,
                }
                print(json.dumps(rejection, indent=2))
                raise SystemExit(3) from exc
        if args.lp50_reference:
            from physics.panda_retract import WristAudit

            from .libero_shell import configure

            e.clearance["shell"] = configure(e.model)
            wrist_guard = WristAudit(e)
            wrist_guard.install(e.env.robots[0].controller)
        available = (*e.cameras, *getattr(e, "views", ()))
        if args.suite == "metaworld":
            available += ("overview",)
        if args.camera and not set(args.camera).issubset(available):
            parser.error(f"Available cameras: {available}")
        source_hash = None
        if args.actions:
            actions = np.load(args.actions, allow_pickle=False)
            if (
                actions.ndim != 2
                or actions.shape[1:] != e.neutral.shape
                or not len(actions)
                or actions.dtype.kind not in "iuf"
                or not np.isfinite(actions).all()
            ):
                parser.error("invalid trajectory shape or values")
            source_hash = hashlib.sha256(args.actions.read_bytes()).hexdigest()
            if (
                args.hold_last
                and args.steps
                and len(actions) + args.hold_last > args.steps
            ):
                parser.error("The trajectory and explicit hold exceed --steps")
            if args.hold_last:
                actions = np.concatenate(
                    [actions, np.repeat(actions[-1:], args.hold_last, axis=0)]
                )
            if args.steps is not None:
                actions = actions[: args.steps]
        else:
            actions = [e.neutral] * (args.steps or 10)
        peak = deepest(e)
        first_success = None
        cumulative_reward = 0.0
        audit = None
        if args.audit_contacts or args.benchmark or args.max_penetration_mm is not None:
            from .contact_audit import ContactAudit

            audit = ContactAudit(e.model, e.data)
        diagnostics = {}
        hooks = pro_profile.guards(e) if args.pro_v4 else nullcontext()
        with hooks as report, audit.observe() if audit else nullcontext():
            for a in actions:
                if args.scripted:
                    a = e.scripted_action(obs)
                if args.guard_runtime_move or args.contact_guard:
                    try:
                        obs, reward, done, trunc, info = e.step(a)
                    except ClearanceRejected as exc:
                        if args.runtime_repair:
                            from .pro_adjust import retry

                            repaired_step = retry(e, a, args.runtime_repair)
                        else:
                            repaired_step = None
                        if repaired_step:
                            (obs, reward, done, trunc, info), move_change = (
                                repaired_step
                            )
                        else:
                            print(
                                json.dumps(
                                    {
                                        "suite": args.suite,
                                        "task": args.task,
                                        "episode": args.episode,
                                        "steps": e.steps,
                                        "runtime_move": e.runtime_move_check,
                                        **(
                                            {"integration_contacts": audit.summary()}
                                            if audit
                                            else {}
                                        ),
                                        **(
                                            {"contact_guard": e.contact_report}
                                            if args.contact_guard
                                            else {}
                                        ),
                                        "reason": str(exc),
                                        "rejected": True,
                                    },
                                    indent=2,
                                )
                            )
                            raise SystemExit(3) from exc
                else:
                    obs, reward, done, trunc, info = e.step(a)
                cumulative_reward += float(reward)
                if info.get("success") and first_success is None:
                    first_success = e.steps
                c = deepest(e)
                if c.get("depth_mm", 0) > peak.get("depth_mm", 0):
                    peak = c
                if done or trunc:
                    break
            if report:
                diagnostics = report(first_success is not None)
                diagnostics["reset_v4"] = e.clearance["reset_v4"]
        dst = args.out / f"{args.suite}-{args.task}-{args.episode}"
        if args.repair_dojo:
            dst = dst.with_name(dst.name + "-repaired")
        if args.repair_dishwasher:
            dst = dst.with_name(dst.name + "-local-goal")
        if args.extra_tools:
            dst = dst.with_name(dst.name + "-extra-tools")
        if args.compliant:
            dst = dst.with_name(dst.name + "-compliant")
        if args.appearance == "legacy":
            dst = dst.with_name(dst.name + "-legacy")
        if args.cloth in (
            "cotton",
            "sewn",
            "sewn_contact",
            "sewn_guard",
            "sewn_recovery",
            "sewn_strain",
            "sewn_panel",
            *SIZED,
        ):
            dst = dst.with_name(dst.name + f"-{args.cloth}")
        if args.cloth == "legacy":
            dst = dst.with_name(dst.name + "-legacy-cloth")
        if args.cloth == "panels":
            dst = dst.with_name(dst.name + "-panels")
        if args.r1_appearance in ("legacy", "asset"):
            dst = dst.with_name(dst.name + "-" + args.r1_appearance)
        if args.r1_fingers == "split":
            dst = dst.with_name(dst.name + "-split")
        if args.peer_fingers == "usd":
            dst = dst.with_name(dst.name + "-usd")
        if args.control != "baseline":
            dst = dst.with_name(dst.name + "-" + args.control)
        if args.physics != "baseline":
            dst = dst.with_name(
                dst.name
                + ("-published" if args.physics == "published" else "-materials")
            )
        if args.repair_clearance:
            dst = dst.with_name(
                dst.name
                + ("-strict-clearance" if args.strict_clearance else "-clearance")
            )
        if audit:
            dst = dst.with_name(dst.name + "-audit")
        if args.contact_guard:
            dst = dst.with_name(dst.name + "-contact-guard")
        if args.light_grasp:
            dst = dst.with_name(dst.name + "-light-grasp")
        if args.force_control:
            dst = dst.with_name(dst.name + "-force-control")
        if args.runtime_repair:
            dst = dst.with_name(dst.name + "-counterfactual-" + args.runtime_repair)
        if args.guard_runtime_move:
            dst = dst.with_name(dst.name + "-guard-move")
        if args.repair_metaworld:
            dst = dst.with_name(dst.name + "-metaworld-repaired")
        if args.repair_casa:
            dst = dst.with_name(dst.name + "-repaired")
        if args.scripted:
            dst = dst.with_name(dst.name + "-scripted")
        if args.repair_support:
            dst = dst.with_name(dst.name + "-support")
        if args.repair_occlusion:
            dst = dst.with_name(dst.name + "-occlusion")
        if args.renderer == "blender":
            dst = dst.with_name(dst.name + "-blender")
        if args.benchmark:
            dst = dst.with_name(
                dst.name
                + (
                    "-pro-v4"
                    if args.pro_v4
                    else "-lp50-reference"
                    if args.lp50_reference
                    else "-reset-v3"
                    if args.reset_v3
                    else "-support-v2"
                    if args.support_v2
                    else "-protocol-v1"
                )
            )
        if args.actions:
            dst = dst.with_name(dst.name + "-" + source_hash[:12])
        try:
            dst.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            dst = dst.with_name(dst.name + "-" + uuid.uuid4().hex[:12])
            dst.mkdir(parents=True, exist_ok=False)
        threshold = args.max_penetration_mm
        if args.suite == "dmc":
            peak.pop("normal_N", None)
        exceeded = audit.exceeds_depth(threshold, peak) if audit else False
        result = {
            "deepest_sampled_contact": peak,
            **diagnostics,
            "protocol": pro_profile.VERSION
            if args.pro_v4
            else "pro-counterfactual-" + args.runtime_repair
            if args.runtime_repair
            else "lp50-guarded-replay"
            if args.lp50_reference and args.guard_runtime_move
            else "lp50-v1-reference"
            if args.lp50_reference
            else "libero-reset-v3"
            if args.reset_v3
            else "libero-support-v2"
            if args.support_v2
            else "v1"
            if args.benchmark
            else "legacy",
            "source_sha256": source_hash,
            "requested_steps": args.steps,
            "supplied_steps": len(actions),
            "hold_last": args.hold_last,
            "run_id": dst.name,
            "max_observed_depth_mm": audit.peak_depth_mm(peak)
            if audit
            else peak.get("depth_mm", 0),
            **(
                {
                    "move_change": move_change,
                    "counterfactual_goal": first_success is not None,
                }
                if args.runtime_repair
                else {}
            ),
            "primary_metric": None
            if args.runtime_repair or args.pro_v4
            else "ever_success"
            if info.get("success") is not None
            else None,
            "primary_success": None
            if args.runtime_repair or args.pro_v4
            else (first_success is not None)
            if info.get("success") is not None
            else None,
            "stop_reason": "terminated" if done else "horizon" if trunc else "budget",
            **({"integration_contacts": audit.summary()} if audit else {}),
            **(
                {"contact_guard": e.contact_report, "light_grasp": args.light_grasp}
                if args.contact_guard
                else {}
            ),
            **(
                {"snag_events": e.touch.events, "snag_hold": e.touch.latched}
                if args.cloth
                in ("sewn_guard", "sewn_recovery", "sewn_strain", "sewn_panel", *SIZED)
                else {}
            ),
            **(
                {"runtime_move": e.runtime_move_check}
                if args.guard_runtime_move
                or (args.contact_guard and args.suite.startswith("pro_"))
                else {}
            ),
            **({"dojo_repair": repair} if args.repair_dojo else {}),
            "max_penetration_mm": threshold,
            "depth_limit_exceeded": exceeded,
            "instruction": getattr(e, "instruction", args.task),
            **({"clearance": e.clearance} if args.repair_clearance else {}),
            **({"casa_repairs": e.repairs} if args.repair_casa else {}),
            "task": args.task,
            "suite": args.suite,
            "episode": args.episode,
            "action_dim": int(e.neutral.size),
            "first_success_step": first_success,
            "ever_success": (first_success is not None)
            if info.get("success") is not None
            else None,
            "episode_return": cumulative_reward,
            **(
                {
                    "repair_metaworld": args.repair_metaworld,
                    "force_control": args.force_control,
                }
                if args.suite == "metaworld"
                else {}
            ),
            "final_success": bool(info["success"])
            if info.get("success") is not None
            else None,
            "terminated": bool(done),
            "policy": "upstream"
            if args.scripted
            else "replay"
            if args.actions
            else "neutral",
            "support_lifts_m": getattr(e, "shifts", {}),
            "occlusion": getattr(e, "occlusion", None),
            "control": e.control if hw or args.suite == "metaworld" else args.control,
            **({"peer_fingers": args.peer_fingers} if args.suite == "robodojo" else {}),
            **({"appearance": e.appearance} if arms else {}),
            "physics": e.physics if args.suite == "metaworld" else args.physics,
            **(
                {"masses": [], "controller_parameters": e.changes}
                if hw and native and args.suite != "robosuite"
                else {"masses": e.changes}
            ),
            **({"compliance": e.compliance} if args.compliant else {}),
            **(
                {"cloth": e.cloth}
                if args.task.startswith("fold_clothes") and args.suite == "robodojo"
                else {}
            ),
            "steps": e.steps,
            "reward": reward,
            "truncated": trunc,
            "info": info,
            "mujoco": mujoco.__version__,
        }
        if args.size and args.renderer == "blender":
            from .blender import render_views

            cameras = {
                cam: native_tasks.camera(args.suite, e, cam) if native else cam
                for cam in args.camera or e.cameras
            }
            with (
                e.visual_state()
                if isinstance(e, native_tasks.gym_tasks.Robotics)
                else nullcontext()
            ):
                frames, metadata = render_views(
                    e,
                    cameras,
                    args.size,
                    args.size,
                    samples=args.samples or 16,
                    save_blend=dst / "scene.blend" if args.save_blend else None,
                )
            for name, frame in frames.items():
                if isinstance(e, Libero):
                    frame = e.postprocess(name, frame)
                Image.fromarray(frame).save(dst / f"{name}.png")
            result["renderer"] = "Blender Cycles CPU"
            result["blender"] = metadata
        elif args.size:
            for cam in args.camera or e.cameras:
                view = (
                    native_tasks.camera(args.suite, e, cam)
                    if args.suite == "metaworld"
                    else cam
                )
                Image.fromarray(e.render(view, args.size)).save(dst / f"{cam}.png")
            from OpenGL import GL

            result["renderer"] = GL.glGetString(GL.GL_RENDERER).decode()
        report = json.dumps(
            native_tasks.gym_tasks._json(result), indent=2, allow_nan=False
        )
        (dst / "result.json").write_text(report + "\n")
        print(report)
        if exceeded:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
