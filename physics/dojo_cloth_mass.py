"""Isolate one RoboDojo garment in an existing Isaac Sim 5.1 GPU environment.

No task runner, table, robot or visual material is needed. Uses local inputs only.
Run with the Isaac Python interpreter, outside the MuJoCo environment.
"""

import argparse
import hashlib
import json
import os
import runpy
import sys
from importlib.metadata import version
from pathlib import Path

from emb import CACHE
from emb.assets import REV, ROOT, layout
from emb.original import UPSTREAM
from physics.garment_mass import mass_config, point_count

GARMENT = CACHE / "dojo/env/scene_manager/objects/garment.py"
GARMENT_SHA = "85f38bd85b52da8dd2ce34ce3692d45848016a9f0f14ecf13114705d4a1ff46a"
DT = 0.004


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(cfg, usd):
    import torch
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import get_current_stage
    from omegaconf import OmegaConf
    from pxr import UsdPhysics

    if digest(GARMENT) != GARMENT_SHA:
        raise ValueError(f"Expected RoboDojo {UPSTREAM} garment.py")
    garment_class = runpy.run_path(str(GARMENT))["GarmentObject"]
    world = World(
        stage_units_in_meters=1.0,
        physics_dt=DT,
        rendering_dt=DT,
        backend="torch",
        device="cuda:0",
    )
    stage = get_current_stage()
    obj = garment_class(
        prim_path="/World/envs/env_0/Garment/Top_Long/target",
        usd_path=str(usd.resolve()),
        inst_config=OmegaConf.create({**cfg, "visual": {}}),
        env_origin=torch.zeros(3, device="cuda:0"),
        default_pos=cfg["default_pos"],
        default_ori=cfg["default_ori"],
        scale=cfg["scale"],
    )
    prim = stage.GetPrimAtPath(obj.mesh_prim_path)
    kg = UsdPhysics.GetStageKilogramsPerUnit(stage)
    report = {
        "usd_points": len(prim.GetAttribute("points").Get()),
        "kg_per_unit": kg,
        "usd_mass_kg_before_reset": UsdPhysics.MassAPI(prim).GetMassAttr().Get() * kg,
        "runtime": [],
    }
    world.reset()
    obj.initialize()
    view = obj._cloth_prim_view
    for step in range(4):
        if step:
            world.step(render=False)
        if not (world.is_playing() and view.is_physics_handle_valid()):
            raise RuntimeError("No live particle cloth view")
        # Read the active PhysX tensor directly. No USD fallback is allowed here.
        masses = view._physics_view.get_masses().double() * kg
        if not masses.is_cuda or masses.shape[0] != 1 or not torch.all(masses > 0):
            raise RuntimeError("Expected a single live cloth with positive GPU masses")
        report["runtime"].append(
            {
                "steps_after_reset": step,
                "particle_count": masses.numel(),
                "min_kg": masses.min().item(),
                "max_kg": masses.max().item(),
                "total_kg": masses.sum().item(),
                "mean_vz_m_s": view.get_velocities()[0, :, 2].double().mean().item(),
            }
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu", type=int, default=0, help="Physical GPU index in PCI bus order"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--mode",
        choices=["upstream", "layout", "earth"],
        default="upstream",
        help="layout distributes the declared mass across USD points, earth also restores 1 g",
    )
    parser.add_argument(
        "--task",
        choices=["fold_clothes", "fold_clothes_random"],
        default="fold_clothes",
    )
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]  # Do not pass probe options to Kit.
    if args.gpu < 0:
        parser.error("Choose a nonnegative GPU index")
    if not version("isaacsim").startswith("5.1."):
        raise RuntimeError("Requires an existing Isaac Sim 5.1 installation")
    path = layout(args.task, args.episode)
    cfg = json.loads(path.read_text())["Garment"]["Top_Long"][0]
    usd = (
        ROOT
        / "Object/RoboDojo/Garment/Top_Long"
        / f"{cfg['category_idx']:05d}"
        / "object.usdz"
    )
    result = {
        "scope": "isolated garment without visual material, robot or table",
        "task": args.task,
        "episode": args.episode,
        "isaacsim": version("isaacsim"),
        "source": UPSTREAM,
        "asset_revision": REV,
        "layout_sha256": digest(path),
        "usd_sha256": digest(usd),
        "dt_s": DT,
        "layout_mass_kg": cfg["physics"]["mass"],
        "configured_particle_mass_kg": cfg["physics"]["garment_config"][
            "particle_mass"
        ],
        "gravity_scale": cfg["physics"]["particle_material"]["gravity_scale"],
    }
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "active_gpu": args.gpu,
            "physics_gpu": 0,
            "multi_gpu": False,
            "create_new_stage": True,
            "extra_args": [
                "--/app/extensions/registryEnabled=false",
                "--/app/analytics/enabled=false",
            ],
        }
    )
    try:
        if args.mode != "upstream":
            n = point_count(usd)
            cfg = mass_config(cfg, n, earth=args.mode == "earth")
            result.update(
                mode=args.mode,
                applied_particle_mass_kg=cfg["physics"]["garment_config"][
                    "particle_mass"
                ],
                applied_gravity_scale=cfg["physics"]["particle_material"][
                    "gravity_scale"
                ],
            )
        result.update(measure(cfg, usd))
        if args.mode != "upstream":
            if result["usd_points"] != n or result["kg_per_unit"] != 1:
                raise RuntimeError("Unexpected point count or stage units")
            for row in result["runtime"]:
                if abs(row["total_kg"] / result["layout_mass_kg"] - 1) > 0.001:
                    raise RuntimeError("Runtime mass differs by more than 0.1%")
        report = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(report)
        print(report, flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
