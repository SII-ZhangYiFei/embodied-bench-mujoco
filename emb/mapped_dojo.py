"""Explicit MuJoCo approximation of published RoboDojo physics."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .assets import REV, layout
from .dojo import RoboDojo
from .dojo_assets import folder

ISAAC_REPORT = Path(__file__).resolve().parents[1] / "docs/physics/dojo-cloth-mass.json"


def _isaac_mass(task, episode):
    """Use only the observed PhysX mass, tied to the exact layout and source USD."""
    record = json.loads(ISAAC_REPORT.read_text())
    if (task, episode, REV) != (
        record["task"],
        record["episode"],
        record["asset_revision"],
    ):
        raise ValueError("Isaac mass is only verified for fold_clothes layout 0")
    raw = layout(task, episode).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["layout_sha256"]:
        raise ValueError("Isaac mass layout mismatch")
    garment = json.loads(raw)["Garment"]["Top_Long"][0]
    usd = folder("Garment", garment) / "object.usdz"
    if hashlib.sha256(usd.read_bytes()).hexdigest() != record["usd_sha256"]:
        raise ValueError("Isaac mass USD mismatch")
    return record["runtime"][0]["total_kg"]


class MappedDojo(RoboDojo):
    """Keep the published rigid mapping and apply garment-only gravity scaling."""

    def __init__(self, task, *, mass="layout", hardware_control=False):
        if mass not in ("layout", "isaac"):
            raise ValueError("Expected mass=layout or isaac")
        if mass == "isaac" and task != "fold_clothes":
            raise ValueError("Isaac mass is only verified for fold_clothes layout 0")
        self.mass_source = mass
        super().__init__(
            task,
            physics="published",
            control="baseline",
            cloth="flex",
            hardware_control=hardware_control,
        )

    def reset(self, episode=0):
        measured = (
            _isaac_mass(self.task, episode) if self.mass_source == "isaac" else None
        )
        rebuild = episode != self.episode
        obs = super().reset(episode)
        if self.task not in ("fold_clothes", "fold_clothes_random"):
            return obs
        desc = json.loads(layout(self.task, episode).read_text())
        self.garment = desc["Garment"]["Top_Long"][0]["physics"]
        scale = self.garment["particle_material"].get("gravity_scale", 1.0)
        m = self.model
        ids = m.flex_vertbodyid
        if m.nflex != 1 or not m.ngravcomp or np.any(m.body_dofnum[ids] != 3):
            raise RuntimeError(
                "Expected movable garment vertices and active X5 gravity compensation"
            )
        if measured is not None and rebuild:
            # Match the sum before the first integration step. Recompute constant
            # quantities in scratch data so the robot's reset state stays intact.
            ratio = measured / m.body_mass[ids].sum()
            m.body_mass[ids] *= ratio
            m.body_inertia[ids] *= ratio
            mujoco.mj_setConst(m, mujoco.MjData(m))
        # Negative compensation adds gravity to cloth only. X5 keeps gravcomp=1.
        m.body_gravcomp[ids] = 1.0 - scale
        mujoco.mj_forward(m, self.data)
        return self.observe()

    def mapping_report(self):
        """Read the compiled model after reset. The source table and garment differ."""
        m = self.model
        result = {
            "task": self.task,
            "episode": self.episode,
            "asset_revision": REV,
            "engine": "MuJoCo " + mujoco.__version__,
            "native": False,
            "control": self.control,
            "physics": self.physics,
            "timestep_s": m.opt.timestep,
            "table_geom_friction": float(m.geom("table").friction[0]),
            "x5_kp": m.actuator_gainprm[:16, 0].tolist(),
            "x5_kd": (-m.actuator_biasprm[:16, 2]).tolist(),
            "x5_effort_range": m.actuator_forcerange[:16].tolist(),
            "unmatched": [
                "PhysX contact law and solver",
                "integration timestep",
                "collision shapes",
                "hard joint velocity limit",
                "upstream task logic",
            ],
        }
        if hasattr(self, "garment"):
            ids = m.flex_vertbodyid
            result["source_garment"] = self.garment
            result["mass_source"] = self.mass_source
            result["mass_note"] = (
                "Isolated Isaac Sim 5.1 cloth tensor sum, anomalously high. Only total mass is matched."
                if self.mass_source == "isaac"
                else "Nominal layout mass. Upstream passes particle_mass to SingleClothPrim. See docs/validation.md."
            )
            result["mapped_garment"] = {
                "vertices": m.nflexvert,
                "total_mass_kg": float(m.body_mass[ids].sum()),
                "gravity_m_s2": (
                    m.opt.gravity * (1 - m.body_gravcomp[ids[0]])
                ).tolist(),
                "flex_friction": float(m.flex_friction[0, 0]),
                "radius_m": float(m.flex_radius[0]),
            }
            result["unmatched"].extend(
                [
                    "USD mesh and initial pose",
                    "particle mass distribution",
                    "spring stiffness and damping",
                    "particle contact, friction and adhesion",
                ]
            )
        return result
