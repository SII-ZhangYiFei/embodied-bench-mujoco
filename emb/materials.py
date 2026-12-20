"""Opt-in mass and sliding friction priors. See docs/validation.md."""

import re

import mujoco as mj
import numpy as np

# Nominal mass in grams of an analogous object. Preserve each model's inertia shape.
GRAMS = {
    "akita_black_bowl": 147,
    "white_bowl": 147,
    "porcelain_mug": 118,
    "red_coffee_mug": 118,
    "white_yellow_mug": 118,
    "glazed_rim_porcelain_ramekin": 118,
    "alphabet_soup": 349,
    "tomato_sauce": 349,
    "chocolate_pudding": 187,
    "plate": 180,
    "wine_bottle": 300,
    "chefmate_8_frypan": 400,
    "basket": 180,
    "moka_pot": 300,
    "wooden_tray": 300,
    "black_book": 220,
    "yellow_book": 160,
    "black_bowl": 147,
    "white_bottle": 300,
    "bigger_akita_black_bowl": 147 * 1.5**3,
    "bigger_alphabet_soup": 349 * 1.5**3,
    "bag_of_yeast": 7,
    "bottle_of_alfredo_sauce": 340,
    "bottle_of_antihistamines": 45,
    "bottle_of_aspirin": 50,
    "bottle_of_baby_oil": 200,
    "bottle_of_barbecue_sauce__2": 300,
    "box_of_shampoo__1": 250,
    "box_of_vegetable_juice__1": 250,
    "box_of_yogurt__1": 125,
    "boxed_ink_cartridge__3": 50,
    "can_of_sardines": 120,
    "can_of_soda__1": 355,
    "canned_food__1": 349,
}
DENSITY = {
    "cream_cheese": 1000,
    "butter": 910,
    "cookies": 350,
    "milk": 1030,
    "orange_juice": 1040,
    "ketchup": 1050,
    "bbq_sauce": 1050,
    "salad_dressing": 950,
    "new_salad_dressing": 950,
}


def apply(m, d, targets=None, scale=None):
    changes = []
    active = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    for g in np.flatnonzero(active):
        body = m.body(m.geom_bodyid[g]).name
        if (targets is None and "finger" in body) or (
            targets is not None
            and body.endswith(("_link7", "_link8"))
            and m.geom_priority[g] == 1
        ):
            m.geom_friction[g, 0] = 0.5
        elif m.geom(g).name == "table" or body.removesuffix("_col") in {
            "table",
            "floor",
            "living_room_table",
            "kitchen_table",
            "study_table",
            "coffee_table",
        }:
            m.geom_friction[g, 0] = 0.3
    for b in m.jnt_bodyid[m.jnt_type == mj.mjtJoint.mjJNT_FREE]:
        name = m.body(b).name
        ids = m.body_rootid == b
        gids = ids[m.geom_bodyid] & active
        mass = float(m.body_mass[ids].sum())
        key = re.sub(r"_(?:occluder_)?\d+_main$", "", name)
        if key not in GRAMS and key not in DENSITY:
            key = re.sub(r"^(?:green|blue|yellow|red)_", "", key)
        new = mass
        reason = "retained"
        if targets is not None:
            if name not in targets:
                continue
            category = targets[name]["category"]
            masses = {
                "sphere": 720 * 4 * np.pi * 0.005**3 / 3,
                "key": 0.012,
                "test_tube": 0.015,
                "coin": 0.007,
                "pen": 0.012,
                "oil_pen": 0.025,
                "pen_holder": 0.160,
                "cup": 0.090,
                "mug": 0.118,
                "egg": 0.056699,
            }
            if category in (
                "plus",
                "minus",
                "multiplication",
                "division",
                "equal",
                "block",
            ) and not targets[name].get("group"):
                masses[category] = float(
                    720
                    * sum(
                        mesh_volume(m, m.geom_dataid[g]) for g in np.flatnonzero(gids)
                    )
                )
            if category == "small_cube":
                from .dojo_assets import dimensions, folder

                masses[category] = float(
                    720
                    * np.prod(
                        dimensions(folder("Rigid", targets[name]))
                        * targets[name]["scale"]
                    )
                )
            if category == "sphere":
                # 10 mm balls otherwise penetrate the 4 mm cup base on impact.
                m.geom_priority[gids] = 1
                m.geom_solref[gids] = [0.003, 1]
                m.geom_solimp[gids, :3] = [0.95, 0.99, 0.001]
            if category in masses:
                new = masses[category]
                reason = "class prior"
            elif category == "stackingblocks":
                # Extrusion area less the through hole. Star treated as a disk fraction.
                j = targets[name]["category_idx"]
                area = [
                    0.65 * np.pi * 0.028**2,
                    0.0576**2,
                    0.0288 * 0.0576,
                    np.pi * 0.0277**2,
                ][j]
                new = 720 * 0.0129 * (area - np.pi * 0.0055**2)
                reason = "beech plate proxy"
            elif category == "matryoshka_dolls":
                # Approximate a hollow wooden shell using a prolate ellipsoid.
                from .dojo_assets import dimensions, folder

                r = (
                    dimensions(folder("Rigid", targets[name]))
                    * targets[name]["scale"]
                    / 2
                )
                new = 4 * np.pi / 3 * 720 * (np.prod(r) - np.prod(r - 0.003))
                reason = "beech shell 3 mm proxy"
            elif category == "bowl":
                new = 0.147
                reason = "YCB bowl"
            elif category == "bottle":
                new = 0.035
                reason = "empty PET proxy"
            elif category == "number":
                new = 0.018
                reason = "small digit proxy"
            elif np.all(m.geom_type[gids] == mj.mjtGeom.mjGEOM_BOX):
                new = 720 * 8 * np.prod(m.geom_size[gids], axis=1).sum()
                reason = "beech proxy"
        elif key in GRAMS:
            new = GRAMS[key] * 0.001 * (scale or {}).get(name, 1) ** 3
            reason = "class prior"
        elif key in DENSITY:
            new = mass * DENSITY[key] / 100
            reason = "density ratio"
        if not new > 0 or not mass > 0:
            raise ValueError(name)
        m.body_mass[ids] *= new / mass
        m.body_inertia[ids] *= new / mass
        m.geom_friction[gids, 0] = 0.3
        changes.append(
            {
                "body": name,
                "baseline_g": mass * 1000,
                "reference_g": float(new * 1000),
                "basis": reason,
            }
        )
    # MuJoCo recomputes constants using qpos0 and mutates the scratch state.
    mj.mj_setConst(m, mj.MjData(m))
    return changes


def mesh_volume(m, j):
    """Volume enclosed by a consistently oriented triangle mesh, m³."""
    a = m.mesh_vertadr[j]
    v = m.mesh_vert[a : a + m.mesh_vertnum[j]].astype(float)
    b = m.mesh_faceadr[j]
    tri = m.mesh_face[b : b + m.mesh_facenum[j]]
    return abs(np.linalg.det(v[tri]).sum()) / 6
