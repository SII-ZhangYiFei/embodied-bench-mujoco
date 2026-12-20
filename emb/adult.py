"""Off-benchmark, flat adult S long sleeve for the dual X5 workspace."""

from dataclasses import dataclass

import numpy as np

# STTU199 size S in metres, garment dimensions measured flat.
CHEST = 0.495
LENGTH = 0.69
SLEEVE = 0.63
HALF_SPAN = 0.65
BASE_X, BASE_Y = 0.405, -0.21
TABLE = (1.8, 1.30)
TABLE_Z = 0.765
# A wider, five-point cuff directed diagonally down the outside of the body.
CUFF_OUT = (HALF_SPAN, LENGTH / 2 - np.sqrt(SLEEVE**2 - (HALF_SPAN - CHEST / 2) ** 2))
CUFF_IN = (0.55, -0.206)
BASE_GSM = 180
REFERENCE = "adult_ref"
RANDOMIZED = ("adult_fine_220", "adult_strain", "adult_guard", REFERENCE)
FINE = (
    "adult_strain",
    "adult_guard",
    REFERENCE,
    "adult_fine",
    "adult_fine_2n",
    "adult_fine_8n",
    "adult_fine_220",
    "adult_fine_260",
    "adult_fine_320",
    "adult_release",
)
ADULT = ("adult", *FINE)
SMALL = ("small_2n", "small_4n", "small_220", "small_260", "small_320")
SIZED = (*ADULT, *SMALL)


@dataclass(frozen=True)
class Fabric:
    gsm: int
    effort: float

    @property
    def THICKNESS(self):
        # Constant bulk density / modulus sensitivity, not a measured fabric.
        return 0.0006 * self.gsm / BASE_GSM

    @property
    def BENDING(self):
        return 5.5e-6 * (self.gsm / BASE_GSM) ** 3

    RADIUS = 0.0012


def fabric(name):
    if name not in SIZED:
        raise ValueError(name)
    if name in RANDOMIZED:
        return Fabric(220, 4.0)
    suffix = name.split("_")[-1]
    return Fabric(
        int(suffix) if suffix.isdigit() else BASE_GSM,
        {"2n": 2.0, "8n": 8.0, "4n": 4.0}.get(suffix, 8.0 if name in SMALL else 4.0),
    )


def markers():
    out = {}
    for sign, side in [(-1, "left"), (1, "right")]:
        for k, p in {
            "sleeve": np.mean([CUFF_OUT, CUFF_IN], axis=0),
            "hem": (CHEST / 2 - 0.010, -LENGTH / 2 + 0.010),
            "chest": (0.235, 0.1),
            "shoulder": (CHEST / 2 - 0.010, LENGTH / 2 - 0.010),
        }.items():
            out[f"{side}_{k}"] = np.array([sign * p[0], p[1]])
    return out


def pose(seed):
    """Layout zero is centered. Positive seeds draw translation (m) and yaw (rad)."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    if not seed:
        return np.zeros(2), 0.0
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.uniform(-0.015, 0.015, 2), float(np.deg2rad(rng.uniform(-2.0, 2.0)))


def layout_bytes(task, episode, cloth):
    """Bind seeded shirt poses to layout 0, including the pose in the trace hash."""
    import json

    from .assets import layout

    if cloth not in RANDOMIZED or episode == 0:
        return layout(task, episode).read_bytes()
    shift, angle = pose(episode)
    base = json.loads(layout(task, 0).read_bytes())
    base["_adult_seed"] = episode
    base["_adult_pose"] = [*shift, angle]
    return json.dumps(base, separators=(",", ":"), sort_keys=True).encode()


def pattern(name="adult", seed=0):
    from .sewn import panels

    m = markers()
    if name not in ADULT:
        raise ValueError(name)
    # Keep the node budget and the four openings. Concentrate three rows
    # at the hem and four intervals at each cuff for pad contact.
    low = -LENGTH / 2
    rows = np.r_[
        low,
        low + 0.018,
        low + 0.036,
        np.linspace(low + 0.054, 0.115, 6),
        np.linspace(0.115, LENGTH / 2, 5)[1:],
    ]
    stations = np.r_[np.linspace(0, 0.88, 7)[1:], 0.91, 0.94, 0.97, 1.0]
    p, t = panels(
        m,
        CHEST / 2,
        -LENGTH / 2,
        LENGTH / 2,
        cuff_vector=(np.array(CUFF_OUT) - CUFF_IN) / 2,
        neck=(0.078, 0.022),
        rows=rows if name in FINE else None,
        stations=stations if name in FINE else None,
    )
    p[:, 2] += TABLE_Z + 0.013
    tags = {
        name: int(np.argmin(np.linalg.norm(p[:, :2] - x, axis=1)))
        for name, x in m.items()
    }
    shift, angle = pose(seed)
    axes = np.eye(2)
    if seed:
        c, s = np.cos(angle), np.sin(angle)
        axes = np.array([[c, -s], [s, c]])
        p[:, :2] = p[:, :2] @ axes.T + shift
    return p, t, tags, axes


def allowances(p, faces):
    """Nodal extra area for turnbacks and seam allowances. Not another collision skin."""

    def outline(piece):
        e, c = np.unique(
            np.sort(
                np.vstack([piece[:, [0, 1]], piece[:, [1, 2]], piece[:, [2, 0]]]),
                axis=1,
            ),
            axis=0,
            return_counts=True,
        )
        return set(map(tuple, e[c == 1]))

    front, back = (outline(x) for x in np.split(faces, 2))
    # Each stitched seam carries two 6 mm seam allowances. Each open
    # panel edge carries a single 15 mm return, including the bound neckline.
    area = np.zeros(len(p))
    seams = front & back
    for a, b in sorted(front | back):
        width = 0.012 if (a, b) in seams else 0.015
        area[[a, b]] += width * np.linalg.norm(p[a] - p[b]) / 2
    return area


def weights(p, t, name):
    from .cotton import masses

    material = fabric(name)
    base = masses(p, t, layers=1)
    if name in SMALL:
        return base * (material.gsm / BASE_GSM)
    return (base / BASE_GSM + allowances(p, t) / 1000) * material.gsm


def workspace(world):
    box = world.find("geom[@name='table']")
    half_z = float(box.get("size").split()[2])
    box.set("size", f"{TABLE[0] / 2} {TABLE[1] / 2} {half_z}")
    box.set("pos", f"0 0 {TABLE_Z - half_z}")
    for side, sign in [("left", -1), ("right", 1)]:
        base = world.find(f"body[@name='{side}_base']")
        base.set("pos", f"{sign * BASE_X} {BASE_Y} {TABLE_Z}")
    cam = world.find("camera[@name='cam_head']")
    cam.set("pos", "0 0 1.84")
    cam.set("euler", "0 0 0")
    cam.set("fovy", "74")
    world.find("camera[@name='agentview']").set("pos", "0 -1.28 2.11")
