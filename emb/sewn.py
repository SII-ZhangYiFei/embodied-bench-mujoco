"""Cut and join two jersey panels, with a front scoop and four open rims."""

import itertools

import numpy as np

GAP = 0.0026
RADIUS = 0.0012
THICKNESS = 0.0006
BENDING = 5.5e-6


def panels(
    markers,
    w,
    y0,
    y1,
    *,
    cuff_vector=(0.027, 0.026),
    neck=(0.036, 0.01),
    rows=None,
    stations=None,
):
    """Return rest vertices and faces in garment coordinates, front faces first.

    Stitching is permanent: both pieces use the same nodes along each sewn
    edge. Free edges at both cuffs, neckline and hem remain independent.
    """
    x = np.linspace(-w, w, 11)
    y = np.linspace(y0, y1, 13) if rows is None else rows
    if stations is None:
        stations = np.linspace(0, 1, 11)[1:]
    xy = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2).tolist()
    body = np.arange(len(xy)).reshape(len(y), len(x))
    faces = []

    def strip(a, b):
        for i in range(len(a) - 1):
            faces.extend([[a[i], b[i], b[i + 1]], [a[i], b[i + 1], a[i + 1]]])

    for a, b in itertools.pairwise(body):
        strip(b, a)
    seam = set(body[-1, [0, 1, 2, 3, 7, 8, 9, 10]])
    for sign, side in [(-1, "left"), (1, "right")]:
        col = body[:, 0 if sign < 0 else -1]
        seam.update(col[:-4])
        prev = col[-5:]
        start = np.asarray(xy)[prev]
        end = markers[side + "_sleeve"] + np.linspace(-1, 1, len(prev))[:, None] * [
            cuff_vector[0] * sign,
            cuff_vector[1],
        ]
        for alpha in stations:
            row = np.arange(len(xy), len(xy) + len(prev))
            xy.extend((1 - alpha) * start + alpha * end)
            seam.update((row[0], row[-1]))
            strip(*([prev, row] if sign > 0 else [row, prev]))
            prev = row
    front = np.c_[xy, np.full(len(xy), GAP / 2)]
    back = front.copy()
    back[:, 2] *= -1
    # Keep both shoulder seams coincident. Fade the scoop into the chest.
    for panel, depth in [(front, neck[0]), (back, neck[1])]:
        for a, row in zip(np.linspace(0.25, 1, 4), body[-4:]):
            panel[row[4:7], 1] -= depth * a * np.array([0.74, 1, 0.74])
    front[list(seam), 2] = 0
    free = np.setdiff1d(np.arange(len(xy)), list(seam))
    ids = np.arange(len(xy))
    ids[free] = len(xy) + np.arange(len(free))
    faces = np.array(faces)
    return np.vstack([front, back[free]]), np.vstack([faces, ids[faces[:, ::-1]]])


def contact_model(xml, *, strain=False, panels=False, jersey=False):
    """Add a collision-only wire mesh sharing the panel's vertex bodies.

    MuJoCo skips self-contact between triangles that share even one vertex.
    Their opposite edges can be disjoint and cross when the two panels form
    a tight hinge. Give the edges a second, thinner contact envelope, which
    only collides with itself. The optional strain model adds tension-only
    limits on the binding independently of this collision mesh.
    """
    import warnings

    import mujoco as mj

    spec = mj.MjSpec.from_string(xml)
    (shirt,) = spec.flexes
    if shirt.dim != 2 or shirt.name != "shirt":
        raise ValueError("Expected one triangulated shirt")
    faces = np.array(shirt.elem).reshape(-1, 3)
    half_edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges, counts = np.unique(np.sort(half_edges, axis=1), axis=0, return_counts=True)
    if strain or panels or jersey:
        from .sewn_strain import hems

        hems(spec, shirt, edges, counts, panels=panels, jersey=jersey)
    mask = 4
    spec.add_flex(
        name="shirt_edges",
        dim=1,
        radius=THICKNESS / 2,
        vertbody=list(shirt.vertbody),
        elem=edges.ravel().tolist(),
        contype=mask,
        conaffinity=mask,
        selfcollide=shirt.selfcollide,
        friction=shirt.friction.tolist(),
        solref=shirt.solref.tolist(),
        rgba=[0, 0, 0, 0],
    )
    with warnings.catch_warnings():
        # The proxy shares all its DOFs with the primary constrained surface.
        warnings.filterwarnings(
            "ignore",
            message="flex 'shirt_edges' is not rigid and has no equality constraints or passive forces",
            category=UserWarning,
        )
        model = spec.compile()
    if (
        np.any((model.geom_contype | model.geom_conaffinity) & mask)
        or (model.flex_contype[0] | model.flex_conaffinity[0]) & mask
    ):
        raise ValueError("Collision mask reserved for the shirt edge mesh is in use")
    return model
