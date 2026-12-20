"""Unilateral extension resistance on the fabric and finished edges of a sewn shirt."""

import numpy as np

EASE = 0.26
PANEL_EASE = 0.35
RESPONSE_S = 0.001
IMPEDANCE = 0.985

# Sensitivity settings for the adult jersey experiment, not measured elongation
# limits. The solver still permits extension beyond these engagement points.
JERSEY_EASE = 0.20
JERSEY_BINDING_EASE = 0.18


def binding_mask(edges, counts):
    """Identify all edges entirely inside the first ring around an opening."""
    rim = edges[counts == 1]
    # Model a binding one mesh cell wide. Reinforcing only the boundary
    # shifts the strain to the first row of unreinforced inner stitches.
    vertices = np.unique(edges[np.isin(edges, rim).any(axis=1)])
    return np.isin(edges, vertices).all(axis=1)


def hems(spec, shirt, edges, counts, *, panels=False, jersey=False):
    """Add massless, tension-only reinforcement on open rims, including the cuffs.

    Travel is relative to each individual cut length. The underlying fabric
    supplies elasticity at smaller strain and all bending/contact response.
    """
    binding = binding_mask(edges, counts)
    selected = np.arange(len(edges)) if panels or jersey else np.flatnonzero(binding)
    vertices = np.unique(edges[selected])
    bodies = {i: spec.body(shirt.vertbody[i]) for i in vertices}
    for i, body in bodies.items():
        body.add_site(name=f"hem_{i}", size=[1e-5, 0, 0], rgba=[0, 0, 0, 0])
    for i in selected:
        a, b = edges[i]
        if jersey:
            ease = JERSEY_BINDING_EASE if binding[i] else JERSEY_EASE
        else:
            ease = EASE if binding[i] else PANEL_EASE
        rest = np.linalg.norm(bodies[a].pos - bodies[b].pos)
        hem = spec.add_tendon(
            name=f"hem_{a}_{b}",
            limited=True,
            range=[0, rest * (1 + ease)],
            solref_limit=[RESPONSE_S, 1.0],
            solimp_limit=[IMPEDANCE, IMPEDANCE, 0.001, 0.5, 2],
            width=1e-5,
            rgba=[0, 0, 0, 0],
        )
        hem.wrap_site(f"hem_{a}")
        hem.wrap_site(f"hem_{b}")
