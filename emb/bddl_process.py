"""Reduced BDDL material and appliance dynamics driven by MuJoCo observations.

Quantities are fractions of a nominal serving per substance, not SI volumes.
No transition reads the task name, requested result, reward or success value.
"""

import json
from collections import Counter, defaultdict, deque
from functools import cache
from itertools import permutations

import mujoco as mj
import numpy as np

from . import bddl_products as products
from .bddl_fabric import envelope, object_id
from .bddl_fabric import pair as contact_pair
from .behavior import BDDL
from .formula import referenced

DB = BDDL / "generated_data"
FLUID = {"contains", "filled", "covered", "saturated"}
THERMAL = {"cooked", "frozen", "hot"}
APPLIANCES = {
    "washer",
    "clothes_dryer",
    "dishwasher",
    "blender",
    "coffee_maker",
    "electric_mixer",
    "food_processor",
    "waffle_iron",
    "rice_cooker",
}
WATER = "water.n.06"
# Additional local appliance models. Public annotations only flag these as
# switchable. Temperatures are effective set points, not device measurements.
EXTRA_HEAT = {"rice_cooker.n.01": 105.0, "waffle_iron.n.01": 160.0}
SIZE = {
    "icetray": (0.24, 0.14, 0.055),
    "rice_cooker": (0.33, 0.32, 0.285),
    "hot_tub": (1.6, 1.6, 0.78),
    "chlorine__bottle": (0.096, 0.096, 0.253),
    "kettle": (0.19, 0.19, 0.185),
    "parer": (0.19, 0.024, 0.018),
    "stove": (0.76, 0.62, 0.85),
    "mug": (0.096, 0.096, 0.11),
    "cookie_sheet": (0.41, 0.29, 0.018),
    "saucepan": (0.215, 0.215, 0.13),
    "saucepot": (0.235, 0.235, 0.145),
    "wok": (0.32, 0.32, 0.108),
}


def attributes(syn):
    p = annotations().get(syn, {})
    if syn not in EXTRA_HEAT:
        return p
    return {
        **p,
        "heatSource": {
            "requires_toggled_on": True,
            "requires_closed": False,
            "requires_inside": True,
            "temperature": EXTRA_HEAT[syn],
        },
    }


@cache
def annotations():
    return json.loads((DB / "propagated_annots_params.json").read_text())


def materials(scope):
    return {n for n, s in scope.items() if "substance" in annotations().get(s, {})}


@cache
def catalogue():
    rules = []
    for name in (
        "heat_cook",
        "substance_cooking",
        "substance_watercooking",
        "melting",
        "mixing_stick",
        "single_toggleable_machine",
        "slicing",
        "dicing",
    ):
        for r in json.loads((DB / f"transition_map/tm_jsons/{name}.json").read_text()):
            if not r["output_synsets"] or len(r["output_synsets"]) != 1:
                continue
            out = next(iter(r["output_synsets"]))
            if any(
                k not in ("cooked", "covered", "ontop")
                for states in (r.get("input_states") or {}).values()
                for k, _ in states
            ):
                continue
            rules.append((name, r, out))
    # A separate, labeled approximation permits dissolving salt in water
    # without requiring the upstream stove + stockpot recipe.
    rules.append(
        (
            "dissolve",
            {
                "input_synsets": {"water.n.06": 1, "salt.n.02": 1},
                "output_synsets": {"seawater.n.01": 1},
                "rule_name": "local_saline",
            },
            "seawater.n.01",
        )
    )
    return rules


def possible(scope, positive, specs):
    """Forward closure filters recipes with unavailable inputs or devices."""
    have = {scope[n] for n, d in specs.items() if not d.get("reserved")}
    have.update(scope[x[2]] for x in positive if x[0] in FLUID | {"insource"})
    if "washer.n.03" in have:
        have.add(WATER)
    kinds = {k for syn in have for k in attributes(syn)}
    chosen = {}
    while True:
        start = len(have)
        for name, r, out in catalogue():
            if (
                not r["input_synsets"].keys() <= have
                or not r.get("machine", {}).keys() <= have
                or not r.get("heat_source", {}).keys() <= have
                or not r.get("container", {}).keys() <= have
            ):
                continue
            if name in ("slicing", "dicing") and not {"slicer", "slicingTool"} & kinds:
                continue
            if (
                name in ("substance_cooking", "substance_watercooking", "melting")
                and "heatSource" not in kinds
            ):
                continue
            if name == "mixing_stick" and "mixingTool" not in kinds:
                continue
            have.add(out)
            chosen[(name, r["rule_name"])] = (name, r, out)
        if len(have) == start:
            break
    return have, list(chosen.values())


def prepare(specs, scope, facts, positive, unknown, initial_issues):
    target_ops = {f[0] for f in facts}
    if not (target_ops | initial_issues) & (
        THERMAL | FLUID | {"insource", "real", "future"}
    ):
        return
    ann = annotations()
    mats = materials(scope)
    available, rules = possible(scope, positive, specs)
    future = {a[1] for a in positive if a[0] == "future"}
    if all(scope[n] in available for n in future):
        outputs = {}
        for n in sorted(future - mats):
            syn = scope[n]
            size, mass = (
                ([0.032, 0.032, 0.022], 0.025)
                if "ice_cube" in syn
                else ([0.043, 0.043, 0.019], 0.032)
            )
            for op, recipe, out in rules:
                if op == "slicing" and out == syn:
                    raw = next(
                        (
                            v
                            for k, v in specs.items()
                            if scope[k] in recipe["input_synsets"]
                        ),
                        None,
                    )
                    if raw is not None:
                        size = raw["size"] * [0.474, 0.99, 0.99]
                        mass = raw["mass"] / 2
            outputs[n] = (syn, size, mass)
        # Intermediates not explicitly named in problem0, e.g. raw dough.
        needed = {scope[n] for n in future}
        for _ in range(4):
            for _, r, out in rules:
                if out in needed:
                    needed.update(r["input_synsets"])
        for op, r, out in rules:
            if (
                out in needed
                and out not in scope.values()
                and "substance" not in ann.get(out, {})
                and op in ("single_toggleable_machine", "slicing")
            ):
                if op == "slicing":
                    # Reserve separate pieces only if another recipe calls for
                    # halves. Otherwise keep the parent as a diced-food carrier.
                    if not any(
                        out in rr["input_synsets"] and k == "heat_cook" and v in needed
                        for k, rr, v in rules
                    ):
                        continue
                    raw = [
                        d for n, d in specs.items() if scope[n] in r["input_synsets"]
                    ]
                    for j, d in enumerate(raw):
                        for k in (0, 1):
                            outputs[f"{out}_slice{j}_{k}"] = (
                                out,
                                d["size"] * [0.474, 0.99, 0.99],
                                d["mass"] / 2,
                            )
                else:
                    outputs[out + "_batch"] = (out, [0.081, 0.067, 0.021], 0.18)
        if outputs:
            next(iter(specs.values()))["outputs"] = outputs
        unknown.discard("real")
        initial_issues.discard("future")
    unknown.difference_update(FLUID | THERMAL)
    initial_issues.difference_update(FLUID | THERMAL | {"insource"})
    types = {k for n in specs for k in ann.get(scope[n], {})}
    if (
        ("cooked" in target_ops or "hot" in target_ops)
        and "heatSource" not in types
        and not future
    ):
        unknown.add("no heat source")
    holders = {
        n
        for x in facts + positive
        if x[0] in ("contains", "filled")
        for n in referenced(x[1], scope)
    }
    sources = {x[1] for x in positive if x[0] == "insource"}
    tops = {x[2] for x in positive if x[0] == "ontop"}
    for n, d in specs.items():
        p = attributes(scope[n])
        kind = d["kind"]
        if kind in SIZE:
            d["size"] = np.array(SIZE[kind], float)
        elif kind.endswith("__bottle") and n in holders:
            d["size"] = np.array([0.086, 0.086, 0.23])
        elif kind.endswith("__jar") and n in holders:
            d["size"] = np.array([0.108, 0.108, 0.145])
        heat = p.get("heatSource", p.get("coldSource", {}))
        machine = kind in APPLIANCES
        d["process"] = True
        # Allow clearance for a vessel and an appliance switch. Closed devices
        # with a load on top cannot use an additional upward-swinging lid.
        if (
            n in sources
            or machine
            or heat.get("requires_toggled_on")
            or ("particleRemover" in p and "toggleable" in p)
        ):
            d["button"] = True
        if d["ground"] or d["table"]:
            continue
        container = (
            n in holders
            or machine
            or heat.get("requires_inside")
            or (
                ("fillable" in p)
                and (mats or d["box"])
                and (not d["fixed"] or kind == "sink")
            )
        )
        if container:
            d["box"] = True
            d["size"] = np.maximum(
                d["size"],
                [0.46, 0.4, 0.36]
                if (machine or heat.get("requires_inside"))
                else [0.085, 0.075, 0.055],
            )
            if n not in tops and (
                heat.get("requires_closed") or (machine and "openable" in p)
            ):
                d["lid"] = True


def removal_conditions(props, s):
    rule = props.get("particleRemover", {})
    direct = rule.get("conditions", {})
    if s in direct:
        return direct[s]
    material = attributes(s)
    typ = (
        "visual"
        if "visualSubstance" in material
        else "fluid"
        if "liquid" in material
        else "non_fluid"
    )
    return rule.get(f"default_{typ}_conditions", [] if not rule else None)


def reset(e):
    e.process = Process(e) if any(d.get("process") for d in e.specs.values()) else None


class Process:
    predicates = THERMAL | FLUID | {"real", "insource", "future"}

    def __init__(self, e):
        self.e = e
        self.syn = {
            **e.scope,
            **{n: d["product_syn"] for n, d in e.specs.items() if d.get("reserved")},
        }
        self.props = {n: attributes(self.syn[n]) for n in e.specs}
        self.ids = {object_id(e.model, n): n for n in e.specs}
        if e.repair_dishwasher:
            for n in self.props:
                if e.specs[n]["lid"]:
                    self.ids[e.model.body(n + "_cover").id] = n
        self.sources = {}
        self.reaction = Counter()
        self.contents = defaultdict(Counter)
        self.coatings = defaultdict(Counter)
        self.saturation = defaultdict(Counter)
        self.temperature = {n: 21.0 for n in e.specs}
        self.cooked = set()
        self.events = deque(maxlen=16)
        self.last = 0
        self.previous = {}
        self.spilled = Counter()
        self.transformed = {}
        self.rules = possible(self.syn, e.positive, e.specs)[1]
        self.heaters = {
            n: p.get("heatSource", p.get("coldSource"))
            for n, p in self.props.items()
            if "heatSource" in p or "coldSource" in p
        }
        self.openings = {n for n, d in e.specs.items() if d["box"]}
        self.appliances = {
            n: d["kind"] for n, d in e.specs.items() if d["kind"] in APPLIANCES
        }
        self.cut = set()
        for op, n, *args in e.positive:
            if n not in e.specs:
                continue
            if op == "insource":
                self.sources[n] = self.syn[args[0]]
            if op in ("filled", "contains", "covered", "saturated"):
                store = {
                    "filled": self.contents,
                    "contains": self.contents,
                    "covered": self.coatings,
                    "saturated": self.saturation,
                }[op]
                store[n][self.syn[args[0]]] = 1.0
            if op == "cooked":
                self.cooked.add(n)
            if op == "hot":
                self.temperature[n] = 75.0
            if op == "frozen":
                self.temperature[n] = -12.0
        self.existing = {
            self.syn[n]
            for n in materials(self.syn)
            if not any(x == ["future", n] for x in e.positive)
        }

        products.reset(self)

    def test(self, op, n, b=None):
        substance = self.syn.get(b, b)
        if op == "filled":
            return self.contents[n][substance] >= 0.75
        if op == "contains":
            return self.contents[n][substance] >= 0.025
        if op == "insource":
            return self.sources.get(n) == substance
        if op == "covered":
            if (n, b) in self.e.residue:
                return bool(self.e.residue[n, b])
            return self.coatings[n][substance] >= 0.05
        if op == "saturated":
            return self.saturation[n][substance] >= 0.5
        if op == "hot":
            return self.temperature[n] >= 50
        if op == "cooked":
            return n in self.cooked
        if op == "frozen":
            return self.temperature[n] <= 0
        if op in ("real", "future"):
            exists = (
                self.syn[n] in self.existing
                if n not in self.e.specs
                else n not in self.inactive and n not in self.transformed
            )
            return exists if op == "real" else not exists
        raise ValueError(op)

    def note(self, op, n, mat):
        self.events.append([self.last, op, n, mat])

    def summary(self):
        def values(mapping):
            return {
                n: {s: round(v, 5) for s, v in mats.items() if v > 1e-7}
                for n, mats in mapping.items()
                if sum(mats.values()) > 1e-7
            }

        return {
            "model": "contact_inventory_v1",
            "contents": values(self.contents),
            "coatings": values(self.coatings),
            "saturated": values(self.saturation),
            "cooked": sorted(self.cooked),
            "temperature_c": {
                n: round(v, 3)
                for n, v in self.temperature.items()
                if abs(v - 21) > 0.01
            },
            "spilled": dict(self.spilled),
            "events": list(self.events),
            "converted": dict(self.transformed),
        }

    def closed(self, n):
        return self.e.specs[n]["lid"] and not self.e.test("open", n)

    def active(self, n):
        return self.e.switches.get(n, True) and (
            not self.e.specs[n]["lid"] or self.closed(n)
        )

    def deposit(self, target, s, q, *, coat=False):
        """Deposit one finite dose, returning the amount accepted."""
        if target is None:
            self.spilled[s] += q
            return q
        p = self.props[target]
        if (
            not coat
            and target in self.openings
            and self.axis[target][2] > 0.65
            and not self.closed(target)
        ):
            store = self.contents[target]
        elif ("particleRemover" in p or "cloth" in p) and "rigidBody" not in p:
            store = self.saturation[target]
        else:
            store = self.coatings[target]
        amount = max(0, min(q, 1 - store[s]))
        if amount > 0:
            if not store[s]:
                self.note("deposit", target, s)
            store[s] += amount
            self.existing.add(s)
        return amount

    def receiver(self, source, spout, reach):
        # Downward ray in the world frame. A nearer surface blocks the next one.
        nearest = None
        for n in self.e.specs:
            if n == source or n in self.inactive:
                continue
            dz = spout[2] - self.top[n]
            if dz < -0.015 or dz > reach:
                continue
            u = self.rot[n].T @ (spout - self.pos[n] - np.array([0, 0, dz]))
            if np.all(abs(u[:2]) <= self.half[n][:2]) and (
                nearest is None or self.top[n] > self.top[nearest]
            ):
                nearest = n
        return nearest

    def transfer(self, dt):
        for n, s in self.sources.items():
            if not self.e.switches[n]:
                continue
            conditions = (
                self.props[n]
                .get("particleApplier", {})
                .get("conditions", {})
                .get(s, [])
            )
            if ["gravity", True] in conditions and self.axis[n][2] > 0.15:
                continue
            if self.e.specs[n]["kind"] == "sink":
                spout = self.pos[n] + [0, 0, self.half[n][2] + 0.12]
            else:
                spout = self.pos[n] + self.axis[n] * self.half[n][2]
            target = self.receiver(n, spout, 0.65)
            if target is not None:
                if self.e.specs[n]["kind"] == "sink" and target not in self.interior[n]:
                    continue
                self.deposit(target, s, dt * 1.5)
                if s == WATER:
                    self.rinse(target, dt)
        for n, doses in list(self.contents.items()):
            if self.axis[n][2] > 0.33 or self.closed(n):
                continue
            spout = self.pos[n] + self.axis[n] * self.half[n][2]
            target = self.receiver(n, spout, 0.65)
            for s, q in list(doses.items()):
                if q <= 0:
                    continue
                amount = min(q, dt * 0.9)
                accepted = self.deposit(target, s, amount)
                doses[s] -= amount
                self.spilled[s] += amount - accepted

    def rinse(self, n, dt):
        # Remove loose material from the item directly under an active source.
        # Adhering stains need a compatible cleaning agent as well as water.
        for s, q in list(self.coatings[n].items()):
            if s == WATER or q <= 0:
                continue
            conditions = washer_rules().get(s, [])
            if s == "adhesive_material.n.01":
                conditions = [
                    "liquid_soap.n.01",
                    "rubbing_alcohol.n.01",
                    "acetone.n.01",
                ]
            if conditions and not any(self.coatings[n][k] > 0.02 for k in conditions):
                continue
            self.coatings[n][s] = max(0, q - dt * 1.5)
            if not self.coatings[n][s]:
                self.note("rinsed", n, s)

    def soak(self, dt):
        for holder, lst in self.interior.items():
            if holder in self.appliances:
                continue
            if not self.contents[holder] or self.axis[holder][2] < 0.8:
                continue
            for n in lst:
                for s, q in list(self.contents[holder].items()):
                    if q <= 0.005:
                        continue
                    # Immersion requires the lower surface below the fluid level.
                    level = (
                        self.pos[holder][2]
                        - self.half[holder][2]
                        + min(1, q) * self.half[holder][2] * 1.8
                    )
                    if self.pos[n][2] - self.half[n][2] > level:
                        continue
                    self.contents[holder][s] -= self.deposit(
                        n, s, min(q, dt * 0.25), coat=True
                    )
                    if s == WATER:
                        self.rinse(n, dt)

    def contacts(self):
        m, d = self.e.model, self.e.data
        floors = [n for n, v in self.e.specs.items() if v["ground"]]
        pairs = set()
        loads = Counter()
        for i, c in enumerate(d.contact):
            if c.efc_address < 0:
                continue
            a, b = contact_pair(m, c)
            if a == b:
                continue
            if a > b:
                a, b = b, a
            if b not in self.ids:
                continue
            y = self.ids[b]
            if a == 0:
                x = next(
                    (
                        n
                        for n in floors
                        if np.all(abs(self.pos[n][:2] - c.pos[:2]) <= self.half[n][:2])
                    ),
                    None,
                )
            else:
                x = self.ids.get(a)
            if x is None or (x, y) in pairs:
                continue
            force = np.zeros(6)
            mj.mj_contactForce(m, d, i, force)
            # A light cloth may distribute its load over hundreds of contacts.
            if b >= m.nbody:
                loads[x, y] += force[0]
            if max(force[0], loads[x, y]) > 0.035:
                pairs.add((x, y))
        return [p for pair in sorted(pairs) for p in permutations(pair)]

    def manipulate(self, pairs, dt):
        for tool, n in pairs:
            p = self.props[tool]
            offset = self.rot[n].T @ (self.pos[tool] - self.pos[n])
            key = tool, n
            distance = np.linalg.norm(offset - self.previous.get(key, offset))
            self.previous[key] = offset
            if not 0.0005 < distance < 0.18:
                continue
            if "slicer" in p and (
                n not in self.transformed or self.transformed[n].startswith("half__")
            ):
                self.reaction["cut", n] += distance
                if self.reaction["cut", n] > 0.018:
                    self.cut.add(n)
            if "mixingTool" in p:
                self.reaction["mix", n] += distance
            kind = self.e.specs[tool]["kind"]
            if kind in ("scraper", "lawn_mower"):
                residue = "snow.n.01" if kind == "scraper" else "bunchgrass.n.01"
                if self.e.switches.get(tool, True) and self.coatings[n][residue] > 0:
                    self.coatings[n][residue] = max(
                        0,
                        self.coatings[n][residue]
                        - distance * (0.5 if kind == "lawn_mower" else 3),
                    )
                continue
            if "particleRemover" not in p or not self.e.switches.get(tool, True):
                continue
            for s, v in list(self.saturation[tool].items()):
                if v > 0.02 and s != WATER:
                    self.saturation[tool][s] -= self.deposit(
                        n, s, min(v, 0.025), coat=True
                    )
            for s, q in list(self.coatings[n].items()):
                if q <= 0:
                    continue
                requirements = removal_conditions(p, s)
                if requirements is None:
                    continue
                if requirements and not any(
                    name == "saturated"
                    and (
                        self.saturation[tool][sub] >= 0.05
                        or self.coatings[n][sub] >= 0.05
                    )
                    or name == "toggled_on"
                    and self.e.switches.get(tool) == sub
                    for name, sub in requirements
                ):
                    continue
                self.coatings[n][s] = max(0.0, q - distance * 5)
                if self.coatings[n][s] == 0:
                    self.note("wiped", n, s)
        self.previous = {pair: self.previous[pair] for pair in pairs}

    def wash(self, dt):
        rules = washer_rules()
        for n, kind in self.appliances.items():
            if kind not in ("washer", "clothes_dryer", "dishwasher") or not self.active(
                n
            ):
                continue
            for item in self.interior[n]:
                key = (n, item)
                self.reaction[key] += dt
                if self.reaction[key] < 2:
                    continue
                self.reaction[key] = 0
                if kind == "clothes_dryer":
                    self.coatings[item].pop(WATER, None)
                    self.saturation[item].pop(WATER, None)
                    self.note("dried", item, WATER)
                    continue
                for s in list(self.coatings[item]):
                    if (s in rules or self.contents[n]["detergent.n.02"] > 0.025) and (
                        not rules.get(s)
                        or any(self.contents[n][r] > 0.025 for r in rules[s])
                    ):
                        self.coatings[item].pop(s)
                self.coatings[item][WATER] = 1.0
                if "cloth" in self.props[item] or "particleRemover" in self.props[item]:
                    self.saturation[item][WATER] = 1.0
                self.existing.add(WATER)
                self.note("washed", item, WATER)

    def thermal(self, dt, pairs):
        targets = {}
        self.thermal_source = {}
        for source, h in self.heaters.items():
            if h.get("requires_toggled_on") and not self.e.switches.get(source):
                continue
            if (
                h.get("requires_closed")
                and self.e.specs[source]["lid"]
                and not self.closed(source)
            ):
                continue
            if h.get("requires_inside"):
                reaches = set(self.interior[source])
            else:
                reaches = {
                    a
                    for a, b in pairs
                    if b == source and self.pos[a][2] > self.pos[b][2]
                }
            for holder in list(reaches):
                reaches.update(self.interior[holder])
            if source in self.appliances:
                reaches.add(source)
            for item in reaches:
                self.thermal_source[item] = self.syn[source]
                targets[item] = np.clip(h["temperature"], -25, 250)
        for n, t in self.temperature.items():
            # Lumped temperature, accelerated for simulation. An unpowered
            # appliance cannot heat a load. Irreversible cooking survives cooling.
            t += (targets.get(n, 21) - t) * (
                1 - np.exp(-dt * (0.65 if n in targets else 0.016))
            )
            self.temperature[n] = float(t)
            threshold = (
                self.props[n].get("cookable", {}).get("cook_temperature", 75) or 75
            )
            if (
                t >= threshold - 0.2
                and n not in self.cooked
                and "cookable" in self.props[n]
            ):
                self.cooked.add(n)
                self.note("cooked", n, None)

    def convert(self, holder, inputs, out, kind, q, solids=()):
        # The rigid carrier stays in MuJoCo. Once spent it cannot react twice.
        for s in inputs:
            self.contents[holder][s] -= q
        for n in solids:
            self.transformed[n] = out
        self.contents[holder][out] += q
        self.existing.add(out)
        self.note(kind, holder, out)

    def batch(self, n, r):
        """Bind ingredients, including coatings and on-top requirements, before any consumption."""
        inputs = r["input_synsets"]
        states = r.get("input_states") or {}

        def items(s):
            return [
                x
                for x in self.props
                if self.syn[x] == s
                and x not in self.transformed
                and x not in self.inactive
            ]

        bound = {}
        substances = []
        for s in inputs:
            if "substance" in annotations().get(s, {}):
                substances.append(s)
            else:
                bound[s] = [
                    x
                    for x in items(s)
                    if x in self.interior[n] or self.e.test("ontop", x, n)
                ]
        reservoirs = {s: self.contents[n] for s in substances}
        for key, needs in states.items():
            parts = key.split(",")
            s = parts[0]
            for k, required in needs:
                if k == "cooked":
                    bound[s] = [
                        x for x in bound.get(s, []) if (x in self.cooked) == required
                    ]
                elif k == "covered":
                    t = parts[1]
                    bound[s] = [
                        x
                        for x in bound.get(s, [])
                        if (self.coatings[x][t] >= 0.05) == required
                    ]
                    if not bound[s]:
                        return
                    if required:
                        reservoirs[t] = self.coatings[bound[s][0]]
                elif k == "ontop":
                    bases = bound.get(parts[1], [])
                    bound[s] = [
                        x
                        for x in items(s)
                        if any(self.e.test("ontop", x, y) for y in bases) == required
                    ]
                else:
                    return
        if any(len(v) < inputs[s] for s, v in bound.items()):
            return
        solids = [x for s, v in bound.items() for x in v[: inputs[s]]]
        dose = min((reservoirs[s][s] for s in substances), default=1.0)
        if dose < 0.025:
            return
        return reservoirs, solids, dose

    def react(self):
        for name, r, out in self.rules:
            inputs = r["input_synsets"]
            if name in ("slicing", "dicing", "melting"):
                syn = next(iter(inputs))
                for item in self.props:
                    state = self.transformed.get(item, self.syn[item])
                    if item in self.inactive or state != syn:
                        continue
                    if name == "melting":
                        if self.temperature[item] < 40:
                            continue
                    else:
                        if item not in self.cut:
                            continue
                        if name == "slicing":
                            self.cut.discard(item)
                            self.reaction["cut", item] = 0
                            if out in self.slots.values():
                                products.produce(self, item, [item], r, True)
                            else:
                                self.transformed[item] = out
                                self.note(name, item, out)
                            continue
                        if any(
                            (item in self.cooked) != v
                            for k, v in r.get("input_states", {}).get(syn, [])
                            if k == "cooked"
                        ):
                            continue
                    self.cut.discard(item)
                    self.reaction["cut", item] = 0
                    dest = next(
                        (n for n in sorted(self.openings) if item in self.interior[n]),
                        item,
                    )
                    self.convert(dest, [], out, name, 1, [item])
                    if name == "melting":
                        others = [t for t in self.interior[dest] if t != item]
                        for t in others:
                            self.contents[dest][out] -= self.deposit(
                                t, out, 0.5 / len(others), coat=True
                            )
                continue
            for n in list(self.props):
                if n in self.inactive:
                    continue
                c = self.contents[n]
                if name == "dissolve" and (
                    n not in self.openings or self.axis[n][2] < 0.7
                ):
                    continue
                if name == "heat_cook":
                    if (
                        self.syn[n] not in r["container"]
                        or self.thermal_source.get(n) not in r["heat_source"]
                    ):
                        continue
                    if self.thermal_source[n] == "deep-freeze.n.02":
                        if self.temperature[n] > -1:
                            continue
                    elif self.temperature[n] < 65:
                        continue
                if (
                    name in ("substance_cooking", "substance_watercooking")
                    and self.temperature[n] < 99.5
                ):
                    continue
                if name == "single_toggleable_machine" and (
                    self.syn[n] not in r["machine"] or not self.active(n)
                ):
                    continue
                if name == "mixing_stick" and self.reaction["mix", n] < 0.06:
                    continue
                if not c and name != "heat_cook":
                    continue
                match = self.batch(n, r)
                if not match:
                    continue
                reservoirs, solids, dose = match
                if out in self.slots.values():
                    if not products.produce(self, n, solids, r):
                        continue
                elif "substance" in annotations().get(out, {}):
                    self.convert(n, [], out, name, dose, solids)
                else:
                    continue
                for syn, store in reservoirs.items():
                    store[syn] -= dose
                if name == "mixing_stick":
                    self.reaction["mix", n] = 0

    def update(self):
        e = self.e
        if e.steps <= self.last:
            return
        dt = 0.05 * (e.steps - self.last)
        self.last = e.steps
        self.pos, self.rot, self.half = {}, {}, {}
        for n, spec in e.specs.items():
            idx = object_id(e.model, n)
            if idx >= e.model.nbody:
                self.pos[n], self.half[n] = envelope(
                    e.model, e.data, idx - e.model.nbody
                )
                self.rot[n] = np.eye(3)
            else:
                self.pos[n] = e.data.xpos[idx]
                self.rot[n] = e.data.xmat[idx].reshape(3, 3)
                self.half[n] = spec["size"] / 2
        self.axis = {n: r[:, 2] for n, r in self.rot.items()}
        self.top = {
            n: v[2] + abs(self.rot[n][2]) @ self.half[n] for n, v in self.pos.items()
        }
        self.interior = defaultdict(list)
        for n in sorted(self.openings):
            for item in e.specs:
                if (
                    item != n
                    and not e.specs[item]["fixed"]
                    and e.test("inside", item, n)
                ):
                    self.interior[n].append(item)
        pairs = self.contacts()
        self.transfer(dt)
        self.soak(dt)
        self.manipulate(pairs, dt)
        self.wash(dt)
        self.thermal(dt, pairs)
        self.react()
        for (n, s), marks in e.residue.items():
            self.coatings[n][self.syn[s]] = len(marks) / 4
        products.visible(self)


@cache
def washer_rules():
    return json.loads((DB / "transition_map/tm_jsons/washer.json").read_text())
