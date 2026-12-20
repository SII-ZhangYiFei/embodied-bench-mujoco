"""Contact and withdrawal safeguards for the sewn shirt and X5 end effectors."""

import mujoco as mj
import numpy as np

from .control import X5_RATE
from .cotton import Touch

# A recessed core engages only after compression of the outer housing.
BACKING = 0.0024
MASK = 8


def backing(world, shirt):
    from xml.etree.ElementTree import SubElement

    shirt.find("contact").set("conaffinity", str(1 | MASK))
    for side in ("left", "right"):
        for link in (7, 8):
            body = world.find(f".//body[@name='{side}_link{link}']")
            (housing,) = [
                g
                for g in body.findall("geom")
                if g.get("type") == "box" and g.get("priority") is None
            ]
            size = np.fromstring(housing.get("size"), sep=" ") - BACKING
            SubElement(
                body,
                "geom",
                type="box",
                name=f"{side}_core{link}",
                pos=housing.get("pos"),
                rgba="0 0 0 0",
                size=" ".join(map(str, size)),
                mass="0",
                contype=str(MASK),
                conaffinity="0",
                solref=".001 1",
                solimp=".96 .995 .001",
            )


class SnagGuard(Touch):
    """Relieve an unexpected fabric load while opening, using position targets only."""

    # Candidate thresholds for the two 44 mm slides, not hardware calibration.
    OPEN = 0.035
    RELIEF = 0.015
    QUIET_SAMPLES = 20
    UNLOADED_N = 0.01

    def __init__(self, m):
        super().__init__(m)
        ids = m.flex_vertbodyid[: m.flex_vertnum[0]]
        self.weight = float(m.body_mass[ids].sum() * abs(m.opt.gravity[2]))
        self.quiet = 0
        self.latched = False
        self.events = []

    def threshold(self):
        return self.weight

    def _load(self, m, d, finger_a, finger_b):
        c = d.contact
        g = c.geom.max(axis=1)
        body = m.geom_bodyid[g]
        loaded = (
            (g >= 0)
            & ((body == finger_a) | (body == finger_b))
            & (c.flex >= 0).any(axis=1)
            & (c.efc_address >= 0)
        )
        load = 0.0
        for k in np.flatnonzero(loaded):
            mj.mj_contactForce(m, d, k, self.wrench)
            load += self.wrench[0]
        return load

    def command(self, m, d, target):
        cmd = super().command(m, d, target)
        if not self.latched:
            for i, _, a, b in self.arms:
                if (
                    min(d.qpos[i + 6 : i + 8]) < self.OPEN
                    or cmd[i + 6] + 1e-6 < d.ctrl[i + 6]
                ):
                    continue
                load = self._load(m, d, a, b)
                if load > self.threshold():
                    self.latched = True
                    self.events.append(
                        {
                            "time_s": d.time,
                            "side": "left" if i == 0 else "right",
                            "normal_N": float(load),
                            # At control boundaries the latest mj_forward can differ
                            # from both adjacent integration samples.
                            "finger_loads_N": [
                                float(self._load(m, d, x, y))
                                for _, _, x, y in self.arms
                            ],
                        }
                    )
                    break
        if self.latched:
            # Pause the arm position targets rather than locking joint states.
            # The motors retain their usual gains, saturation and compliance.
            peak = max(self._load(m, d, a, b) for _, _, a, b in self.arms)
            self.quiet = self.quiet + 1 if peak < self.UNLOADED_N else 0
            if self.quiet >= self.QUIET_SAMPLES:
                self.latched = False
                self.quiet = 0
                self.events[-1]["released_s"] = d.time
            cmd.reshape(2, 8)[:, :6] = d.ctrl[:16].reshape(2, 8)[:, :6]
            # Narrow open jaws to give a hooked edge slack. Normal actuator
            # limits still apply. A closer user target takes precedence.
            for i, *_ in self.arms:
                fingers = slice(i + 6, i + 8)
                step = X5_RATE[fingers] * 0.001
                cmd[fingers] = np.minimum(
                    cmd[fingers], np.maximum(self.RELIEF, d.ctrl[fingers] - step)
                )
        return cmd


class SnagRecovery(SnagGuard):
    """Bounded dual-arm release for a shirt stretched across both open X5s.

    The fixed layout has the left/right bases on either side of the table.
    A small inward yaw feeds slack, then reducing shoulder pitch lifts the
    jaws. Never try this from arbitrary arm poses or on a loaded pinch.
    """

    # These rates are specific to the X5 layout. Faster inward yaw alone
    # can collide the link4 housings even when both tips are well apart.
    YAW_RATE = 0.15
    WRIST_RATE = 0.20
    TESTED_RATES = ((0.14, 0.20), (0.15, 0.20), (0.16, 0.25))
    FEED_S = 0.22
    LIFT_RATE = 0.38
    TIMEOUT_S = 0.95
    OVERLOAD_N = 2.0

    def _tips(self, d):
        return np.array(
            [
                d.xpos[body] + 0.15727 * d.xmat[body].reshape(3, 3)[:, 0]
                for _, body, _, _ in self.arms
            ]
        )

    def _housing_gap(self, m, d):
        # Check the fourth links separately from the fingertip positions.
        links = [
            np.flatnonzero(
                (m.geom_bodyid == m.body(side + "_link4").id)
                & ((m.geom_contype | m.geom_conaffinity) != 0)
            )
            for side in ("left", "right")
        ]
        return min(
            (
                mj.mj_geomDistance(m, d, a, b, 0.1, None)
                for a in links[0]
                for b in links[1]
            ),
            default=0.0,
        )

    def _eligible(self, m, d):
        tips = self._tips(d)
        return (
            tips[0, 0] < -0.04
            and tips[1, 0] > 0.04
            and tips[1, 0] - tips[0, 0] > 0.15
            and self._housing_gap(m, d) >= 0.04
            and np.all(np.abs(tips[:, 1]) < 0.10)
            and np.all(np.abs(tips[:, 2] - self.height - 0.04) < 0.025)
            and all(
                d.xmat[body, 6] < -0.97
                and min(d.qpos[i + 6 : i + 8]) > 0.030
                and self._load(m, d, a, b) > self.threshold()
                for i, body, a, b in self.arms
            )
        )

    def command(self, m, d, target):
        if not self.latched:
            cmd = super().command(m, d, target)
            if self.latched and self._eligible(m, d):
                self.events[-1]["recovery_s"] = d.time
            return cmd
        event = self.events[-1]
        if "recovery_s" not in event or "aborted_s" in event:
            return super().command(m, d, target)
        elapsed = d.time - event["recovery_s"]
        tips = self._tips(d)
        peak = max(self._load(m, d, a, b) for _, _, a, b in self.arms)
        if (
            elapsed > self.TIMEOUT_S
            or peak > self.OVERLOAD_N
            or tips[1, 0] - tips[0, 0] < 0.085
        ):
            event["aborted_s"] = d.time
            self.quiet = 0
            return super().command(m, d, target)
        # A short zero-load interval while the edge rides up a jaw is
        # insufficient. Require both tips to be above the release zone.
        free = peak < self.UNLOADED_N and min(tips[:, 2]) - self.height >= 0.090
        self.quiet = self.quiet + 1 if free else 0
        if self.quiet >= self.QUIET_SAMPLES:
            event.setdefault("released_s", d.time)
            if min(tips[:, 2]) - self.height >= 0.135:
                event["cleared_s"] = d.time
                self.latched = False
                self.quiet = 0
                return super().command(m, d, target)
        cmd = d.ctrl[:16].copy()
        for i, *_ in self.arms:
            if elapsed < self.FEED_S:
                cmd[i] += (1 if i else -1) * self.YAW_RATE * 0.001
                cmd[i + 1] -= 0.13 * 0.001
                cmd[i + 4] += (-1 if i else 1) * self.WRIST_RATE * 0.001
            else:
                cmd[i + 1] -= self.LIFT_RATE * 0.001
            fingers = slice(i + 6, i + 8)
            cmd[fingers] = np.minimum(target[fingers], self.RELIEF)
        step = X5_RATE * 0.001
        return np.clip(
            d.ctrl[:16] + np.clip(cmd - d.ctrl[:16], -step, step),
            *m.actuator_ctrlrange[:16].T,
        )


class HemRecovery(SnagRecovery):
    """Use a shared-load trigger only for a sustained two-handed hem release."""

    def __init__(self, m):
        super().__init__(m)
        self.shared_samples = 0

    def threshold(self):
        return self.weight * (0.25 if self.shared_samples >= 20 else 1.0)

    def command(self, m, d, target):
        if not self.latched:
            # A hanging half shirt shared by two hands is a load scale,
            # not an equivalence between vertical and normal force. Require
            # 20 ms of open-jaw contact by both arms, clear of the table.
            shared = (
                all(
                    min(target[i + 6 : i + 8]) >= self.OPEN
                    and min(d.qpos[i + 6 : i + 8]) >= self.OPEN
                    and target[i + 6] + 1e-6 >= d.ctrl[i + 6]
                    for i, *_ in self.arms
                )
                and min(self._tips(d)[:, 2]) > self.height + 0.015
                and all(
                    self._load(m, d, a, b) > self.weight * 0.25
                    for _, _, a, b in self.arms
                )
            )
            self.shared_samples = self.shared_samples + 1 if shared else 0
        before = len(self.events)
        cmd = super().command(m, d, target)
        if len(self.events) > before:
            self.events[-1]["threshold_N"] = self.threshold()
        return cmd


class JerseyRecovery(SnagRecovery):
    """Retract both open pads vertically if either catches a sewn hem.

    The posture gate is specific to the adult bench. At wide grasps,
    feed both hands inward to relax the stretched hem before lifting.
    Hold above the fold before handing back to the open-loop trajectory.
    """

    RELIEF = 0.014
    FEED_S = 0.18
    INWARD_S = 0.25
    NARROW_LIFT_S = 0.45
    LIFT_S = 0.25
    HOLD_S = 1.28
    TIMEOUT_S = 1.35
    OVERLOAD_N = 4.0

    def __init__(self, m):
        super().__init__(m)
        self.sustained = 0

    def threshold(self):
        # An open jaw can support just one corner. Use a sustained fraction
        # of the garment weight as a signal, not as a vertical force estimate.
        return self.weight * (0.1 if self.sustained >= 12 else 1.0)

    def _zone(self, m, d, target):
        # The loaded hand must be open. Allow a small lag on the peer
        # without moving an arm whose jaws still enclose a pinch.
        if max(min(d.qpos[i + 6 : i + 8]) for i, *_ in self.arms) < self.OPEN:
            return False
        if not all(
            min(d.qpos[i + 6 : i + 8]) >= 0.032
            and min(target[i + 6 : i + 8]) >= 0.032
            and target[i + 6] + 1e-6 >= d.ctrl[i + 6]
            and d.xmat[body, 6] < -0.995
            for i, body, *_ in self.arms
        ):
            return False
        tips = self._tips(d)
        return (
            -0.27 < tips[0, 0] < -0.155
            and 0.155 < tips[1, 0] < 0.27
            and np.all(np.abs(tips[:, 1]) < 0.055)
            and np.all(np.abs(tips[:, 2] - self.height - 0.040) < 0.020)
            and np.max(np.abs(d.ctrl[[4, 12]])) < 0.04
            and self._housing_gap(m, d) >= 0.04
        )

    def _rise(self, m, d, target, elapsed):
        from .x5_ik import inverse

        def smooth(t):
            t = np.clip(t, 0.0, 1.0)
            return t * t * (3 - 2 * t)

        feed_s = self.INWARD_S if self.inward_mm else self.FEED_S
        feed = smooth(elapsed / feed_s) if self.inward_mm else 0.0
        lift_s = self.NARROW_LIFT_S if self.inward_mm == 30 else self.LIFT_S
        blend = smooth((elapsed - feed_s) / lift_s)
        cmd = d.ctrl[:16].copy()
        for k, (i, *_) in enumerate(self.arms):
            side = 1 if i else -1
            x, y, z = self.start[k]
            # Millimetres. Lower by 6 mm only when feeding the hem inward.
            q = inverse(
                -side * x + self.inward_mm * feed,
                y,
                z - 6 * feed + (151 - z + 6 * feed) * blend,
                0.0,
                0.0,
                self.RELIEF * 1000,
                side,
            )
            if self.inward_mm:
                cmd[i] = q[0]
                # Keep the downward pads aligned while changing yaw.
                cmd[i + 5] = self.anchor[i + 5] + q[0] - self.anchor[i]
            cmd[i + 1 : i + 4] = q[1:4]
            cmd[i + 6 : i + 8] = np.minimum(self.RELIEF, target[i + 6 : i + 8])
        step = X5_RATE * 0.001
        return np.clip(
            d.ctrl[:16] + np.clip(cmd - d.ctrl[:16], -step, step),
            *m.actuator_ctrlrange[:16].T,
        )

    def command(self, m, d, target):
        if not self.latched:
            zone = self._zone(m, d, target)
            loaded = zone and any(
                self._load(m, d, a, b) > 0.1 * self.weight for _, _, a, b in self.arms
            )
            self.sustained = self.sustained + 1 if loaded else 0
            cmd = SnagGuard.command(self, m, d, target)
            if self.latched and zone:
                self.start = (self._tips(d) - [0.0, 0.0, self.height]) * 1000
                self.anchor = d.ctrl[:16].copy()
                self.wide = bool(
                    self.start[1, 0] - self.start[0, 0] > 420
                    and np.min(np.abs(self.start[:, 0])) > 195
                    and np.max(np.abs(self.start[:, 1])) < 35
                    and np.min(self.start[:, 2]) > 30
                )
                self.events[-1].update(recovery_s=d.time, threshold_N=self.threshold())
                # Leave room for vertical IK and the 6 mm downward feed.
                narrow = (
                    np.min(np.abs(self.start[:, 0])) > 170
                    and np.max(np.abs(self.start[:, 1])) < 35
                    and np.min(self.start[:, 2]) > 30
                )
                self.inward_mm = 42 if self.wide else (30 if narrow else 0)
                if self.inward_mm:
                    self.events[-1]["inward_feed_mm"] = self.inward_mm
                self.sustained = 0
            return cmd
        event = self.events[-1]
        if "recovery_s" not in event or "aborted_s" in event:
            return SnagGuard.command(self, m, d, target)
        elapsed = d.time - event["recovery_s"]
        tips = self._tips(d)
        peak = max(self._load(m, d, a, b) for _, _, a, b in self.arms)
        if (
            elapsed > self.TIMEOUT_S
            or peak > self.OVERLOAD_N
            or tips[1, 0] - tips[0, 0] < 0.20
            or self._housing_gap(m, d) < 0.04
            or min(tips[:, 2]) - self.height < 0.015
        ):
            self.quiet = 0
            event["aborted_s"] = d.time
            return SnagGuard.command(self, m, d, target)
        free = peak < self.UNLOADED_N and min(tips[:, 2]) - self.height >= 0.090
        self.quiet = self.quiet + 1 if free else 0
        if self.quiet >= self.QUIET_SAMPLES:
            event.setdefault("released_s", d.time)
            if elapsed >= self.HOLD_S and min(tips[:, 2]) - self.height >= 0.135:
                event["cleared_s"] = d.time
                self.latched = False
                self.quiet = 0
                return SnagGuard.command(self, m, d, target)
        return self._rise(m, d, target, elapsed)
