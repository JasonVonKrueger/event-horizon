"""Alcubierre warp drive: route planning, speed profile and engagement state machine.

FICTIONAL PROPULSION. The factor table and all behaviour here are game design, not physics.
Warp motion moves the ship along a planned path without touching its conventional velocity,
so leaving warp never leaves the ship with an impossible local speed.
"""
import math
import numpy as np
import orbital_physics as op
from configuration import C, LY, AU

IDLE, ALIGN, CHARGE, COUNTDOWN, CRUISE, EXIT = "IDLE", "ALIGN", "CHARGE", "COUNTDOWN", "CRUISE", "EXIT"


def factor_to_speed(factor, table):
    """Continuous interpolation (geometric between presets) of the configurable factor table, km/s."""
    factor = max(0.0, min(len(table) - 1, factor))
    i = int(math.floor(factor))
    if i >= len(table) - 1:
        return table[-1] * C
    f = factor - i
    if table[i] <= 0:
        return table[i + 1] * f * C
    return table[i] * (table[i + 1] / table[i]) ** f * C


def speed_to_factor(v, table):
    v /= C
    if v <= table[1]:
        return max(0.0, v / table[1])
    for i in range(1, len(table) - 1):
        if v <= table[i + 1]:
            return i + math.log(v / table[i]) / math.log(table[i + 1] / table[i])
    return float(len(table) - 1)


class SpeedProfile:
    """v(s) = min(v_max, k (s + s0), k (remaining + r0)).

    Speed is proportional to distance at both ends, so bodies grow and shrink at a steady,
    natural rate and the ship cannot overshoot.
    """

    def __init__(self, length, s0, r0, vmax, k):
        self.length, self.s0, self.r0 = length, max(s0, 1e-6), max(r0, 1e-6)
        self.vmax, self.k = vmax, k

    def speed(self, s):
        return min(self.vmax, self.k * (s + self.s0), self.k * (max(0.0, self.length - s) + self.r0))

    def time_to_go(self, s=0.0):
        """Closed-form remaining time from arc length *s*."""
        L, k, v = self.length, self.k, self.vmax
        up_end = v / k - self.s0
        dn_start = L + self.r0 - v / k
        if up_end > dn_start:                      # never reaches vmax
            up_end = dn_start = 0.5 * (L + self.r0 - self.s0)
        up_end, dn_start = max(0.0, up_end), max(0.0, min(L, dn_start))
        t = 0.0
        if s < up_end:
            t += math.log((up_end + self.s0) / (s + self.s0)) / k
        if s < dn_start:
            t += max(0.0, dn_start - max(s, up_end)) / v
        a = max(s, dn_start)
        t += math.log((L - a + self.r0) / self.r0) / k if a < L else 0.0
        return t


def smart_profile(length, s0, r0, target_time, vcap):
    """Choose cruise speed and approach rate so the trip takes *target_time* seconds."""
    lo, hi = 0.02, 60.0
    prof = None
    for _ in range(48):
        k = math.sqrt(lo * hi)
        prof = SpeedProfile(length, s0, r0, min(vcap, length / (0.16 * target_time)), k)
        if prof.time_to_go() > target_time:
            lo = k
        else:
            hi = k
    return prof


def target_time(kind, distance, times):
    """Comfortable trip time by destination class, log-interpolated over distance."""
    spans = {"moon": (1e5, 3e6), "planet": (0.05 * AU, 3 * AU), "system": (3 * AU, 45 * AU),
             "interstellar": (3 * LY, 15 * LY), "distant": (15 * LY, 90 * LY)}
    a, b = spans[kind]
    t0, t1 = times[kind]
    f = (math.log(max(distance, 1.0)) - math.log(a)) / (math.log(b) - math.log(a))
    return t0 + (t1 - t0) * max(0.0, min(1.0, f))


def trip_class(distance):
    if distance > 15 * LY:
        return "distant"
    if distance > 0.02 * LY:
        return "interstellar"
    if distance > 3 * AU:
        return "system"
    return "planet" if distance > 0.03 * AU else "moon"


def plan_path(start, end, obstacles, smooth=96):
    """Collision-free sampled path. *obstacles* is [(centre, exclusion radius, name)].

    Straight when clear; otherwise detour waypoints are pushed out perpendicular to the
    blocking body and the corner is rounded. Returns (points, list of avoided names, clear?).
    """
    pts = [np.asarray(start, float), np.asarray(end, float)]
    avoided = []
    for _ in range(10):
        hit = None
        for i in range(len(pts) - 1):
            for c, rad, name in obstacles:
                d, u = op.segment_sphere_clearance(pts[i], pts[i + 1], c)
                if d < rad and not (u <= 0 and i == 0) and not (u >= 1 and i == len(pts) - 2):
                    if hit is None or d / rad < hit[0]:
                        hit = (d / rad, i, c, rad, name, u)
        if hit is None:
            break
        _, i, c, rad, name, u = hit
        p = pts[i] + (pts[i + 1] - pts[i]) * u
        away = p - c
        if op.norm(away) < 1e-3 * rad:
            away = np.cross(pts[i + 1] - pts[i], [0.0, 0.0, 1.0])
        pts.insert(i + 1, c + op.unit(away) * rad * 1.7)
        if name not in avoided:
            avoided.append(name)
    else:
        return np.array(pts), avoided, False
    if len(pts) == 2:
        return np.array(pts), avoided, True
    # Round interior corners with quadratic Beziers spanning part of the adjacent legs.
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        r = 0.45 * min(op.norm(a - b), op.norm(c - b))
        p0, p1 = b + op.unit(a - b) * r, b + op.unit(c - b) * r
        for u in np.linspace(0, 1, smooth):
            out.append((1 - u) ** 2 * p0 + 2 * u * (1 - u) * b + u * u * p1)
    out.append(pts[-1])
    out = np.array(out)
    ok = all(min(op.segment_sphere_clearance(out[j], out[j + 1], c)[0] for j in range(len(out) - 1)) >= min(rad, op.norm(out[0] - c), op.norm(out[-1] - c)) * .995
             for c, rad, _ in obstacles if rad > 0)
    return out, avoided, ok


class WarpDrive:
    def __init__(self, settings):
        self.s = settings["warp"]
        self.table = self.s["factors_c"]
        self.smart = self.s["smart_cruise"]
        self.factor = 1.0           # manual selection
        self.reset()

    def reset(self):
        self.state = IDLE
        self.timer = 0.0
        self.charge = 0.0
        self.field = 0.0            # visual/metric field strength 0..1
        self.flash = 0.0
        self.speed = 0.0            # effective warp speed, km/s
        self.path = None
        self.cum = None
        self.s_pos = 0.0
        self.profile = None
        self.free = False
        self.dest = None
        self.approach_shift = 0.0

    @property
    def active(self):
        return self.state != IDLE

    @property
    def cruising(self):
        return self.state == CRUISE

    @property
    def effective_factor(self):
        return speed_to_factor(self.speed, self.table)

    def set_path(self, pts, s0, r0, kind):
        self.path = pts
        seg = np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(1))
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.s_pos = 0.0
        self.s0, self.r0, self.kind = s0, r0, kind
        self._profile()

    def _profile(self):
        length = self.cum[-1]
        if self.smart:
            self.profile = smart_profile(length, self.s0, self.r0,
                                         target_time(self.kind, length, self.s["target_times_s"]), self.table[-1] * C)
        else:
            self.profile = SpeedProfile(length, self.s0, self.r0, max(factor_to_speed(self.factor, self.table), 1.0), 0.8)

    def estimate(self, distance, s0, r0):
        """(seconds, recommended continuous factor) for a trip of *distance* km."""
        kind = trip_class(distance)
        smart = smart_profile(distance, s0, r0, target_time(kind, distance, self.s["target_times_s"]), self.table[-1] * C)
        rec = speed_to_factor(smart.vmax, self.table)
        if self.smart:
            return smart.time_to_go(), rec
        return SpeedProfile(distance, s0, r0, max(factor_to_speed(self.factor, self.table), 1.0), .8).time_to_go(), rec

    def change_factor(self, step):
        """Preset step; also re-plans mid-flight."""
        self.smart = False
        self.factor = max(1.0, min(len(self.table) - 1.0, round(self.factor) + step))
        if self.profile and self.state == CRUISE and not self.free:
            self._profile()

    def point(self, s):
        i = int(np.searchsorted(self.cum, s, side="right")) - 1
        i = max(0, min(len(self.path) - 2, i))
        seg = self.cum[i + 1] - self.cum[i]
        f = (s - self.cum[i]) / seg if seg > 0 else 0.0
        # Measured from the nearer end of the path so arrival keeps full precision.
        return self.path[i + 1] + (self.path[i] - self.path[i + 1]) * (1 - f), op.unit(self.path[i + 1] - self.path[i])

    def advance(self, dt):
        """Integrate arc length; returns True on arrival."""
        n = 8
        ramp = min(1.0, self.timer / 1.2)
        ramp = ramp * ramp * (3 - 2 * ramp)
        for _ in range(n):
            self.speed = self.profile.speed(self.s_pos) * max(.02, ramp)
            self.s_pos += self.speed * dt / n
        self.s_pos = min(self.s_pos, self.cum[-1])
        return self.cum[-1] - self.s_pos <= 0

    def time_to_go(self):
        return self.profile.time_to_go(self.s_pos) if self.profile else None

    def remaining(self):
        return self.cum[-1] - self.s_pos if self.cum is not None else 0.0
