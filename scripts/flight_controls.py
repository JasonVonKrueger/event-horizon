"""Pilot input state and flight laws (assisted and Newtonian)."""
import math
import numpy as np
import orbital_physics as op
from configuration import C


class ControlState:
    """Held actions plus accumulated mouse motion. Filled by the UI layer or by tests."""

    def __init__(self):
        self.held = set()
        self.mouse = [0.0, 0.0]     # normalised pitch/yaw command, decays each step

    def axis(self, pos, neg):
        return float(pos in self.held) - float(neg in self.held)

    def translation(self):
        return np.array([self.axis("right", "left"), self.axis("forward", "reverse"), self.axis("up", "down")])

    def has_flight_input(self):
        return bool(self.held & {"forward", "reverse", "left", "right", "up", "down", "roll_left", "roll_right",
                                 "brake"})

    def clear(self):
        self.held.clear()
        self.mouse = [0.0, 0.0]


class FlightController:
    def __init__(self, settings):
        self.s = settings["physics"]
        self.assisted = True
        self.cruise = 0.0       # smoothed assisted speed command

    def speed_limit(self, altitude, boost):
        """Assisted-mode speed ceiling grows with altitude, so handling feels the same at any scale."""
        v = min(max(0.10 * altitude, 0.02), 6000.0)
        return v * (4.0 if boost else 1.0)

    def rotation_command(self, ctl, dt):
        m = math.radians(self.s["max_rate_deg"])
        roll = ctl.axis("roll_right", "roll_left")
        cmd = np.array([ctl.mouse[1] * m, roll * m * 1.2, -ctl.mouse[0] * m])
        k = math.exp(-7.0 * dt)
        ctl.mouse[0] *= k
        ctl.mouse[1] *= k
        return cmd

    def engine_acceleration(self, ship, ctl, altitude, grav, dt):
        """World-space engine acceleration for the current input, km/s^2."""
        t = ctl.translation()
        boost = "boost" in ctl.held
        brake = "brake" in ctl.held
        axes = op.quat_matrix(ship.q)
        ship.boosting = boost and bool(t.any())
        ship.rcs = np.array([t[0], 0.0, t[2]])
        if self.assisted:
            if t.any() or brake:
                ship.coasting = False
            if ship.coasting:
                ship.throttle *= math.exp(-4 * dt)
                return np.zeros(3)
            limit = self.speed_limit(altitude, boost)
            want = axes @ (t * np.array([.5, 1.0 if t[1] >= 0 else .5, .5])) * limit
            rate = 3.5 if brake else 1.1
            a = (want - ship.vel) * rate
            # Authority also scales with altitude; falls off to a hard floor near surfaces.
            amax = max(limit * 1.2, 0.05)
            n = op.norm(a)
            if n > amax:
                a *= amax / n
            target = float(t[1]) if t[1] else min(1.0, n / amax) * .3
            ship.throttle += (target - ship.throttle) * min(1, 5 * dt)
            g = op.norm(grav)
            hold = -grav * min(1.0, amax / g if g else 1.0)     # hover compensation, thrust-limited
            return a + hold
        acc = np.array([self.s["rcs_accel_kms2"], self.s["main_accel_kms2"], self.s["rcs_accel_kms2"]]) * ship.accel_scale
        if boost:
            acc = acc * self.s["boost_multiplier"]
        a = axes @ (t * acc)
        if brake:
            v = ship.speed
            if v > 1e-7:
                a = a - ship.vel / v * min(acc[1], v / max(dt, 1e-6))
        ship.throttle += (float(t[1]) - ship.throttle) * min(1, 5 * dt)
        return a

    def max_acceleration(self, altitude):
        return max(self.speed_limit(altitude, True) * 1.2, .05)


def limit_velocity(ship):
    """Conventional propulsion is kept well below c, so no relativistic flight model is needed."""
    v = ship.speed
    if v > 0.2 * C:
        ship.vel *= 0.2 * C / v
