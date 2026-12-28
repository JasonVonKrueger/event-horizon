"""Spacecraft state and rigid-body dynamics (no rendering)."""
import math
import numpy as np
import orbital_physics as op


class Spacecraft:
    """ISV Meridian. Position and velocity are relative to ``ref``, the local reference body.

    Storing state relative to a nearby body is what keeps double precision at sub-metre
    level anywhere in the universe (the simulation half of the floating origin).
    """
    NAME = "ISV MERIDIAN"
    HULL_RADIUS = 0.034     # km
    craft = ""               # "lander" or "rover" for the landing craft
    EYE = np.array([0.0, 22.05, 1.62])      # pilot eye point, m
    VIEW = (125.0, 48.0, 900.0)             # chase camera distance: start, nearest, farthest
    gaze = 0.0                      # where the pilot's head rests, rad above the nose

    def __init__(self):
        self.ref = None
        self.pos = np.zeros(3)
        self.vel = np.zeros(3)
        self.q = np.array([1.0, 0, 0, 0])
        self.omega = np.zeros(3)        # body rates, rad/s
        self.accel_cmd = np.zeros(3)    # world-space engine acceleration, km/s^2
        self.accel_scale = 1.0
        self.throttle = 0.0             # signed, for display and engine glow
        self.rcs = np.zeros(3)
        self.boosting = False
        self.coasting = False           # True while in free fall under assisted flight
        self.integrity = 1.0
        self.radiation = 0.0

    @property
    def axes(self):
        m = op.quat_matrix(self.q)
        return m[:, 0], m[:, 1], m[:, 2]

    @property
    def forward(self):
        return op.quat_matrix(self.q)[:, 1]

    @property
    def speed(self):
        return op.norm(self.vel)

    def rotate(self, rate_cmd, response, dt):
        """First-order lag toward the commanded body rates (rotational damping)."""
        self.omega += (rate_cmd - self.omega) * (1 - math.exp(-response * dt))
        self.q = op.quat_integrate(self.q, self.omega, dt)

    def turn_toward(self, direction, dt, max_rate=0.9, up=None):
        """Critically damped slew that points the nose along *direction*. Returns error in radians."""
        r, f, u = self.axes
        d = op.unit(direction)
        err = math.acos(max(-1.0, min(1.0, float(f @ d))))
        axis = op.cross(f, d)
        if op.norm(axis) < 1e-9:
            axis = u if err > 1 else np.zeros(3)
        if err > 1e-9 and op.norm(axis) > 0:
            axis = op.unit(axis)
        rate = min(max_rate, 2.2 * err)
        cmd = np.array([axis @ r, axis @ f, axis @ u]) * rate
        if up is not None and err < 1.0:
            side = float(np.dot(r, up))
            cmd[1] += max(-.5, min(.5, 1.6 * side)) * (1.0 - err)
        self.rotate(cmd, 5.0, dt)
        return err

    def set_ref(self, body, states):
        """Re-express position and velocity relative to another body with no jump."""
        if self.ref is body:
            return
        if self.ref is not None:
            p0, v0 = states[self.ref]
            p1, v1 = states[body]
            self.pos = self.pos + (p0 - p1)
            self.vel = self.vel + (v0 - v1)
        self.ref = body
