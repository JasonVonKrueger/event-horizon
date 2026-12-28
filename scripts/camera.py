"""Camera rig: cockpit, damped chase and free cameras. Offsets are metres in ship space."""
import math
import numpy as np
import orbital_physics as op

COCKPIT, CHASE, FREE = "COCKPIT", "CHASE", "FREE"
EYE = np.array([0.0, 22.05, 1.62])      # pilot eye point


class CameraRig:
    def __init__(self, fov_deg):
        self.cockpit_fov = math.radians(fov_deg)
        self.mode = COCKPIT
        self.yaw = self.pitch = 0.0         # head look
        self.orbit = [0.55, 0.20]           # chase azimuth/elevation offset from astern
        self.dist = 125.0
        self.q = None                       # lagged chase orientation
        self.free_pos = np.array([55.0, -60.0, 22.0])
        self.free_q = op.quat_look([-.62, .75, -.2], [0, 0, 1])
        self.looking = False
        self.sway = np.zeros(3)

    @property
    def fov(self):
        """External cameras use a longer lens, so planets near the frame edge keep their shape."""
        return self.cockpit_fov if self.mode == COCKPIT else self.cockpit_fov * .72

    def cycle(self):
        self.mode = {COCKPIT: CHASE, CHASE: FREE, FREE: COCKPIT}[self.mode]
        self.q = None
        return self.mode

    def look(self, dx, dy):
        """Mouse motion while the look button is held (or always, in free mode)."""
        if self.mode == COCKPIT:
            self.yaw = max(-2.4, min(2.4, self.yaw - dx))
            self.pitch = max(-1.2, min(1.2, self.pitch + dy))
        elif self.mode == CHASE:
            self.orbit[0] -= dx * 1.6
            self.orbit[1] = max(-1.5, min(1.5, self.orbit[1] - dy * 1.6))
        else:
            self.free_q = op.quat_mul(self.free_q, op.quat_axis([0, 0, 1], -dx))
            self.free_q = op.quat_mul(self.free_q, op.quat_axis([1, 0, 0], dy))
            self.free_q /= np.linalg.norm(self.free_q)

    def zoom(self, k):
        self.dist = max(48.0, min(900.0, self.dist * k))

    def fly_free(self, t, dt, fast):
        m = op.quat_matrix(self.free_q)
        self.free_pos = self.free_pos + m @ t * dt * (160.0 if fast else 28.0)
        n = np.linalg.norm(self.free_pos)
        if n > 6000:
            self.free_pos *= 6000 / n

    def update(self, ship, dt, accel_kms2=None):
        if not self.looking and self.mode == COCKPIT:
            k = math.exp(-4 * dt)
            self.yaw *= k
            self.pitch *= k
        if self.q is None:
            self.q = ship.q.copy()
        # Damped slerp-like follow
        d = ship.q if float(self.q @ ship.q) >= 0 else -ship.q
        self.q = self.q + (d - self.q) * (1 - math.exp(-3.2 * dt))
        self.q /= np.linalg.norm(self.q)
        # Head sway under rotation, small and damped
        target = np.array([ship.omega[2], 0, -ship.omega[0]]) * .035
        self.sway += (target - self.sway) * (1 - math.exp(-5 * dt))

    def pose(self, ship):
        """(offset in metres in world axes, right, up, forward)."""
        ms = op.quat_matrix(ship.q)
        if self.mode == COCKPIT:
            m = ms @ op.quat_matrix(op.quat_mul(op.quat_axis([0, 0, 1], self.yaw), op.quat_axis([1, 0, 0], self.pitch)))
            return ms @ (EYE + self.sway), m[:, 0], m[:, 2], m[:, 1]
        if self.mode == CHASE:
            mq = op.quat_matrix(ship.q if self.q is None else self.q)     # a frame can be drawn before the first update
            az, el = self.orbit
            back = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
            off = mq @ (back * self.dist)
            m = op.quat_matrix(op.quat_look(-off + mq @ np.array([0, 0, 5.0]), mq[:, 2]))
            return off, m[:, 0], m[:, 2], m[:, 1]
        m = op.quat_matrix(self.free_q)
        return self.free_pos.copy(), m[:, 0], m[:, 2], m[:, 1]
