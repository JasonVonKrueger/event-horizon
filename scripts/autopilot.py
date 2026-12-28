"""Autopilot: destination travel, orbit insertion, velocity matching, braking."""
import math
import numpy as np
import orbital_physics as op


class Autopilot:
    """Produces engine acceleration and attitude commands. Any pilot input cancels it."""

    def __init__(self, sim):
        self.sim = sim
        self.mode = None            # None, GOTO, ORBIT, MATCH
        self.orbit_axis = None
        self.orbit_radius = 0.0
        self.orbit_body = None
        self.settled = 0.0

    @property
    def engaged(self):
        return self.mode is not None

    def cancel(self, message=None):
        if self.mode and message:
            self.sim.notify(message)
        self.mode = None

    def goto(self):
        sim = self.sim
        t = sim.nav.target
        if t is None:
            sim.notify("AUTOPILOT: NO TARGET SELECTED", "caution")
            return False
        self.mode = "GOTO"
        if sim.trip_needed(t):
            if not sim.engage_warp():
                self.mode = None
                return False
        elif t.is_massive:
            return self.orbit(t)
        else:
            self.mode = "MATCH"
        return True

    def orbit(self, body=None):
        """Begin insertion into a circular orbit at the current radius (raised if unsafe)."""
        sim, ship = self.sim, self.sim.ship
        body = body or ship.ref
        if not body.is_massive or body.kind == "barycenter":
            sim.notify("ORBIT: NO MASSIVE BODY IN RANGE", "caution")
            return False
        if body is not ship.ref:
            sim.notify(f"ORBIT: OUTSIDE {body.name.upper()} SPHERE OF INFLUENCE", "caution")
            return False
        r = op.norm(ship.pos)
        lo = body.radius * 1.06 + body.atmo_height
        if body.kind == "star":
            lo = body.radius * 3
        if body.kind == "black_hole":
            lo = body.radius * 40
        # Stay where the ship arrived when that is safe: a small moon's gravity makes long descents take an hour.
        self.orbit_radius = max(min(r, body.soi * .75), lo)
        h = np.cross(ship.pos, ship.vel)
        if op.norm(ship.vel) < .1 * op.circular_velocity(body.mu, r):
            # Prograde, close to the direction the ship already faces.
            f = ship.forward - op.unit(ship.pos) * float(ship.forward @ op.unit(ship.pos))
            h = np.cross(ship.pos, f if op.norm(f) > .15 else np.cross([0, 0, 1.0], ship.pos))
            if op.norm(h) < 1e-6 * r:
                h = np.cross(ship.pos, [1.0, 0, 0])
        self.orbit_axis = op.unit(h)
        self.orbit_body = body
        self.mode = "ORBIT"
        self.settled = 0.0
        sim.notify(f"ORBITAL INSERTION: {body.name.upper()}")
        return True

    def orbit_guidance(self, grav, dt):
        """Engine acceleration steering onto the circular orbit; None once established."""
        sim, ship = self.sim, self.sim.ship
        body = self.orbit_body
        if ship.ref is not body:
            self.cancel("ORBIT INSERTION ABORTED")
            return np.zeros(3)
        r = op.norm(ship.pos)
        rad = ship.pos / r
        gm = op.norm(grav) * r * r if body.kind == "black_hole" else body.mu
        tangent = op.unit(np.cross(self.orbit_axis, rad))
        plane_err = float(ship.pos @ self.orbit_axis)
        vc = math.sqrt(gm / r)
        gain = max(.02, vc / r * 6)
        want = tangent * vc + rad * np.clip((self.orbit_radius - r) * gain, -.4 * vc, .4 * vc) - self.orbit_axis * np.clip(plane_err * gain, -.3 * vc, .3 * vc)
        dv = want - ship.vel
        n = op.norm(dv)
        amax = max(vc / 9.0, .02)
        a = dv * 1.5
        an = op.norm(a)
        if an > amax:
            a *= amax / an
        if n < 2e-3 * vc and abs(r - self.orbit_radius) < 4e-3 * r:
            self.settled += dt
            if self.settled > .5:
                ship.vel = tangent * vc
                ship.coasting = True
                self.mode = None
                sim.on_orbit(body, r)
                return np.zeros(3)
        ship.throttle += (min(1.0, n / vc * 1.5 + .05) - ship.throttle) * min(1, 3 * dt)
        # Cancel the non-centripetal remainder of gravity while the velocity is wrong.
        v_t = ship.vel - rad * float(ship.vel @ rad)
        return a - grav - rad * float(v_t @ v_t) / r
