"""Going down to the ground: the lander HALCYON, the rover SANDPIPER, and the way back to the Meridian.

While an expedition runs, ``sim.ship`` is the craft being flown or driven, so cameras, navigation and
displays follow it. The Meridian keeps its own orbit in ``mother``. Craft are simulated in metres in the
frame that turns with the planet, where parked things stay parked. Contains no Blender code.
"""
import math
from collections import deque
import numpy as np
import orbital_physics as op
from configuration import fmt_distance
from navigation import Waypoint
from spacecraft import Spacecraft
from terrain import Boulders, Terrain

LAND, RETURN = "LAND", "RETURN"
DOCK_AT = np.array([0.0, -5.0, -15.0])      # where the lander waits below the Meridian, ship axes, m


class SurfaceCraft(Spacecraft):
    """A craft with a second state in planet-fixed axes: p (m from the centre), v (m/s), b (orientation)."""
    craft = ""

    def __init__(self):
        super().__init__()
        self.p, self.v, self.b = np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0])
        self.fixed = False          # standing still on the ground

    def place(self, p, up, forward):
        self.p, self.v, self.omega = np.asarray(p, float), np.zeros(3), np.zeros(3)
        f = forward - up * float(forward @ up)
        self.b = op.quat_look(op.unit(f), up)

    def export(self, m, spin):
        """Fill in the ordinary ship state. *m*: planet axes in world space, *spin*: rad/s about its axis."""
        self.pos = m @ self.p / 1000
        self.vel = m @ (self.v + op.cross([0, 0, spin], self.p)) / 1000
        self.q = _quat(m @ op.quat_matrix(self.b))

    def adopt(self, m, spin):
        """The reverse: take the planet-fixed state from pos, vel and q."""
        self.p = m.T @ self.pos * 1000
        self.v = m.T @ self.vel * 1000 - op.cross([0, 0, spin], self.p)
        self.b = _quat(m.T @ op.quat_matrix(self.q))


class Lander(SurfaceCraft):
    NAME, craft = "HALCYON", "lander"
    HULL_RADIUS = .006
    EYE = np.array([0.0, 1.62, 3.42])
    VIEW = (24.0, 9.0, 400.0)       # chase distance: start, nearest, farthest
    FEET = [(2.75, 2.75, 0.0), (-2.75, 2.75, 0.0), (-2.75, -2.75, 0.0), (2.75, -2.75, 0.0)]
    HEIGHT = 0.0                    # the origin lies on the ground when it stands

    def __init__(self):
        super().__init__()
        self.pitch = 0.0            # held nose angle, rad
        self.cut = False            # engines off after touchdown
        self.still = 0.0


class Rover(SurfaceCraft):
    NAME, craft = "SANDPIPER", "rover"
    HULL_RADIUS = .002
    EYE = np.array([-.42, -.02, 1.72])
    VIEW = (9.0, 4.0, 90.0)
    RADIUS = .42                    # wheel
    WHEELS = [(s * 1.12, y, .42) for y in (1.45, 0.0, -1.45) for s in (-1, 1)]     # hubs at rest, m
    HEIGHT = 0.0
    TOP = 14.0                      # m/s

    def __init__(self):
        super().__init__()
        self.steer = 0.0
        self.sink = [0.0] * 6       # suspension travel of each wheel
        self.turn = [0.0] * 6       # wheel rotation
        self.still = self.over = 0.0
        self.grip = 0               # wheels on the ground
        self.odometer = 0.0


def _quat(m):
    return op.quat_look(m[:, 1], m[:, 2])


class CraftMark(Waypoint):
    """Navigation mark that follows a craft."""
    kind = "waypoint"

    def __init__(self, exp, ship, name, cls):
        self.exp, self.ship, self.name, self.cls = exp, ship, name, cls

    @property
    def ref(self):
        return self.ship.ref

    @property
    def offset(self):
        return self.ship.pos

    def info(self):
        return [("CLASS", self.cls)]


class Expedition:
    def __init__(self, sim, threaded=True):
        self.sim = sim
        self.body = sim.ship.ref
        self.mother = sim.ship
        self.terrain = Terrain(self.body, threaded)
        self.rocks = Boulders(self.terrain)
        self.lander, self.rover = Lander(), Rover()
        self.driving = False
        self.landed = False
        self.site = None                    # planet-fixed direction to land at
        self.fine_site = False
        self.agl = 1e6                      # m above the ground
        self.xy = (0.0, 0.0)
        self.tracks = deque(maxlen=900)     # (point, side vector, distance) in planet axes
        self.puffs = np.zeros((0, 9))       # dust: position 3, velocity 3, age, life, size
        self.rng = np.random.default_rng(5)
        self.lamps = False
        self.near_rocks, self.near_at = [], None
        self._frame = None
        self.marks = {"lander": CraftMark(self, self.lander, "Halcyon", "Lander"),
                      "ship": CraftMark(self, self.mother, "Meridian", "Mother ship")}
        self.spin = 2 * math.pi / (self.body.period if self.body.d.get("tidally_locked") and self.body.a else self.body.rotation_period)

    # -- state shared with the simulation ------------------------------------------------------
    @property
    def craft(self):
        return self.rover if self.driving else self.lander

    @property
    def mode(self):
        return self.sim.autopilot.mode

    @mode.setter
    def mode(self, m):
        self.sim.autopilot.mode = m

    @property
    def g(self):
        return self.body.mu * 1e9 / (self.body.radius * 1000) ** 2

    def rotation(self):
        return self.body.rotation(self.sim.t)

    def sun(self):
        """Planet-fixed direction to the main light."""
        s = self.sim.system.primary_light()
        return self.rotation().T @ op.unit(self.sim.states[s][0] - self.sim.states[self.body][0])

    # -- readings for the displays ------------------------------------------------------------
    @property
    def low(self):
        """Near enough to the ground for motion to be shown relative to it."""
        return self.agl < 6e4

    @property
    def speed(self):
        """km/s over the ground when low, along the orbit otherwise."""
        return op.norm(self.craft.v) / 1000 if self.low else self.craft.speed

    def velocity(self):
        """The same as a vector in world axes."""
        return self.rotation() @ self.craft.v / 1000 if self.low else self.craft.vel

    @property
    def climb(self):
        return float(self.craft.v @ op.unit(self.craft.p))

    @property
    def drift(self):
        return math.sqrt(max(0.0, float(self.craft.v @ self.craft.v) - self.climb ** 2))

    def bearing(self, v):
        """Degrees clockwise from north of a vector in planet axes."""
        up = op.unit(self.craft.p)
        east = np.array([-up[1], up[0], 0.0])
        return math.degrees(math.atan2(float(v @ east), float(v @ op.cross(up, east)))) % 360

    @property
    def heading(self):
        return self.bearing(op.quat_matrix(self.craft.b)[:, 1])

    @property
    def incline(self):
        """Slope of the ground below, degrees."""
        return math.degrees(math.atan(math.hypot(*self.terrain.slope(*self.xy, 3.0))))

    @property
    def to_lander(self):
        return op.norm(self.lander.p - self.rover.p) if self.driving else 0.0

    def hint(self):
        """The keys that matter at this moment."""
        if self.driving:
            return "L  BOARD LANDER" if self.to_lander < 14 else "W A S D  DRIVE     SPACE  BRAKE     SHIFT  FAST     N  LAMPS"
        if self.landed:
            return "L  BRING OUT ROVER     O  RETURN TO MERIDIAN     R  LIFT OFF"
        if self.mode:
            return "P  AUTOPILOT OFF" if self.mode == LAND else ""
        if op.norm(self.lander.pos - self.mother.pos) < .25:
            return "P  AUTOMATIC LANDING     L  DOCK AGAIN"
        return "P  AUTOMATIC LANDING     O  RETURN     R / F  UP, DOWN     W A S D  MOVE"

    # -- leaving and joining ----------------------------------------------------------------------
    def launch(self):
        sim, M, L = self.sim, self.mother, self.lander
        L.ref, L.q = self.body, M.q.copy()
        L.pos = M.pos + op.quat_matrix(M.q) @ DOCK_AT / 1000
        L.vel, L.coasting, L.omega = M.vel.copy(), True, np.zeros(3)
        L.adopt(self.rotation(), self.spin)
        sim.ship = L
        self.mode = None
        self.kept_target, sim.nav.target = sim.nav.target, self.marks["ship"]
        self._ground(True)
        sim.notify("HALCYON RELEASED.  P  AUTOMATIC LANDING    O  RETURN TO MERIDIAN")

    def dock(self):
        sim, M = self.sim, self.mother
        self.terrain.close()
        M.omega = np.zeros(3)
        sim.ship, sim.exp = M, None
        self.mode = None
        sim.nav.target = getattr(self, "kept_target", None)
        sim.notify("DOCKED WITH MERIDIAN")

    def abort(self):
        self.dock()
        self.sim.destroyed = None
        self.sim.notify("LANDER LOST. YOU ARE BACK ABOARD, WITH A SPARE IN THE BAY", "caution")

    def deploy(self):
        """Drive the rover down the ramp."""
        L, R, T = self.lander, self.rover, self.terrain
        f = self._local(L)
        ahead = op.quat_matrix(L.b)[:, 1]
        a = np.array([ahead @ f[:, 0], ahead @ f[:, 1]])
        a /= np.hypot(*a) or 1
        x, y = T.to_xy(op.unit(L.p))
        x, y = x + a[0] * 7.2, y + a[1] * 7.2
        self._stand(R, x, y, ahead)
        R.ref = self.body
        self.driving = True
        self.sim.ship = R
        self.sim.nav.target = self.marks["lander"]
        self.sim.notify("SANDPIPER READY.  W A S D  DRIVE    SPACE  BRAKE    L  BOARD LANDER WHEN CLOSE")
        self._export()

    def board(self):
        self.driving = False
        self.sim.ship = self.lander
        self.sim.nav.target = self.marks["ship"]
        self.tracks.append(None)
        self.sim.notify("ROVER STOWED.  R  LIFT OFF    O  RETURN TO MERIDIAN")

    def _stand(self, craft, x, y, forward):
        """Set a craft on the ground at local (x, y), tilted with the slope."""
        T = self.terrain
        f = T.frame(x, y)
        sx, sy = T.slope(x, y, 1.2)
        up = op.unit(f @ np.array([-sx, -sy, 1.0]))
        craft.place(f[:, 2] * (T.R + T.height(x, y) + .02), up, forward)

    # -- commands ---------------------------------------------------------------------------------------
    def command(self, name):
        """True when the key means something different down here than aboard the Meridian."""
        sim = self.sim
        if name == "lander":
            self._transfer()
        elif name == "autopilot":
            if self.driving:
                sim.notify("THE ROVER HAS NO AUTOPILOT", "caution")
            elif self.mode:
                self.mode = None
                sim.notify("AUTOPILOT DISENGAGED")
            elif self.landed:
                sim.notify("ON THE GROUND.  L  ROVER    O  RETURN TO MERIDIAN")
            else:
                self.begin_landing()
        elif name == "orbit":
            if self.driving:
                sim.notify("RETURN TO THE LANDER FIRST", "caution")
            else:
                self._lift()
                self.mode = RETURN
                sim.notify("RETURNING TO MERIDIAN")
        elif name == "lamps":
            self.lamps = not self.lamps
            sim.notify("LAMPS " + ("ON" if self.lamps else "OFF"))
        elif name in ("warp", "warp_up", "warp_down", "smart_cruise"):
            sim.notify("THE WARP DRIVE IS ABOARD THE MERIDIAN", "caution")
        elif name == "match_velocity":
            sim.notify("NOT AVAILABLE IN THIS CRAFT", "caution")
        elif name == "toggle_assist" and self.driving:
            pass
        elif name == "time_faster" and not self.craft.fixed:
            sim.notify("TIME ACCELERATION ONLY WHILE PARKED", "caution")
        else:
            return False
        return True

    def _transfer(self):
        sim = self.sim
        if self.driving:
            d = op.norm(self.rover.p - self.lander.p)
            if d > 14:
                sim.notify(f"LANDER IS {d:,.0f} m AWAY", "caution")
            elif op.norm(self.rover.v) > 3:
                sim.notify("STOP BEFORE BOARDING", "caution")
            else:
                self.board()
        elif self.landed:
            if self.terrain.is_water(*self.xy):
                sim.notify("NO DRY GROUND HERE", "caution")
            else:
                self.deploy()
        elif op.norm(self.lander.pos - self.mother.pos) < .25:
            self.dock()
        else:
            sim.notify("LAND FIRST, THEN  L  BRINGS OUT THE ROVER", "caution")

    # -- choosing a place ------------------------------------------------------------------------------
    def begin_landing(self):
        d = self._choose_site()
        if d is None:
            self.sim.notify("NO SUITABLE GROUND FOUND", "caution")
            return False
        self.site, self.fine_site, self.mode = d, False, LAND
        self.lander.coasting = self.lander.cut = False
        self.sim.notify("LANDING SITE SELECTED. DESCENDING")
        return True

    def _choose_site(self):
        """Level, dry ground in good light, as near as possible to the point below."""
        here, sun = op.unit(self.lander.p), self.sun()
        for reach in (.12 if self.agl < 2e4 else .9, math.pi):
            n = 420
            z = 1 - (1 - math.cos(reach)) * (np.arange(n) + .5) / n
            a, r = np.arange(n) * 2.399963, np.sqrt(np.maximum(0, 1 - z * z))
            x = op.unit(op.cross(here, [.31, .52, .79]))
            y = op.cross(here, x)
            c = here[:, None] * z + x[:, None] * (r * np.cos(a)) + y[:, None] * (r * np.sin(a))
            c[:, 0] = here
            e = 2500.0 / self.terrain.R
            s = np.array([.3, .5, .8])
            t1 = np.cross(c, s, axisa=0, axisc=0)
            t1 /= np.sqrt((t1 ** 2).sum(0))
            t2 = np.cross(c, t1, axis=0)
            pts = np.concatenate([c, c + e * t1, c + e * t2], 1)
            h, wet = self.terrain.survey(pts / np.sqrt((pts ** 2).sum(0)), 1200.0)
            h, wet = h.reshape(3, n), wet.reshape(3, n).any(0)
            slope = np.hypot(h[1] - h[0], h[2] - h[0]) / 2500
            lift = sun @ c                                        # sine of the sun's height
            cost = slope * 6 + np.arccos(np.clip(z, -1, 1)) * .5 + np.maximum(0, .38 - lift) * 8 + np.maximum(0, lift - .75) * .8
            cost = np.where(wet, 1e9, cost)
            if self.body.shader["type"] == "terra":
                cost += np.maximum(0, h[0] - 1200) / 1500 + np.where(h[0] < 60, 1.5, 0) + 2.5 * np.maximum(0, np.abs(c[2]) - .55)
            i = int(np.argmin(cost))
            if cost[i] < 3:
                return c[:, i]
        return c[:, i] if cost[i] < 1e8 else None

    # -- time ----------------------------------------------------------------------------------------------
    def advance(self, n, h):
        """n fixed steps of h seconds, after the simulation clock has moved."""
        sim, dt = self.sim, n * h * self.sim.time_scale
        if dt:
            M = self.mother
            if M.coasting or not sim.flight.assisted:
                M.pos, M.vel = op.propagate(M.pos, M.vel, self.body.mu, dt)
        if sim.time_index:
            if self.craft.coasting and not self.craft.fixed:
                sim.set_time_index(0)
        elif sim.ship is self.craft:
            for i in range(n):
                self.left = (n - i) * h         # the Meridian and the planet already stand at the end of this update
                if sim.destroyed:
                    break
                self._drive(h) if self.driving else self._fly(h)
                if sim.exp is not self:
                    return
        self._ground()
        self.lander.gaze = 0.0 if self.landed or self.mode == RETURN or not self.low else -.30      # watch the ground on the way down
        self._export()
        self._dust(n * h)

    def _export(self):
        m = self.rotation()
        self.lander.export(m, self.spin)
        if self.driving:
            self.rover.export(m, self.spin)

    def _ground(self, wait=False):
        c = self.craft
        d = op.unit(c.p)
        self.xy = self.terrain.to_xy(d) if self.terrain.anchor is not None else (0, 0)
        self.agl = op.norm(c.p) - self.terrain.R - self.terrain.height(*self.xy)
        a = self.terrain.anchor
        self.terrain.update(d, max(self.agl, 0), self.sun(), wait)
        if self.terrain.anchor is not a:
            self._frame = None
        self.xy = self.terrain.to_xy(d)
        self.agl = op.norm(c.p) - self.terrain.R - self.terrain.height(*self.xy)
        if self.agl < 1500:
            if not self.driving and not self.landed:
                self.rocks.keep = None if self.site is None else (*(round(v, 1) for v in self.terrain.to_xy(self.site)), 11.0)
            self.rocks.update(*self.xy)

    def _local(self, craft):
        """Local axes as columns (x, y, up), refreshed every few metres."""
        if self._frame is None or op.norm(craft.p - self._frame[0]) > 4 + 1e-4 * max(self.agl, 0):
            x, y = self.terrain.to_xy(op.unit(craft.p))
            self._frame = (craft.p.copy(), x, y, self.terrain.frame(x, y))
        return self._frame[3]

    def _xy(self, d):
        """Local metres of an offset d (local axes) from the frame's origin."""
        return self._frame[1] + d[0], self._frame[2] + d[1]

    # -- lander ---------------------------------------------------------------------------------------------
    def _lift(self):
        L = self.lander
        L.fixed = L.cut = L.coasting = self.landed = False
        L.still = 0.0

    def _fly(self, h):
        L, ctl, T, sim = self.lander, self.sim.controls, self.terrain, self.sim
        if self.mode and (ctl.has_flight_input() or max(map(abs, ctl.mouse)) > .35):
            self.mode = None
            sim.notify("PILOT OVERRIDE: AUTOPILOT OFF")
        if L.fixed:
            if ctl.axis("up", "down") > 0 or self.mode == RETURN:
                self._lift()
            else:
                L.throttle *= math.exp(-3 * h)
                ctl.mouse[0] *= math.exp(-7 * h)
                ctl.mouse[1] *= math.exp(-7 * h)
                return
        f = self._local(L)
        up = f[:, 2]
        at = f.T @ (L.p - self._frame[0])
        x, y = self._xy(at)
        ground = T.height(x, y)
        self.agl = agl = op.norm(L.p) - T.R - ground
        grav = -L.p * (self.body.mu * 1e9 / op.norm(L.p) ** 3)
        m = op.quat_matrix(L.b)
        t = ctl.translation()
        boost = 3.0 if "boost" in ctl.held else 1.0
        if t.any() or "brake" in ctl.held:
            L.coasting = False
        L.boosting = boost > 1 and bool(t.any())
        near = 1.0 if agl < 6e4 else 0.0
        want = None
        if self.mode == LAND:
            want = self._descend(f, agl)
        elif self.mode == RETURN:
            want = self._ascend(f, agl)
            if want is None:
                self.dock()
                return
        elif L.coasting:
            pass
        elif sim.flight.assisted:
            lim = max(.10 * agl, 3.0) * boost
            if near:
                ahead = m[:, 1] - up * float(m[:, 1] @ up)
                ahead = op.unit(ahead if op.norm(ahead) > .05 else m[:, 2])
                side = op.cross(ahead, up)
                hor = max(.12 * agl, 7.0) * boost
                want = side * t[0] * hor * .6 + ahead * t[1] * hor + up * t[2] * lim
            else:
                want = m @ (t * np.array([.5, 1.0, .5])) * lim
            if agl > 30:                          # never fly into rising ground
                sink = -float(want @ up)
                want = want + up * max(0.0, sink - .35 * agl)
        w = np.array([0, 0, self.spin])
        fict = -2 * op.cross(w, L.v) - op.cross(w, op.cross(w, L.p))
        if L.cut and t[2] <= 0 and self.mode != RETURN:
            a, thrust = np.zeros(3), 0.0
        elif want is not None:
            L.cut = False if t[2] > 0 else L.cut
            dv = want - L.v
            amax = max(6.0, .35 * self.g + 3, .6 * op.norm(want), 1.5 * op.norm(L.v) * (agl > 500))
            a = dv * 2.0
            n = op.norm(a)
            if n > amax:
                a *= amax / n
            if not (self.docking and self.mode == RETURN):     # beside the Meridian both are in free fall
                a = a - grav - fict
            thrust = min(1.0, .28 + .5 * n / amax) if not L.coasting else 0.0
        elif L.coasting:
            a, thrust = np.zeros(3), 0.0
        else:                                    # Newtonian: the main engine pushes along the craft's up axis
            a = m @ (t * np.array([2.0, 2.0, 0])) * boost + m[:, 2] * max(0.0, t[2]) * (self.g * 1.9 + 2.0) * boost + m[:, 2] * min(0.0, t[2]) * 1.5
            thrust = max(0.0, float(t[2]))
        L.throttle += (thrust - L.throttle) * min(1, 6 * h)
        touch, acc, tor = 0, a + grav + fict, np.zeros(3)
        if agl < 12:
            touch, fa, tor = self._feet(L, f, at, m)
            acc = acc + fa
        L.v = L.v + acc * h
        L.p = L.p + L.v * h
        self._attitude(L, f, m, a if want is not None else None, tor, touch, near, h)
        self._touchdown(L, up, agl, touch, h)

    def _feet(self, L, f, at, m):
        """Leg springs and pad friction. Returns (pads down, acceleration, torque) per unit mass."""
        T, g = self.terrain, max(self.g, 2.5)
        k, damp = g / (4 * .11), .55 * 2 * math.sqrt(g / .11) / 4
        b = f.T @ m
        v, w = f.T @ L.v, b @ L.omega
        F, Q, n = np.zeros(3), np.zeros(3), 0
        for foot in L.FEET:
            r = b @ np.array(foot)
            x, y = self._xy(at + r)
            pen = T.height(x, y) - (at[2] + r[2] + self._base())
            if pen <= 0:
                continue
            n += 1
            u = v + op.cross(w, r)
            up = max(0.0, k * min(pen, .5) - damp * u[2] + 60 * max(0.0, pen - .5))
            lat = -u[:2] * 6.0 / 4 * 2
            s, cap = math.hypot(*lat), .9 * up
            if s > cap:
                lat *= cap / s
            a = np.array([lat[0], lat[1], up])
            F += a
            Q += op.cross(r - b @ np.array([0, 0, 1.9]), a)
        return n, f @ F, b.T @ Q / 4.5

    def _base(self):
        """Height of the local frame's origin above the mean radius."""
        return op.norm(self._frame[0]) - self.terrain.R

    def _attitude(self, L, f, m, a, torque, touch, near, h):
        ctl, up = self.sim.controls, f[:, 2]
        yaw, dip = ctl.mouse[0], ctl.mouse[1]
        if touch or not near:
            rate = self.sim.flight.rotation_command(ctl, h) if not touch else np.zeros(3)
            if self.mode and not touch:
                d = self.aim if self.aim is not None else m[:, 1]
                rate = self._turn(m, op.quat_matrix(op.quat_look(op.unit(d), up)), 1.2)
            k = 1 - math.exp(-(1.0 if touch else 5.0) * h)
            L.omega = L.omega + (rate - L.omega) * k + torque * h
        else:
            for i in (0, 1):
                ctl.mouse[i] *= math.exp(-7 * h)
            level = self.sim.flight.assisted or self.mode
            if level:
                L.pitch = max(-.9, min(.45, L.pitch + dip * .9 * h)) if not self.mode else L.pitch * math.exp(-h)
                ahead = m[:, 1] - up * float(m[:, 1] @ up)
                ahead = op.unit(ahead) if op.norm(ahead) > .02 else op.unit(op.cross(up, [.3, .4, .5]))
                if self.mode and self.aim is not None:
                    q = self.aim - up * float(self.aim @ up)
                    ahead = op.unit(ahead + op.unit(q) * 1.2 * h) if op.norm(q) > .05 else ahead
                s = math.sin(-yaw * 1.1 * h * 3)
                ahead = op.unit(ahead + op.cross(up, ahead) * s)
                lean = np.zeros(3) if a is None else (a - up * float(a @ up))
                n = op.norm(lean)
                lean = lean / n * min(.22, n / 30) if n > 1e-6 else lean
                u = op.unit(up + lean)
                fwd = op.unit(ahead * math.cos(L.pitch) + u * math.sin(L.pitch))
                rate = self._turn(m, op.quat_matrix(op.quat_look(fwd, u)), 1.6)
                rate[2] += -yaw * 1.1
                L.omega = L.omega + (rate - L.omega) * (1 - math.exp(-6 * h)) + torque * h
            else:
                r = math.radians(40)
                cmd = np.array([dip * r, ctl.axis("roll_right", "roll_left") * r, -yaw * r])
                L.omega = L.omega + (cmd - L.omega) * (1 - math.exp(-3 * h)) + torque * h
        L.b = op.quat_integrate(L.b, L.omega, h)

    aim = None
    left = 0.0
    docking = False

    @staticmethod
    def _turn(m, goal, gain):
        """Body rates that bring orientation m to goal."""
        e = m.T @ goal
        v = np.array([e[2, 1] - e[1, 2], e[0, 2] - e[2, 0], e[1, 0] - e[0, 1]]) * .5
        s = op.norm(v)
        ang = math.atan2(s, (np.trace(e) - 1) * .5)
        if s < 1e-9:
            return np.array([0, 0, .5]) if ang > 1 else np.zeros(3)
        return v / s * min(1.0, ang * gain)

    def _touchdown(self, L, up, agl, touch, h):
        sim = self.sim
        sink = -float(L.v @ up)
        if agl < -1.2 or (touch and sink > 9):
            sim.destroy(f"IMPACT: {self.body.name.upper()}")
            return
        if touch and sink > 3.5 and L.still >= 0:
            L.integrity -= min(.5, (sink - 3.5) * .09)
            L.still = -.5
            sim.notify("HARD CONTACT", "danger")
            if L.integrity <= 0:
                sim.destroy("LANDER STRUCTURE FAILED")
                return
        if touch >= 2 and sim.controls.axis("up", "down") <= 0 and self.mode != RETURN:
            if not L.cut:
                sim.shake = max(sim.shake, .5)
            L.cut = True
            if self.mode == LAND:
                self.mode = None
        elif not touch and agl > 1.5:
            L.cut = False
        if L.cut and op.norm(L.v) < .06 and op.norm(L.omega) < .03:
            L.still += h
            if L.still > .6:
                L.fixed = self.landed = True
                L.v, L.omega = np.zeros(3), np.zeros(3)
                L.still, L.pitch = 0.0, 0.0
                self.rocks.keep = (*(round(q, 1) for q in self.terrain.to_xy(op.unit(L.p))), 9.0)
                name = self.body.name.upper()
                sim.notify(f"THE HALCYON HAS LANDED ON {name}.  L  BRINGS OUT THE ROVER")
                sim.discover(self.body)
        else:
            L.still = min(L.still + h, 0.0)

    # -- guidance ----------------------------------------------------------------------------------------------
    def _descend(self, f, agl):
        """Velocity toward the landing site: sideways first, then down, always slowing."""
        L, T = self.lander, self.terrain
        up = f[:, 2]
        if agl < 700 and not self.fine_site:
            spot = T.flat_spot(*T.to_xy(self.site))
            if spot and T.low <= 3:
                self.site = np.array(T.direction(*spot))
                self.fine_site = True
        ang = math.acos(max(-1.0, min(1.0, float(op.unit(L.p) @ self.site))))
        D = ang * T.R if ang > 1e-5 else op.norm(self.site - op.unit(L.p)) * T.R
        way = self.site - up * float(self.site @ up)
        way = op.unit(way) if op.norm(way) > 1e-12 else f[:, 0]
        self.aim = way if D > 30 else None
        r = op.norm(L.p) / T.R                      # ground speed is scaled up with height
        out = way * min(.26 * D * r, 2.5 * D) + up * (0.0 if D > 60 else 0.0)
        floor = min(.30 * D, 4e4 + .05 * D) if D > 4 else 0.0
        if not self.fine_site:
            floor = max(floor, 260.0)
        gap = agl - floor
        down = min(.17 * gap, agl * .17) if gap > 0 else .4 * gap
        if gap > 0 and self.fine_site and D <= 4:
            down = max(down, .75 + .02 * agl)
        return out - up * down

    def _ascend(self, f, agl):
        """Velocity toward the Meridian; None when close enough to dock."""
        L, M = self.lander, self.mother
        m = self.rotation()
        goal = m.T @ (M.pos * 1000 + op.quat_matrix(M.q) @ DOCK_AT)
        vm = m.T @ M.vel * 1000 - op.cross([0, 0, self.spin], goal)
        d = goal - vm * self.left - L.p
        dist = op.norm(d)
        self.docking = dist < 5000
        if dist < 8:
            return None
        up, r, rg = f[:, 2], op.norm(L.p), op.norm(goal)
        ang = math.acos(max(-1.0, min(1.0, float(L.p @ goal) / (r * rg))))
        if agl < 400 and dist > 2000:
            self.aim = None
            return up * (4.0 + .55 * agl)
        self.aim = d
        if ang > .3:                                # go round the planet, not through it
            way = op.unit(goal / rg - up * float(goal @ up) / rg)
            climb = .20 * (rg - r)
            along = min(.20 * ang * r, 1.2 * max(agl, 500.0))
            return way * along + up * climb
        return vm + d / dist * max(1.5, min(.28 * dist, 1.2 * max(agl, 500.0)))

    # -- rover -------------------------------------------------------------------------------------------------
    def _drive(self, h):
        R, ctl, T, sim = self.rover, self.sim.controls, self.terrain, self.sim
        gas, turn = ctl.axis("forward", "reverse"), ctl.axis("right", "left")
        brake = "brake" in ctl.held
        ctl.mouse[:] = 0.0, 0.0
        f = self._local(R)
        at = f.T @ (R.p - self._frame[0])
        base = self._base()
        m = f.T @ op.quat_matrix(R.b)               # body axes in local axes
        v = f.T @ R.v
        long_ = float(v @ m[:, 1])
        limit = .50 / (1 + (abs(long_) / 9.0) ** 2)
        R.steer += (turn * limit - R.steer) * min(1.0, 6 * h)
        if R.fixed:
            if gas or op.norm(R.v) > .2:
                R.fixed = False
            else:
                R.throttle *= math.exp(-6 * h)
                return
        x, y = self._xy(at)
        sx, sy = T.slope(x, y, .9)
        nrm = np.array([-sx, -sy, 1.0]) / math.sqrt(sx * sx + sy * sy + 1)
        if self.near_at is None or abs(x - self.near_at[0]) + abs(y - self.near_at[1]) > 1.5:
            self.near_at = (x, y)
            self.near_rocks = [tuple(q[:4]) for q in self.rocks.near(x, y, 7.0)]
        g = self.g
        stiff = max(g, 2.2) / (6 * .10)
        damp = .50 * 2 * math.sqrt(6 * stiff) / 6
        w = m @ R.omega
        top = R.TOP * (1.75 if "boost" in ctl.held else 1.0)
        goal = gas * (top if gas > 0 else 5.0)
        F, Q = np.array([0.0, 0.0, -g]), np.zeros(3)
        cog = m @ np.array([0, 0, .55])
        R.grip, slip = 0, 0.0
        for i, hub in enumerate(R.WHEELS):
            r = m @ np.array(hub)
            px, py = self._xy(at + r)
            ground = T.height(px, py)
            for qx, qy, qz, qr in self.near_rocks:              # wheels ride over small stones
                d2 = (px - qx) ** 2 + (py - qy) ** 2
                if qr < .30 and d2 < qr * qr:
                    ground = max(ground, qz + math.sqrt(qr * qr - d2) * .8)
            pen = ground - (base + at[2] + r[2] - R.RADIUS)
            R.sink[i] += (max(-.22, min(.10, pen)) - R.sink[i]) * min(1, 25 * h)
            u = v + op.cross(w, r - m[:, 2] * R.RADIUS)
            a = R.steer if i < 2 else -R.steer * .75 if i > 3 else 0.0
            ahead = m[:, 1] * math.cos(a) + m[:, 0] * math.sin(a)
            fwd = float(u @ ahead)
            if pen <= -.02:
                R.turn[i] += goal / R.RADIUS * h * .6
                continue
            R.grip += 1
            N = max(0.0, stiff * (pen + .02) - damp * float(u @ nrm) + 90 * max(0.0, pen - .24))
            side = op.cross(ahead, nrm)
            hold = 6.0 / (1 + 36 * float(u @ u)) if brake or not gas and long_ * long_ < .1 else 0.0       # the brakes grip once it stands
            lat = -float(u @ side) * (1.6 + hold)
            if brake or hold:
                push = -fwd * (1.6 + hold)
            elif gas:
                push = max(-.75, min(.75, (goal - fwd) * .5))
            else:
                push = -fwd * .10
            grip = .95 * N + .30                         # cleats bite even where weight is slight
            s = math.hypot(lat, push)
            if s > grip:
                lat, push = lat * grip / s, push * grip / s
                slip = max(slip, 1.0)
            q = nrm * N + side * lat + ahead * push
            F += q
            Q += op.cross(r - m[:, 2] * R.RADIUS - cog, q)
            R.turn[i] += fwd / R.RADIUS * h
        F += self._bump(at, v)
        loose = 1.4 if R.grip else .5
        R.omega = R.omega + (m.T @ Q / np.array([1.5, .9, 1.9]) - R.omega * loose) * h
        if R.grip < 2:                                         # reaction wheels keep it level in a jump
            lean = m.T @ op.cross(m[:, 2], nrm)
            R.omega += lean * 2.2 * h
        v = v + F * h
        dv = v - f.T @ R.v
        R.v = f @ v
        R.p = R.p + R.v * h
        R.b = op.quat_integrate(R.b, R.omega, h)
        speed = op.norm(v)
        R.throttle += ((abs(goal - long_) / top * .6 + .3 if gas else 0.0) - R.throttle) * min(1, 6 * h)
        self._rover_state(R, m, nrm, v, at, base, gas, h, dv)
        if R.grip:
            R.odometer += speed * h
            self._leave_tracks(R, f, m, nrm)
            if speed > 1.5 and self.rng.random() < (.10 + .25 * slip) * min(1, speed / 9):
                self._puff(R, f, m, v)

    def _bump(self, at, v):
        """Push from boulders too big to climb."""
        x, y = self._xy(at)
        F = np.zeros(3)
        for qx, qy, qz, qr in self.near_rocks:
            if qr < .30:
                continue
            dx, dy = x - qx, y - qy
            d = math.hypot(dx, dy) or 1e-6
            pen = 1.45 + qr * .85 - d
            if pen > 0:
                vn = (v[0] * dx + v[1] * dy) / d
                a = 60 * pen - 9 * min(vn, 0)
                F += np.array([dx / d * a, dy / d * a, 0])
                if vn < -2.5:
                    self.sim.shake = max(self.sim.shake, min(1.0, -vn * .12))
                    self.rover.integrity -= max(0.0, -vn - 6) * .01
        return F

    def _rover_state(self, R, m, nrm, v, at, base, gas, h, dv):
        sim = self.sim
        ground = self.terrain.height(*self._xy(at))
        self.agl = base + at[2] - ground
        if self.agl < -.6:                                     # finer ground arrived above the wheels
            R.p = R.p + self._frame[3][:, 2] * (-self.agl + .05)
            R.v = R.v * .5
        jolt = op.norm(dv) / h
        if jolt > 25:
            sim.shake = max(sim.shake, min(.6, jolt / 120))
        R.over = R.over + h if m[2, 2] < .25 and op.norm(v) < 1.5 else 0.0
        if R.over > 2.0:
            x, y = self._xy(at)
            self._stand(R, x, y, op.quat_matrix(R.b)[:, 1])
            R.over = 0.0
            sim.notify("ROVER RIGHTED", "caution")
        if not gas and R.grip >= 4 and op.norm(v) < .10 and op.norm(R.omega) < .10:
            R.still += h
            if R.still > .35:
                R.fixed, R.still = True, 0.0
                R.v, R.omega = np.zeros(3), np.zeros(3)
        else:
            R.still = 0.0
        x, y = self._xy(at)
        ahead = R.v if op.norm(R.v) > .5 else self._frame[3] @ m[:, 1]
        p = self._frame[3].T @ op.unit(ahead)
        if self.terrain.is_water(x + p[0] * 2.5, y + p[1] * 2.5):
            into = float(R.v @ (self._frame[3] @ p))
            if into > 0:
                R.v = R.v - self._frame[3] @ p * into
                sim.notify("WATER AHEAD", "caution")
        R.integrity = min(1.0, max(.05, R.integrity + h * .01))

    # -- traces on the ground -----------------------------------------------------------------------------------------
    def _leave_tracks(self, R, f, m, nrm):
        last = self.tracks[-1] if self.tracks else None
        q = R.p + f @ (m[:, 1] * -1.45)
        if last is None or op.norm(q - last[0]) > .45:
            side = f @ op.unit(op.cross(m[:, 1], nrm))
            x, y = self.terrain.to_xy(op.unit(q))
            self.tracks.append((op.unit(q) * (self.terrain.R + self.terrain.height(x, y)), side, R.odometer))

    def _puff(self, R, f, m, v):
        i = int(self.rng.integers(2, 6))
        hub = m @ np.array(R.WHEELS[i]) - m[:, 2] * .35
        kick = -m[:, 1] * float(v @ m[:, 1]) * .28 + np.array([0, 0, .9]) + self.rng.normal(0, .45, 3)
        self._emit(R.p + f @ hub, R.v * .35 + f @ kick, .28)

    def _emit(self, p, v, size):
        thick = bool(self.body.atmosphere)
        row = np.array([*p, *v, 0.0, 2.6 if thick else 1.8, size])
        self.puffs = np.vstack([self.puffs, row])[-260:]

    def _dust(self, dt):
        L = self.lander
        if not self.driving and L.throttle > .12 and self.agl < 22 and self.agl > -1 and not self.sim.time_index:
            f = self._local(L)
            n = self.rng.poisson(110 * dt * (1 - self.agl / 22) * L.throttle * 1.6)
            for _ in range(int(n)):                            # blown outward along the ground
                a = self.rng.uniform(0, 2 * math.pi)
                out = f[:, 0] * math.cos(a) + f[:, 1] * math.sin(a)
                self._emit(L.p - f[:, 2] * (self.agl - .3) + out * self.rng.uniform(1, 4), out * self.rng.uniform(5, 13) + f[:, 2] * self.rng.uniform(.2, 1.6), .8)
        q = self.puffs
        if len(q) and dt:
            up = op.unit(self.craft.p)
            q[:, 6] += dt
            if self.body.atmosphere:                           # air stops the dust and lets it hang
                q[:, 3:6] *= math.exp(-2.4 * dt)
                q[:, 3:6] += up * .25 * dt
            else:
                q[:, 3:6] -= up * self.g * dt
            q[:, :3] += q[:, 3:6] * dt
            q[:, 8] += dt * (.75 if self.body.atmosphere else .35)
            self.puffs = q[q[:, 6] < q[:, 7]]

    # -- saving ---------------------------------------------------------------------------------------------------------
    def state(self):
        def craft(c):
            return {"p": c.p.tolist(), "v": c.v.tolist(), "b": c.b.tolist(), "fixed": c.fixed, "coasting": c.coasting, "integrity": c.integrity}
        M = self.mother
        return {"body": self.body.name, "anchor": self.terrain.anchor.tolist(), "driving": self.driving, "landed": self.landed, "lamps": self.lamps, "lander": craft(self.lander), "rover": craft(self.rover),
                "odometer": self.rover.odometer}

    @classmethod
    def restore(cls, sim, d, threaded=True):
        """Rebuild from state(). sim.ship must already be the Meridian in her orbit."""
        e = cls(sim, threaded)
        e.terrain._set_anchor(np.array(d["anchor"], float))       # the same grid, so the ground is the same to the millimetre
        for c, s in ((e.lander, d["lander"]), (e.rover, d["rover"])):
            c.ref = e.body
            c.p, c.v, c.b = (np.array(s[k], float) for k in ("p", "v", "b"))
            c.fixed, c.coasting, c.integrity = s["fixed"], s["coasting"], s["integrity"]
        e.driving, e.landed, e.lamps, e.rover.odometer = d["driving"], d["landed"], d["lamps"], d["odometer"]
        e.lander.cut = e.landed
        sim.exp, sim.ship = e, e.craft
        e.rocks.keep = None
        e._ground(True)
        if e.landed:
            e.rocks.keep = (*(round(q, 1) for q in e.terrain.to_xy(op.unit(e.lander.p))), 9.0)
        for c in ([e.lander] if e.landed else []) + ([e.rover] if e.driving else []):
            x, y = e.terrain.to_xy(op.unit(c.p))
            low = op.norm(c.p) - e.terrain.R - e.terrain.height(x, y)
            if low < -.05:                                     # never restore a craft inside the ground
                c.p = c.p + op.unit(c.p) * (.02 - low)
        e._export()
        return e
