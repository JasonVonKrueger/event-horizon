"""Simulation core: owns the universe, ship and all subsystems. Contains no Blender code.

Use ``Simulation().update(real_dt)`` from any host: the Blender operator, a test, or
eventually a dedicated engine.
"""
import math
import numpy as np
import configuration as cfg
import orbital_physics as op
import warp_drive as wd
import black_hole
from configuration import LY, AU, C, fmt_distance
from universe import Universe, StarSystem
from spacecraft import Spacecraft
from flight_controls import ControlState, FlightController, limit_velocity
from navigation import Navigation, Waypoint
from autopilot import Autopilot
from optimization import RockField
from expedition import Expedition
from terrain import Terrain

TIME_SCALES = [1, 10, 100, 1000, 10000, 100000, 1000000]
SAFETY_TEXT = {"warp": "WARP INHIBITED"}


class Simulation:
    def __init__(self, settings=None):
        self.settings = settings or cfg.load_settings()
        self.universe = Universe(self.settings["universe_seed"])
        self.controls = ControlState()
        self.flight = FlightController(self.settings)
        self.warp = wd.WarpDrive(self.settings)
        self.ship = Spacecraft()
        self.t = 0.0                    # universe time, s
        self.elapsed = 0.0              # real mission time, s
        self.time_index = 0
        self.accum = 0.0
        self.messages = []              # [text, level, age]
        self.discoveries = {}
        self.scan = None                # [target, progress]
        self.destroyed = None           # [reason, seconds]
        self.checkpoint = None
        self.proximity = None           # (name, seconds, distance)
        self.shake = 0.0
        self.face = None                # body to turn toward after an arrival
        self.system = None
        self.exp = None                 # Expedition while the lander is away from the Meridian
        self.threaded = True            # build terrain on a worker thread
        self.rocks = RockField(self.settings)
        self._load_system("helios")
        self.nav = Navigation(self)
        self.autopilot = Autopilot(self)
        self.new_game()

    # -- setup -------------------------------------------------------------------
    def new_game(self):
        """Opening shot: off Aurelia's sunlit limb with Selene beyond it."""
        self._load_system("helios")
        earth, moon = self.system.by_name["Aurelia"], self.system.by_name["Selene"]
        pe, pm, ps = (self.states[b][0] for b in (earth, moon, self.system.root))
        to_moon, to_sun = op.unit(pm - pe), op.unit(ps - pe)
        up = op.unit(op.cross(to_moon, to_sun))
        if up[2] < 0:
            up = -up
        side = op.unit(op.cross(to_moon, up))
        self._end_expedition()
        ship = self.ship
        ship.__init__()
        ship.ref = earth
        # Planet fills the left of the canopy; the moon hangs over open space to the right.
        ship.pos = -to_moon * earth.radius * 1.95 + side * earth.radius * 1.22 * (1 if side @ to_sun > 0 else -1) + up * earth.radius * .35
        look = op.unit(pm - pe - ship.pos)
        ship.q = op.quat_look(op.unit(look * 1.0 + op.unit(-ship.pos) * .40), up)
        self.nav.refresh_markers(True)
        self.nav.target = None
        self.nav.history = [("helios", "Aurelia")]
        self.save_checkpoint()

    def _load_system(self, key):
        self.system = self.universe.load(key)
        self.states = self.system.positions(self.t)
        self.rocks.clear()

    def _end_expedition(self):
        if self.exp:
            self.exp.terrain.close()
            self.ship, self.exp = self.exp.mother, None

    # -- convenient state -----------------------------------------------------------
    @property
    def ship_pos(self):
        return self.states[self.ship.ref][0] + self.ship.pos

    @property
    def ship_vel(self):
        return self.states[self.ship.ref][1] + self.ship.vel

    @property
    def pos_ly(self):
        return self.system.pos_ly + self.ship_pos / LY

    @property
    def deep_space(self):
        return op.norm(self.ship_pos) > 0.02 * LY

    @property
    def time_scale(self):
        return TIME_SCALES[self.time_index]

    @property
    def altitude(self):
        """Distance to the surface of the reference body (or to the centre of small anchors)."""
        if self.exp:
            return max(self.exp.agl, 0.0) / 1000
        ref = self.ship.ref
        r = op.norm(self.ship.pos)
        if ref.kind == "barycenter":
            near = min((op.norm(self.states[b][0] - self.ship_pos) - b.radius for b in self.system.stars), default=r)
            return max(near, 1.0)
        if ref.is_massive:
            return max(r - ref.radius, 0.0)
        return max(r, 8.0)

    def notify(self, text, level="info"):
        if self.messages and self.messages[-1][0] == text:
            self.messages[-1][2] = 0.0
            return
        self.messages.append([text, level, 0.0])
        del self.messages[:-4]

    # -- gravity ------------------------------------------------------------------------
    def true_gravity(self, pos=None):
        """Physical gravitational acceleration from the reference body, km/s^2."""
        ref = self.ship.ref
        pos = self.ship.pos if pos is None else pos
        if not ref.is_massive and ref.kind != "barycenter":
            return np.zeros(3)
        if ref.kind == "black_hole":
            return op.pseudo_newtonian_gravity(pos, ref.mu, ref.radius)
        return op.gravity(pos, ref.mu)

    def applied_gravity(self, pos=None):
        """Gravity acting on the ship. Near a black hole the warp hull attenuates it
        (fictional; see black_hole.compensation)."""
        g = self.true_gravity(pos)
        if self.ship.ref.kind == "black_hole" and self.settings["physics"]["gravity_compensation"]:
            g = g * black_hole.compensation(self.ship.ref)
        return g

    def gravity_status(self):
        """Values for the HUD gravity indicator."""
        ref = self.ship.ref
        r = max(op.norm(self.ship.pos), 1e-6)
        g = op.norm(self.true_gravity()) / cfg.G0
        out = {"g": g, "vesc": op.escape_velocity(ref.mu, r), "danger": 0.0, "level": "info", "text": ""}
        if ref.kind == "black_hole":
            out.update(black_hole.danger(ref, r, op.norm(self.applied_gravity()), self.flight.max_acceleration(self.altitude)))
        elif ref.kind == "star":
            x = r / ref.radius
            out["danger"] = max(0.0, min(1.0, (5 - x) / 3.5))
            if x < 3:
                out.update(level="caution" if x > 1.8 else "danger", text="STELLAR THERMAL LIMIT")
        return out

    # -- warp ------------------------------------------------------------------------------
    def _arrival_offset(self, target):
        """Arrival point relative to the target centre, on the approach side but biased to daylight."""
        away = op.unit(-self.nav.vector_to(target))
        if target.kind == "system":
            return None
        dist = target.safe_distance if hasattr(target, "safe_distance") else 1.0
        if target.kind in ("planet", "moon"):
            star = self.system.primary_light()
            sun = op.unit(self.states[star][0] - self.states[target][0])
            c = float(away @ sun)
            if c < .45:
                # Swing the arrival point toward a three-quarter-lit view.
                side = sun - away * c
                if op.norm(side) < 1e-3:
                    side = op.cross(sun, [0, 0, 1.0])
                away = op.unit(sun * .55 + op.unit(side - sun * float(side @ sun) + away * .6) * .83)
        if target.kind == "belt" and target.d.get("rocks", {}).get("flat"):
            n = target.parent.spin_axis()
            flat = op.unit(away - n * float(away @ n))
            away = op.unit(flat + n * .30)
        return away * dist

    def _obstacles(self, target):
        """Exclusion spheres relative to the warp frame origin (target or system root)."""
        base = self.states[target][0] if target in self.states else np.zeros(3)
        obs = []
        for b in self.system.bodies:
            if b.is_massive:
                rad = b.exclusion_radius
                if b is target:
                    rad = min(rad, b.safe_distance * .98)
                obs.append((self.states[b][0] - base, rad, b.name))
        return obs

    def trip_needed(self, t):
        d = self.nav.distance(t)
        if self.exp:
            return False
        if hasattr(t, "pos_ly"):
            return True
        if t.kind == "waypoint":
            return d > 500
        return d > max(t.safe_distance * 1.6, 150.0)

    def _scales(self, target):
        ref = self.ship.ref
        s0 = max(.05 * op.norm(self.ship.pos), .02) if ref.is_massive else 20.0
        if target.kind in ("system", "nebula"):
            r0 = 50.0 if target.kind == "system" else 1e-4 * target.radius_ly * LY
        elif target.kind == "waypoint":
            r0 = 1.0
        else:
            r0 = max(target.safe_distance * .02, .02)
        return s0, r0

    def trip_estimate(self, t):
        """(eta seconds or None, recommended factor)."""
        if self.warp.cruising and self.warp.dest is t:
            return self.warp.time_to_go(), self.warp.effective_factor
        d = self.nav.distance(t)
        if not self.trip_needed(t):
            rel = self.nav.relative_velocity(t)
            c = float(rel @ op.unit(self.nav.vector_to(t)))
            return (d / c if c > 1e-3 else None), 0.0
        return self.warp.estimate(d, *self._scales(t))

    def warp_inhibit_reason(self):
        ref = self.ship.ref
        r = op.norm(self.ship.pos)
        if self.destroyed:
            return "SHIP DISABLED"
        if ref.is_massive and r < ref.exclusion_radius:
            return f"INSIDE {ref.name.upper()} GRAVITY WELL"
        if self.exp:
            return "DRIVE IS ABOARD MERIDIAN"
        if self.time_index:
            return "TIME ACCELERATION ACTIVE"
        return None

    def engage_warp(self):
        """Begin the engagement sequence toward the target, or free warp along the nose."""
        reason = self.warp_inhibit_reason()
        if reason:
            self.notify(f"WARP INHIBITED: {reason}", "danger")
            return False
        t = self.nav.target
        if t is not None and not self.trip_needed(t):
            self.notify(f"{t.name.upper()} IS WITHIN CONVENTIONAL RANGE", "caution")
            return False
        self.face = None
        self.warp.reset()
        self.warp.dest = t
        self.warp.free = t is None
        if t is not None and not self._plan(t):
            self.warp.reset()
            self.notify("NO SAFE ROUTE. REPOSITION AND RETRY", "danger")
            return False
        self.warp.state = wd.ALIGN
        self.notify(f"COURSE PLOTTED: {t.name.upper()}" if t else "FREE WARP: HEADING LOCKED TO NOSE")
        return True

    def _plan(self, t):
        w = self.warp
        origin = self.states[t][0] if t in self.states else np.zeros(3)
        start = self.ship_pos - origin
        if t.kind == "system":
            rec = self.universe.record(t.key)
            s2 = self.universe.load(t.key)
            arr = rec["arrival"]
            st = s2.positions(self.t)
            body = s2.by_name[arr["body"]]
            star = s2.primary_light()
            p = st[body][0]
            back = op.unit(start - (t.pos_ly - self.system.pos_ly) * LY)
            sun = op.unit(st[star][0] - p) if star is not body else back
            side = op.unit(op.cross(sun, [.1, .2, 1.0]))
            local = p + op.unit(sun * .5 + side * .75 + np.array([0, 0, .28])) * body.radius * arr["distance_radii"]
            w.arrive_local, w.arrive_body = local, body
            end = (t.pos_ly - self.system.pos_ly) * LY + local
        elif t.kind == "nebula":
            end = self.nav.vector_to(t) + start
            end = end - op.unit(end - start) * t.radius_ly * .55 * LY
        elif t.kind == "waypoint":
            origin = self.states[t.ref][0]
            start = self.ship_pos - origin
            end = t.offset
        else:
            end = self._arrival_offset(t)
        obs = [(c - (origin if t.kind == "waypoint" else 0), r, n) for c, r, n in self._obstacles(t)]
        pts, avoided, ok = wd.plan_path(start, end, obs)
        if not ok:
            return False
        w.origin_key = self.system.key
        length = float(np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(1)).sum())
        kind = wd.trip_class(length)
        if t.kind == "moon" and length < 3e6:
            kind = "moon"
        s0, r0 = self._scales(t)
        w.set_path(pts, s0, r0, kind)
        w.avoided = avoided
        return True

    def cancel_warp(self, emergency=True):
        w = self.warp
        if not w.active or w.state == wd.EXIT:
            return
        was = w.state
        w.state, w.timer = wd.EXIT, 0.0
        w.flash = .4 if was == wd.CRUISE else 0.0
        if was == wd.CRUISE:
            self._drop_out()
        self.autopilot.cancel()
        self.notify("EMERGENCY WARP SHUTDOWN" if emergency and was == wd.CRUISE else "WARP SEQUENCE CANCELLED", "caution")

    def _drop_out(self):
        """Leave warp at rest relative to the local reference body."""
        self.ship.set_ref(self.system.dominant(self.ship_pos, self.states), self.states)
        self.ship.vel = np.zeros(3)
        self.ship.coasting = False

    def _warp_step(self, dt):
        w, ship = self.warp, self.ship
        w.timer += dt
        w.flash *= math.exp(-3.2 * dt)
        if w.state == wd.ALIGN:
            d = w.point(0.0)[1] if not w.free else ship.forward
            err = ship.turn_toward(d, dt)
            if err < .004 and op.norm(ship.omega) < .02:
                # Bodies have moved during alignment: re-verify the route before charging.
                if not w.free and not self._plan(w.dest):
                    self.cancel_warp(False)
                    return
                if getattr(w, "avoided", None) and not w.free:
                    self.notify("ROUTE CURVED AROUND " + ", ".join(w.avoided).upper(), "caution")
                w.state, w.timer = wd.CHARGE, 0.0
        elif w.state == wd.CHARGE:
            w.charge = min(1.0, w.timer / self.settings["warp"]["charge_seconds"])
            w.field = .10 * w.charge ** 2
            if not w.free:
                ship.turn_toward(w.point(0.0)[1], dt)
            if w.charge >= 1:
                w.state, w.timer = wd.COUNTDOWN, 0.0
        elif w.state == wd.COUNTDOWN:
            T = self.settings["warp"]["countdown_seconds"]
            w.field = .10 + .35 * (w.timer / T) ** 2
            if not w.free:
                ship.turn_toward(w.point(0.0)[1], dt)
            self.shake = max(self.shake, .25 * w.timer / T)
            if w.timer >= T:
                if not w.free and not self._plan(w.dest):
                    self.cancel_warp(False)
                    return
                w.state, w.timer = wd.CRUISE, 0.0
                w.flash = .22
                if w.dest is not None and w.dest in self.states:
                    ship.set_ref(w.dest, self.states)
                elif w.dest is not None and w.dest.kind == "waypoint":
                    ship.set_ref(w.dest.ref, self.states)
                else:
                    ship.set_ref(self.system.root, self.states)
                ship.vel = np.zeros(3)
                ship.coasting = False
        elif w.state == wd.CRUISE:
            self._free_warp(dt) if w.free else self._route_warp(dt)
        elif w.state == wd.EXIT:
            w.field *= math.exp(-3.0 * dt)
            w.speed *= math.exp(-6 * dt)
            w.charge *= math.exp(-2 * dt)
            if w.timer > 1.6:
                done = w.dest
                flash = w.flash
                w.reset()
                w.flash = flash
                if self.autopilot.mode == "GOTO":
                    self.autopilot.mode = None
                    if done is not None and done.kind in ("planet", "moon"):
                        self.autopilot.orbit(done)
                    elif done is not None and done.kind in ("station", "belt", "comet", "waypoint"):
                        self.autopilot.mode = "MATCH"

    def _field_target(self):
        return max(.25, min(1.0, .45 + .11 * math.log10(max(self.warp.speed, 1.0) / 2e4 + 1)))

    def _route_warp(self, dt):
        w, ship = self.warp, self.ship
        arrived = w.advance(dt)
        end = w.path[-1]
        if w.dest.kind == "system" and self.system.key != w.dest.key and w.remaining() < .5 * w.cum[-1]:
            # Half way: hand over to the destination's own coordinate system.
            w.path = w.path - (end - w.arrive_local)
            self._load_system(w.dest.key)
            ship.ref = self.system.root
            self.nav.refresh_markers(True)
        p, d = w.point(w.s_pos)
        ship.pos = p - (self.states[ship.ref][0] if w.dest.kind == "system" else 0)
        ship.vel = np.zeros(3)
        ship.turn_toward(d, dt, 1.6)
        w.field += (self._field_target() - w.field) * min(1, 2.2 * dt)
        self.shake = max(self.shake, .12)
        # Look at the destination for the last seconds of the approach.
        if w.time_to_go() < 5 and w.dest.kind not in ("nebula", "waypoint"):
            body = getattr(w, "arrive_body", None) if w.dest.kind == "system" else w.dest
            if body in self.states:
                ship.turn_toward(self.states[body][0] - self.ship_pos, dt, 1.2)
        if arrived:
            w.state, w.timer, w.flash = wd.EXIT, 0.0, .55
            self._drop_out()
            name = w.dest.name
            self.face = getattr(w, "arrive_body", None) if w.dest.kind == "system" else w.dest
            self.notify(f"ARRIVED: {name.upper()}")
            self.nav.record_visit(getattr(w, "arrive_body", w.dest) if w.dest.kind == "system" else w.dest)
            self.discover(w.dest)
            if w.dest.kind == "system":
                body = w.arrive_body
                self.nav.target = body
                w.dest = body
                self.discover(body)
                if self.autopilot.mode == "GOTO" and body.kind == "black_hole":
                    self.autopilot.mode = None
            self.save_checkpoint()

    def _free_warp(self, dt):
        """Steerable warp with no destination; speed is limited by the nearest mass."""
        w, ship = self.warp, self.ship
        ship.rotate(self.flight.rotation_command(self.controls, dt) * .6, 4, dt)
        vmax = wd.factor_to_speed(w.factor, w.table)
        near, who = math.inf, None
        p = self.ship_pos
        for b in self.system.bodies:
            if b.is_massive:
                d = self.states[b][0] - p
                gap = op.norm(d) - b.exclusion_radius * 1.02
                # Only bodies ahead limit speed; departures accelerate freely.
                lim = gap if float(d @ ship.forward) > 0 else max(gap, .3 * op.norm(d))
                if lim < near:
                    near, who = lim, b
        ramp = min(1.0, w.timer / 1.5)
        goal = min(vmax, .8 * max(near, 0.0)) * ramp * ramp
        w.speed += (goal - w.speed) * min(1.0, (8 if goal < w.speed else 2.0) * dt)
        w.speed = min(w.speed, .8 * max(near, 0) + 1e-6)
        if near < max(5.0, .01 * who.radius if who else 5.0) and w.timer > 1:
            self.notify(f"WARP DROP-OUT: {who.name.upper()} MASS LIMIT", "caution")
            self.cancel_warp(False)
            return
        ship.pos = ship.pos + ship.forward * w.speed * dt
        w.field += (self._field_target() - w.field) * min(1, 2.2 * dt)
        self.shake = max(self.shake, .1)
        self._handover()

    def _handover(self):
        """Adopt the coordinate system of whichever known star is now nearest."""
        if not self.deep_space:
            return
        self.nav.refresh_markers()
        p = self.pos_ly
        best = min((m for m in self.nav.markers if m.kind == "system"), key=lambda m: op.norm(m.pos_ly - p), default=None)
        if best and best.key != self.system.key and op.norm(best.pos_ly - p) < .5 * op.norm(self.system.pos_ly - p):
            offset = (p - best.pos_ly) * LY
            self._load_system(best.key)
            self.ship.ref = self.system.root
            self.ship.pos = offset

    # -- discrete commands ---------------------------------------------------------------------
    def command(self, name):
        """Execute a one-shot action. Unknown names are ignored by returning False."""
        s, w = self.ship, self.warp
        if self.destroyed:
            return False
        if self.exp and self.exp.command(name):
            return True
        if name == "lander":
            self.launch_lander()
        elif name == "lamps":
            return False
        elif name == "warp":
            self.cancel_warp() if w.active else self.engage_warp()
        elif name == "warp_up" or name == "warp_down":
            w.change_factor(1 if name == "warp_up" else -1)
            self.notify(f"WARP {w.factor:.0f} SELECTED  {cfg.fmt_speed(wd.factor_to_speed(w.factor, w.table))}")
        elif name == "smart_cruise":
            w.smart = not w.smart
            if w.cruising and not w.free:
                w._profile()
            self.notify("SMART CRUISE " + ("ON" if w.smart else "OFF"))
        elif name == "autopilot":
            if self.autopilot.engaged:
                self.autopilot.cancel("AUTOPILOT DISENGAGED")
                if w.active:
                    self.cancel_warp()
            else:
                self.autopilot.goto()
        elif name == "orbit":
            if not w.active:
                self.autopilot.orbit()
        elif name == "match_velocity":
            if self.nav.target is None or hasattr(self.nav.target, "pos_ly"):
                self.notify("MATCH VELOCITY: NO LOCAL TARGET", "caution")
            elif not w.active:
                self.autopilot.mode = "MATCH"
                self.notify(f"MATCHING VELOCITY: {self.nav.target.name.upper()}")
        elif name == "toggle_assist":
            self.flight.assisted = not self.flight.assisted
            s.coasting = False
            self.notify("ASSISTED FLIGHT" if self.flight.assisted else "NEWTONIAN FLIGHT")
        elif name == "target_reticle":
            t = self.nav.select_reticle(s.forward)
            self.notify(f"TARGET: {t.name.upper()}" if t else "NO TARGET UNDER RETICLE", "info" if t else "caution")
        elif name == "cycle_target":
            t = self.nav.cycle()
            self.notify(f"TARGET: {t.name.upper()}")
        elif name == "return_previous":
            t = self.nav.previous()
            self.notify(f"RETURN COURSE: {t.name.upper()}" if t else "NO PREVIOUS LOCATION", "info" if t else "caution")
        elif name in ("time_faster", "time_slower"):
            self.set_time_index(self.time_index + (1 if name == "time_faster" else -1))
        elif name in ("accel_up", "accel_down"):
            s.accel_scale = max(.1, min(100.0, s.accel_scale * (2 if name == "accel_up" else .5)))
            self.notify(f"ENGINE AUTHORITY x{s.accel_scale:g}")
        elif name == "scan":
            t = self.nav.target
            if t is None:
                self.notify("SCAN: NO TARGET", "caution")
            else:
                self.scan = [t, 0.0]
        else:
            return False
        return True

    def launch_lander(self):
        """Leave the Meridian in the lander HALCYON."""
        b = self.ship.ref
        if self.warp.active:
            self.notify("LANDER: NOT DURING WARP", "caution")
        elif not Terrain.landable(b):
            self.notify("LANDER: NO SOLID SURFACE HERE" if b.is_massive else "LANDER: NO PLANET OR MOON IN RANGE", "caution")
        elif not self.ship.coasting and self.ship.speed > .05 or self.altitude > 12 * b.radius:
            self.notify(f"LANDER: ENTER ORBIT OF {b.name.upper()} FIRST  (O)", "caution")
        else:
            self.set_time_index(0) if self.time_index else None
            self.autopilot.cancel()
            self.face = None
            self.save_checkpoint()
            self.exp = Expedition(self, self.threaded)
            self.exp.launch()
            return True
        return False

    def set_time_index(self, i):
        i = max(0, min(len(TIME_SCALES) - 1, i))
        if i and self.warp.active:
            self.notify("TIME ACCELERATION UNAVAILABLE IN WARP", "caution")
            return
        if i and self.ship.ref.kind == "black_hole" and op.norm(self.ship.pos) < self.ship.ref.radius * 200:
            self.notify("TIME ACCELERATION UNSAFE HERE", "caution")
            return
        self.time_index = i
        self.notify(f"TIME x{self.time_scale:,}")

    def discover(self, obj):
        """Log a first visit or scan; returns new entries."""
        new = []
        if obj.name not in self.discoveries:
            self.discoveries[obj.name] = getattr(obj, "cls", obj.kind)
            new.append(obj.name)
        return new

    def _scan_step(self, dt):
        if not self.scan:
            return
        t = self.scan[0]
        self.scan[1] += dt / 3.0
        if self.scan[1] < 1:
            return
        self.scan = None
        self.discover(t)
        d = self.nav.distance(t)
        rng_km = max(t.radius * 40, 5000) if not hasattr(t, "pos_ly") else 0
        for p in self.universe.pois:
            if p["system"] == self.system.key and p["anchor"] == t.name:
                if d < rng_km:
                    if p["name"] not in self.discoveries:
                        self.discoveries[p["name"]] = p["text"]
                        self.notify(f"DISCOVERY: {p['name'].upper()}", "discovery")
                        self.last_discovery = (p["name"], p["text"], self.elapsed)
                        return
                else:
                    self.notify(f"ANOMALOUS RETURN FROM {t.name.upper()}: CLOSE TO {fmt_distance(rng_km)}", "caution")
                    return
        self.notify(f"SCAN COMPLETE: {t.name.upper()}")

    # -- failure and recovery ------------------------------------------------------------------
    def save_checkpoint(self):
        s = self.ship
        self.checkpoint = (self.system.key, s.ref.name, s.pos.copy(), s.vel.copy(), s.q.copy(), s.coasting)

    def destroy(self, reason):
        if self.destroyed:
            return
        self.destroyed = [reason, 0.0]
        self.autopilot.cancel()
        self.warp.reset()
        self.face = None
        self.time_index = 0

    def _recover(self):
        if self.exp:
            self.exp.abort()
            return
        key, ref, pos, vel, q, coast = self.checkpoint
        if self.system.key != key:
            self._load_system(key)
        s = self.ship
        s.ref = self.system.by_name[ref]
        s.pos, s.vel, s.q, s.coasting = pos.copy(), vel.copy(), q.copy(), coast
        s.omega = np.zeros(3)
        s.integrity = 1.0
        self.destroyed = None
        self.notify("SIMULATION RESTORED FROM LAST SAFE POINT")

    def on_orbit(self, body, r):
        self.notify(f"STABLE ORBIT: {body.name.upper()}  ALT {fmt_distance(r - body.radius)}")
        if Terrain.landable(body):
            self.notify("L  LAUNCHES THE LANDER")
        self.discover(body)
        self.save_checkpoint()

    # -- main update -------------------------------------------------------------------------------
    def update(self, real_dt):
        """Advance by wall-clock seconds using fixed physics steps."""
        real_dt = min(real_dt, .1)
        self.elapsed += real_dt
        for m in self.messages:
            m[2] += real_dt
        self.messages = [m for m in self.messages if m[2] < 5.5]
        self.shake *= math.exp(-5 * real_dt)
        if self.destroyed:
            self.destroyed[1] += real_dt
            if self.destroyed[1] > 5.0:
                self._recover()
            return
        ctl = self.controls
        if self.exp:
            self._expedition(real_dt)
            return
        if self.autopilot.engaged and (ctl.has_flight_input() or max(map(abs, ctl.mouse)) > .35):
            self.autopilot.cancel("PILOT OVERRIDE: AUTOPILOT OFF")
            if self.warp.active and not self.warp.cruising:
                self.cancel_warp(False)
        if self.time_index and ctl.has_flight_input():
            self.set_time_index(0)
        h = self.settings["fixed_timestep"]
        self.accum += real_dt
        n = int(self.accum / h)
        self.accum -= n * h
        self.t += n * h * self.time_scale
        self.states = self.system.positions(self.t)
        if self.time_index:
            self._coast(n * h * self.time_scale)
            self.ship.rotate(self.flight.rotation_command(ctl, n * h), 5, n * h)
        else:
            for _ in range(n):
                self._step(h)
        self._scan_step(real_dt)
        if not self.warp.cruising:
            new = self.system.dominant(self.ship_pos, self.states)
            if new is not self.ship.ref and not (self.warp.active and self.warp.state != wd.EXIT):
                self.ship.set_ref(new, self.states)
        self.rocks.update(self)
        self._collisions(real_dt)

    def _expedition(self, real_dt):
        """update() while the lander or rover is in use."""
        if self.time_index and self.controls.has_flight_input():
            self.set_time_index(0)
        h = self.settings["fixed_timestep"]
        self.accum += real_dt
        n = int(self.accum / h)
        self.accum -= n * h
        self.t += n * h * self.time_scale
        self.states = self.system.positions(self.t)
        self.proximity = None
        self.exp.advance(n, h)
        self._scan_step(real_dt)

    def _coast(self, dt):
        """Time-accelerated motion: exact two-body propagation, or station keeping when hovering."""
        s = self.ship
        falling = s.coasting or not self.flight.assisted
        if falling and (s.ref.is_massive or s.ref.kind == "barycenter"):
            s.pos, s.vel = op.propagate(s.pos, s.vel, s.ref.mu, dt)
        else:
            s.pos = s.pos + s.vel * dt
            s.vel *= .0 if self.flight.assisted else 1.0
        if s.ref.is_massive and op.norm(s.pos) < s.ref.radius * 1.02:
            s.pos = op.unit(s.pos) * s.ref.radius * 1.02
            self.set_time_index(0)

    def _step(self, h):
        s, w, ap = self.ship, self.warp, self.autopilot
        if self.face is not None and not w.cruising:
            if self.face not in self.states or ap.mode == "ORBIT" or self.controls.has_flight_input() or max(map(abs, self.controls.mouse)) > .02:
                self.face = None
            elif s.turn_toward(self.states[self.face][0] - self.ship_pos, h, .8) < .003:
                self.face = None
                s.omega = np.zeros(3)
        if w.active:
            self._warp_step(h)
            if w.cruising or w.state in (wd.EXIT,):
                return
        w.flash *= math.exp(-3.2 * h) if not w.active else 1.0
        grav = self.applied_gravity()
        a = None
        if ap.mode == "ORBIT":
            a = ap.orbit_guidance(grav, h)
            look = op.unit(op.cross(ap.orbit_axis, s.pos)) if ap.mode else s.forward
            # Nose prograde, pitched down so the limb sits just above the middle of the canopy.
            dip = math.acos(min(1.0, s.ref.radius / op.norm(s.pos))) + math.radians(5)
            s.turn_toward(look * math.cos(dip) - op.unit(s.pos) * math.sin(dip), h, .5, up=op.unit(s.pos))
        elif ap.mode == "MATCH":
            a = self._match(grav, h)
        elif not w.active and self.face is None:
            s.rotate(self.flight.rotation_command(self.controls, h), 7 if self.flight.assisted else 3.0, h)
        if a is None:
            a = self.flight.engine_acceleration(s, self.controls, self.altitude, grav, h)
        s.accel_cmd = a
        s.pos, s.vel = op.leapfrog(s.pos, s.vel, lambda p: self.applied_gravity(p) + a, h)
        limit_velocity(s)

    def _match(self, grav, h):
        """Null velocity relative to the target; close to arrival distance for small targets."""
        s, t = self.ship, self.nav.target
        if t is None or hasattr(t, "pos_ly"):
            self.autopilot.mode = None
            return np.zeros(3)
        rel = self.nav.relative_velocity(t)
        v = self.nav.vector_to(t)
        d = op.norm(v)
        want = np.zeros(3)
        near = t.d.get("arrival_km", 0) if not t.is_massive else 0
        if near and d > near * 1.1 and d < 5000:
            want = v / d * min((d - near) * .35, 40.0)
            s.turn_toward(v, h, .6)
        dv = want - rel
        amax = max(self.flight.max_acceleration(self.altitude), .05, op.norm(rel) / 20)
        a = dv * 1.6
        n = op.norm(a)
        if n > amax:
            a *= amax / n
        s.throttle += (min(1.0, n / amax) - s.throttle) * min(1, 4 * h)
        if op.norm(dv) < 2e-4 and op.norm(want) < 1e-3:
            self.autopilot.mode = None
            self.notify("VELOCITY MATCHED")
        return a - grav

    def _collisions(self, dt):
        """Collision tests and time-to-impact warnings."""
        s = self.ship
        self.proximity = None
        if self.warp.cruising:
            return
        r = op.norm(s.pos)
        ref = s.ref
        if ref.is_massive:
            limit = ref.radius * (1.0 if ref.kind == "black_hole" else 1.0005)
            if r < limit:
                self.destroy({"black_hole": "EVENT HORIZON CROSSED", "star": "HULL VAPORISED"}.get(ref.kind, f"IMPACT: {ref.name.upper()}"))
                return
            if ref.kind == "star" and r < ref.radius * 1.35:
                s.integrity -= dt * .25
            sink = -float(s.vel @ s.pos) / r
            if sink > 1e-3 and not s.coasting:
                tti = (r - ref.radius) / sink
                if tti < 25:
                    self.proximity = (ref.name, tti, r - ref.radius)
        hit = self.rocks.nearest(s.pos if s.ref is self.rocks.body else None, s.vel)
        if hit:
            gap, normal, name, closing, rock_r = hit
            if gap < s.HULL_RADIUS:
                vn = float(s.vel @ normal)
                if vn < 0:
                    s.integrity -= min(.6, abs(vn) * 1.8)
                    s.vel = s.vel - normal * vn * 1.4
                    self.shake = 1.0
                    self.notify("HULL CONTACT", "danger")
                s.pos = s.pos + normal * (s.HULL_RADIUS - gap)
            elif closing > 1e-3 and gap / closing < 12 and (self.proximity is None or gap / closing < self.proximity[1]):
                self.proximity = (name, gap / closing, gap)
        if s.integrity <= 0:
            self.destroy("HULL FAILURE")
        elif s.integrity < 1:
            s.integrity = min(1.0, s.integrity + dt * .01)
