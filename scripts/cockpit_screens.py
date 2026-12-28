"""Contents of the cockpit displays. Every value and plot comes from the simulation."""
import math
import numpy as np
import gpu
import orbital_physics as op
import warp_drive as wd
from configuration import fmt_distance, fmt_speed, fmt_time
from terrain import Terrain
from renderer_constants import SCREENS, SCREEN_ATLAS

WHITE, DIM, CYAN = (.88, .93, .96), (.42, .54, .62), (.36, .76, .95)
AMBER, RED, GREEN, BLUE = (1.0, .66, .22), (1.0, .28, .22), (.40, .95, .55), (.16, .34, .55)
BACK = (.010, .026, .044)
ORDER = ["nav", "flight", "nav", "warp", "nav", "target", "nav", "orbit", "nav", "touch"]


class Screens:
    def __init__(self, sim, painter):
        self.sim, self.p = sim, painter
        self.i, self.time = 0, -1.0
        self.full = True

    def draw(self, renderer):
        """Redraw one zone every 1/30 s, so the cost is spread evenly. The first call draws all."""
        t = renderer.target("mfd", *SCREEN_ATLAS)
        new = renderer.screen_tex is not t.texture_color
        renderer.screen_tex = t.texture_color
        now = self.sim.elapsed
        if not (new or self.full) and 0 <= now - self.time < 1 / 30:
            return
        self.time = now
        todo = list(SCREENS) if new or self.full else [ORDER[self.i % len(ORDER)]]
        self.i += 1
        self.full = False
        with t.bind():
            gpu.state.viewport_set(0, 0, *SCREEN_ATLAS)
            for n in todo:
                self.ox, self.oy, self.w, self.h = SCREENS[n]
                p = self.p
                p.begin(*SCREEN_ATLAS, 1.0)
                p.rect(self.ox, self.oy, self.w, self.h, BACK, 1)
                getattr(self, "_" + n)()
                p.flush()

    # -- small vocabulary in local pixels ----------------------------------------
    def t(self, x, y, s, size=16, c=WHITE, a=.95, al="l"):
        self.p.text(self.ox + x, self.oy + y, s, size, c, a, al)

    def fit(self, x, y, s, size, width, c=WHITE, al="r"):
        s = str(s)
        while self.p.width(s, size) > width and size > 9:
            size -= 1
        self.t(x, y, s, size, c, .95, al)

    def l(self, x0, y0, x1, y1, c=CYAN, a=.6, w=1.8):
        self.p.line(self.ox + x0, self.oy + y0, self.ox + x1, self.oy + y1, c, a, w)

    def r(self, x, y, w, h, c=CYAN, a=.9):
        self.p.rect(self.ox + x, self.oy + y, w, h, c, a)

    def frame(self, x, y, w, h, c=BLUE, a=.8, lw=1.6):
        self.p.poly([(self.ox + x + i * w, self.oy + y + j * h) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))], c, a, lw, True)

    def arc(self, x, y, r, a0=0, a1=360, c=CYAN, a=.6, w=1.8):
        self.p.arc(self.ox + x, self.oy + y, r, a0, a1, c, a, w)

    def dot(self, x, y, r, c, a=.95):
        self.p.disc(self.ox + x, self.oy + y, r, c, a)

    def poly(self, pts, c=CYAN, a=.9, w=1.8, closed=False):
        self.p.poly([(self.ox + x, self.oy + y) for x, y in pts], c, a, w, closed)

    def bar(self, x, y, w, h, v, c=CYAN):
        self.r(x, y, w, h, BLUE, .45)
        self.r(x, y, w * max(0.0, min(1.0, v)), h, c, .95)

    def pair(self, x, y, k, v, c=WHITE, width=190, al="l", size=30):
        """Small caption with its value underneath."""
        self.t(x, y + 34, k, 19, DIM, .95, al)
        self.fit(x, y, v, size, width, c, al)

    def edge(self, divider=False):
        """Backdrop: faint grid and corner brackets, or a hairline where two zones share a display."""
        w, h = self.w, self.h
        for i in range(1, 8):
            self.l(w * i / 8, 8, w * i / 8, h - 8, CYAN, .035, 1.4)
            self.l(8, h * i / 8, w - 8, h * i / 8, CYAN, .035, 1.4)
        if divider:
            self.l(w - 1, 26, w - 1, h - 30, BLUE, .75, 2)
            return
        m, k = 12, 46
        for x, sx in ((m, 1), (w - m, -1)):
            for y, sy in ((m, 1), (h - m, -1)):
                self.poly([(x + sx * k, y), (x + sx * 12, y), (x, y + sy * 12), (x, y + sy * k)], CYAN, .75, 3)

    # -- zones ---------------------------------------------------------------------
    def _flight(self):
        sim, ship, w, e = self.sim, self.sim.ship, self.sim.warp, self.sim.exp
        self.edge(True)
        self.t(44, 356, "WARP VELOCITY" if w.cruising else "GROUND SPEED" if e and e.low else "VELOCITY", 20, DIM)
        v = w.speed if w.cruising else e.speed if e else ship.speed
        self.fit(44, 292, f"{v * 3600:.0f} km/h" if e and e.driving else fmt_speed(v), 62, 350, WHITE, "l")
        thr = abs(ship.throttle)
        self.t(44, 246, "THROTTLE", 19, DIM)
        self.t(396, 246, f"{thr * 100:.0f} %", 22, WHITE, .95, "r")
        self.bar(44, 226, 352, 9, thr, CYAN)
        g = sim.gravity_status()
        gc = WHITE if g["level"] == "info" else AMBER if g["level"] == "caution" else RED
        if e and e.driving:
            self.pair(44, 142, "DRIVEN", f"{ship.odometer / 1000:.2f} km", width=176)
        else:
            self.pair(44, 142, "ALTITUDE", fmt_distance(max(sim.altitude, 0)) if ship.ref.is_massive else "--", width=176)
        self.pair(240, 142, "GRAVITY", f"{g['g']:.3g} g", gc, 160)
        self.pair(44, 48, "REFERENCE", ship.ref.name.upper())
        self.pair(240, 48, "HULL", f"{ship.integrity * 100:.0f} %", GREEN if ship.integrity > .6 else RED, 160)

    def _warp(self):
        sim, w = self.sim, self.sim.warp
        self.edge()
        if sim.exp:
            self._heading() if sim.exp.driving else self._altimeter()
            return
        bad = sim.warp_inhibit_reason() if w.state == wd.IDLE else None
        state = {wd.IDLE: "STANDBY", wd.ALIGN: "ALIGNING", wd.CHARGE: "CHARGING", wd.COUNTDOWN: "COUNTDOWN", wd.CRUISE: "CRUISE", wd.EXIT: "EXIT"}[w.state]
        cx, cy, R = 185, 236, 118
        c = RED if bad else CYAN if w.cruising or not w.active else AMBER
        self.arc(cx, cy, R, 0, 360, BLUE, .65, 13)
        lit = 1.0 if w.cruising else w.charge if w.active else 0.0
        if lit > .005:
            self.arc(cx, cy, R, 90, 90 - 360 * min(1, lit), c, .95, 13)
        n = len(w.table) - 1
        cur = w.effective_factor if w.cruising else (sim.trip_estimate(sim.nav.target)[1] if w.smart and sim.nav.target else w.factor)
        for i in range(n + 1):                                    # factor scale around the inside
            a = math.radians(225 - 270 * i / n)
            on = i <= cur + .05
            self.dot(cx + 92 * math.cos(a), cy + 92 * math.sin(a), 5 if on else 3.5, c if on else DIM)
        self.t(cx, cy - 16, f"{cur:.1f}", 62, WHITE, .95, "c")
        self.t(cx, cy - 48, "WARP", 19, DIM, .95, "c")
        self.t(cx, 70, "INHIBITED" if bad else state, 25, c, .95, "c")
        self.fit(cx, 36, bad.upper() if bad else ("SMART CRUISE" if w.smart else "MANUAL FACTOR"), 19, 320, DIM, "c")

    def _altimeter(self):
        """Lander: height on a logarithmic ring, climb rate, sideways drift."""
        e = self.sim.exp
        cx, cy, R = 185, 236, 118
        self.arc(cx, cy, R, 0, 360, BLUE, .65, 13)
        k = min(1.0, math.log10(1 + max(e.agl, 0.0)) / 6)
        fast = e.low and not e.landed and e.climb < -max(4.0, .3 * e.agl)
        c = RED if fast else GREEN if e.landed else CYAN
        if k > .004:
            self.arc(cx, cy, R, 90, 90 - 360 * k, c, .95, 13)
        big = f"{e.agl:.0f}" if e.agl < 9999.5 else f"{e.agl / 1000:,.0f}"
        self.fit(cx, cy - 12, big if e.agl > .5 else "0", 56, 178, WHITE, "c")
        self.t(cx, cy - 44, "METRES" if e.agl < 9999.5 else "KM", 19, DIM, .95, "c")
        self.t(cx, 70, "LANDED" if e.landed else {"LAND": "LANDING", "RETURN": "RETURNING"}.get(e.mode, "MANUAL"), 25, c, .95, "c")
        self.fit(cx, 36, f"SLOPE {e.incline:.0f} deg" if e.landed else f"VERT {e.climb:+.1f}    SIDE {e.drift:.1f} m/s" if e.low else "HIGH ORBIT", 19, 320, DIM, "c")

    def _heading(self):
        """Rover: compass rose with the way back to the lander."""
        e = self.sim.exp
        cx, cy, R = 185, 236, 118
        head = e.heading
        self.arc(cx, cy, R, 0, 360, BLUE, .65, 3)
        for d in range(0, 360, 15):
            a = math.radians(90 + head - d)
            q = R - (16 if d % 90 == 0 else 8)
            self.l(cx + q * math.cos(a), cy + q * math.sin(a), cx + R * math.cos(a), cy + R * math.sin(a), CYAN, .7, 2.4)
            if d % 90 == 0:
                self.t(cx + 82 * math.cos(a), cy + 82 * math.sin(a) - 8, "NESW"[d // 90], 22, AMBER if d == 0 else WHITE, .95, "c")
        a = math.radians(90 + head - e.bearing(e.lander.p - e.rover.p))
        self.poly([(cx + (R + r) * math.cos(a + o), cy + (R + r) * math.sin(a + o)) for r, o in ((4, 0), (24, .11), (24, -.11))], GREEN, 1, 4, True)
        self.t(cx, cy - 14, f"{head:03.0f}", 46, WHITE, .95, "c")
        self.t(cx, 70, "LANDER  " + fmt_distance(e.to_lander / 1000), 25, GREEN, .95, "c")
        self.t(cx, 36, f"SLOPE {e.incline:.0f} deg", 19, DIM, .95, "c")

    def _ground_map(self):
        """Surroundings from above, nose up: lander, rocks, own track and landing site."""
        e = self.sim.exp
        cx, cy, R = 224, 204, 182
        far = e.to_lander if e.driving else e.agl * .5
        span = next(r for r in (60, 120, 300, 600, 1500, 3000, 6000, 15000, 30000, 1e6) if r >= far * 1.15)
        for i in range(3):
            self.arc(cx, cy, R * (i + 1) / 3, 0, 360, CYAN, .22 + .2 * (i == 2), 2)
        up = op.unit(e.craft.p)
        f = op.quat_matrix(e.craft.b)[:, 1]
        f = op.unit(f - up * float(f @ up))
        r = np.cross(f, up)

        def at(p):
            v = np.asarray(p) - e.craft.p
            return cx + float(v @ r) / span * R, cy + float(v @ f) / span * R

        def inside(q):
            return math.hypot(q[0] - cx, q[1] - cy) < R - 3
        last = None
        for t in list(e.tracks)[::-3][:160]:
            q = at(t[0]) if t is not None else None
            if q and last and inside(q) and inside(last):
                self.l(*last, *q, DIM, .8, 2)
            last = q
        if span <= 300:
            fx, fy = e.xy
            fr = e.terrain.frame(fx, fy)
            for k in e.rocks.near(fx, fy, min(span, 90.0))[:140]:
                if k[3] > (.25 if span < 100 else .5):
                    q = at(e.craft.p + fr[:, 0] * (k[0] - fx) + fr[:, 1] * (k[1] - fy))
                    if inside(q):
                        self.dot(*q, max(1.6, k[3] / span * R), DIM, .8)
        for p, name, c in ([(e.lander.p, "LANDER", GREEN)] if e.driving else [(e.site * op.norm(e.craft.p), "SITE", AMBER)] if e.site is not None and not e.landed else []):
            q = at(p)
            if inside(q):
                self.arc(*q, 10, 0, 360, c, 1, 3)
                self.t(q[0] + 16, q[1] - 7, name, 19, c)
        self.t(436, 22, fmt_distance(span / 1000), 19, DIM, .95, "r")
        self.poly([(cx, cy + 15), (cx - 10, cy - 11), (cx, cy - 5), (cx + 10, cy - 11)], CYAN, 1, 2.8, True)

    def _nav(self):
        sim, ship = self.sim, self.sim.ship
        self.edge()
        if sim.exp and sim.exp.agl < 25000:
            self._ground_map()
            return
        cx, cy, R = 224, 204, 182
        for i in range(3):
            self.arc(cx, cy, R * (i + 1) / 3, 0, 360, CYAN, .26 + .20 * (i == 2), 2)
        for k in range(24):
            a = math.radians(k * 15)
            q = R - (14 if k % 6 == 0 else 6)
            self.l(cx + q * math.sin(a), cy + q * math.cos(a), cx + R * math.sin(a), cy + R * math.cos(a), CYAN, .6, 2)
        r_, f_, u_ = ship.axes
        for b in sim.system.selectable:
            v = sim.states[b][0] - sim.ship_pos
            d = op.norm(v)
            px, py = float(v @ r_), float(v @ f_)
            h = math.hypot(px, py) + 1e-9
            k = R * max(.08, min(1.0, (math.log10(max(d, 100)) - 1) / 9)) / h * min(1, h / d + .15)
            x, y = cx + px * k, cy + py * k
            on = b is sim.nav.target
            z = max(-24, min(24, 28 * float(v @ u_) / d))
            self.l(x, y, x, y + z, AMBER if on else CYAN, .5, 1.6)                  # height above the ship's plane
            c = AMBER if on else (1, .86, .55) if b.kind == "star" else WHITE if b.is_massive else DIM
            self.dot(x, y + z, 7 if b.kind in ("star", "black_hole") else 5.5 if b.kind == "planet" else 3.5, c)
            if on:
                self.arc(x, y + z, 14, 0, 360, AMBER, .95, 2.6)
            if on or b is ship.ref:
                self.t(x + 19, y + z - 7, b.name.upper(), 19, c)
        self.poly([(cx, cy + 15), (cx - 10, cy - 11), (cx, cy - 5), (cx + 10, cy - 11)], CYAN, 1, 2.8, True)

    def _target(self):
        i = self.sim.nav.target_info()
        self.edge()
        self.t(40, 356, "DESTINATION", 20, DIM)
        if not i:
            self.t(40, 306, "NONE", 44, WHITE)
            for j, s in enumerate(("T     under the reticle", "TAB   next in line", "M     map", "/      search")):
                self.t(40, 238 - 42 * j, s, 23, DIM)
            return
        self.fit(40, 304, i["name"].upper(), 46, 345, AMBER, "l")
        rows = [("RANGE", fmt_distance(i["distance"])), ("ARRIVAL", fmt_time(i["eta"]))] + i["rows"][:3]
        for j, (k, v) in enumerate(rows):
            y = 246 - 48 * j
            self.t(40, y, k, 20, DIM)
            self.fit(384, y, v, 25, 225)
            self.l(40, y - 14, 384, y - 14, BLUE, .5, 1.6)

    def _orbit(self):
        sim, ship = self.sim, self.sim.ship
        self.edge()
        ref = ship.ref
        cx, cy = 180, 256
        if not ref.is_massive or sim.warp.cruising:
            self.arc(cx, cy, 100, 0, 360, BLUE, .7, 2)
            self.t(cx, cy - 8, "IN TRANSIT" if sim.warp.cruising else "NO ORBIT", 20, DIM, .95, "c")
            return
        low = sim.exp is not None and sim.exp.low                    # on the way down, watch the ship above
        r, v = (sim.exp.mother.pos, sim.exp.mother.vel) if low else (ship.pos, ship.vel)
        rn = op.norm(r)
        a, e, pe, ap = op.orbit_elements(r, v, ref.mu)
        closed = e < .98 and math.isfinite(ap) and pe > 0
        k = 122 / max(rn, ap if closed else 0, ref.radius * 1.3)
        R = max(4, ref.radius * k)
        self.dot(cx, cy, R, BLUE, .55)
        self.arc(cx, cy, R, 0, 360, CYAN, .8, 2.2)
        x_ = r / rn                                                # plot plane: radial direction and motion
        h = np.cross(r, v)
        y_ = op.unit(np.cross(h, x_)) if op.norm(h) > 1e-9 else op.unit(np.cross([.1, .2, 1.0], x_))
        if closed and pe > ref.radius * .02:
            ev = np.cross(v, h) / ref.mu - x_
            w = math.atan2(float(ev @ y_), float(ev @ x_)) if e > 1e-5 else 0.0
            pr = a * (1 - e * e)
            self.poly([(cx + k * pr / (1 + e * math.cos(t - w)) * math.cos(t), cy + k * pr / (1 + e * math.cos(t - w)) * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 49)], GREEN, .9, 2.8)
        self.dot(cx + rn * k, cy, 8, AMBER)
        if low:
            self.dot(cx + k * float(ship.pos @ x_), cy + k * float(ship.pos @ y_), 6, WHITE)
        stable = closed and pe > ref.radius
        state = "MERIDIAN" if low else "STABLE ORBIT" if stable else "INSERTING" if sim.autopilot.mode == "ORBIT" else "HOLDING" if ship.speed < .05 else "OPEN PATH" if not closed else "DESCENDING"
        self.t(cx, 86, state, 25, GREEN if stable else AMBER, .95, "c")
        self.fit(cx, 44, f"{fmt_distance(pe - ref.radius)}  x  {fmt_distance(ap - ref.radius)}" if stable else ref.name.upper(), 21, 330, DIM, "c")

    def _touch(self):
        """Touch keys along the lower edge: name, keyboard key and present state."""
        sim, w = self.sim, self.sim.warp
        keys = [("AUTOPILOT", "P", sim.autopilot.engaged, GREEN), ("WARP", "J", w.active, AMBER), ("SMART CRUISE", "K", w.smart, CYAN), ("ORBIT", "O", sim.ship.coasting, GREEN),
                ("ASSIST", "G", sim.flight.assisted, CYAN), ("SCAN", "V", bool(sim.scan), AMBER), ("MAP", "M", False, CYAN), (f"TIME x{sim.time_scale:,}", ",  .", sim.time_scale > 1, AMBER)]
        e = sim.exp
        if e:
            time_ = keys[7]
            keys = [("BOARD", "L", e.to_lander < 14, GREEN), ("LAMPS", "N", e.lamps, AMBER), ("BRAKE", "SPACE", "brake" in sim.controls.held, AMBER), ("FAST", "SHIFT", "boost" in sim.controls.held, AMBER),
                    ("CAMERA", "C", False, CYAN), keys[5], keys[6], time_] if e.driving else \
                   [("LAND", "P", e.mode == "LAND", GREEN), ("RETURN", "O", e.mode == "RETURN", GREEN), ("ROVER" if e.agl < 5e3 else "DOCK", "L", e.landed, GREEN), ("LAMPS", "N", e.lamps, AMBER),
                    keys[4], keys[5], keys[6], time_]
        elif Terrain.landable(sim.ship.ref) and sim.ship.coasting:
            keys[6] = ("LANDER", "L", True, GREEN)
        g = (self.w - 36) / 4
        for i, (n, k, on, c) in enumerate(keys):                   # two rows of four
            x, y = 18 + g * (i % 4), 52 - 45 * (i // 4)
            self.r(x + 4, y, g - 8, 40, c if on else BLUE, .26 if on else .30)
            self.r(x + 4, y, g - 8, 3, c if on else BLUE, .95)
            self.t(x + 16, y + 13, n, 19, WHITE if on else DIM)
            self.t(x + g - 16, y + 13, k, 19, c if on else DIM, .95, "r")
