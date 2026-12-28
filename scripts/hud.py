"""Head-up display, navigation map, menus and live cockpit displays.

Everything is drawn into an offscreen target, so it appears identically in the viewport,
in screenshots and in headless tests.
"""
import math
import os
import time
import numpy as np
import blf
import gpu
from gpu.types import GPUBatch, GPUShaderCreateInfo, GPUStageInterfaceInfo, GPUVertBuf, GPUVertFormat
from mathutils import Matrix
import configuration as cfg
import orbital_physics as op
import warp_drive as wd
from camera import COCKPIT
from cockpit_screens import Screens
from configuration import AU, C, LY, fmt_distance, fmt_speed, fmt_time

WHITE = (.86, .89, .90)
DIM = (.55, .61, .64)
CYAN = (.48, .78, .84)
AMBER = (.96, .68, .26)
RED = (.96, .30, .24)
LEVEL = {"info": WHITE, "caution": AMBER, "danger": RED, "discovery": CYAN}

HELP = [("FLIGHT", ["W / S  thrust forward, reverse", "A / D  thrust left, right", "R / F  thrust up, down", "Q / E  roll", "Mouse  pitch and yaw",
                    "Shift  boost      Space  brake", "G  assisted / Newtonian", "[ / ]  engine authority", "L  lander, from orbit"]),
        ("NAVIGATION", ["T  target under reticle", "Tab  cycle targets", "M  navigation map", "/  search by name", "P  autopilot to target", "O  enter orbit",
                        "X  match velocity / approach", "Backspace  previous location", "V  scan target"]),
        ("WARP", ["J  engage, cancel or emergency stop", "+ / -  warp factor preset", "K  smart cruise on / off", "No target: warp along the nose"]),
        ("SYSTEM", ["C  camera: cockpit, chase, free", "Right mouse or Alt  look around", "Wheel  chase distance", "H  hide interface", ", / .  time acceleration",
                    "F5  save    F9  load", "F12  screenshot", "Esc  pause and settings"])]

SURFACE_HELP = [("LANDER", ["P  automatic landing", "O  return to the Meridian and dock", "R / F  up, down", "W A S D  move over the ground", "Mouse  turn and tilt", "Shift  faster     Space  hold",
                            "G  assisted / Newtonian", "L  dock when beside the Meridian"]),
                ("ROVER", ["L  bring out, or board the lander", "W / S  drive, reverse", "A / D  steer", "Shift  fast     Space  brake", "Mouse  look around", "N  lamps"]),
                ("NAVIGATION", ["Tab  cycle targets", "T  target under reticle", "V  scan target", "M  navigation map", "/  search by name"]), HELP[3]]


class Painter:
    """Batches feathered lines, fills and text for one pass."""

    def __init__(self):
        info = GPUShaderCreateInfo()
        info.push_constant("VEC2", "res")
        info.vertex_in(0, "VEC2", "pos")
        info.vertex_in(1, "VEC4", "color")
        info.vertex_in(2, "VEC2", "edge")
        i = GPUStageInterfaceInfo("eh_ui_if")
        i.smooth("VEC4", "vC")
        i.smooth("VEC2", "vE")
        info.vertex_out(i)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source("void main(){ vC = color; vE = edge; gl_Position = vec4(pos / res * 2.0 - 1.0, 0.0, 1.0); }")
        from renderer import _src
        info.fragment_source(_src("ui.glsl"))
        self.shader = gpu.shader.create_from_info(info)
        self.fmt = GPUVertFormat()
        for k, n in (("pos", 2), ("color", 4), ("edge", 2)):
            self.fmt.attr_add(id=k, comp_type="F32", len=n, fetch_mode="FLOAT")
        self.v, self.t = [], []

    def begin(self, w, h, scale, alpha=1.0):
        self.w, self.h, self.s, self.alpha = w, h, scale, alpha
        self.shift = 0.0
        self.v, self.t = [], []

    def line(self, x0, y0, x1, y1, c=WHITE, a=.8, w=1.2):
        d = math.hypot(x1 - x0, y1 - y0)
        if d < 1e-3:
            return
        hw = max(.5, w * .5 * max(self.s, .75))
        e = hw + 1.0
        nx, ny = -(y1 - y0) / d * e, (x1 - x0) / d * e
        k = (*c, a * self.alpha)
        p = ((x0 - nx, y0 - ny, -e), (x1 - nx, y1 - ny, -e), (x1 + nx, y1 + ny, e), (x0 + nx, y0 + ny, e))
        for i in (0, 1, 2, 0, 2, 3):
            self.v.append((p[i][0], p[i][1], *k, p[i][2], hw))

    def poly(self, pts, c=WHITE, a=.8, w=1.2, closed=False):
        for i in range(len(pts) - (0 if closed else 1)):
            q = pts[(i + 1) % len(pts)]
            self.line(*pts[i], *q, c, a, w)

    def arc(self, x, y, r, a0=0, a1=360, c=WHITE, a=.8, w=1.2, seg=None):
        seg = seg or max(6, int(abs(a1 - a0) / 360 * min(96, 14 + r * .5)))
        self.poly([(x + r * math.cos(math.radians(a0 + (a1 - a0) * i / seg)), y + r * math.sin(math.radians(a0 + (a1 - a0) * i / seg)))
                   for i in range(seg + 1)], c, a, w)

    def rect(self, x, y, w, h, c=(0, 0, 0), a=.4):
        k = (*c, a * self.alpha, 0, 1000)
        for px, py in ((x, y), (x + w, y), (x + w, y + h), (x, y), (x + w, y + h), (x, y + h)):
            self.v.append((px, py, *k))

    def disc(self, x, y, r, c, a=1.0):
        n = max(8, min(40, int(r * 1.5) + 8))
        k = (*c, a * self.alpha, 0, 1000)
        for i in range(n):
            t0, t1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
            self.v += [(x, y, *k), (x + r * math.cos(t0), y + r * math.sin(t0), *k), (x + r * math.cos(t1), y + r * math.sin(t1), *k)]

    def text(self, x, y, s, size=13, c=WHITE, a=.95, align="l", spacing=None):
        self.t.append((x, y, str(s), size * self.s, (*c, a * self.alpha), align))

    def width(self, s, size):
        blf.size(0, size * self.s)
        return blf.dimensions(0, s)[0]

    def flush(self):
        """Draw fills and lines, then text above them."""
        gpu.state.blend_set("ALPHA")
        if self.v:
            a = np.array(self.v, np.float32)
            a[:, 0] += self.shift
            vb = GPUVertBuf(self.fmt, len(a))
            vb.attr_fill("pos", a[:, :2])
            vb.attr_fill("color", a[:, 2:6])
            vb.attr_fill("edge", a[:, 6:])
            self.shader.bind()
            self.shader.uniform_float("res", (self.w, self.h))
            GPUBatch(type="TRIS", buf=vb).draw(self.shader)
        if self.t:
            with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
                gpu.matrix.load_matrix(Matrix())
                gpu.matrix.load_projection_matrix(Matrix(((2 / self.w, 0, 0, -1), (0, 2 / self.h, 0, -1), (0, 0, -1, 0), (0, 0, 0, 1))))
                for x, y, s, size, c, al in self.t:
                    blf.size(0, max(7.0, size))
                    if al != "l":
                        w = blf.dimensions(0, s)[0]
                        x -= w if al == "r" else w / 2
                    blf.color(0, *c)
                    blf.position(0, x + self.shift, y, 0)
                    blf.draw(0, s)
        self.v, self.t = [], []


class CockpitMask:
    """Tells whether solid cockpit lies in a given direction from the pilot's eye."""

    FILES = {"": "spacecraft/cockpit.npz", "lander": "landing/cabin.npz", "rover": "landing/rover.npz"}

    def __init__(self, ship):
        self.craft = ship.craft
        with np.load(os.path.join(cfg.ROOT, "assets", self.FILES[ship.craft])) as z:
            t = z["pos"].astype(np.float64).reshape(-1, 3, 3) - ship.EYE
        # Leave out screws and keys: only faces that cover a visible angle (about 0.6 degrees) matter here.
        c = t.mean(1)
        size = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / (c ** 2).sum(1)
        t = t[size > 1e-4]
        # A direction is inside a triangle when it lies on the same side of the three planes through the eye and its edges.
        n = np.concatenate([np.cross(t[:, i], t[:, (i + 1) % 3]) for i in range(3)])
        self.n = np.asfortranarray(n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20), np.float32)
        self.c = np.asfortranarray(t.mean(1), np.float32)

    def solid(self, d):
        d = np.asarray(d, np.float32)
        a, b, c = (self.n @ d > 0).reshape(3, -1)
        return bool(((a == b) & (b == c) & (self.c @ d > 0)).any())


class Hud:
    def __init__(self, sim):
        self.mask = None
        self.hidden, self.hidden_at = False, 0.0
        self.reach, self.reach_at = 1.0, 0.0        # how far out the off-screen arrow sits
        self.occluded = False       # True while drawing a view that the cockpit can cover
        self.sim = sim
        self.p = Painter()
        self.visible = True
        self.show_help = False
        self.paused = False
        self.map = None             # None, "SYSTEM", "STARS"
        self.map_zoom = 1.0
        self.map_rows = []          # [(y0, y1, object)] for mouse picking
        self.map_points = []        # [(x, y, object)]
        self.menu_rows = []
        self.scroll = 0
        self.search = None          # None or current text
        self.fps = (0, 0)
        self.preset = ""
        self.memory = 0
        self.screens = Screens(sim, self.p)

    # -- projection --------------------------------------------------------------
    def project(self, v):
        """World-direction km vector to (x, y, in_front)."""
        c = self.cam
        z = float(v @ c["f"])
        x, y = float(v @ c["r"]), float(v @ c["u"])
        ty = math.tan(c["fov"] / 2)
        k = abs(z) + 1e-12
        return (self.w * (.5 + .5 * x / k / (ty * self.w / self.h)), self.h * (.5 + .5 * y / k / ty), z > 0)

    # -- main entry ----------------------------------------------------------------
    def _world_marks(self):
        self._labels()
        self._target_mark()
        self._reticle()

    def _behind_cockpit(self, x, y):
        """True when screen point (x, y) shows solid cockpit instead of the view outside."""
        if not self.occluded:
            return False
        if self.mask is None or self.mask.craft != self.sim.ship.craft:
            self.mask = CockpitMask(self.sim.ship)
        c, ty = self.cam, math.tan(self.cam["fov"] / 2)
        d = c["f"] + c["r"] * ((2 * x / self.w - 1) * ty * self.w / self.h) + c["u"] * ((2 * y / self.h - 1) * ty)
        return self.mask.solid(op.quat_matrix(self.sim.ship.q).T @ d)

    def draw(self, cam, w, h, renderer):
        """Draw the interface into the currently bound framebuffer, just after *renderer* made the frame."""
        sim, p = self.sim, self.p
        self.cam, self.w, self.h = cam, w, h
        s = self.s = sim.settings["ui_scale"] * min(h / 1080, w / 1500)
        p.begin(w, h, s)
        # Navigation interference: strong tidal and plasma fields make the display tear and drop out.
        self.noise = 0.0
        if sim.ship.ref.kind == "black_hole" and not sim.warp.cruising:
            self.noise = max(0.0, sim.gravity_status()["danger"] - .25) / .75
            tick = int(sim.elapsed * 14)
            h1, h2 = (math.sin(tick * 12.9898) * 43758.5453) % 1.0, (math.sin(tick * 78.233) * 12543.123) % 1.0
            if h1 < .5 * self.noise:
                p.alpha = .35 + .4 * h2
                p.shift = (h2 - .5) * 26 * s * self.noise
        if sim.destroyed:
            self._destroyed()
        elif self.map:
            self._map()
        else:
            if self.visible:
                # Marks that belong to things outside go behind the cockpit; panels stay in front.
                self.occluded = cam["mode"] == COCKPIT
                if self.occluded:
                    renderer.draw_marks(w, h, lambda: (self._world_marks(), p.flush()))
                else:
                    self._world_marks()
                self._target_pointer()
                # The touchscreen already shows speed and warp data while the pilot looks ahead.
                ahead = self.occluded and float(cam["f"] @ sim.ship.forward) > .94
                if not ahead:
                    self._flight_panel()
                self._status_panel()
                self._target_panel()
                self._warp_panel(ahead) if not sim.exp else self._surface_panel(ahead)
                self._compass()
            self._messages()
            if self.visible:
                self._warnings()
        if self.show_help:
            self._help()
        if self.search is not None:
            self._search()
        if self.paused:
            self._pause()
        p.flush()

    # -- elements ---------------------------------------------------------------------
    def _reticle(self):
        p, s, sim = self.p, self.s, self.sim
        if sim.ship.craft == "rover":
            return
        x, y, front = self.project(sim.ship.forward * 1e6)
        if not front:
            return
        r = 15 * s
        for a in (0, 90, 180, 270):
            p.arc(x, y, r, a + 18, a + 72, WHITE, .75, 1.3)
            c, q = math.cos(math.radians(a)), math.sin(math.radians(a))
            p.line(x + c * r * 1.25, y + q * r * 1.25, x + c * r * 1.75, y + q * r * 1.75, WHITE, .6, 1.2)
        p.disc(x, y, 1.4 * s, WHITE, .9)
        vel = sim.exp.velocity() if sim.exp else sim.ship.vel
        if op.norm(vel) > 1e-3 and not sim.warp.cruising:         # flight-path marker
            vx, vy, f = self.project(op.unit(vel) * 1e6)
            if f and abs(vx - self.w / 2) < self.w * .48 and abs(vy - self.h / 2) < self.h * .46:
                p.arc(vx, vy, 7 * s, 0, 360, CYAN, .85, 1.3)
                for dx, dy in ((1, 0), (-1, 0), (0, 1)):
                    p.line(vx + dx * 7 * s, vy + dy * 7 * s, vx + dx * 13 * s, vy + dy * 13 * s, CYAN, .85, 1.3)
        ref = sim.ship.ref
        if ref.is_massive and sim.altitude < ref.radius * 2.2 and not sim.warp.cruising:     # artificial horizon
            up = op.unit(sim.ship.pos)
            f, r_, u_ = sim.ship.forward, sim.ship.axes[0], sim.ship.axes[2]
            pitch = math.degrees(math.asin(max(-1, min(1, float(f @ up)))))
            roll = math.atan2(float(up @ r_), float(up @ u_))
            c, q = math.cos(roll), -math.sin(roll)
            dip = -math.degrees(math.acos(min(1.0, ref.radius / op.norm(sim.ship.pos))))
            ppd = self.h / math.degrees(self.cam["fov"]) * .9
            for d in range(-90, 91, 10):
                off = (d - pitch) * ppd
                if abs(off) > 170 * s:
                    continue
                fade = .42 * (1 - abs(off) / (175 * s))
                L0, L1 = 62 * s, (98 if d == 0 else 80) * s
                for sg in (-1, 1):
                    ax, ay, bx = sg * L0, off, sg * L1
                    p.line(x + ax * c - ay * q, y + ax * q + ay * c, x + bx * c - ay * q, y + bx * q + ay * c, CYAN if d == 0 else WHITE, fade * (1.7 if d == 0 else 1), 1.1)
                if d % 30 == 0 and d:
                    p.text(x + (L1 + 14 * s) * c - off * q, y + (L1 + 14 * s) * q + off * c - 4 * s, f"{d:+d}", 9, WHITE, fade, "c")
            off = (dip - pitch) * ppd
            if abs(off) < 170 * s:                                                            # true limb
                for sg in (-1, 1):
                    p.line(x + sg * 104 * s * c - off * q, y + sg * 104 * s * q + off * c, x + sg * 128 * s * c - off * q, y + sg * 128 * s * q + off * c, AMBER, .5, 1.1)

    def _panel_title(self, x, y, t, w=230, align="l"):
        p, s = self.p, self.s
        p.text(x, y, t, 10.5, CYAN, .9, align)
        x0 = x if align == "l" else x - w * s
        p.line(x0, y - 6 * s, x0 + w * s, y - 6 * s, CYAN, .35, 1)

    def _row(self, x, y, k, v, w=230, c=WHITE):
        s = self.s
        self.p.text(x, y, k, 10.5, DIM, .85)
        self.p.text(x + w * s, y, v, 12.5, c, .95, "r")

    def _flight_panel(self):
        """Lower left: velocity, throttle, engine state."""
        sim, p, s = self.sim, self.p, self.s
        x, y = 48 * s, 58 * s
        p.rect(x - 16 * s, y - 14 * s, 254 * s, 164 * s, (.004, .008, .010), .50)
        ship, w = sim.ship, sim.warp
        cruising = w.cruising
        e = sim.exp
        v = w.speed if cruising else e.speed if e else ship.speed
        p.text(x + 26 * s, y + 92 * s, f"{v * 3600:.0f} km/h" if e and e.driving else fmt_speed(v), 30, WHITE)
        p.text(x + 26 * s, y + 128 * s, "EFFECTIVE WARP VELOCITY" if cruising else "GROUND SPEED" if e and e.low else f"VELOCITY  /  {ship.ref.name.upper()}", 10, CYAN, .9)
        h = 128 * s                                                    # throttle bar, centre-zero
        p.line(x, y, x, y + h, WHITE, .35, 1)
        for i in range(9):
            L = (7 if i % 4 == 0 else 4) * s
            p.line(x - L, y + h * i / 8, x, y + h * i / 8, WHITE, .5, 1)
        t = max(-1, min(1, ship.throttle))
        mid = y + h * .5
        p.rect(x + 3 * s, min(mid, mid + t * h * .5), 6 * s, abs(t) * h * .5, AMBER if ship.boosting else CYAN, .85)
        p.line(x, mid, x + 13 * s, mid, WHITE, .7, 1)
        rows = [("THROTTLE", f"{t * 100:.0f} %" + ("  BOOST" if ship.boosting else "")),
                ("MOTORS" if e and e.driving else "ENGINES", "PARKED" if e and ship.fixed else "WARP FIELD" if cruising else "COASTING" if ship.coasting else "HOLD" if abs(t) < .02 else "ACTIVE"),
                ("HULL", f"{ship.integrity * 100:.0f} %")]
        for i, (k, val) in enumerate(rows):
            bad = k == "HULL" and ship.integrity < .6
            self._row(x + 26 * s, y + (58 - 21 * i) * s, k, val, 190, RED if bad else WHITE)

    def _status_panel(self):
        """Upper left: modes, reference body, gravity."""
        sim, p, s = self.sim, self.p, self.s
        x, y = 48 * s, self.h - 58 * s
        ap = sim.autopilot
        rows = [("FLIGHT", "ASSISTED" if sim.flight.assisted else "NEWTONIAN", WHITE if sim.flight.assisted else AMBER),
                ("AUTOPILOT", {None: "OFF", "GOTO": "EN ROUTE", "ORBIT": "ORBIT INSERTION", "MATCH": "MATCHING", "LAND": "LANDING", "RETURN": "TO MERIDIAN"}[ap.mode], CYAN if ap.mode else DIM)]
        ref = sim.ship.ref
        e = sim.exp
        if e:
            rows.insert(0, ("CRAFT", sim.ship.NAME + ("  ROVER" if e.driving else "  LANDER"), CYAN))
            if e.driving:
                rows[1:] = [("LANDER", fmt_distance(e.to_lander / 1000), WHITE), ("DRIVEN", f"{sim.ship.odometer / 1000:.2f} km", WHITE)]
            else:
                rows.append(("ALTITUDE", fmt_distance(sim.altitude), WHITE))
                if e.low and not e.landed:
                    rows += [("VERTICAL", f"{e.climb:+.1f} m/s", AMBER if e.climb < -max(4.0, .3 * e.agl) else WHITE), ("SIDEWAYS", f"{e.drift:.1f} m/s", WHITE)]
            if e.agl < 2000:
                a = e.incline
                rows.append(("SLOPE", f"{a:.0f} deg", WHITE if a < 14 else AMBER))
        elif ref.is_massive and not sim.deep_space:
            rows.append(("ALTITUDE" if ref.kind != "black_hole" else "RANGE", fmt_distance(sim.altitude), WHITE))
            if sim.ship.coasting and not sim.warp.active:
                a, e, pe, ap_ = op.orbit_elements(sim.ship.pos, sim.ship.vel, ref.mu)
                if ref.kind != "black_hole":
                    rows.append(("ORBIT", f"{fmt_distance(max(0, pe - ref.radius))} x {fmt_distance(ap_ - ref.radius) if math.isfinite(ap_) else 'ESCAPE'}", CYAN))
        if sim.time_scale > 1:
            rows.append(("TIME", f"x {sim.time_scale:,}", AMBER))
        if sim.flight.assisted is False and sim.ship.accel_scale != 1:
            rows.append(("AUTHORITY", f"x {sim.ship.accel_scale:g}", WHITE))
        if e:                                           # the frames of these craft are pale
            b = (84 + 21 * len(rows)) * s
            p.rect(x - 16 * s, y - b, 262 * s, b + 24 * s, (.004, .008, .010), .55)
        self._panel_title(x, y, f"{sim.system.name}  SYSTEM" if not sim.deep_space else "INTERSTELLAR SPACE")
        for i, (k, v, c) in enumerate(rows):
            self._row(x, y - (28 + 21 * i) * s, k, v, 230, c)
        g = sim.gravity_status()
        if (ref.is_massive or g["danger"]) and not sim.deep_space:
            yy = y - (42 + 21 * len(rows)) * s
            col = LEVEL[g["level"]] if g["level"] != "info" else WHITE
            self._row(x, yy, "GRAVITY", f"{g['g']:.3g} g" if g["g"] < 1e4 else f"{g['g']:.1e} g", 230, col)
            f = g["danger"] if g["danger"] else min(1.0, g["g"] / 3)
            p.rect(x, yy - 11 * s, 230 * s, 2 * s, WHITE, .18)
            p.rect(x, yy - 11 * s, 230 * s * f, 2 * s, col, .9)
            self._row(x, yy - 28 * s, "ESCAPE VEL", fmt_speed(g["vesc"]), 230)
            if ref.kind == "black_hole":
                self._row(x, yy - 49 * s, "SCHWARZSCHILD R", f"{g['rs']:.1f}", 230, col)
                self._row(x, yy - 70 * s, "TIME DILATION", f"{g['dilation']:.5f}", 230, col)

    def _target_panel(self):
        sim, p, s = self.sim, self.p, self.s
        x, y = self.w - (48 + 262) * s, self.h - 58 * s
        info = sim.nav.target_info()
        if sim.exp:
            p.rect(x - 16 * s, y - (54 + 21 * (3 + len(info["rows"])) if info else 44) * s, 294 * s, (78 + 21 * (3 + len(info["rows"])) if info else 68) * s, (.004, .008, .010), .55)
        self._panel_title(x, y, "TARGET", 262)
        if not info:
            p.text(x, y - 28 * s, "NO TARGET      T  /  TAB  /  M", 11, DIM, .8)
            return
        p.text(x, y - 34 * s, info["name"].upper(), 19, WHITE)
        rows = [("DISTANCE", fmt_distance(info["distance"]))]
        rows += info["rows"]
        if info["rel_speed"] > 1e-4 and not sim.warp.cruising:
            rows.append(("REL VELOCITY", fmt_speed(info["rel_speed"])))
        rows.append(("ARRIVAL", fmt_time(info["eta"])))
        if info["factor"]:
            rows.append(("WARP REQ", f"{info['factor']:.1f}"))
        for i, (k, v) in enumerate(rows):
            v = str(v)
            size = 12.5
            while p.width(v, size) > 178 * s and size > 8.5:
                size -= .5
            p.text(x, y - (58 + 21 * i) * s, k, 10.5, DIM, .85)
            p.text(x + 262 * s, y - (58 + 21 * i) * s, v, size, CYAN if k in ("DISTANCE", "ARRIVAL") else WHITE, .95, "r")
        if sim.scan:
            yy = y - (64 + 21 * len(rows)) * s
            p.text(x, yy - 6 * s, "SCANNING", 10.5, CYAN)
            p.rect(x + 80 * s, yy - 3 * s, 182 * s, 2 * s, WHITE, .2)
            p.rect(x + 80 * s, yy - 3 * s, 182 * s * min(1, sim.scan[1]), 2 * s, CYAN, .9)

    def _surface_panel(self, brief):
        """Bottom centre in the lander and rover: what the keys do now."""
        p, s, t = self.p, self.s, self.sim.exp.hint()
        if t and not brief:
            w = p.width(t, 11.5) / 2 + 20 * s
            p.rect(self.w / 2 - w, 36 * s, 2 * w, 30 * s, (.004, .008, .010), .6)
            p.text(self.w / 2, 46 * s, t, 11.5, CYAN, .95, "c")

    def _countdown(self):
        """Ring and seconds in the middle of the view while the drive charges."""
        sim, p, s, w = self.sim, self.p, self.s, self.sim.warp
        cx = self.w / 2
        if w.state in (wd.CHARGE, wd.COUNTDOWN):
            p.arc(cx, self.h / 2, 46 * s, 90, 90 - 360 * w.charge, CYAN, .9, 1.8)
            if w.state == wd.COUNTDOWN:
                left = sim.settings["warp"]["countdown_seconds"] - w.timer
                p.text(cx, self.h / 2 + 62 * s, f"{math.ceil(left):.0f}", 34, WHITE, .95, "c")

    def _warp_panel(self, brief=False):
        """Bottom centre: factor scale, charge, sequence state."""
        sim, p, s, w = self.sim, self.p, self.s, self.sim.warp
        self._countdown()
        if brief:
            return
        cx, y = self.w / 2, 44 * s
        L = 340 * s
        p.rect(cx - L / 2 - 20 * s, y - 24 * s, L + 92 * s, (96 if w.cruising and not w.free else 70) * s, (.004, .008, .010), .86)
        n = len(w.table) - 1
        p.line(cx - L / 2, y, cx + L / 2, y, WHITE, .4, 1)
        for i in range(n + 1):
            x = cx - L / 2 + L * i / n
            p.line(x, y, x, y + 7 * s, WHITE, .6, 1)
            p.text(x, y - 15 * s, str(i), 9.5, DIM, .8, "c")
        cur = w.effective_factor if w.cruising else 0
        p.rect(cx - L / 2, y + 1 * s, L * cur / n, 3 * s, CYAN, .9)
        sel = w.factor if not w.smart else (sim.trip_estimate(sim.nav.target)[1] if sim.nav.target and not w.cruising else cur)
        x = cx - L / 2 + L * min(sel, n) / n
        p.poly([(x - 4 * s, y + 16 * s), (x + 4 * s, y + 16 * s), (x, y + 9 * s)], AMBER, .9, 1.2, True)
        label = {wd.IDLE: "WARP DRIVE  STANDBY", wd.ALIGN: "ALIGNING", wd.CHARGE: "CHARGING", wd.COUNTDOWN: "WARP IN", wd.CRUISE: f"WARP {cur:.1f}", wd.EXIT: "FIELD COLLAPSE"}[w.state]
        reason = sim.warp_inhibit_reason() if w.state == wd.IDLE else None
        if reason:
            label = f"WARP INHIBITED  {reason}"
        c = AMBER if reason or w.state in (wd.ALIGN, wd.CHARGE, wd.COUNTDOWN) else CYAN if w.active else DIM
        p.text(cx, y + 28 * s, label, 11.5, c, .95, "c")
        p.text(cx + L / 2 + 14 * s, y - 3 * s, "SMART" if w.smart else "MANUAL", 9.5, CYAN if w.smart else AMBER, .8)
        if w.cruising and not w.free:
            p.text(cx, y + 50 * s, f"ARRIVAL  {fmt_time(w.time_to_go())}      {fmt_distance(w.remaining())}", 13, WHITE, .95, "c")

    def _compass(self):
        """Top centre heading tape: ecliptic longitude in space, degrees from north near the ground."""
        p, s, sim = self.p, self.s, self.sim
        f = sim.ship.forward
        ground = sim.exp is not None and sim.exp.low
        head = sim.exp.heading if ground else math.degrees(math.atan2(f[1], f[0])) % 360
        nose = float(f @ op.unit(sim.ship.pos)) if ground else f[2]
        cx, y, L = self.w / 2, self.h - 44 * s, 300 * s
        p.line(cx - L / 2, y, cx + L / 2, y, WHITE, .35, 1)
        for d in range(-30, 31, 5):
            a = round(head / 5) * 5 + d
            off = (head - a) / 60 * L * (-1 if ground else 1)      # +longitude lies to port, east to starboard
            if abs(off) > L / 2:
                continue
            k = 1 - abs(off) / (L / 2)
            p.line(cx + off, y, cx + off, y - (8 if a % 10 == 0 else 4) * s, WHITE, .7 * k, 1)
            if a % 10 == 0:
                p.text(cx + off, y - 22 * s, {0: "N", 90: "E", 180: "S", 270: "W"}.get(a % 360, f"{a % 360:03d}") if ground else f"{a % 360:03d}", 9.5, WHITE, .8 * k, "c")
        p.poly([(cx - 4 * s, y + 9 * s), (cx + 4 * s, y + 9 * s), (cx, y + 2 * s)], CYAN, .9, 1.2, True)
        p.text(cx, y + 15 * s, f"{math.degrees(math.asin(max(-1, min(1, nose)))):+.0f}", 9.5, CYAN, .85, "c")

    def _labels(self):
        """Faint names for bodies in view."""
        sim, p, s = self.sim, self.p, self.s
        if sim.warp.cruising or sim.deep_space:
            return
        placed = []
        blockers = []
        for o in sim.system.bodies:                         # large discs hide what is behind them
            if o.is_massive:
                c = sim.states[o][0] - self.cam["pos"]
                n = op.norm(c)
                if o.radius / n > .02:
                    blockers.append((o, c, n))
        for b in sorted(sim.system.selectable, key=sim.nav.distance):
            if b is sim.nav.target:
                continue
            v = sim.states[b][0] - self.cam["pos"]
            d = op.norm(v)
            x, y, f = self.project(v)
            if any(o is not b and rng < d and op.norm(np.cross(v / d, c)) < o.radius and v @ c > 0 for o, c, rng in blockers):
                continue
            if not f or not (0 < x < self.w and 0 < y < self.h) or b.radius / d > .12:
                continue
            if b.kind == "moon" and d > b.a * 25 or b.kind == "station" and d > 3e6:
                continue
            r = b.radius / d / math.tan(self.cam["fov"] / 2) * self.h / 2 + 8 * s
            if any(abs(x - a) < 90 * s and abs(y - q) < 16 * s for a, q in placed) or len(placed) > 9:
                continue
            placed.append((x, y))
            p.line(x + r * .72, y + r * .72, x + r * .72 + 8 * s, y + r * .72 + 8 * s, WHITE, .35, 1)
            p.text(x + r * .72 + 11 * s, y + r * .72 + 6 * s, b.name.upper(), 9.5, WHITE, .55)

    def _target_mark(self):
        sim, p, s = self.sim, self.p, self.s
        t = sim.nav.target
        if t is None:
            return
        v = sim.nav.vector_to(t) + sim.ship_pos - self.cam["pos"]
        d = op.norm(v)
        x, y, f = self.project(v)
        m = 60 * s
        self.pointer = None
        if f and m < x < self.w - m and m < y < self.h - m:
            r = min(max(t.radius / d / math.tan(self.cam["fov"] / 2) * self.h / 2 * 1.08, 13 * s), self.h * .42)
            k = r * .32
            for sx in (-1, 1):
                for sy in (-1, 1):
                    p.poly([(x + sx * r, y + sy * (r - k)), (x + sx * r, y + sy * r), (x + sx * (r - k), y + sy * r)], CYAN, .9, 1.4)
            if r < self.h * .35:
                p.text(x + r + 9 * s, y + 2 * s, t.name.upper(), 11.5, CYAN)
                p.text(x + r + 9 * s, y - 14 * s, fmt_distance(d), 10.5, WHITE, .85)
            now = time.perf_counter()
            if not self.occluded or now - self.hidden_at > .1:          # ten times a second is enough for the arrow
                self.hidden_at = now
                self.hidden = self._behind_cockpit(x, y) and all(self._behind_cockpit(x + i * r, y + j * r) for i in (-1, 1) for j in (-1, 1))
            if self.hidden:
                self.pointer = (x, y, f)                    # nothing of the mark is visible
        else:
            self.pointer = (x, y, f)

    def _target_pointer(self):
        """Arrow toward a target that is off screen or fully hidden by the cockpit."""
        if self.sim.nav.target is not None and self.pointer:
            p, s, t = self.p, self.s, self.sim.nav.target
            x, y, f = self.pointer
            dx, dy = x - self.w / 2, y - self.h / 2
            if not f and abs(dx) + abs(dy) < 1:
                dy = -1
            k = min((self.w / 2 - 330 * s) / (abs(dx) + 1e-6), (self.h / 2 - 150 * s) / (abs(dy) + 1e-6))
            if not self.occluded:
                self.reach = 1.0
            elif time.perf_counter() - self.reach_at > .1:          # keep the arrow on the glass, clear of the cockpit
                self.reach_at = time.perf_counter()
                for i in range(20, 5, -1):
                    self.reach = i / 20
                    ax, ay = self.w / 2 + dx * k * self.reach, self.h / 2 + dy * k * self.reach
                    if not any(self._behind_cockpit(ax + i_ * s, ay + j * s) for i_, j in ((0, 14), (0, -32), (-40, -20), (40, -20))):
                        break
            k *= self.reach
            ax, ay = self.w / 2 + dx * k, self.h / 2 + dy * k
            a = math.atan2(dy, dx)
            pts = [(ax + 11 * s * math.cos(a + o) * m_, ay + 11 * s * math.sin(a + o) * m_) for o, m_ in ((0, 1), (2.5, .8), (-2.5, .8))]
            p.poly(pts, CYAN, .9, 1.5, True)
            p.text(ax, ay - 26 * s, t.name.upper(), 9.5, CYAN, .8, "c")

    def _messages(self):
        p, s, sim = self.p, self.s, self.sim
        y = self.h - 112 * s
        for text, level, age in reversed(sim.messages if self.visible else []):
            p.text(self.w / 2, y, text, 13.5, LEVEL[level], min(1, (5.5 - age) / .8), "c")
            y -= 22 * s
        d = getattr(sim, "last_discovery", None)
        if d and sim.elapsed - d[2] < 14 and self.visible:
            a = min(1, (14 - (sim.elapsed - d[2])) / 2)
            words, lines, cur = d[1].split(), [], ""
            for w in words:
                if p.width(cur + w, 13) > 460 * s:
                    lines.append(cur)
                    cur = ""
                cur += w + " "
            lines.append(cur)
            x0, y0 = self.w / 2 - 250 * s, self.h * .30
            p.rect(x0, y0 - 20 * s * len(lines) - 12 * s, 500 * s, 20 * s * len(lines) + 48 * s, (.01, .02, .025), .62 * a)
            p.line(x0, y0 + 36 * s, x0 + 500 * s, y0 + 36 * s, CYAN, .7 * a, 1.2)
            p.text(x0 + 20 * s, y0 + 12 * s, d[0].upper(), 13, CYAN, a)
            for i, l in enumerate(lines):
                p.text(x0 + 20 * s, y0 - (12 + 20 * i) * s, l, 13, WHITE, .9 * a)

    def _warnings(self):
        sim, p, s = self.sim, self.p, self.s
        rows = []
        if sim.proximity:
            n, t, d = sim.proximity
            rows.append((f"COLLISION  {n.upper()}  {t:.0f} s", RED if t < 8 else AMBER))
        e = sim.exp
        if e and not e.driving and not e.landed and not sim.autopilot.mode and e.agl < 3000:
            if e.climb < -max(5.0, .22 * e.agl):
                rows.append(("SINK RATE", RED))
            elif e.agl < 150 and e.incline > 16:
                rows.append(("STEEP GROUND", AMBER))
        g = sim.gravity_status()
        if self.noise > .15:
            rows.append(("NAVIGATION INTERFERENCE", AMBER))
        if g["text"]:
            rows.append((g["text"], LEVEL[g["level"]]))
        blink = .6 + .4 * math.sin(sim.elapsed * 9)
        for i, (t, c) in enumerate(rows):
            y = self.h * .5 - (118 + 34 * i) * s
            w = p.width(t, 14) / 2 + 18 * s
            p.rect(self.w / 2 - w, y - 9 * s, 2 * w, 28 * s, (0, 0, 0), .35)
            for sg in (-1, 1):
                p.line(self.w / 2 + sg * w, y - 9 * s, self.w / 2 + sg * w, y + 19 * s, c, blink, 2)
            p.text(self.w / 2, y, t, 14, c, .6 + .4 * blink, "c")

    def _destroyed(self):
        p, s, sim = self.p, self.s, self.sim
        t = sim.destroyed[1]
        p.text(self.w / 2, self.h / 2 + 10 * s, sim.destroyed[0], 26, RED, min(1, t), "c")
        p.text(self.w / 2, self.h / 2 - 26 * s, "RESTORING LAST SAFE POINT", 12, WHITE, min(1, max(0, t - 1.5)), "c")

    # -- map ---------------------------------------------------------------------------
    def toggle_map(self):
        self.map = None if self.map else ("STARS" if self.sim.deep_space else "SYSTEM")
        self.scroll = 0
        self.map_zoom = 1.0
        self.sim.nav.refresh_markers()

    def _map(self):
        p, s, sim = self.p, self.s, self.sim
        W, H = self.w, self.h
        p.rect(0, 0, W, H, (.004, .008, .011), .86)
        p.text(48 * s, H - 62 * s, "NAVIGATION", 22, WHITE)
        self.tabs = []
        for i, t in enumerate(("SYSTEM", "STARS")):
            x = (230 + 110 * i) * s
            on = self.map == t
            p.text(x, H - 60 * s, t, 13, CYAN if on else DIM)
            if on:
                p.line(x, H - 68 * s, x + 66 * s, H - 68 * s, CYAN, .9, 1.5)
            self.tabs.append((x - 8 * s, H - 74 * s, x + 90 * s, H - 40 * s, t))
        p.text(48 * s, 40 * s, "CLICK  select      WHEEL  zoom      1 / 2  view      /  search      ENTER  engage autopilot      M  close", 11, DIM, .85)
        cx, cy, R = W * .36, H * .49, min(W * .31, H * .40)
        self.map_points = []
        self._system_map(cx, cy, R) if self.map == "SYSTEM" else self._star_map(cx, cy, R)
        # Destination list
        objs = [o for o in sim.nav.candidates() if (hasattr(o, "pos_ly")) == (self.map == "STARS")]
        x, y, lw = W * .72, H - 104 * s, W * .72
        n = int((H - 210 * s) / (30 * s))
        self.scroll = max(0, min(self.scroll, max(0, len(objs) - n)))
        self.map_rows = []
        for i, o in enumerate(objs[self.scroll:self.scroll + n]):
            yy = y - 30 * s * i
            on = o is sim.nav.target
            if on:
                p.rect(x - 12 * s, yy - 10 * s, W - x - 28 * s, 28 * s, CYAN, .14)
            seen = o.name in sim.discoveries
            p.text(x, yy, o.name.upper(), 13, CYAN if on else WHITE, .95 if seen or on else .72)
            p.text(W - 52 * s, yy, fmt_distance(sim.nav.distance(o)), 11.5, WHITE, .7, "r")
            self.map_rows.append((x - 12 * s, yy - 11 * s, W - 40 * s, yy + 18 * s, o))
        if len(objs) > n:
            p.text(x, y - 30 * s * n - 4 * s, f"{self.scroll + 1}-{min(len(objs), self.scroll + n)} of {len(objs)}   scroll over list", 10, DIM)

    def _dot(self, x, y, r, c, o, label=True, a=.9):
        p, s = self.p, self.s
        on = o is self.sim.nav.target
        p.disc(x, y, r, c, a)
        if on:
            p.arc(x, y, r + 6 * s, 0, 360, CYAN, .95, 1.5)
        if (label or on) and not any(abs(x - q[0]) < 70 * s and abs(y - q[1]) < 13 * s for q in self.map_points if q[3]):
            p.text(x + r + 8 * s, y - 4 * s, o.name.upper(), 10.5, CYAN if on else WHITE, .8)
            self.map_points.append((x, y, o, True))
        else:
            self.map_points.append((x, y, o, False))

    def _system_map(self, cx, cy, R):
        """Top-down ecliptic view with logarithmic radius. Moons cluster round their planet."""
        sim, p, s = self.sim, self.p, self.s
        orb = [b for b in sim.system.bodies if b.parent is sim.system.root and b.a]
        lo = min([b.a for b in orb] + [AU]) * .55
        hi = sim.system.max_orbit * 1.25

        def rad(d):
            return R * self.map_zoom * max(0.0, math.log(max(d, lo * .5) / (lo * .5)) / math.log(hi / (lo * .5)))

        def place(v):
            d = math.hypot(v[0], v[1])
            k = rad(d) / d if d > 0 else 0
            return cx + v[0] * k, cy + v[1] * k
        for b in orb:
            if b.kind == "belt" and "belt_inner_au" in b.d:
                r0, r1 = rad(b.d["belt_inner_au"] * AU), rad(b.d["belt_outer_au"] * AU)
                g = np.random.default_rng(b.seed)
                for u, a in zip(g.random(170), g.random(170) * 2 * math.pi):
                    r = r0 + (r1 - r0) * u
                    p.rect(cx + r * math.cos(a), cy + r * math.sin(a), 1.6 * s, 1.6 * s, DIM, .5)
                continue
            pts = []
            for i in range(73):
                q, _ = op.kepler_state(b.a, b.ecc, b.inc, b.node, b.peri, i / 72 * 2 * math.pi, 1.0, 0.0)
                pts.append(place(q * b.bary_scale))
            p.poly(pts, WHITE, .20 if b.kind != "comet" else .10, 1)
        for b in sim.system.selectable:
            pos = sim.states[b][0]
            if b.parent in (None, sim.system.root):
                x, y = place(pos)
                c = {"star": (1, .85, .6), "black_hole": (.9, .5, .2), "comet": (.5, .75, .9), "belt": DIM, "station": AMBER}.get(b.kind, WHITE)
                self._dot(x, y, {"star": 7, "black_hole": 7, "planet": 4.5}.get(b.kind, 3) * s, c, b)
            else:
                x, y = place(sim.states[b.parent][0])
                k = b.parent.children.index(b)
                v = b.local_state(sim.t)[0]
                a = math.atan2(v[1], v[0])
                r = (17 + 10 * k) * s * max(1, self.map_zoom ** .7)
                if self.map_zoom > 1.8:
                    p.arc(x, y, r, 0, 360, WHITE, .14, 1)
                self._dot(x + r * math.cos(a), y + r * math.sin(a), 2.2 * s, AMBER if b.kind == "station" else DIM, b, self.map_zoom > 2.4)
        x, y = place(sim.ship_pos)
        f = sim.ship.forward
        a = math.atan2(f[1], f[0])
        p.poly([(x + 12 * s * math.cos(a + o), y + 12 * s * math.sin(a + o)) for o in (0, 2.6, -2.6)], AMBER, 1, 1.6, True)

    def _star_map(self, cx, cy, R):
        sim, p, s = self.sim, self.p, self.s
        k = R / 24 * self.map_zoom
        for r in (5, 10, 20):
            p.arc(cx, cy, r * k, 0, 360, WHITE, .14, 1)
            p.text(cx + 4 * s, cy + r * k + 4 * s, f"{r} ly", 9.5, DIM, .7)
        o = sim.pos_ly
        for m in sorted(sim.nav.markers, key=lambda m: m.pos_ly[2]):
            v = m.pos_ly - o
            x, y = cx + v[0] * k, cy + (v[1] * .82 + v[2] * .57) * k
            fx, fy = x, cy + v[1] * .82 * k
            if m.kind == "nebula":
                r = max(10 * s, m.radius_ly * k)
                p.disc(x, y, r, tuple(m.d["c1"]), .13)
                p.arc(x, y, r, 0, 360, tuple(m.d["c1"]), .5, 1)
                self._dot(x, y, 2 * s, tuple(m.d["c1"]), m)
                continue
            known = m.key in sim.universe.records
            p.line(x, y, fx, fy, WHITE, .10, 1)
            from procedural_generation import blackbody_rgb
            col = tuple(float(c) for c in .35 + .65 * blackbody_rgb(m.temp))
            self._dot(x, y, (4.5 if known else 2.6) * s, col, m, known or self.map_zoom > 1.6, .95 if known else .7)
        p.poly([(cx + 9 * s * math.cos(a), cy + 9 * s * math.sin(a)) for a in (1.57, 3.9, 5.5)], AMBER, 1, 1.6, True)

    def click(self, x, y):
        """Mouse press on the map or menu. Returns an action string when a menu row is hit."""
        if self.paused:
            for x0, y0, x1, y1, act in self.menu_rows:
                if x0 < x < x1 and y0 < y < y1:
                    return act
            return None
        if self.map:
            for x0, y0, x1, y1, t in self.tabs:
                if x0 < x < x1 and y0 < y < y1:
                    self.map, self.scroll = t, 0
                    return None
            for x0, y0, x1, y1, o in self.map_rows:
                if x0 < x < x1 and y0 < y < y1:
                    self.sim.nav.select(o)
                    return None
            best = min(self.map_points, key=lambda q: math.hypot(q[0] - x, q[1] - y), default=None)
            if best and math.hypot(best[0] - x, best[1] - y) < 22 * self.s:
                self.sim.nav.select(best[2])
        return None

    def wheel(self, x, up):
        if x > self.w * .70:
            self.scroll += -3 if up else 3
        else:
            self.map_zoom = max(.6, min(6.0, self.map_zoom * (1.2 if up else 1 / 1.2)))

    def _search(self):
        p, s = self.p, self.s
        x, y = self.w / 2 - 230 * s, self.h * .62
        p.rect(x, y - 214 * s, 460 * s, 262 * s, (.006, .012, .015), .92)
        p.line(x, y + 48 * s, x + 460 * s, y + 48 * s, CYAN, .8, 1.4)
        caret = "_" if int(time.time() * 2) % 2 else ""
        p.text(x + 20 * s, y + 14 * s, (self.search or "") + caret, 18, WHITE)
        hits = self.sim.nav.search(self.search)[:7]
        if not hits:
            p.text(x + 20 * s, y - 20 * s, "Type a name. Enter selects, Esc cancels." if not self.search else "No match", 11.5, DIM)
        for i, o in enumerate(hits):
            p.text(x + 20 * s, y - (22 + 25 * i) * s, o.name.upper(), 13, CYAN if i == 0 else WHITE)
            p.text(x + 440 * s, y - (22 + 25 * i) * s, fmt_distance(self.sim.nav.distance(o)), 11.5, WHITE, .7, "r")

    def _help(self):
        p, s = self.p, self.s
        w, h = 1240 * s, 330 * s
        x, y = (self.w - w) / 2, (self.h - h) / 2
        p.rect(x, y, w, h, (.006, .012, .015), .92)
        p.line(x, y + h, x + w, y + h, CYAN, .8, 1.4)
        for i, (t, rows) in enumerate(SURFACE_HELP if self.sim.exp else HELP):
            cx = x + (28 + 304 * i) * s
            p.text(cx, y + h - 38 * s, t, 12.5, CYAN)
            for j, r in enumerate(rows):
                p.text(cx, y + h - (72 + 25 * j) * s, r, 12, WHITE, .9)

    def _pause(self):
        p, s = self.p, self.s
        self.menu_rows = []
        p.rect(0, 0, self.w, self.h, (.002, .005, .007), .60)
        x, y = self.w / 2 - 170 * s, self.h * .70
        p.text(x, y + 34 * s, "EVENT HORIZON", 28, WHITE)
        p.line(x, y + 18 * s, x + 340 * s, y + 18 * s, CYAN, .7, 1.2)
        st = self.sim.settings
        items = [("RESUME", "resume", ""), ("SAVE", "save", "F5"), ("LOAD", "load", "F9"), ("CONTROLS", "help", "F1"),
                 ("GRAPHICS", "preset", self.preset), ("ADAPTIVE RESOLUTION", "adaptive", "ON" if st["adaptive_resolution"] else "OFF"),
                 ("INVERT PITCH", "invert", "ON" if st["invert_y"] else "OFF"), ("RESTART VOYAGE", "restart", ""), ("EXIT SIMULATION", "exit", "")]
        for i, (t, act, val) in enumerate(items):
            yy = y - (16 + 36 * i) * s
            p.text(x, yy, t, 15, WHITE)
            p.text(x + 340 * s, yy, val, 13, CYAN, .9, "r")
            self.menu_rows.append((x - 10 * s, yy - 11 * s, x + 350 * s, yy + 23 * s, act))
        p.text(x, y - (30 + 36 * len(items)) * s, f"{self.fps[0]:.0f} fps      worst frame {self.fps[1]:.0f} ms      {self.memory:,.0f} MB", 10.5, DIM)

    # -- cockpit displays -------------------------------------------------------------------
    def draw_mfd(self, renderer):
        """Keep the live cockpit displays current."""
        self.screens.draw(renderer)
