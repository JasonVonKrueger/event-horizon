"""Models of the landing craft: lander HALCYON (outside and cabin), rover SANDPIPER and its wheel.

Craft space is metres: +X right, +Y forward, +Z up, with the origin on the ground under the middle.
Built by build_assets.py; `blender -b --python scripts/build_assets.py -- landing` rebuilds only these.
"""
import math
from mathutils import Matrix, Vector
from expedition import Lander, Rover
from renderer_constants import PANELS, SCREEN_ATLAS

V, R = Vector, Matrix.Rotation
UP = R(math.radians(90), 4, "X")            # turns a lathe's +Y axis to +Z


def tube(p, pts, r, mat, seg=8):
    for a, b in zip(pts, pts[1:]):
        p.cyl(a, b, r, mat, seg)


def bent(a, b, sag, n=7):
    """Points of a hanging cable."""
    a, b = V(a), V(b)
    return [a.lerp(b, i / n) + V((0, 0, -4 * sag * (i / n) * (1 - i / n))) for i in range(n + 1)]


def display(p, name, c, w, h, tilt, yaw=0.0, bezel=.022, back=.05):
    """Live screen showing one panel of the display texture."""
    m = Matrix.Translation(c) @ R(yaw, 4, "Z") @ R(tilt, 4, "X")       # local: x right, z up the screen, -y toward the eye
    rot = (R(yaw, 4, "Z") @ R(tilt, 4, "X")).to_3x3()
    p.box(m @ V((0, back / 2 + .004, 0)), (w + 2 * bezel, back, h + 2 * bezel), "ck_dark", .010, rot)
    for sx in (-1, 1):
        p.box(m @ V((sx * (w / 2 + bezel * .5), 0, 0)), (bezel * .7, .014, h + bezel), "ck_frame", .003, rot)
    for sz in (-1, 1):
        p.box(m @ V((0, 0, sz * (h / 2 + bezel * .5))), (w + 1.6 * bezel, .014, bezel * .7), "ck_frame", .003, rot)
    u0, v0, sw, sh = PANELS[name]
    W, H = SCREEN_ATLAS
    p.quad_uv([m @ V((sx * w / 2, -.004, sz * h / 2)) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
              [((u0 + a * sw) / W, (v0 + b * sh) / H) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], "screen")


def keys(p, c, nx, ny, pitch, size, rot, lit=()):
    for i in range(nx):
        for j in range(ny):
            q = V(c) + rot @ V(((i - (nx - 1) / 2) * pitch, (j - (ny - 1) / 2) * pitch, 0))
            p.box(q, (size, size, .012), "led_amber" if (i, j) in lit else "ck_key" if (i + j) % 3 else "ck_switch", .002, rot)


# ------------------------------------------------------------------ lander
def build_lander(Part, col):
    p = Part("Halcyon_Descent", col)
    turn = UP @ R(math.radians(22.5), 4, "Y")
    p.lathe([(1.38, .4), (1.38, 1.75), (1.50, 1.98), (2.34, 1.98), (2.46, 1.84), (2.46, .4)], "foil", turn, 8)
    p.lathe([(2.40, 1.86), (2.40, 2.04), (2.52, 2.04), (2.52, 1.80), (2.40, 1.80)], "hull_grey", turn, 8)
    p.lathe([(1.34, 1.55), (1.34, 1.80), (1.44, 1.86), (1.44, 1.5)], "hull_dark", turn, 8)
    for k in range(4):                                              # tank domes and equipment bays on the flats
        a = math.radians(90 * k)
        c, s = math.cos(a), math.sin(a)
        if k != 1:
            p.box((c * 1.90, s * 1.90, 1.92), (.22, 1.05, .62), "hull_grey", .04, R(a, 3, "Z"))
            p.box((c * 2.02, s * 2.02, 1.98), (.05, .72, .32), "hull_dark", .015, R(a, 3, "Z"))
        a += math.radians(45)
        c, s = math.cos(a), math.sin(a)
        p.lathe([(-.42, .04), (-.38, .20), (-.22, .33), (0, .37), (.22, .33), (.38, .20), (.42, .04)], "tank", Matrix.Translation((c * 1.62, s * 1.62, 1.92)) @ UP, 20)
    # main engine
    p.lathe([(1.40, .20), (1.28, .22), (1.18, .17), (1.05, .24), (.80, .42), (.56, .54), (.50, .56), (.50, .53), (.56, .50), (.80, .38), (1.05, .20), (1.16, .10)], "bell", UP, 36)
    p.lathe([(1.10, .02), (1.09, .13)], "engine_glow", UP, 20)
    for k in range(3):
        a = 2.094 * k + .5
        p.cyl((math.cos(a) * .7, math.sin(a) * .7, 1.40), (math.cos(a) * .26, math.sin(a) * .26, 1.12), .025, "metal", 8)
    # legs
    for fx, fy, _ in Lander.FEET:
        sx, sy = math.copysign(1, fx), math.copysign(1, fy)
        foot = V((fx, fy, .16))
        p.lathe([(.0, .02), (.0, .34), (.035, .40), (.07, .40), (.10, .30), (.16, .10), (.20, .04)], "hull_grey", Matrix.Translation((fx, fy, 0)) @ UP, 24)
        p.lathe([(.20, .02), (.17, .09), (.13, .09)], "metal_dark", Matrix.Translation((fx, fy, 0)) @ UP, 12)
        knee = V((sx * 1.52, sy * 1.52, 2.30))
        mid = foot.lerp(knee, .52)
        p.cyl(foot, mid, .055, "metal", 12)
        p.cyl(mid, knee, .088, "foil", 14)
        p.cyl(mid - (knee - foot).normalized() * .05, mid + (knee - foot).normalized() * .07, .105, "hull_dark", 14)
        for q in ((sx * 1.86, sy * .74, 1.50), (sx * .74, sy * 1.86, 1.50)):
            p.cyl(foot.lerp(knee, .33), q, .034, "foil", 8)
            p.cyl(q, V(q) + V((0, 0, .10)), .06, "hull_dark", 8)
        p.cyl(foot, foot + V((sx * .03, sy * .03, -.02)), .07, "metal_dark", 8)
    # ramp and bay door for the rover, under the cabin
    p.box((0, 1.90, 1.86), (1.90, .10, .84), "hull_dark", .03)
    for sx in (-1, 1):
        p.box((sx * .74, 3.30, .74), (.34, 3.16, .06), "metal_dark", .012, R(math.radians(-26), 3, "X"))
        for j in range(9):
            t = (j + .5) / 9
            p.box((sx * .74, 1.93 + 2.74 * t, 1.455 - 1.345 * t), (.30, .03, .03), "ck_yellow" if j in (0, 8) else "metal", 0, R(math.radians(-26), 3, "X"))
        p.cyl((sx * 1.0, 1.95, 2.2), (sx * .95, 3.6, .72), .016, "metal", 6)
    p.finish(subdivide=.6)

    p = Part("Halcyon_Cabin_Hull", col)
    # pressure cabin: a faceted nose with large windows low down, so the ground stays in view
    p.loft([(-1.55, 1.18, 2.52, 4.10, .42), (-1.40, 1.36, 2.50, 4.34, .42), (.95, 1.40, 2.50, 4.44, .42), (1.35, 1.36, 2.52, 4.40, .42)], "hull_white")
    p.loft([(1.34, 1.36, 2.52, 2.86, .12), (1.95, 1.22, 2.52, 2.82, .12), (2.42, .82, 2.54, 2.78, .10)], "hull_grey")
    p.loft([(1.34, 1.30, 4.12, 4.42, .12), (1.80, 1.10, 4.14, 4.36, .10), (2.06, .74, 4.14, 4.28, .06)], "hull_white")
    sill, head = [(-1.34, 1.36, 2.84), (-1.18, 1.95, 2.82), (-.70, 2.40, 2.78), (.70, 2.40, 2.78), (1.18, 1.95, 2.82), (1.34, 1.36, 2.84)], \
        [(-1.28, 1.36, 4.16), (-1.06, 1.78, 4.18), (-.60, 2.04, 4.18), (.60, 2.04, 4.18), (1.06, 1.78, 4.18), (1.28, 1.36, 4.16)]
    for i in range(5):
        p.add([sill[i], sill[i + 1], head[i + 1], head[i]], [(0, 1, 2, 3)], "ext_glass")
    for i in range(6):
        p.cyl(sill[i], head[i], .055, "hull_grey", 10)
    p.cyl((0, 2.40, 2.78), (0, 2.04, 4.18), .03, "hull_grey", 8)
    for a in (sill, head):
        tube(p, a, .055, "hull_grey", 10)
    p.loft([(-1.0, 1.42, 3.02, 3.26, .02), (.9, 1.46, 3.02, 3.26, .02)], "accent")
    for sx in (-1, 1):
        m = Matrix.Translation((sx * 1.412, -.1, 3.66)) @ R(math.radians(90) * sx, 4, "Z") @ UP
        p.text("HALCYON", .34, m, "marking")
        m = Matrix.Translation((sx * 1.412, -.1, 3.38)) @ R(math.radians(90) * sx, 4, "Z") @ UP
        p.text("ISV MERIDIAN  L1", .15, m, "marking")
        p.lathe([(-.78, .04), (-.72, .26), (-.50, .40), (.50, .40), (.72, .26), (.78, .04)], "tank", Matrix.Translation((sx * 1.72, -.35, 2.92)), 24)
        for y in (-.72, .02):
            p.lathe([(y - .03, .41), (y - .03, .43), (y + .03, .43), (y + .03, .41)], "hull_dark", Matrix.Translation((sx * 1.72, 0, 2.92)), 24)
        for y in (-1.25, .85):                                      # attitude thrusters
            q = V((sx * 1.55, y, 4.02))
            p.box(q, (.26, .30, .26), "hull_dark", .03)
            for d in ((sx, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                p.cyl(q + V(d) * .12, q + V(d) * .26, .030, "bell", 10, .062, caps=False)
        p.box((sx * 1.05, 2.12, 2.66), (.20, .10, .12), "hull_dark", .02)       # landing lamps
        p.box((sx * 1.05, 2.18, 2.66), (.15, .03, .08), "window", .01)
        p.box((sx * 1.44, .3, 4.38), (.05, .10, .05), "nav_green" if sx > 0 else "nav_red", .01)
    p.box((0, -1.62, 3.28), (.86, .16, 1.10), "hull_grey", .10)                 # rear hatch, ladder
    p.lathe([(-1.74, .02), (-1.74, .10), (-1.70, .12)], "metal", Matrix.Translation((0, 0, 3.3)), 12)
    for sx in (-.22, .22):
        p.cyl((sx, -1.72, 2.6), (sx, -2.25, .30), .022, "metal", 8)
    for j in range(8):
        t = (j + .5) / 8
        p.cyl((-.22, -1.72 - .53 * t, 2.6 - 2.3 * t), (.22, -1.72 - .53 * t, 2.6 - 2.3 * t), .016, "metal", 6)
    p.lathe([(4.40, .62), (4.66, .62), (4.74, .54), (4.74, .44), (4.66, .42), (4.66, .02)], "hull_grey", Matrix.Translation((0, -.35, 0)) @ UP, 28)
    p.lathe([(4.74, .56), (4.80, .56), (4.80, .47), (4.74, .47)], "metal", Matrix.Translation((0, -.35, 0)) @ UP, 28)
    p.cyl((.85, -.95, 4.36), (.98, -1.05, 5.05), .025, "metal", 8)              # dish and whip aerials
    d = Matrix.Translation((.98, -1.05, 5.08)) @ R(math.radians(50), 4, "X") @ R(math.radians(-25), 4, "Z")
    p.lathe([(.26 * (q / .42) ** 2, q) for q in (.02, .12, .22, .32, .42)] + [(.25 * (q / .42) ** 2 - .02, q) for q in (.42, .32, .22, .12, .02)], "white_old", d, 28)
    p.cyl(d @ V((0, .02, 0)), d @ V((0, .30, 0)), .014, "metal", 6)
    p.cyl((-.85, -1.0, 4.36), (-1.02, -1.16, 5.62), .012, "metal", 6, .004)
    p.box((-.4, .55, 4.50), (.5, .4, .12), "hull_dark", .02)
    p.box((0, -1.2, 4.42), (.05, .05, .08), "strobe", .01)
    for y in (-1.0, .6):
        p.cyl((-.9, y, 4.42), (-.35, y, 4.52), .018, "ck_yellow", 8)
    p.finish(subdivide=.6)


def build_cabin(Part, col, glass):
    """What the pilot sees: window frame down to the knees, a low console, displays and controls."""
    E = V(Lander.EYE)
    p = Part("Halcyon_Cabin", col, smooth=30)
    sill = [(-1.28, 1.20, 2.80), (-1.12, 1.93, 2.80), (-.68, 2.34, 2.76), (.68, 2.34, 2.76), (1.12, 1.93, 2.80), (1.28, 1.20, 2.80)]
    head = [(-1.22, 1.20, 4.16), (-1.00, 1.76, 4.14), (-.57, 2.00, 4.12), (.57, 2.00, 4.12), (1.00, 1.76, 4.14), (1.22, 1.20, 4.16)]
    for i, (a, b) in enumerate(zip(sill, head)):
        p.cyl(a, b, .040, "ck_paint", 14)
        a, b = V(a), V(b)
        for t in (.12, .5, .88):                                                # clamps
            q = a.lerp(b, t)
            p.cyl(q - (b - a).normalized() * .025, q + (b - a).normalized() * .025, .050, "ck_edge", 14)
        if i in (1, 4):
            s = math.copysign(1, a.x)
            o = V((-s * .045, -.045, 0))
            tube(p, [a + o, a.lerp(b, .3) + o * 1.25, a.lerp(b, .62) + o * .95, b + o], .011, "ck_yellow")
            tube(p, [a + o * 1.4 + V((s * .03, 0, 0)), a.lerp(b, .4) + o * 1.1 + V((s * .03, 0, 0)), b + o * 1.4], .009, "ck_cable")
    for a, m, r in ((sill, "ck_rail", .050), (head, "ck_paint", .045)):
        tube(p, a, r, m, 14)
        for q in a:
            p.box(q, (.12, .12, .12), "ck_frame", .02)
    # walls, floor and roof behind the glazing
    for s in (-1, 1):
        p.box((s * 1.32, .35, 2.66), (.10, 1.75, .30), "ck_shell", .03)
        p.box((s * 1.32, -.10, 3.46), (.08, 2.4, 1.50), "ck_shell", .03)
        p.box((s * 1.27, .55, 3.12), (.05, .70, .34), "ck_panel", .015)
        keys(p, (s * 1.235, .55, 3.12), 6, 3, .085, .055, R(math.radians(-90 * s), 3, "Y") @ R(math.radians(90), 3, "Z"), ((1, 2), (4, 0)))
        p.box((s * .92, 1.45, 2.62), (.52, .80, .18), "ck_shell", .035)          # side consoles
        keys(p, (s * .95, 1.42, 2.716), 5, 6, .070, .046, Matrix.Identity(3), ((0, 5), (3, 1), (4, 4)))
        p.box((s * .60, 1.30, 2.70), (.09, .42, .07), "ck_pad", .025)            # arm rests
        p.cyl((s * .60, 1.60, 2.66), (s * .60, 1.63, 2.88), .020, "ck_soft", 12, .026)       # hand controllers
        p.box((s * .60, 1.64, 2.92), (.055, .06, .09), "ck_dark", .018)
        p.box((s * .60, 1.665, 2.955), (.02, .012, .02), "ck_red" if s > 0 else "led_amber", .003)
    p.box((0, .2, 2.50), (2.7, 4.0, .06), "ck_floor", .01)
    p.box((0, .10, 4.36), (2.5, 2.9, .10), "ck_shell", .03)
    p.box((0, -1.35, 3.46), (2.6, .08, 1.8), "ck_shell", .02)
    p.box((0, 1.28, 4.24), (1.05, .62, .10), "ck_paint", .03)                    # overhead panel
    keys(p, (0, 1.24, 4.185), 11, 5, .080, .046, Matrix.Identity(3), ((2, 1), (7, 3), (9, 0)))
    p.box((0, 1.60, 4.17), (.70, .05, .03), "ck_lamp", .01)
    for x0, x1, m in ((-.9, -.3, "ck_yellow"), (-.7, .1, "ck_cable"), (.35, .95, "ck_yellow")):
        tube(p, bent((x0, 1.62, 4.16), (x1, 1.72, 4.16), .09), .010, m)
    # main console: low, so that the window reaches down to the ground
    p.box((0, 2.12, 2.60), (1.34, .44, .20), "ck_paint", .035, R(math.radians(18), 3, "X"))
    p.box((0, 2.20, 2.735), (1.26, .16, .05), "ck_rail", .02)
    display(p, "centre", E + V((0, .42, -.560)), .56, .327, math.radians(-46))
    display(p, "left", E + V((-.485, .385, -.540)), .270, .300, math.radians(-42), math.radians(20))
    display(p, "right", E + V((.490, .385, -.540)), .305, .300, math.radians(-42), math.radians(-20))
    for s in (-1, 1):
        p.cyl((s * .20, 2.10, 2.60), (s * .14, 2.06, 2.80), .022, "ck_edge", 10)
        p.box((s * .30, 2.02, 2.655), (.16, .10, .04), "ck_dark", .01)
    p.finish(subdivide=.12)

    g = Part("Halcyon_Glass", glass, smooth=10)
    for i in range(5):
        a, b, c, e = V(sill[i]), V(sill[i + 1]), V(head[i + 1]), V(head[i])
        k = 4
        for u in range(k):
            for v in range(k):
                q = lambda s, t: a.lerp(b, s).lerp(e.lerp(c, s), t)
                g.add([q(u / k, v / k), q((u + 1) / k, v / k), q((u + 1) / k, (v + 1) / k), q(u / k, (v + 1) / k)], [(0, 1, 2, 3)], "canopy")
    g.finish(recalc=False)


# ------------------------------------------------------------------ rover
def build_rover(Part, col):
    p = Part("Sandpiper", col)
    # ladder chassis
    for s in (-1, 1):
        p.box((s * .46, 0, .62), (.09, 3.50, .13), "hull_grey", .02)
        p.box((s * .80, 0, .80), (.46, 3.10, .05), "hull_dark", .015)                       # running boards / fenders base
    for y in (-1.6, -.8, 0, .8, 1.6):
        p.box((0, y, .62), (.92, .08, .10), "hull_grey", .015)
    p.box((0, .1, .70), (1.30, 3.0, .04), "metal_dark", .01)
    p.box((0, -.05, .56), (.70, 1.6, .16), "foil", .03)                                       # battery box
    # rocker arms to every wheel
    for x, y, z in Rover.WHEELS:
        s = math.copysign(1, x)
        p.cyl((s * .50, y, .62), (s * .90, y, z + .02), .040, "metal", 10)
        p.cyl((s * .50, y + .16, .70), (s * .84, y + .05, z + .10), .024, "metal_dark", 8)
        p.cyl((s * .56, y, .80), (s * .82, y, z + .10), .034, "ck_yellow", 10)                  # damper
        p.cyl((s * .80, y, z), (s * .98, y, z), .085, "hull_dark", 16)                           # motor
        n = 9                                                                                     # mudguard
        for k in range(n):
            a0, a1 = (math.radians(28 + 124 * q / n) for q in (k, k + 1))
            q = [(s * (1.12 - .17), y + .54 * math.cos(a0), z + .54 * math.sin(a0)), (s * (1.12 + .19), y + .54 * math.cos(a0), z + .54 * math.sin(a0)),
                 (s * (1.12 + .19), y + .54 * math.cos(a1), z + .54 * math.sin(a1)), (s * (1.12 - .17), y + .54 * math.cos(a1), z + .54 * math.sin(a1))]
            t = [(x_, y + (y_ - y) * 1.03, z + (z_ - z) * 1.03) for x_, y_, z_ in q]
            p.add(q + t, [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], "hull_white")
    # nose: low bonnet with lamps, winch and camera mast
    p.loft([(.86, .62, .70, 1.10, .10), (1.35, .58, .70, 1.02, .10), (1.86, .48, .70, .90, .08)], "hull_white")
    p.box((0, 1.50, 1.005), (.52, .50, .03), "solar", .005, R(math.radians(-12), 3, "X"))
    p.box((0, 1.92, .74), (1.02, .10, .16), "hull_dark", .03)
    for s in (-1, 1):
        for x in (.24, .42):
            p.cyl((s * x, 1.88, .80), (s * x, 1.97, .80), .066, "hull_dark", 16)
            p.lathe([(1.972, .001), (1.972, .054)], "window", Matrix.Translation((s * x, 0, .80)), 16)
        p.cyl((s * .52, 1.90, .72), (s * .30, 2.10, .66), .022, "ck_yellow", 8)
    p.cyl((-.12, 1.98, .70), (.12, 1.98, .70), .05, "metal", 14)
    p.cyl((-.30, 2.10, .66), (.30, 2.10, .66), .022, "ck_yellow", 8)
    # seats (the driver sits on the left)
    for x in (-.42, .42):
        p.box((x, -.16, .98), (.50, .52, .12), "ck_seat", .04, R(math.radians(6), 3, "X"))
        p.box((x, -.46, 1.34), (.48, .12, .70), "ck_seat", .04, R(math.radians(12), 3, "X"))
        p.box((x, -.555, 1.76), (.26, .09, .18), "ck_seat", .03, R(math.radians(12), 3, "X"))
        p.box((x, -.16, .82), (.42, .40, .22), "hull_dark", .02)
        for s in (-1, 1):
            p.box((x + s * .15, -.395, 1.36), (.045, .02, .58), "accent", 0, R(math.radians(12), 3, "X"))
    # instrument board, wheel-shaped hand grip and centre console
    p.box((0, .70, 1.14), (1.16, .20, .12), "ck_paint", .03)
    p.box((0, .76, 1.02), (1.20, .12, .20), "hull_grey", .03)
    display(p, "centre", (-.42, .56, 1.300), .40, .233, math.radians(-24), bezel=.018, back=.04)
    display(p, "left", (.02, .56, 1.285), .195, .216, math.radians(-24), math.radians(-10), bezel=.014, back=.035)
    for x in (-.42, .02):
        p.cyl((x, .66, 1.12), (x, .60, 1.27), .016, "ck_edge", 8)
    keys(p, (.42, .665, 1.207), 6, 2, .060, .040, Matrix.Identity(3), ((1, 1), (4, 0)))
    p.box((0, .12, .95), (.18, .72, .24), "hull_dark", .03)
    p.cyl((0, .30, 1.05), (0, .34, 1.24), .016, "ck_edge", 10)
    p.box((0, .345, 1.27), (.13, .05, .05), "ck_soft", .018)                                   # T-shaped drive handle
    p.cyl((.05, .10, 1.07), (.05, .10, 1.10), .035, "ck_red", 14)
    # roll cage
    A = [(-.66, .74, .78), (-.62, .62, 1.95), (-.62, -.70, 2.02), (-.66, -.92, .80)]
    B = [(-x, y, z) for x, y, z in A]
    for c in (A, B):
        tube(p, c, .030, "ck_yellow", 12)
        for q in c[1:3]:
            p.box(q, (.075, .075, .075), "hull_dark", .015)
    for i in (1, 2):
        p.cyl(A[i], B[i], .030, "ck_yellow", 12)
    p.cyl(A[2], (B[3][0], B[3][1], 1.0), .020, "metal", 8)
    p.cyl(B[2], (A[3][0], A[3][1], 1.0), .020, "metal", 8)
    p.box((0, -.05, 2.05), (1.22, 1.22, .035), "solar", .008)                                   # solar roof
    p.box((0, -.05, 2.028), (1.28, 1.28, .02), "hull_grey", .005)
    for x in (-.38, -.13, .13, .38):
        p.box((x, .66, 2.04), (.17, .07, .10), "hull_dark", .02)
        p.box((x, .70, 2.04), (.13, .02, .065), "window", .006)
    # load bed: crates, sample rack, dish and mast
    p.box((0, -1.35, .84), (1.20, .92, .05), "metal_dark", .01)
    for x, y, sx, sy, sz, m in ((-.32, -1.22, .48, .52, .34, "hull_white"), (.24, -1.14, .42, .36, .26, "hull_grey"), (.30, -1.56, .46, .34, .20, "accent"), (-.32, -1.64, .42, .22, .22, "hull_dark")):
        p.box((x, y, .87 + sz / 2), (sx, sy, sz), m, .025)
        p.box((x, y, .875 + sz), (sx * .5, .03, .02), "metal", .005)
    for s in (-1, 1):
        tube(p, [(s * .60, -.92, 1.12), (s * .60, -1.80, 1.12), (s * .60, -1.80, .84)], .018, "metal")
    p.cyl((-.60, -1.80, 1.12), (.60, -1.80, 1.12), .018, "metal", 8)
    p.cyl((.54, -.95, .86), (.54, -.95, 2.42), .022, "metal", 10)
    d = Matrix.Translation((.54, -.95, 2.44)) @ R(math.radians(48), 4, "X") @ R(math.radians(20), 4, "Z")
    p.lathe([(.15 * (q / .26) ** 2, q) for q in (.02, .08, .14, .20, .26)] + [(.14 * (q / .26) ** 2 - .012, q) for q in (.26, .20, .14, .08, .02)], "white_old", d, 24)
    p.cyl(d @ V((0, .01, 0)), d @ V((0, .18, 0)), .009, "metal", 6)
    p.cyl((-.56, -1.0, .86), (-.60, -1.10, 2.9), .008, "metal", 6, .003)
    p.box((-.60, -1.10, 2.9), (.03, .03, .05), "nav_red", .005)
    for s in (-1, 1):
        m = Matrix.Translation((s * .632, 1.12, .90)) @ R(math.radians(90) * s, 4, "Z") @ UP
        p.text("SANDPIPER", .10, m, "marking")
        p.box((s * .50, -1.86, .76), (.10, .04, .06), "nav_red", .008)
    p.finish(subdivide=.35)


def build_wheel(Part, col):
    """Woven-metal tyre with cleats, turning about X, centred on its hub."""
    p = Part("Sandpiper_Wheel", col, smooth=40)
    r, w = Rover.RADIUS, .15
    ax = R(math.radians(-90), 4, "Z")
    p.lathe([(-w, .285), (-w, r - .045), (-w * .72, r - .012), (0, r - .004), (w * .72, r - .012), (w, r - .045), (w, .285), (w * .6, .270), (-w * .6, .270), (-w, .285)], "metal_dark", ax, 44)
    for k in range(22):                                     # chevron cleats
        a = 2 * math.pi * k / 22
        for s in (-1, 1):
            m = R(a + s * .035, 4, "X") @ Matrix.Translation((s * .070, 0, r - .002)) @ R(math.radians(s * 24), 4, "Z")
            p.box(m.translation, (.145, .026, .022), "metal", .004, m.to_3x3())
    p.lathe([(-w * .55, .272), (-w * .55, .250), (w * .55, .250), (w * .55, .272)], "metal", ax, 36)
    for k in range(8):
        a = 2 * math.pi * k / 8
        c, s = math.cos(a), math.sin(a)
        for x in (-.05, .05):
            p.cyl((x * 1.2, c * .07, s * .07), (x, math.cos(a + .28) * .255, math.sin(a + .28) * .255), .014, "metal", 8)
    p.lathe([(-.10, .02), (-.10, .085), (.10, .085), (.12, .06), (.12, .02)], "accent", ax, 20)
    p.finish()
