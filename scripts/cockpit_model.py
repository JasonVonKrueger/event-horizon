"""Flight deck of the ISV Meridian: struts, monitors, overhead console, hand controls, seat and glazing.

Coordinates below are metres relative to the pilot's eye: +X starboard, +Y forward, +Z up.
"""
import math
import numpy as np
from mathutils import Matrix, Vector
from camera import EYE
from renderer_constants import SCREENS, SCREEN_ATLAS

E = Vector(EYE)
Z = Vector((0, 0, 1))


class Frame:
    """Local axes on a surface: x right, y up, z toward the viewer."""

    def __init__(self, c, right, up):
        self.c, r = Vector(c), Vector(right).normalized()
        n = r.cross(Vector(up)).normalized()
        self.rot = Matrix((r, n.cross(r).normalized(), n)).transposed()

    def pt(self, x, y, z=0.0):
        return self.c + self.rot @ Vector((x, y, z))

    def m(self, x=0, y=0, z=0):
        return Matrix.Translation(self.pt(x, y, z)) @ self.rot.to_4x4()

    @staticmethod
    def facing(c, k=1.0, roll=0.0):
        """Surface at *c* turned toward the eye; k = 1 faces it fully, 0 faces straight aft."""
        c = Vector(c)
        n = Vector((0, -1, 0)).lerp((-c).normalized(), k).normalized()
        right = Z.cross(n).normalized()
        right = Matrix.Rotation(roll, 3, n) @ right
        return Frame(c, right, n.cross(right))


def spline(pts, n=8):
    """Catmull-Rom through the given points."""
    p = [Vector(q) for q in pts]
    p = [2 * p[0] - p[1]] + p + [2 * p[-1] - p[-2]]
    out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1:i + 3]
        for k in range(n):
            t = k / n
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return out + [p[-2]]


class Deck:
    """Wraps a mesh part with the small vocabulary the cockpit is made of."""

    def __init__(self, part):
        self.p = part

    def box(self, f, x, y, z, sx, sy, sz, mat, bev=0.0, edge=None, tilt=None):
        """Box in a surface frame, resting centre at (x, y, z). Bevelled corners may show worn metal."""
        p = self.p
        rot = f.rot if tilt is None else f.rot @ tilt
        first = len(p.bm.faces)
        p.box(E + f.pt(x, y, z), (sx, sy, sz), mat, bev, rot)
        if edge and bev:
            i = p._mi(edge)
            p.bm.faces.ensure_lookup_table()
            for fc in p.bm.faces[first:]:
                if fc.calc_area() < .25 * min(sx * sy, sy * sz, sx * sz) or min(e.calc_length() for e in fc.edges) < bev * 1.2:
                    fc.material_index = i

    def cyl(self, f, a, b, r, mat, seg=10, r1=None):
        self.p.cyl(E + f.pt(*a), E + f.pt(*b), r, mat, seg, r1)

    def tube(self, pts, r, mat, seg=8, n=8, smooth=True):
        q = spline(pts, n) if smooth else [Vector(v) for v in pts]
        v, fc, u = [], [], None
        for i, c in enumerate(q):
            t = (q[min(i + 1, len(q) - 1)] - q[max(i - 1, 0)]).normalized()
            u = t.orthogonal().normalized() if u is None else (u - t * u.dot(t)).normalized()
            w = t.cross(u)
            v += [E + c + (u * math.cos(a) + w * math.sin(a)) * r for a in (2 * math.pi * k / seg for k in range(seg))]
        for i in range(len(q) - 1):
            for k in range(seg):
                a, b = i * seg + k, i * seg + (k + 1) % seg
                fc.append((a, b, b + seg, a + seg))
        fc += [tuple(reversed(range(seg))), tuple((len(q) - 1) * seg + k for k in range(seg))]
        self.p.add(v, fc, mat)

    def screw(self, f, x, y, z, r=.0038):
        self.p.cyl(E + f.pt(x, y, z), E + f.pt(x, y, z + r * .55), r, "ck_edge", 6)

    def key(self, f, x, y, z, w, h, mat="ck_key", led=None):
        self.box(f, x, y, z + .004, w, h, .010, mat, .002)
        if led:
            self.box(f, x, y + h * .28, z + .0095, w * .5, h * .12, .0015, led)

    def handle(self, f, a, b, h, r=.008, mat="ck_edge"):
        a, b = Vector(a), Vector(b)
        up = Vector((0, 0, h))
        d = (b - a) * .12
        self.tube([f.pt(*v) for v in (a, a + up * .8, a + up + d, b + up - d, b + up * .8, b)], r, mat, 8, 5)

    def sweep(self, path, profile, mat):
        """Sweep a closed (up, out) profile along path(i) -> (point, up, out) and cap both ends."""
        n = len(profile)
        v = [E + q + u * a + o * b for q, u, o in path for a, b in profile]
        f = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(len(path) - 1) for k in range(n)]
        f += [tuple(range(n)), tuple((len(path) - 1) * n + k for k in reversed(range(n)))]
        self.p.add(v, f, mat)


# The touchscreen: one arc of radius ARC, tilted toward the eye.
ARC, HALF, HIGH, CENTRE, TILT = 1.75, .650, .310, Vector((0, .965, -.350)), math.radians(20)


def arc_point(x):
    """Surface point, up direction and direction toward the pilot at arc length *x* from the middle."""
    t = x / ARC
    out = Vector((-math.sin(t), -math.cos(t), 0))
    q = CENTRE + Vector((ARC * math.sin(t), -ARC * (1 - math.cos(t)), 0))
    return q, Z * math.cos(TILT) - out * math.sin(TILT), out * math.cos(TILT) + Z * math.sin(TILT)


def strut(d, a, b, cables, w=.074, dp=.092, k=1.0):
    """Extruded member whose inner channel carries conduits, clamps and small fittings."""
    a, b = Vector(a), Vector(b)
    y = (b - a).normalized()
    c = (a + b) / 2
    inn = -(c - y * c.dot(y)).normalized()                      # toward the eye
    f = Frame(c, y.cross(inn), y)
    L = (b - a).length
    d.box(f, 0, 0, -.022, w * .92, L, dp * .56, "ck_paint", .008, "ck_edge")
    for s in (-1, 1):
        d.box(f, s * w * .46, 0, .004, .012, L, dp * .74, "ck_paint", .0035, "ck_edge")
    if not cables:
        return f
    for i, (x, r, mat) in enumerate(((-.018, .0078, "ck_copper"), (.000, .0078, "ck_copper"), (.0165, .0062, "ck_soft" if a.x > 0 else "ck_cable"))):
        d.cyl(f, (x, -L / 2, .012), (x, L / 2, .012), r, mat, 8)
    n = max(2, int(L / (.145 * k)))
    for i in range(n):
        t = -L / 2 + L * (i + .5) / n
        d.box(f, 0, t, .015, w * .86, .016, .022, "ck_dark" if i % 3 else "ck_edge", .003, "ck_edge")
        for s in (-1, 1):
            d.screw(f, s * w * .34, t, .026)
    return f


def joint(d, c, up, w=.115, h=.150):
    f = Frame.facing(c, 1.0)
    u = Vector(up).normalized()
    f = Frame(c, u.cross(-Vector(c)).normalized() if u.cross(-Vector(c)).x > 0 else -u.cross(-Vector(c)).normalized(), u)
    d.box(f, 0, 0, .004, w, h, .070, "ck_paint", .012, "ck_edge")
    d.box(f, 0, 0, .041, w * .62, h * .62, .008, "ck_dark", .004, "ck_edge")
    for s in (-1, 1):
        for t in (-1, 1):
            d.screw(f, s * w * .40, t * h * .41, .039, .0052)
    return f


def build(Part, col, glass_col):
    X = Vector((1, 0, 0))
    mir = lambda v, s: Vector((v[0] * s, v[1], v[2]))
    # Three pairs of kinked struts: windscreen, side, rear. Bottom, knee, top.
    S1 = ((.70, 1.42, -1.14), (.93, 1.32, -.27), (.36, .82, .90))
    S2 = ((1.22, .22, -1.14), (1.42, .12, -.27), (.70, .06, .94))
    S3 = ((1.12, -.74, -1.14), (1.30, -.80, -.27), (.66, -.70, .94))

    # ------------------------------------------------------------ structure
    d = Deck(Part("Cockpit_Frame", col, 40))
    p = d.p
    for s in (-1, 1):
        for i, knots in enumerate((S1, S2, S3)):
            a, k, b = (mir(q, s) for q in knots)
            strut(d, a, k, i < 2)
            f = strut(d, k, b, i < 2)
            joint(d, k, (b - a))
            if i == 0:
                L = (b - k).length
                d.box(f, 0, L * .16, .030, .044, .030, .003, "ck_yellow")
                d.box(f, 0, L * .16, .0318, .034, .004, .001, "ck_dark")
        for q0, q1, w in ((S1[1], S2[1], .040), (S2[1], S3[1], .060), (S1[0], S2[0], .09), (S2[0], S3[0], .09), (S1[2], S2[2], .08), (S2[2], S3[2], .08)):
            strut(d, mir(q0, s), mir(q1, s), False, w, w * 1.1)
        r = (mir(S2[1], s) - mir(S1[1], s)) * s
        d.handle(Frame(mir((1.175, .72, -.27), s), r, Z), (-.22, 0, .01), (.22, 0, .01), .060, .011, "ck_edge")
        d.tube([mir(q, s) for q in ((.90, 1.27, -.36), (.86, 1.18, -.52), (.76, 1.22, -.72), (.62, 1.38, -1.05))], .011, "ck_soft")
        # Rear quarter walls with lockers
        a, b, c, e = (mir(q, s) for q in (S2[0], S3[0], S3[1], S2[1]))
        p.add([E + v * 1.02 for v in (a, b, c, e)], [(0, 1, 2, 3)], "ck_shell")
        f = Frame(mir((1.16, -.30, -.70), s), Vector((0, -s, 0)), Z)
        for j in range(3):
            d.box(f, -.29 + .29 * j, 0, .02, .27, .80, .06, "ck_paint", .014, "ck_edge")
            d.box(f, -.29 + .29 * j, .24, .055, .10, .024, .014, "ck_dark", .005, "ck_edge")
    strut(d, mir(S1[2], -1), S1[2], False, .09, .10)
    strut(d, mir(S1[0], -1), S1[0], False, .10, .10)
    roof = [mir(S3[2], -1), mir(S2[2], -1), mir(S1[2], -1), Vector(S1[2]), Vector(S2[2]), Vector(S3[2])]
    p.add([E + v + Z * .03 for v in roof], [tuple(range(6))], "ck_shell")
    # Floor: grating over a dark well, pedals, kick plates
    fl = [mir(S3[0], -1), mir(S2[0], -1), mir(S1[0], -1), Vector(S1[0]), Vector(S2[0]), Vector(S3[0])]
    p.add([E + v - Z * .035 for v in fl], [tuple(range(6))], "ck_floor")
    g = Frame((0, .45, -1.14), X, (0, 1, 0))
    for j in range(23):
        d.box(g, 0, -.80 + .073 * j, 0, 1.36, .016, .020, "ck_paint", .003, "ck_edge")
    for j in range(5):
        d.box(g, -.64 + .32 * j, 0, -.012, .018, 1.68, .018, "ck_frame")
    for s in (-1, 1):
        f = Frame((s * .27, 1.10, -.93), X, (0, .45, .9))
        d.box(f, 0, 0, 0, .13, .20, .018, "ck_edge", .006)
        for j in range(5):
            d.box(f, 0, -.072 + .036 * j, .012, .112, .010, .008, "ck_soft", .002)
        d.cyl(f, (0, .02, -.01), (0, .16, -.22), .012, "metal", 8)
    # Rear bulkhead with hatch
    b = Frame((0, -.86, -.12), -X, Z)
    d.box(b, 0, 0, -.05, 2.6, 2.2, .06, "ck_shell")
    d.box(b, 0, -.10, .00, .86, 1.72, .05, "ck_paint", .05, "ck_edge")
    d.box(b, 0, -.10, .03, .70, 1.54, .03, "ck_dark", .04, "ck_edge")
    d.handle(b, (-.24, -.22, .04), (-.24, .10, .04), .05, .011, "ck_yellow")
    for s in (-1, 1):
        for j in range(4):
            d.box(b, s * .74, -.75 + .44 * j, .02, .48, .40, .08, "ck_paint" if (j + s) % 2 else "ck_frame", .02, "ck_edge")
            d.box(b, s * .74, -.75 + .44 * j + .12, .064, .14, .022, .012, "ck_dark", .004)
    p.finish(subdivide=.30)

    # ------------------------------------------------------------ touchscreen
    d = Deck(Part("Cockpit_Console", col, 40))
    p = d.p
    N, h = 48, HIGH / 2
    path = [arc_point(-HALF + 2 * HALF * i / N) for i in range(N + 1)]
    wide = [arc_point((-1 + 2 * i / N) * (HALF + .011)) for i in range(N + 1)]
    b = h + .011
    # Slim body with a rounded back, a thin metal rim, then one uninterrupted sheet of glass
    d.sweep(wide, [(-b, .000), (b, .000), (b, -.012), (b * .82, -.030), (b * .45, -.042), (-b * .45, -.042), (-b * .82, -.030), (-b, -.012)], "ck_paint")
    for a in (-1, 1):
        d.sweep(wide, [(a * (b - .0035), -.001), (a * (b + .0015), -.001), (a * (b + .0015), .0045), (a * (b - .0035), .0045)], "ck_edge")
        e = arc_point(a * (HALF + .011))
        f = Frame(e[0], e[1].cross(e[2]), e[1])
        d.box(f, 0, 0, -.004, .005, 2 * b, .017, "ck_edge", .002)
    d.sweep(wide, [(-b, .0005), (b, .0005), (b, .0012), (-b, .0012)], "ck_bezel")
    u, w_, sw, sh = SCREENS["wide"]
    W, H = SCREEN_ATLAS
    v = [E + q + up * (a * h) + o * .0032 for q, up, o in path for a in (-1, 1)]
    _, fs = p.add(v, [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(N)], "screen")      # welded, so reflections stay smooth
    for i, fc in enumerate(fs):
        for loop, (a, b_) in zip(fc.loops, ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))):
            loop[p.uv].uv = (u + sw * a / N) / W, (w_ + sh * b_) / H
    # Soft light along the lower lip
    d.sweep(path[4:-4], [(-b - .004, -.004), (-b - .0015, -.004), (-b - .0015, -.001), (-b - .004, -.001)], "led_cyan")
    # One crossbar and one pillar carry it
    bar = [(-.90, 1.30, -.34), (-.70, 1.17, -.37), (-.35, 1.10, -.38), (0, 1.09, -.38), (.35, 1.10, -.38), (.70, 1.17, -.37), (.90, 1.30, -.34)]
    d.tube(bar, .021, "ck_paint", 14, 7)
    for x in (-.36, 0, .36):
        q = arc_point(x)
        d.tube([q[0] - q[2] * .035, q[0] - q[2] * .075, (x, 1.095, -.38)], .020, "ck_edge", 12, 5)
    d.sweep([(Vector((0, 1.10 + .10 * t + .16 * t * t, -.40 - .74 * t)), X, Vector((0, -1, 0))) for t in np.linspace(0, 1, 9)],
            [(-.050, .010), (-.036, .030), (.036, .030), (.050, .010), (.050, -.026), (.036, -.040), (-.036, -.040), (-.050, -.026)], "ck_paint")
    p.finish()

    # ------------------------------------------------------------ hand controls, overhead, seat
    d = Deck(Part("Cockpit_Controls", col, 40))
    p = d.p
    for s in (-1, 1):                                             # wing pods beside the pilot's hands
        f = Frame((s * .715, .86, -.560), Vector((1, -.10 * s, .05 * s)), (0, 1, .10))
        d.box(f, 0, 0, -.045, .235, .46, .075, "ck_paint", .016, "ck_edge")
        d.box(f, 0, 0, -.004, .205, .425, .012, "ck_dark", .005, "ck_edge")
        d.tube([f.pt(s * .06, .16, -.08), (s * .82, 1.12, -.68), (s * .90, 1.30, -.60)], .022, "ck_edge", 10, 6)
        d.handle(f, (s * .128, -.12, -.03), (s * .128, .16, -.03), .055, .0085)
        for j in range(3):
            d.key(f, -.054 + .054 * j, -.150, .002, .046, .030, "ck_key", ("led_cyan", "led_white", "led_amber")[j])
        if s < 0:                                                 # twin throttle in a graduated slot
            d.box(f, .010, .045, .003, .120, .200, .006, "ck_frame", .004)
            for x in (-.022, .042):
                d.box(f, x, .045, .0065, .012, .180, .002, "ck_soft")
                d.cyl(f, (x, .060, 0), (x, .078, .092), .0075, "metal", 10)
                d.box(f, x, .080, .100, .054, .046, .034, "ck_dark", .012, "ck_paint")
                d.box(f, x, .066, .119, .034, .010, .004, "led_amber" if x < 0 else "led_cyan", .001)
            for j in range(9):
                d.box(f, .077, -.035 + .020 * j, .007, .014 if j % 4 else .024, .0022, .001, "led_white")
        else:                                                     # side-stick
            m = f.m(0, .055, .002)
            up = Matrix.Rotation(math.radians(90), 4, "X")
            p.lathe([(0, .056), (.010, .056), (.014, .046), (.020, .050), (.026, .038), (.032, .042), (.040, .026), (.052, .017), (.070, .014)],
                    "ck_soft", Matrix.Translation(E) @ m @ up, 20)
            lean = Matrix.Rotation(math.radians(-9), 4, "X") @ Matrix.Rotation(math.radians(6), 4, "Y") @ Matrix.Diagonal((.86, 1.12, 1, 1))
            p.lathe([(.055, .013), (.062, .022), (.070, .024), (.092, .0215), (.115, .0225), (.140, .0205), (.158, .0235), (.176, .0255), (.190, .0215), (.197, .001)],
                    "ck_dark", Matrix.Translation(E) @ m @ lean @ up, 20)
            t = Frame(f.pt(0, 0, 0), f.rot.col[0], f.rot.col[1])
            d.box(t, .018, .076, .186, .012, .012, .012, "ck_red", .003)
            d.box(t, .006, .066, .199, .016, .016, .008, "ck_edge", .003)
            d.box(t, .012, .112, .150, .012, .012, .030, "ck_edge", .003)
            d.box(t, .012, .053, .100, .050, .070, .010, "ck_dark", .005, "ck_paint")
    # Overhead: a plain canopy beam with two light panels and a quiet plate behind the heading tape
    f = Frame((0, .700, .492), X, (0, -1, -.10))
    d.box(f, 0, 0, -.050, .98, .52, .075, "ck_paint", .026, "ck_edge")
    d.box(f, 0, 0, -.008, .92, .465, .014, "ck_frame", .008, "ck_edge")
    d.box(f, 0, -.150, .001, .340, .120, .008, "ck_dark", .005, "ck_edge")
    for s in (-1, 1):
        d.box(f, s * .310, .030, .001, .230, .320, .008, "ck_dark", .010, "ck_edge")
        d.box(f, s * .310, .030, .0055, .200, .290, .003, "ck_lamp", .002)
        d.handle(f, (s * .445, -.16, -.02), (s * .445, .10, -.02), .055, .0095)
        d.cyl(Frame((0, 0, 0), X, (0, 1, 0)), (s * .34, .88, .56), (s * .36, .88, .92), .014, "ck_edge", 10)
        d.cyl(Frame((0, 0, 0), X, (0, 1, 0)), (s * .34, .54, .53), (s * .36, .54, .92), .014, "ck_edge", 10)
    # Seat
    b = Frame((0, -.16, -.76), X, (0, 1, .06))
    d.box(b, 0, 0, 0, .50, .54, .13, "ck_seat", .045)
    d.box(b, 0, .02, .066, .30, .46, .030, "ck_fabric", .014)
    for s in (-1, 1):
        d.box(b, s * .215, .02, .062, .085, .50, .060, "ck_fabric", .028)
        d.box(b, s * .30, .05, .150, .075, .42, .045, "ck_soft", .018)
        d.box(b, s * .30, -.10, .05, .035, .06, .18, "ck_edge", .008)
    b = Frame((0, -.43, -.36), X, (0, -.14, 1))
    d.box(b, 0, 0, -.02, .50, .78, .12, "ck_seat", .045)
    for j in range(4):
        d.box(b, 0, -.27 + .18 * j, .045, .29, .165, .030, "ck_fabric", .014)
    d.box(b, 0, .47, .00, .30, .20, .11, "ck_seat", .040)
    for s in (-1, 1):
        d.box(b, s * .21, .02, .055, .080, .66, .060, "ck_fabric", .026)
        d.tube([b.pt(s * .10, .36, .05), b.pt(s * .13, .10, .075), b.pt(s * .15, -.30, .08)], .012, "ck_yellow", 6)
    d.box(Frame((0, -.18, -.99), X, (0, 1, 0)), 0, 0, 0, .34, .42, .32, "ck_frame", .03, "ck_edge")
    p.finish()

    # ------------------------------------------------------------ glass
    p = Part("Cockpit_Glass", glass_col, 5)

    def pane(a, b, c, e, k=5):
        a, b, c, e = (E + Vector(q) * 1.015 for q in (a, b, c, e))
        v = [a.lerp(b, i / k).lerp(e.lerp(c, i / k), j / k) for j in range(k + 1) for i in range(k + 1)]
        p.add(v, [(i + (k + 1) * j, i + 1 + (k + 1) * j, i + 1 + (k + 1) * (j + 1), i + (k + 1) * (j + 1)) for j in range(k) for i in range(k)], "canopy")
    for lo, hi in ((0, 1), (1, 2)):
        pane(mir(S1[lo], -1), S1[lo], S1[hi], mir(S1[hi], -1))
        for s in (-1, 1):
            pane(mir(S1[lo], s), mir(S2[lo], s), mir(S2[hi], s), mir(S1[hi], s))
            if lo:
                pane(mir(S2[lo], s), mir(S3[lo], s), mir(S3[hi], s), mir(S2[hi], s))
    p.finish(recalc=False)
