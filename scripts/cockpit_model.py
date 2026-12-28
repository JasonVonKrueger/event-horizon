"""Flight deck of the ISV Meridian: Y-shaped window frame, wrap-around console, displays, hand controls, seat and glazing.

Coordinates below are metres relative to the pilot's eye: +X starboard, +Y forward, +Z up.
"""
import math
import numpy as np
from mathutils import Matrix, Vector
from camera import EYE
from renderer_constants import PANELS, SCREEN_ATLAS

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


# Path of the console rim: a U around the pilot, from the middle of the dash to the starboard wall. (x, y, z)
RIM = [(0, 1.28, -.235), (.38, 1.24, -.238), (.72, 1.10, -.248), (.96, .80, -.262), (1.07, .40, -.27), (1.10, -.10, -.27), (1.10, -.70, -.27)]


def _rim():
    half = spline(RIM, 10)
    pts = [Vector((-q.x, q.y, q.z)) for q in reversed(half[1:])] + half
    out, arc = [], [0.0]
    for i, q in enumerate(pts):
        t = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        o = Vector((-t.y, t.x, 0)).normalized()                      # horizontal, toward the pilot
        out.append(o if o.dot(Vector((0, .2, 0)) - Vector((q.x, q.y, 0))) > 0 else -o)
        if i:
            arc.append(arc[-1] + (q - pts[i - 1]).length)
    mid = arc[len(pts) // 2]
    return pts, out, [a - mid for a in arc]


PTS, OUT, ARC = _rim()
SHELF = ((-.045, .02), (-.185, .36))                                  # (up, out) of the shelf's outer and inner edge


def _depth(a):
    """The shelf is shallow behind the screens and deep beside the pilot."""
    t = max(0.0, min(1.0, (abs(a) - .45) / .55))
    return .42 + .58 * t * t * (3 - 2 * t)


def shelf(a, u=.5):
    """Frame on the console shelf, *a* metres along the rim from the middle (starboard positive), u = 0 at the rim, 1 inboard."""
    i = min(range(len(ARC)), key=lambda k: abs(ARC[k] - a))
    q, o, k = PTS[i], OUT[i], _depth(ARC[i])
    e0, e1 = (q + Z * h + o * d * k for h, d in SHELF)
    up = (e0 - e1).normalized()
    t = Vector((-o.y, o.x, 0))
    if t.cross(up).z < 0:
        t = -t
    return Frame(e0.lerp(e1, u), t, up)


# Displays: centre, facing amount, width, height, and their rectangle in the screen atlas.
DISPLAYS = {
    "centre": ((0, 1.02, -.362), .93, .560, .326),
    "left": ((-.462, .965, -.362), .95, .232, .257),
    "right": ((.462, .965, -.362), .95, .250, .244),
    "tablet": ((-.715, .770, -.288), .88, .185, .200),
}


def strut(d, a, b, w=.085, dp=.100, ribs=True):
    """Painted beam with a recessed inner face, raised edges and bolted straps."""
    a, b = Vector(a), Vector(b)
    y = (b - a).normalized()
    c = (a + b) / 2
    inn = -(c - y * c.dot(y)).normalized()                      # toward the eye
    f = Frame(c, y.cross(inn), y)
    L = (b - a).length
    d.box(f, 0, 0, -.020, w * .96, L, dp * .62, "ck_paint", .012, "ck_edge")
    for s in (-1, 1):
        d.box(f, s * w * .43, 0, .006, w * .17, L, dp * .74, "ck_paint", .005, "ck_edge")
    if ribs:
        n = max(1, int(L / .24))
        for i in range(n):
            t = -L / 2 + L * (i + .5) / n
            d.box(f, 0, t, .015, w * .62, .030, .014, "ck_paint", .004, "ck_edge")
            d.box(f, 0, t + L / n * .5, .0135, w * .40, L / n * .46, .006, "ck_dark" if i % 2 else "ck_paint", .003, "ck_edge")
            for s in (-1, 1):
                d.screw(f, s * w * .20, t, .022)
                d.screw(f, s * w * .43, t + .05, .0435, .0045)
    return f


def loom(d, a, b, sag, mats, r=.0065, side=0.0, wob=.012):
    """Loose cables between two points, hanging by *sag* metres."""
    a, b = Vector(a), Vector(b)
    for i, m in enumerate(mats):
        k = i - (len(mats) - 1) / 2
        off = Vector((side + k * .013, 0, 0))
        pts = [a + off] + [a.lerp(b, t) + off * (1 + .5 * math.sin(7 * t + i)) - Z * (sag * (1 + .22 * k) * 4 * t * (1 - t)) + Vector((wob * math.sin(5 * t + 2.1 * i), 0, 0)) for t in (.2, .45, .7, .88)] + [b + off * .6]
        d.tube(pts, r * (1 - .13 * i), m, 8, 6)


def knob(d, f, x, y, r, mark="led_white"):
    d.cyl(f, (x, y, 0), (x, y, .006), r * 1.35, "ck_edge", 18)
    d.cyl(f, (x, y, .004), (x, y, .024), r, "ck_dark", 18, r * .86)
    d.box(f, x, y + r * .45, .0245, r * .16, r * .8, .002, mark)


def dial(d, f, x, y, r, angle):
    """Analogue instrument: pale face, ticks and a needle."""
    d.cyl(f, (x, y, -.004), (x, y, .008), r * 1.16, "ck_edge", 24)
    d.cyl(f, (x, y, 0), (x, y, .009), r, "ck_label", 24)
    for k in range(9):
        t = math.radians(220 - 32.5 * k)
        d.box(Frame(f.pt(x, y), f.rot.col[0] * math.sin(t) - f.rot.col[1] * math.cos(t), f.rot.col[0] * math.cos(t) + f.rot.col[1] * math.sin(t)), 0, r * .80, .0092, r * .07, r * .20, .001, "ck_dark")
    g = Frame(f.pt(x, y), f.rot.col[0] * math.sin(angle) - f.rot.col[1] * math.cos(angle), f.rot.col[0] * math.cos(angle) + f.rot.col[1] * math.sin(angle))
    d.box(g, 0, r * .33, .0110, r * .08, r * .80, .0016, "ck_red")
    d.cyl(f, (x, y, .008), (x, y, .014), r * .13, "ck_dark", 10)


def keypad(d, f, x, y, w, h, nx, ny, lit=()):
    d.box(f, x, y, 0, w, h, .012, "ck_dark", .005, "ck_edge")
    for i in range(nx):
        for j in range(ny):
            k = j * nx + i
            d.key(f, x - w / 2 + w * (i + .5) / nx, y - h / 2 + h * (j + .5) / ny, .006, w / nx * .72, h / ny * .66, "ck_keylight" if (i * 7 + j * 3) % 5 else "ck_key", lit[k % len(lit)] if lit and (i * 5 + j * 11) % 7 == 0 else None)


def vents(d, f, x, y, w, h, n):
    d.box(f, x, y, -.006, w, h, .010, "ck_dark", .004)
    for j in range(n):
        d.box(f, x, y - h / 2 + h * (j + .5) / n, .006, w * .94, h / n * .46, .016, "ck_paint", .003, "ck_edge", Matrix.Rotation(math.radians(24), 3, "X"))


def build(Part, col, glass_col):
    X = Vector((1, 0, 0))
    mir = lambda v, s: Vector((v[0] * s, v[1], v[2]))
    # Front frame: three beams meet at a node N on each side. I inner foot, O outer foot, T roof. Then two hoops behind the pilot.
    N, I, O, T = (.76, 1.34, .43), (.47, 1.58, -.36), (1.10, 1.00, -.25), (.80, .86, .93)
    K2, T2, K3, T3 = (1.42, .12, -.27), (.74, .06, .96), (1.30, -.80, -.27), (.66, -.70, .94)
    low = lambda v, k=.97: Vector((v[0] * k, v[1] * k, -1.14))

    # ------------------------------------------------------------ structure
    d = Deck(Part("Cockpit_Frame", col, 40))
    p = d.p
    for s in (-1, 1):
        m = lambda v: mir(v, s)
        strut(d, m(I), m(N), .105, .120)
        strut(d, m(O), m(N), .110, .125)
        strut(d, m(N), m(T), .125, .135)
        strut(d, m(K2), m(T2), .100, .110)
        strut(d, m(K3), m(T3), .090, .100, False)
        for a, b, w in ((I, O, .07), (O, K2, .075), (K2, K3, .075), (T, T2, .09), (T2, T3, .08)):
            strut(d, m(a), m(b), w, w * 1.1, False)
        # Node: a heavy gusset with a cap plate, in the plane of the beams
        c = m(N)
        up = (m(T) - c).normalized()
        n = -(c - up * c.dot(up)).normalized()
        f = Frame(c, up.cross(n), up)
        d.box(f, 0, -.015, .010, .185, .215, .090, "ck_paint", .024, "ck_edge")
        d.box(f, 0, -.010, .058, .115, .135, .014, "ck_dark", .008, "ck_edge")
        d.box(f, 0, .012, .066, .070, .040, .006, "ck_label", .002)
        d.box(f, 0, -.040, .066, .050, .014, .004, "ck_yellow", .001)
        for a in (-1, 1):
            for b in (-1, 1):
                d.screw(f, a * .076, -.015 + b * .090, .055, .0075)
        # Dark equipment boxes in the roof corners, with their wiring
        g = Frame.facing(m((.535, 1.12, .600)), .75, -.10 * s)
        d.box(g, 0, 0, -.06, .315, .165, .150, "ck_dark", .020, "ck_frame")
        d.box(g, 0, 0, .018, .270, .120, .010, "ck_frame", .006)
        for j in range(4):
            d.box(g, -.045 * s, -.036 + .024 * j, .025, .130, .010, .006, "ck_soft", .002)
        knob(d, g, .085 * s, .020, .018)
        d.box(g, .085 * s, -.032, .025, .034, .010, .004, "led_amber" if s < 0 else "led_green")
        for a in (-1, 1):
            d.cyl(g, (a * .12, .06, -.08), (a * .13, .28, -.16), .013, "ck_edge", 10)
        loom(d, m((.45, 1.12, .520)), m((.735, 1.27, .400)), .085, ("ck_yellow", "ck_cable", "ck_label"), .0062)
        loom(d, m((.60, 1.10, .520)), m((.750, 1.25, .455)), .050, ("ck_soft", "ck_yellow"), .0085)
        # One cable follows each lower beam down to the console, clipped at intervals
        for a, off, mat in ((I, .024, "ck_yellow"), (O, -.024, "ck_cable")):
            v = m(N) - m(a)
            pts = [m(a).lerp(m(N), t) * .955 + Vector((s * off, 0, 0)) + Vector((.010 * math.sin(9 * t), 0, 0)) for t in (.10, .3, .5, .7, .90)]
            d.tube(pts, .0065, mat, 8, 6)
        # Hull below the sill
        for a, b in ((I, O), (O, K2), (K2, K3)):
            q = [low(m(a)), low(m(b)), m(b) * 1.01, m(a) * 1.01]
            p.add([E + v for v in q], [(0, 1, 2, 3)], "ck_shell")
        f = Frame(m((1.20, -.36, -.72)), Vector((0, -s, 0)), Z)
        for j in range(3):
            d.box(f, -.25 + .25 * j, 0, .02, .235, .74, .06, "ck_paint", .014, "ck_edge")
            d.box(f, -.25 + .25 * j, .22, .055, .10, .024, .014, "ck_dark", .005, "ck_edge")
    strut(d, mir(I, -1), I, .10, .10, False)
    strut(d, mir(T, -1), T, .115, .12, False)
    p.add([E + v for v in (low(mir(I, -1)), low(Vector(I)), Vector(I), mir(I, -1))], [(0, 1, 2, 3)], "ck_shell")
    roof = [mir(T3, -1), mir(T2, -1), mir(T, -1), Vector(T), Vector(T2), Vector(T3)]
    p.add([E + v + Z * .03 for v in roof], [tuple(range(6))], "ck_shell")
    fl = [low(mir(K3, -1), 1.0), low(mir(K2, -1), 1.0), low(mir(O, -1), 1.0), low(mir(I, -1), 1.0), low(Vector(I), 1.0), low(Vector(O), 1.0), low(Vector(K2), 1.0), low(Vector(K3), 1.0)]
    p.add([E + v - Z * .035 for v in fl], [tuple(range(8))], "ck_floor")
    g = Frame((0, .35, -1.14), X, (0, 1, 0))
    for j in range(21):
        d.box(g, 0, -.76 + .073 * j, 0, 1.36, .016, .020, "ck_paint", .003, "ck_edge")
    for j in range(5):
        d.box(g, -.64 + .32 * j, 0, -.012, .018, 1.56, .018, "ck_frame")
    for s in (-1, 1):
        f = Frame((s * .25, .90, -.95), X, (0, .45, .9))
        d.box(f, 0, 0, 0, .13, .20, .018, "ck_edge", .006)
        for j in range(5):
            d.box(f, 0, -.072 + .036 * j, .012, .112, .010, .008, "ck_soft", .002)
        d.cyl(f, (0, .02, -.01), (0, .12, -.20), .012, "metal", 8)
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

    # ------------------------------------------------------------ console: one wrap-around body
    d = Deck(Part("Cockpit_Console", col, 40))
    p = d.p
    path = [(q, Z, o) for q, o in zip(PTS, OUT)]
    reach = [(q, Z, o * _depth(a)) for q, o, a in zip(PTS, OUT, ARC)]
    d.sweep(path, [(-.09, -.02), (-.055, -.30), (-.025, -.30), (.004, -.055), (.020, -.030), (.024, .0), (.016, .030), (-.006, .046), (-.034, .048), (-.050, .038), (-.09, .030)], "ck_rail")
    (h0, d0), (h1, d1) = SHELF
    d.sweep(reach, [(h0, d0), (h1, d1), (h1 - .012, d1 + .010), (h1 - .040, d1 + .010), (h1 - .055, d1 - .004), (-.90, d1 - .07), (-.90, .0)], "ck_paint")
    d.sweep(reach, [(h1 - .110, d1 + .004), (h1 - .110, d1 - .03), (h1 - .125, d1 - .03), (h1 - .125, d1 + .004)], "ck_edge")
    for a in np.arange(-2.7, 2.71, .30):                          # panel joints across the shelf
        if abs(a) > .6:
            f = shelf(a)
            d.box(f, 0, 0, .0005, .005, .33, .003, "ck_dark")
    for s in (-1, 1):
        # Front corner: keys, vents and dials; beside the pilot: breakers and more vents
        f = shelf(s * 1.10, .50)
        if s > 0:
            d.box(f, 0, .0, .002, .270, .300, .010, "ck_paint", .006, "ck_edge")
            keypad(d, f, -.055, .070, .135, .120, 5, 4, ("led_cyan", "led_amber", "led_green"))
            vents(d, f, -.055, -.075, .135, .125, 5)
            d.box(f, .078, .055, .008, .080, .165, .016, "ck_red", .006)                    # guarded lever over warning stripes
            for j in range(5):
                d.box(f, .078, -.015 + .034 * j, .0168, .060, .013, .002, "ck_yellow" if j % 2 else "ck_dark", 0, None, Matrix.Rotation(math.radians(28), 3, "Z"))
            d.cyl(f, (.052, .055, .012), (.052, .055, .046), .006, "metal", 10)
            d.cyl(f, (.104, .055, .012), (.104, .055, .046), .006, "metal", 10)
            d.cyl(f, (.046, .055, .046), (.110, .055, .046), .0085, "ck_yellow", 12)
            for j in range(3):
                knob(d, f, .055 + .024 * j, -.095, .008)
        f = shelf(s * 1.46, .50)
        d.box(f, 0, 0, .002, .270, .300, .010, "ck_paint", .006, "ck_edge")
        keypad(d, f, 0, .085, .220, .095, 8, 3, ("led_green", "led_white"))
        for j in range(4):
            knob(d, f, -.078 + .052 * j, .008, .014)
        vents(d, f, 0, -.085, .220, .105, 4)
        for a, u in ((1.88, .5), (2.24, .5)):
            f = shelf(s * a, u)
            d.box(f, 0, 0, .002, .280, .290, .010, "ck_paint", .006, "ck_edge")
            keypad(d, f, 0, .050, .230, .150, 7, 4, ("led_cyan", "led_white"))
            vents(d, f, 0, -.090, .230, .080, 3)
        # Rolled red bolster along the inner edge, strapped down
        q = [shelf(s * a, 1.0).pt(0, -.028, -.030) for a in (.98, 1.08, 1.18, 1.28, 1.38)]
        d.tube(q, .040, "ck_pad", 16, 5)
        for a in (1.03, 1.18, 1.33):
            c0 = shelf(s * a, 1.0).pt(0, -.028, -.030)
            t = (shelf(s * (a + .05), 1.0).pt(0, -.028, -.030) - shelf(s * (a - .05), 1.0).pt(0, -.028, -.030)).normalized()
            d.tube([c0 - t * .010, c0 + t * .010], .0425, "ck_soft", 16, 1, False)
        # Cables lying along the rim
        for r, off, mat in ((.0068, .060, "ck_yellow"), (.0055, .074, "ck_cable")):
            q = [PTS[i] + OUT[i] * (off + .010 * math.sin(i * 1.3)) + Z * (-.040 - .4 * (off - .04)) for i in range(len(PTS)) if .50 < s * ARC[i] < 2.2]
            d.tube(q, r, mat, 8, 3)
        for a in (.75, 1.28, 1.66, 2.05):
            d.box(shelf(s * a, .10), 0, .0, .006, .022, .060, .022, "ck_dark", .005, "ck_edge")

    # ------------------------------------------------------------ displays in their housings
    W, H = SCREEN_ATLAS
    F = {}
    for name, (c, k, w, h) in DISPLAYS.items():
        f = F[name] = Frame.facing(c, k)
        big = name == "centre"
        m = .034 if big else .024
        d.box(f, 0, 0, -.046, w + 2 * m, h + 2 * m, .084, "ck_dark", .012, "ck_frame")
        for sx in (-1, 1):
            d.box(f, sx * (w / 2 + m * .52), 0, -.001, m * .62, h + m, .014, "ck_frame", .004, "ck_edge")
        for sy in (-1, 1):
            d.box(f, 0, sy * (h / 2 + m * .52), -.001, w + 1.5 * m, m * .62, .014, "ck_frame", .004, "ck_edge")
            for sx in (-1, 1):
                d.screw(f, sx * (w / 2 + m * .52), sy * (h / 2 + m * .52), .006, .0052)
        d.box(f, 0, 0, -.004, w + .010, h + .010, .006, "ck_bezel")
        u0, v0, sw, sh = PANELS[name]
        q = [E + f.pt(sx * w / 2, sy * h / 2, .0002) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        p.quad_uv(q, [((u0 + a * sw) / W, (v0 + b_ * sh) / H) for a, b_ in ((0, 0), (1, 0), (1, 1), (0, 1))], "screen")
        n = 14 if big else 6                                        # soft keys under the glass
        for j in range(n):
            d.key(f, (-.5 + (j + .5) / n) * w * .92, -h / 2 - m - .009, -.010, w / n * .62, .011, "ck_keylight")
        d.cyl(f, (0, 0, -.08), (0, -.06, -.20), .035, "ck_edge", 14)
    # Hood and sensor bar over the centre screen, knob columns on both sides of it
    f = F["centre"]
    d.box(f, 0, .220, -.058, .700, .034, .150, "ck_dark", .012, "ck_frame")
    d.box(f, 0, .252, -.070, .230, .040, .070, "ck_dark", .010, "ck_frame")
    for j in range(5):
        d.box(f, -.075 + .0375 * j, .252, -.034, .020, .012, .003, ("led_green", "led_white", "led_cyan", "led_white", "led_amber")[j])
    for s in (-1, 1):
        g = Frame((s * .3275, 1.005, -.362), X, f.rot.col[1])
        d.box(g, 0, 0, -.040, .052, .345, .070, "ck_dark", .010, "ck_frame")
        for j in range(5):
            if j % 2 == 0:
                knob(d, g, 0, -.120 + .060 * j, .0150)
            else:
                d.box(g, 0, -.120 + .060 * j, -.003, .026, .012, .008, "led_cyan" if j == 1 else "led_amber", .002)
    # Keyboard to starboard, radio set to port
    k = Frame((.450, .815, -.520), X, (0, .80, .52))
    d.box(k, 0, 0, -.014, .265, .118, .026, "ck_rail", .007, "ck_edge")
    for j in range(5):
        for i in range(13):
            if j == 0 and 3 < i < 9:
                continue
            d.box(k, -.117 + .0195 * i, -.042 + .021 * j, .003, .0155, .0165, .010, "ck_dark", .002)
    d.box(k, 0, -.042, .003, .094, .0165, .010, "ck_dark", .002)
    d.cyl(k, (0, .02, -.02), (0, .10, -.12), .018, "ck_edge", 10)
    k = Frame((-.450, .815, -.520), X, (0, .80, .52))
    d.box(k, 0, 0, -.020, .265, .110, .040, "ck_paint", .008, "ck_edge")
    for x in (-.100, -.055):
        knob(d, k, x, .012, .015)
    d.box(k, .045, .020, .002, .130, .030, .004, "ck_bezel", .002)
    d.box(k, .045, .020, .0045, .110, .010, .001, "led_amber")
    for j in range(6):
        d.key(k, -.010 + .022 * j, -.026, .000, .016, .014, "ck_keylight")
    d.cyl(k, (0, .02, -.03), (0, .10, -.12), .018, "ck_edge", 10)
    # Cables hanging under the dash
    for s in (-1, 1):
        loom(d, (s * .20, 1.00, -.575), (s * .52, .98, -.520), .060, ("ck_yellow", "ck_cable", "ck_soft"), .0068)

    # Centre pedestal: two dials above the twin throttle
    f = Frame((0, .770, -.655), X, (0, .82, .57))
    d.box(f, 0, 0, -.050, .215, .400, .090, "ck_rail", .016, "ck_edge")
    d.box(f, 0, 0, -.003, .185, .370, .008, "ck_paint", .005, "ck_edge")
    for s in (-1, 1):
        dial(d, f, s * .044, .135, .034, math.radians(150 if s < 0 else 60))
        d.box(f, s * .044, .000, .003, .012, .150, .004, "ck_soft")
        d.cyl(f, (s * .044, .020, 0), (s * .044, .034, .078), .0075, "metal", 10)
        d.box(f, s * .044, .036, .086, .056, .044, .032, "ck_dark", .012, "ck_edge")
        d.box(f, s * .044, .022, .104, .034, .010, .004, "led_amber" if s < 0 else "led_cyan", .001)
        for j in range(3):
            d.box(f, s * .044 - .022 + .022 * j, -.115, .003, .012, .016, .010, "ck_red" if j == 1 else "ck_keylight", .003)
    for j in range(8):
        d.box(f, 0, -.065 + .0185 * j, .0015, .016 if j % 4 else .028, .0022, .001, "ck_label")
    d.box(Frame((0, .80, -.93), X, Z), 0, 0, 0, .17, .46, .24, "ck_paint", .02, "ck_edge")
    p.finish()

    # ------------------------------------------------------------ hand controls, overhead, seat
    d = Deck(Part("Cockpit_Controls", col, 40))
    p = d.p
    for s in (-1, 1):                                             # rests on the console beside the pilot's hands
        f = Frame((s * .800, .420, -.385), Vector((1, 0, .22 * s)), (0, 1, 0))
        d.box(f, 0, 0, -.030, .190, .420, .060, "ck_paint", .016, "ck_edge")
        d.box(f, 0, -.080, .010, .130, .230, .034, "ck_pad", .015)
        for j in range(3):
            d.key(f, -.054 + .054 * j, .175, .000, .040, .026, "ck_key", ("led_cyan", "led_white", "led_amber")[j])
        if s > 0:                                                 # side-stick
            m = f.m(0, .100, .002)
            up = Matrix.Rotation(math.radians(90), 4, "X")
            p.lathe([(0, .050), (.010, .050), (.014, .042), (.020, .046), (.026, .036), (.032, .040), (.040, .026), (.052, .017), (.070, .014)],
                    "ck_soft", Matrix.Translation(E) @ m @ up, 20)
            lean = Matrix.Rotation(math.radians(-9), 4, "X") @ Matrix.Rotation(math.radians(6), 4, "Y") @ Matrix.Diagonal((.86, 1.12, 1, 1))
            p.lathe([(.055, .013), (.062, .022), (.070, .024), (.092, .0215), (.115, .0225), (.140, .0205), (.158, .0235), (.176, .0255), (.190, .0215), (.197, .001)],
                    "ck_dark", Matrix.Translation(E) @ m @ lean @ up, 20)
            t = Frame(f.pt(0, .045, 0), f.rot.col[0], f.rot.col[1])
            d.box(t, .018, .076, .186, .012, .012, .012, "ck_red", .003)
            d.box(t, .006, .066, .199, .016, .016, .008, "ck_edge", .003)
            d.box(t, .012, .112, .150, .012, .012, .030, "ck_edge", .003)
        else:
            keypad(d, f, 0, .095, .150, .090, 5, 3, ("led_green", "led_amber"))
    # Overhead console: breakers between two light panels
    f = Frame((0, .460, .800), X, (0, -1, -.16))
    d.box(f, 0, 0, -.050, 1.05, .56, .080, "ck_paint", .026, "ck_edge")
    d.box(f, 0, 0, -.006, .98, .50, .014, "ck_frame", .008, "ck_edge")
    keypad(d, f, 0, .085, .380, .190, 10, 4, ("led_green", "led_white", "led_amber"))
    for j in range(6):
        knob(d, f, -.150 + .060 * j, -.080, .016)
    vents(d, f, 0, -.180, .380, .070, 3)
    for s in (-1, 1):
        d.box(f, s * .345, .030, .001, .230, .330, .008, "ck_dark", .010, "ck_edge")
        d.box(f, s * .345, .030, .0055, .200, .300, .003, "ck_lamp", .002)
        d.handle(f, (s * .490, -.16, -.02), (s * .490, .10, -.02), .055, .0095)
    loom(d, (-.40, .74, .80), (.40, .74, .80), .045, ("ck_yellow", "ck_soft", "ck_cable"), .008)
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
    def tri(a, b, c):
        pane(a, b, c, Vector(a).lerp(Vector(c), .5))

    pane(mir(I, -1), I, N, mir(N, -1))
    pane(mir(N, -1), N, T, mir(T, -1))
    for s in (-1, 1):
        m = lambda v: mir(v, s)
        tri(m(I), m(O), m(N))
        tri(m(O), m(T), m(N))
        pane(m(O), m(K2), m(T2), m(T))
        pane(m(K2), m(K3), m(T3), m(T2))
    p.finish(recalc=False)
