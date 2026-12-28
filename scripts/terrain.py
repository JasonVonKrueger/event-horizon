"""Solid ground: a height field for rocky and Earth-like worlds, detailed enough to land and drive on.

The heights come from the same noise and crater functions as ``planet.glsl``, evaluated in double
precision, so the craters and mountains seen from orbit are the ones found on the ground. Below the
scale the planet shader draws, the series simply continues down to half a metre.

The ground is a stack of square grids round the craft. Each level has cells twice as large as the one
inside it, and only adds the features of its own scale to a smooth enlargement of the next coarser
level. Levels are computed on a worker thread. Contains no Blender code.

Local coordinates: metres (x, y) on the surface around an anchor point (azimuthal equidistant map).
"""
import math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import orbital_physics as op

CELLS = 128                 # per level and side
PAD = CELLS // 2 + 1        # lattice steps from the centre to the padded edge
SIZE = 2 * PAD + 1
SNAP = 16                   # a level moves in steps of this many cells
FINEST = .5                 # m
ANCHOR = .10                # rad between possible anchor points
F = np.float32
ROT = np.array([[0, -.80, -.60], [.80, .36, -.48], [.60, -.48, .64]])


# -- the shader's noise, in numpy ---------------------------------------------------------------
def _hash(x, y, z):
    """pcg3 of integer cells: three uint32 arrays."""
    m, a = np.uint32(1664525), np.uint32(1013904223)
    x, y, z = x * m + a, y * m + a, z * m + a
    x = x + y * z
    y = y + z * x
    z = z + x * y
    s = np.uint32(16)
    x, y, z = x ^ (x >> s), y ^ (y >> s), z ^ (z >> s)
    x = x + y * z
    y = y + z * x
    z = z + x * y
    return x, y, z


def hash33(x, y, z):
    k = F(1 / 4294967295.0)
    return [h.astype(F) * k for h in _hash(x, y, z)]


def _cells(v):
    fl = np.floor(v)
    return (v - fl).astype(F), (fl.astype(np.int64) + 32768).astype(np.uint32)


def noise3(p):
    """Gradient noise at points p (3, n)."""
    (fx, ix), (fy, iy), (fz, iz) = (_cells(v) for v in p)
    one = np.uint32(1)
    u, v, w = (f * f * f * (f * (f * 6 - 15) + 10) for f in (fx, fy, fz))
    out = 0
    for c in range(8):
        a, b, d = c & 1, c >> 1 & 1, c >> 2 & 1
        hx, hy, hz = hash33(ix + one if a else ix, iy + one if b else iy, iz + one if d else iz)
        g = (hx * 2 - 1) * (fx - a) + (hy * 2 - 1) * (fy - b) + (hz * 2 - 1) * (fz - d)
        out = out + g * (u if a else 1 - u) * (v if b else 1 - v) * (w if d else 1 - w)
    return out


def octave(freq, i, shift):
    """Affine map (matrix, offset) that the shader's fbm loops apply before octave i."""
    m, o = np.eye(3) * freq, np.zeros(3)
    for _ in range(i):
        m, o = 2.03 * ROT @ m, 2.03 * ROT @ o + shift
    return m, o


def craters(p, freq, density, seed):
    """Height of one crater layer, in units of the planet radius (craterLayer in common.glsl)."""
    q = p * freq + seed
    b = np.floor(q - .5)
    base = [(v.astype(np.int64) + 32768).astype(np.uint32) for v in b]
    r0 = (q - b).astype(F)
    out = np.zeros(p.shape[1], F)
    for c in range(8):
        o = (c & 1, c >> 1 & 1, c >> 2 & 1)
        cell = [base[k] + np.uint32(o[k]) for k in range(3)]
        far = [v + np.uint32(911) for v in cell]
        h2 = hash33(*far)
        on = np.nonzero(h2[0] <= density)[0]
        if not len(on):
            continue
        h = hash33(*(v[on] for v in cell))
        v = [r0[k][on] - (o[k] + F(.5) + (h[k] - F(.5)) * F(.55)) for k in range(3)]
        r = F(.16) + F(.26) * h2[1][on] ** 2
        x = np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) / r
        k = np.nonzero(x < 1.9)[0]
        x, r = x[k], r[k]
        x2 = x * x
        bowl = -.55 + .595 * x2 * x2 + .255 * x2 + np.where(r > .33, .28 * np.exp(-x2 * 40), 0)
        y = np.where(x < 1, bowl, .30 * np.exp(-(x - 1) * 3.6))
        out[on[k]] += (1 - .75 * h2[2][on[k]]) * r * (1 - smooth(1.5, 1.9, x)) * y
    return out / F(freq)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _bilinear(a, fx, fy):
    i, j = np.floor(fx).astype(int), np.floor(fy).astype(int)
    u, v = fx - i, fy - j
    return (a[j, i] * (1 - u) + a[j, i + 1] * u) * (1 - v) + (a[j + 1, i] * (1 - u) + a[j + 1, i + 1] * u) * v


def _enlarge(a, start):
    """Cubic enlargement (x2) of the part of a parent grid that a child needs. *start*: first row, column."""
    j, i = start
    a = a[j:j + PAD + 4, i:i + PAD + 4]
    for _ in (0, 1):
        mid = (9 * (a[1:-2] + a[2:-1]) - a[:-3] - a[3:]) / 16
        out = np.empty((2 * len(mid), a.shape[1]), a.dtype)
        out[::2], out[1::2] = a[1:-2], mid
        a = out[1:1 + SIZE].T
    return a


# -- the ground of one kind of world ------------------------------------------------------------------
class Rocky:
    """Heights in planet radii, matching the normals of surface() for ROCKY worlds."""

    def __init__(self, body):
        s = body.shader.get
        self.R = body.radius * 1000
        self.seed = (body.seed % 61 + .37) * 1.73
        self.sd = body.seed % 61 + .37
        self.k = .30 * .62 * s("relief", 1)
        self.crater, self.maria, self.canyon, self.volc = s("craters", 0), s("maria", 0), s("canyons", 0), s("volcanoes", 0)
        self.k *= 1 - .45 * s("ice", 0)
        if s("sulphur", 0):
            self.k *= .22
        self.det = [(octave(5.0, i, 7.13), .55 ** min(i, 13) * .26 ** max(0, i - 13), self.R / (5.0 * 2.03 ** i)) for i in range(26)]
        self.big = [(octave(1.25, i, 7.13), .52 ** i, self.R / (1.25 * 2.03 ** i)) for i in range(5)]
        self.gul = [(octave(11.0, i, 3.71), .5 * .56 ** i, self.R / (11.0 * 2.03 ** i)) for i in range(10)]
        self.layers = [(2.1 * 1.93 ** i, i, .55 * self.R / (2.1 * 1.93 ** i)) for i in range(24)] if self.crater else []

    def start(self, p):
        sp = p + self.seed
        w = [noise3(sp * 1.7 + o) for o in (0, 19.0, 47.0)]
        z = np.zeros(p.shape[1], F)
        return dict(w0=w[0], w1=w[1], w2=w[2], det=z, big=z.copy(), pits=z.copy(), gul=z.copy(), prev=z + 1)

    def refine(self, c, p, lo, hi):
        """Add the features whose size lies in [lo, hi) metres."""
        sp = p + self.seed
        w = np.array([c["w0"], c["w1"], c["w2"]], float)
        for (m, o), a, s in self.big:
            if lo <= s < hi:
                c["big"] = c["big"] + a * noise3(m @ (sp + .35 * w) + o[:, None])
        for (m, o), a, s in self.det:
            if lo <= s < hi:
                c["det"] = c["det"] + a * noise3(m @ (sp + .05 * w) + o[:, None])
        if self.canyon:
            for (m, o), a, s in self.gul:
                if lo <= s < hi:
                    v = (1 - np.abs(noise3(m @ sp + o[:, None])) * 1.7) ** 2
                    c["gul"] = c["gul"] + a * c["prev"] * v
                    c["prev"] = 1 + .7 * (np.clip(v, 0, 1) - 1)
        mare = self._mare(c, p) if self.layers else 0
        for f, i, s in self.layers:
            if lo <= s < hi:
                sup = (1 - mare * (.95 if i < 2 else .72)) * smooth(-.6, .35, noise3(sp * f * .31 + 5.0) + self.crater - .55)
                fine = i > 10               # smaller than anything the planet shader draws: fewer and softer
                y = craters(sp, f, .80 * self.crater * (.55 if fine else 1), i * 17.3)
                c["pits"] = c["pits"] + y * sup * 1.45 * (.7 if i < 2 else .42 if fine else 1.0)

    def _mare(self, c, p):
        if not self.maria:
            return np.zeros(p.shape[1], F)
        return smooth(.10, .24, c["big"] * 1.25 + .10 * c["det"] + (self.maria - .62) * .9 + .22 * p[1])

    def height(self, c, p):
        det = .036 * c["det"]
        h = det * (1 - .72 * self._mare(c, p)) + c["pits"]
        if self.volc:
            cone, w = self._shields(p)
            h = h + (.013 * c["det"] - h) * w * self.volc + cone * self.volc
        if self.canyon:
            deep, floor = self._rift(c, p)
            h = h + (det * .9 - h) * np.clip(floor * self.canyon * 1.6, 0, 1) + deep * self.canyon
        return h * self.k

    def wet(self, c, p):
        return np.zeros(p.shape[1], bool)

    def _rift(self, c, p):
        rc, rt = op.unit([1.0, 0, -.10]), op.unit([.012, 1.0, .12])
        rn = np.cross(rc, rt)
        ax, ay = np.arctan2(rt @ p, rc @ p), rn @ p
        deep, floor = np.zeros(p.shape[1]), np.zeros(p.shape[1])
        k = np.nonzero((np.abs(ax) < .8) & (np.abs(ay) < .2))[0]
        if not len(k):
            return deep, floor
        ax, ay, gul = ax[k], ay[k], c["gul"][k] - .4
        one = np.ones(len(k))
        for j in range(3):
            off, mid, ln = (0, 0, .70) if j == 0 else (.052, -.22, .32) if j == 1 else (-.046, .27, .32)
            wd = (.034 if j == 0 else .015) * np.sqrt(np.maximum(0, 1 - ((ax - mid) / ln) ** 2)) * (1 + .8 * noise3(np.array([ax * 7, one * j * 5, one * self.sd])))
            wd = np.maximum(wd, 1e-6)
            y = ay - off - .030 * noise3(np.array([ax * 3.2, one * j * 9, one * (self.sd + 3)]))
            t = np.clip((np.abs(y) / wd + gul * (.95 if j == 0 else .80) - .40) / .60, 0, 1)
            live = smooth(.0015, .004, wd)
            deep[k] = np.minimum(deep[k], 1.56 * wd * (2 * t * t - 4 / 3 * t ** 3 - 2 / 3) * live)
            floor[k] = np.maximum(floor[k], (1 - smooth(0, 1, t)) * live)
        return deep, floor

    _profile = None

    def _shields(self, p):
        if Rocky._profile is None:              # height of a shield volcano from the shader's slope function
            x = np.linspace(0, 1.3, 400)
            cal = smooth(.045, .12, x) * (1 - smooth(.125, .17, x))
            g = -(.55 + .45 * (1 - x)) * smooth(.17, .24, x) * (1 - smooth(.90, 1.12, x)) - .375 * np.exp(-((x - .97) * 11) ** 2) + 2.6 * cal
            y = np.cumsum(g) * (x[1] - x[0])
            Rocky._profile = x, y - y[-1]
        cone, mask = np.zeros(p.shape[1]), np.zeros(p.shape[1])
        for i in range(4):
            lo = -1.25 if i == 0 else -.92 + .05 * (i - 2) ** 2
            la, r = (.36, .105) if i == 0 else (-.17 + .19 * (i - 1), .050 + .007 * i)
            v = p - np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])[:, None]
            x = np.sqrt((v * v).sum(0)) / r
            cone += np.interp(x, *Rocky._profile) * r
            mask = np.maximum(mask, smooth(1.04, .95, x))
        return cone, mask


class Terra:
    """Continents, mountains and seas of surface() for TERRA worlds. The planet shader exaggerates the
    slopes of high ground so that it reads from orbit; here mountains keep believable heights."""

    def __init__(self, body):
        s = body.shader.get
        self.R = body.radius * 1000
        self.seed, self.sea = (body.seed % 61 + .37) * 3.17, s("sea", 0)
        self.cont = [(octave(1.15, i, 7.13), .55 ** i, self.R / (1.15 * 2.03 ** i)) for i in range(6)]
        self.det = [(octave(9.0, i, 7.13), .52 ** min(i, 12) * .40 ** max(0, i - 12), self.R / (9.0 * 2.03 ** i)) for i in range(26)]
        self.mt = [(octave(6.5, i, 3.71), .5 * .54 ** min(i, 11) * .44 ** max(0, i - 11), self.R / (6.5 * 2.03 ** i)) for i in range(20)]

    def start(self, p):
        sp = p + self.seed
        w = [noise3(sp * 1.4 + o) for o in (0, 19.0, 47.0)]
        z = np.zeros(p.shape[1], F)
        return dict(w0=w[0], w1=w[1], w2=w[2], cont=z, det=z.copy(), mt=z.copy(), prev=z + 1, gate=noise3(sp * 2.3 + 71.0))

    def refine(self, c, p, lo, hi):
        sp = p + self.seed
        w = np.array([c["w0"], c["w1"], c["w2"]], float)
        for (m, o), a, s in self.cont:
            if lo <= s < hi:
                c["cont"] = c["cont"] + .9 * a * noise3(m @ (sp + .42 * w) + o[:, None])
        for (m, o), a, s in self.det:
            if lo <= s < hi:
                c["det"] = c["det"] + a * noise3(m @ (sp + .06 * w[[1, 2, 0]]) + o[:, None])
        for (m, o), a, s in self.mt:
            if lo <= s < hi:
                v = (1 - np.abs(noise3(m @ (sp + .03 * c["det"]) + o[:, None])) * 1.7) ** 2
                c["mt"] = c["mt"] + a * c["prev"] * v
                c["prev"] = 1 + .7 * (np.clip(v, 0, 1) - 1)

    def _level(self, c):
        """The shader's own height (land where positive) and its mountain mask."""
        mask = smooth(.02, .36, c["cont"] - self.sea + .10 * c["w1"]) * smooth(-.25, .25, c["gate"] + .05)
        h = c["cont"] - self.sea + c["det"] * .075
        return h + mask * (c["mt"] - .25) * .42 * (h >= 0), mask

    def height(self, c, p):
        h, mask = self._level(c)
        land = np.maximum(h, 0)
        up = smooth(0, .12, land)
        return land * 4.5e-4 + up * (.0034 * mask * c["mt"] + 2.4e-4 * c["det"])

    def wet(self, c, p):
        return self._level(c)[0] < 0


class Level:
    __slots__ = ("k", "cell", "ix", "iy", "ch", "h", "wet", "nrm", "pos", "shade", "origin", "version")

    def inside(self, x, y, margin=1.0):
        q = (CELLS / 2 - margin) * self.cell
        return abs(x - self.ix * self.cell) < q and abs(y - self.iy * self.cell) < q


class Terrain:
    """The ground of one body around a moving point."""

    def __init__(self, body, threaded=True):
        self.body = body
        self.R = body.radius * 1000
        self.kind = {"rocky": Rocky, "terra": Terra}[body.shader["type"]](body)
        self.top = max(3, math.ceil(math.log2(.35 * self.R / (CELLS / 2) / FINEST)))
        self.levels = {}
        self.anchor = None
        self.sun = np.array([0, 0, 1.0])        # body-fixed direction to the main light
        self.pool = ThreadPoolExecutor(1) if threaded else None
        self.job = None
        self.version = 0
        self.low = 0                            # finest level in use

    @staticmethod
    def landable(body):
        return body.kind in ("planet", "moon") and body.shader.get("type") in ("rocky", "terra")

    # -- coordinates ---------------------------------------------------------------------
    def _set_anchor(self, d):
        lat, lon = math.asin(max(-1, min(1, d[2]))), math.atan2(d[1], d[0])
        lat = round(lat / ANCHOR) * ANCHOR
        step = ANCHOR / max(math.cos(lat), .12)
        lon = round(lon / step) * step
        a = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
        e = np.array([-math.sin(lon), math.cos(lon), 0.0])
        if self.job:
            self.job[0].result() if self.pool else None
        self.anchor, self.east, self.north = a, e, op.cross(a, e)
        self.levels, self.job = {}, None

    def to_xy(self, d):
        """Local metres of a body-fixed direction."""
        u, v, w = float(d @ self.east), float(d @ self.north), float(d @ self.anchor)
        s = math.hypot(u, v)
        k = self.R * (math.atan2(s, w) / s if s > 1e-12 else 1.0)
        return u * k, v * k

    def direction(self, x, y):
        """Unit body-fixed directions of local metres; scalars or arrays, components first."""
        r = np.hypot(x, y) / self.R
        k = np.sinc(r / math.pi) / self.R
        return [np.cos(r) * self.anchor[i] + k * (x * self.east[i] + y * self.north[i]) for i in range(3)]

    def frame(self, x, y):
        """Local axes (columns: along +x, +y, up) in body-fixed space."""
        u = np.array(self.direction(x, y))
        e = np.array(self.direction(x + 1.0, y)) - u
        e = op.unit(e - u * float(e @ u))
        return np.column_stack([e, op.cross(u, e), u])

    # -- queries -----------------------------------------------------------------------------
    def _find(self, x, y):
        for k in sorted(self.levels):
            if self.levels[k].inside(x, y):
                return self.levels[k]
        return None

    def height(self, x, y):
        """Height of the ground above the mean radius, m. Uses the same grid that is drawn."""
        L = self._find(x, y)
        if L is None:
            return 0.0
        fx, fy = x / L.cell - L.ix + PAD, y / L.cell - L.iy + PAD
        i, j = int(fx), int(fy)
        u, v = fx - i, fy - j
        h = L.h
        a, b, c, d = h.item(j, i), h.item(j, i + 1), h.item(j + 1, i), h.item(j + 1, i + 1)
        return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v

    def slope(self, x, y, d=1.0):
        return (self.height(x + d, y) - self.height(x - d, y)) / (2 * d), (self.height(x, y + d) - self.height(x, y - d)) / (2 * d)

    def is_water(self, x, y):
        L = self._find(x, y)
        return bool(L is not None and L.wet[int(round(y / L.cell)) - L.iy + PAD, int(round(x / L.cell)) - L.ix + PAD])

    def survey(self, dirs, smallest):
        """Heights (m) and water mask at body-fixed directions (3, n), from features larger than *smallest* m."""
        c = self.kind.start(dirs)
        self.kind.refine(c, dirs, smallest, math.inf)
        return self.kind.height(c, dirs) * self.R, self.kind.wet(c, dirs)

    def flat_spot(self, x, y, radius=8.0, reach=140.0):
        """Smoothest sunlit dry spot near (x, y) with room for a lander, or None if the fine ground is not ready."""
        L = next((self.levels[k] for k in sorted(self.levels) if self.levels[k].cell >= 1 and self.levels[k].inside(x, y, 24)), None)
        if L is None or L.cell > 4:
            return None
        n = max(1, int(round(radius / L.cell)))
        h, best = L.h, None
        reach = min(reach, (CELLS / 2 - 3 * n) * L.cell)
        for dy in np.arange(-reach, reach + .1, n * L.cell):
            for dx in np.arange(-reach, reach + .1, n * L.cell):
                i, j = int(round((x + dx) / L.cell)) - L.ix + PAD, int(round((y + dy) / L.cell)) - L.iy + PAD
                if not (n < i < SIZE - n - 1 and n < j < SIZE - n - 1):
                    continue
                q = h[j - n:j + n + 1, i - n:i + n + 1]
                if L.wet[j - n:j + n + 1, i - n:i + n + 1].any():
                    continue
                cost = float(q.max() - q.min()) + .006 * math.hypot(dx, dy) + 1.5 * (1 - float(L.shade[j, i]))
                if best is None or cost < best[0]:
                    best = cost, x + dx, y + dy
        return best and best[1:]

    # -- building ------------------------------------------------------------------------------
    def _grid(self, ix, iy, cell):
        x, y = np.meshgrid((ix + np.arange(-PAD, PAD + 1)) * cell, (iy + np.arange(-PAD, PAD + 1)) * cell)
        return x, y, np.array(self.direction(x.ravel(), y.ravel()))

    def _build(self, k, ix, iy, levels, sun):
        L = Level()
        L.k, L.cell, L.ix, L.iy = k, FINEST * 2 ** k, ix, iy
        x, y, p = self._grid(ix, iy, L.cell)
        lo, up = 4 * L.cell, levels.get(k + 1)
        if k == self.top:
            c = self.kind.start(p)
            self.kind.refine(c, p, lo, math.inf)
        else:
            at = [(q - PAD - 1) // 2 - 1 - (o - PAD) for q, o in ((iy, up.iy), (ix, up.ix))]
            c = {n: _enlarge(a, at).ravel() for n, a in up.ch.items()}
            self.kind.refine(c, p, lo, 2 * lo)
        h = self.kind.height(c, p).reshape(SIZE, SIZE) * self.R
        L.wet = self.kind.wet(c, p).reshape(SIZE, SIZE)
        L.ch = {n: a.reshape(SIZE, SIZE) for n, a in c.items()}
        if up is not None:                      # the outer cells settle onto the coarser grid, so there is no step
            e = np.maximum(np.abs(np.arange(SIZE) - PAD)[None], np.abs(np.arange(SIZE) - PAD)[:, None])
            w = smooth(PAD * .80, PAD - 2, e)
            h = h + (_bilinear(up.h, x / up.cell - up.ix + PAD, y / up.cell - up.iy + PAD) - h) * w
        L.h = h.astype(np.float64)
        d = p.reshape(3, SIZE, SIZE)
        o = np.array(self.direction(ix * L.cell, iy * L.cell))
        P = np.moveaxis(d * (self.R + L.h) - (o * self.R)[:, None, None], 0, -1)
        n = np.cross(P[1:-1, 2:] - P[1:-1, :-2], P[2:, 1:-1] - P[:-2, 1:-1])
        L.nrm = (n / np.linalg.norm(n, axis=-1, keepdims=True)).astype(F)
        L.pos, L.origin = P[1:-1, 1:-1].astype(F), o
        self._shade(L, levels, sun)
        return L

    def _shade(self, L, levels, sun):
        """Shadows cast by the ground: follow the ray to the sun across this level and the coarser ones."""
        f = self.frame(L.ix * L.cell, L.iy * L.cell)
        s = f.T @ sun
        flat = math.hypot(s[0], s[1])
        x, y = np.meshgrid((L.ix + np.arange(-PAD, PAD + 1)) * L.cell, (L.iy + np.arange(-PAD, PAD + 1)) * L.cell)
        # Elevation changes across a level, because the ground is curved.
        tan = (s[2] - ((x - L.ix * L.cell) * s[0] + (y - L.iy * L.cell) * s[1]) / self.R) / max(flat, 1e-3)
        ex, ey = s[0] / max(flat, 1e-3), s[1] / max(flat, 1e-3)
        clear, q = np.full(x.shape, 9.0), 1.5 * L.cell
        known = {**levels, L.k: L}
        while q < 6e4 and flat > 1e-3:
            for k in range(L.k, self.top + 1):
                g = known.get(k)
                if g is None:
                    continue
                room = (CELLS / 2 - 1) * g.cell
                if abs(L.ix * L.cell + ex * q - g.ix * g.cell) + PAD * L.cell < room and abs(L.iy * L.cell + ey * q - g.iy * g.cell) + PAD * L.cell < room or k == self.top:
                    fx = np.clip((x + ex * q) / g.cell - g.ix + PAD, 0, SIZE - 1.001)
                    fy = np.clip((y + ey * q) / g.cell - g.iy + PAD, 0, SIZE - 1.001)
                    clear = np.minimum(clear, tan + (L.h - _bilinear(g.h, fx, fy)) / q + q / (2 * self.R))
                    break
            q *= 1.45
        L.shade = smooth(-.012, .014, clear).astype(F)

    def _wanted(self, x, y, agl):
        """(level, ix, iy) of the first level that is missing or off centre, coarsest first."""
        self.low = max(0, min(self.top, int(math.log2(max(agl / 150, FINEST) / FINEST))))
        for k in range(self.top, self.low - 1, -1):
            c = FINEST * 2 ** k
            ix, iy = (int(round(v / c / SNAP)) * SNAP for v in (x, y))
            L = self.levels.get(k)
            if L is None or max(abs(x / c - L.ix), abs(y / c - L.iy)) > SNAP * .75:
                return k, ix, iy
        return None

    def update(self, d, agl, sun=None, wait=False):
        """Keep the levels centred under the body-fixed direction *d*. *agl*: height above ground, m."""
        if sun is not None:
            self.sun = np.asarray(sun, float)
        if self.sun_used is None:
            self.sun_used = self.sun.copy()
        if self.anchor is None or math.acos(max(-1, min(1, float(d @ self.anchor)))) > ANCHOR * 1.6 and agl > 3000:
            self._set_anchor(d)
        x, y = self.to_xy(d)
        while True:
            if self.job:
                fut, k = self.job
                if self.pool and not wait and not fut.done():
                    return
                self._accept(k, fut.result() if self.pool else fut)
            w = self._wanted(x, y, agl)
            if w is None:
                w = self._stale()
                if w is None:
                    break
                f, args, k = self._reshade, (w, dict(self.levels), self.sun.copy()), w.k
            else:
                f, args, k = self._build, (*w, dict(self.levels), self.sun.copy()), w[0]
            self.job = (self.pool.submit(f, *args) if self.pool else f(*args), k)
            if self.pool and not wait:
                return
        for k in [k for k in self.levels if k < self.low - 1]:
            del self.levels[k]

    def _accept(self, k, L):
        self.job = None
        self.version += 1
        L.version = (self.version, self.sun_used)
        self.levels[k] = L

    sun_used = None

    def _stale(self):
        """A level whose shadows were made for another position of the sun."""
        if float(self.sun_used @ self.sun) < math.cos(math.radians(.6)):
            self.sun_used = self.sun.copy()
        return next((self.levels[k] for k in sorted(self.levels) if self.levels[k].version[1] is not self.sun_used), None)

    def _reshade(self, L, levels, sun):
        N = Level()
        for a in Level.__slots__[:-1]:
            setattr(N, a, getattr(L, a))
        self._shade(N, levels, sun)
        return N

    def heights(self, x, y):
        """height() for arrays, from the finest level that holds every point it is asked for."""
        out, left = np.zeros(len(x)), np.ones(len(x), bool)
        for k in sorted(self.levels):
            L = self.levels[k]
            q = (CELLS / 2 - 1) * L.cell
            on = np.nonzero(left & (np.abs(x - L.ix * L.cell) < q) & (np.abs(y - L.iy * L.cell) < q))[0]
            if len(on):
                out[on] = _bilinear(L.h, x[on] / L.cell - L.ix + PAD, y[on] / L.cell - L.iy + PAD)
                left[on] = False
            if not left.any():
                break
        return out

    @property
    def ready(self):
        return self.anchor is not None and all(k in self.levels for k in range(self.low, self.top + 1))

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)


class Boulders:
    """Loose rocks on the ground. Every patch of ground always holds the same ones."""

    # (patch size m, patches each way, rocks per patch, smallest and largest radius m)
    BANDS = [(9.0, 7, 9, .05, .22), (45.0, 9, 5, .22, 1.3)]

    def __init__(self, terrain):
        self.t = terrain
        s = terrain.body.shader.get
        self.amount = .30 if s("type") == "terra" else max(.25, 1.0 - .55 * s("ice", 0) - .3 * s("dunes", 0))
        self.key, self.data = None, np.zeros((0, 8))
        self.keep = None                # (x, y, radius) kept clear for the lander

    def update(self, x, y):
        """rows: x, y, z, radius, variant, three random numbers."""
        fine = min(self.t.levels, default=99)
        key = [(int(x // s), int(y // s)) for s, *_ in self.BANDS] + [self.t.anchor.tobytes(), self.keep]
        if key != self.key:
            self.key, parts = key, []
            for b, ((s, n, per, r0, r1), (cx, cy)) in enumerate(zip(self.BANDS, key)):
                i, j, m = (a.ravel() for a in np.meshgrid(np.arange(cx - n, cx + n + 1), np.arange(cy - n, cy + n + 1), np.arange(per)))
                q = [(a + 32768).astype(np.uint32) for a in (i, j, m + 64 * b + 977 * (self.t.body.seed % 61))]
                h, g = hash33(*q), hash33(q[0], q[1], q[2] + np.uint32(5000))
                clump = noise3(np.array([i * s / 60 + .5, j * s / 60 + .5, np.full(len(i), 3.5)]))
                on = h[2] < self.amount * np.clip(.42 + 1.1 * clump, .06, 1)
                r = r0 * (r1 / r0) ** (g[0] ** 2.6)
                parts.append(np.column_stack([(i + h[0]) * s, (j + h[1]) * s, 0 * r, r, g[1] * 1e3 % 12 // 1, g[1], g[2], h[2]])[on].astype(float))
            d = np.concatenate(parts)
            if self.keep:
                d = d[np.hypot(d[:, 0] - self.keep[0], d[:, 1] - self.keep[1]) > self.keep[2] + d[:, 3]]
            self.data, self.at = d, None
        stamp = (fine, self.t.version if fine < 3 else -1)
        if len(self.data) and self.at != stamp:
            self.at = stamp
            self.data[:, 2] = self.t.heights(self.data[:, 0], self.data[:, 1]) + self.data[:, 3] * (.45 - .5 * self.data[:, 7])
        return self.data

    def near(self, x, y, reach):
        d = self.data
        return d[np.abs(d[:, 0] - x) + np.abs(d[:, 1] - y) < reach] if len(d) else d
