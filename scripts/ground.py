"""Draws the terrain of an expedition, what stands on it, and the dust and tracks it leaves."""
import math
import numpy as np
import gpu
from gpu.types import GPUBatch, GPUFrameBuffer, GPUIndexBuf, GPUShaderCreateInfo, GPUStageInterfaceInfo, GPUTexture, GPUVertBuf, GPUVertFormat
import orbital_physics as op
from terrain import CELLS

GROUND_ROWS = 6
SHADOW_RADIUS = 42.0                    # m of ground round the craft that receives its shadow
NEAR, FAR = .25, 6e4                    # depth range of things standing on the ground


def ground_shader():
    from renderer import FRAME_ROWS, _src
    info = GPUShaderCreateInfo()
    info.typedef_source(f"struct Fr{{vec4 d[{FRAME_ROWS}];}};\nstruct Gd{{vec4 d[{GROUND_ROWS}];}};")
    info.uniform_buf(0, "Fr", "fr")
    info.uniform_buf(1, "Gd", "gd")
    for i, (t, n) in enumerate((("VEC3", "pos"), ("VEC3", "nrm"), ("VEC4", "aux"), ("VEC2", "trk"))):
        info.vertex_in(i, t, n)
    s = GPUStageInterfaceInfo("ground_if")
    for t, n in (("VEC3", "vW"), ("VEC3", "vN"), ("VEC4", "vA"), ("VEC2", "vT")):
        s.smooth(t, n)
    info.vertex_out(s)
    for i, n in enumerate(("gA", "gB", "gC")):
        info.fragment_out(i, "VEC4", n)
    info.depth_write("ANY")
    head = _src("common.glsl").split("// --- hashing")[0]
    info.vertex_source(head + _src("ground_vert.glsl"))
    info.fragment_source(head + _src("ground_frag.glsl"))
    return gpu.shader.create_from_info(info)


def dust_shader():
    from renderer import FRAME_ROWS, MESH_ROWS, _src
    info = GPUShaderCreateInfo()
    info.typedef_source(f"struct Fr{{vec4 d[{FRAME_ROWS}];}};\nstruct Md{{vec4 d[{MESH_ROWS}];}};")
    info.uniform_buf(0, "Fr", "fr")
    info.uniform_buf(1, "Md", "md")
    for i, (t, n) in enumerate((("VEC4", "pos"), ("VEC4", "col"), ("VEC2", "corner"))):
        info.vertex_in(i, t, n)
    s = GPUStageInterfaceInfo("dust_if")
    s.smooth("VEC4", "vCol")
    s.smooth("VEC3", "vUV")
    info.vertex_out(s)
    info.fragment_out(0, "VEC4", "fragColor")
    info.vertex_source(_src("common.glsl").split("// --- hashing")[0] + _src("dust_vert.glsl"))
    info.fragment_source(_src("dust_frag.glsl"))
    return gpu.shader.create_from_info(info)


def _format():
    f = GPUVertFormat()
    for k, n in (("pos", 3), ("nrm", 3), ("aux", 4), ("trk", 2)):
        f.attr_add(id=k, comp_type="F32", len=n, fetch_mode="FLOAT")
    return f


class Ground:
    def __init__(self, renderer):
        self.R = renderer
        self.exp = None
        self.fmt = _format()
        n = CELLS + 1
        i, j = np.meshgrid(np.arange(CELLS), np.arange(CELLS))
        a = (j * n + i).ravel()
        flip = ((i + j) & 1).ravel()[:, None]
        q0 = np.column_stack([a, a + 1, a + n + 1, a, a + n + 1, a + n])
        q1 = np.column_stack([a, a + 1, a + n, a + 1, a + n + 1, a + n])
        self.index = GPUIndexBuf(type="TRIS", seq=np.where(flip, q1, q0).reshape(-1, 3).astype(np.int32))
        self.pool, self.size, self.shadow = [], None, None
        self.forget()

    def forget(self):
        self.batches, self.active, self.track = {}, False, None

    # -- which part of the relief shows --------------------------------------------------------
    @staticmethod
    def fade(exp):
        """0 far out, where the smooth globe is drawn, to 1 where the relief has its full height."""
        x = exp.agl / exp.terrain.R
        t = max(0.0, min(1.0, (.22 - x) / .12))
        return t * t * (3 - 2 * t)

    def prepare(self, cam, frame, w, h):
        """Draw the terrain into the geometry buffer. Returns False when the globe is enough."""
        exp = self.R.sim.exp
        if exp is not self.exp:
            self.exp = exp
            self.forget()
        self.active = False
        if exp is None or exp.agl > .22 * exp.terrain.R or not exp.terrain.levels:
            return False
        T = exp.terrain
        self.M = M = exp.rotation()
        self.eye = exp.craft.p + M.T @ cam["off"]               # camera in planet axes, m
        k = max(T.low, min(T.levels))
        have = [q for q in sorted(T.levels) if q >= k]
        if have[-1] - have[0] + 1 != len(have):                 # a gap while levels are being made
            have = [q for q in have if all(p in T.levels for p in range(q, have[-1] + 1))]
        r = op.norm(self.eye)
        horizon = math.sqrt(max(0.0, r * r - (T.R - 3e4 if T.R > 3e6 else T.R * .994) ** 2)) + 2e4
        if self.size != (w, h):
            self.size = (w, h)
            self.tex = [GPUTexture((w, h), format=f) for f in ("RGBA32F", "RGBA16F", "RGBA16F")]
            self.depth = GPUTexture((w, h), format="DEPTH_COMPONENT32F")
            self.fb = GPUFrameBuffer(depth_slot=self.depth, color_slots=tuple(self.tex))
        near = max(.12, min(exp.agl * .04, 2000.0))
        fade = self.fade(exp)
        jobs, hole = [], (1, -1, 1, -1)
        for q in have:
            L = T.levels[q]
            jobs.append((self._batch(L), L.origin * T.R, (near, fade, L.cell, 0), hole, L.origin))
            m = (CELLS / 2 - 1.0) * L.cell
            hole = (L.ix * L.cell - m, L.ix * L.cell + m, L.iy * L.cell - m, L.iy * L.cell + m)
            if min(horizon, 3.2 * T.R) < m * .8:
                break
        tb = self._track_batch(exp) if len(exp.tracks) > 1 and exp.agl < 600 else None
        if tb:
            jobs.append((tb[0], tb[1], (near, 1.0, 0, 1), (1, -1, 1, -1), op.unit(tb[1])))
        from renderer import Uniform
        while len(self.pool) < len(jobs):
            self.pool.append(Uniform(GROUND_ROWS))
        sh = self.R.shader("ground")
        with self.fb.bind():
            gpu.state.viewport_set(0, 0, w, h)
            self.fb.clear(color=(0, 0, 0, 0), depth=1.0)
            gpu.state.depth_test_set("LESS_EQUAL")
            gpu.state.depth_mask_set(True)
            gpu.state.blend_set("NONE")
            sh.bind()
            sh.uniform_block("fr", frame.ubo)
            for u, (batch, origin, row, hole, d) in zip(self.pool, jobs):
                off = M @ (origin - self.eye)
                u.a[:3, :3], u.a[:3, 3] = M, off
                u.a[3], u.a[4], u.a[5, :3] = row, hole, M @ d * T.R
                u.push()
                sh.uniform_block("gd", u.ubo)
                batch.draw(sh)
            gpu.state.depth_test_set("NONE")
            gpu.state.depth_mask_set(False)
        self.active = True
        return True

    def _batch(self, L):
        got = self.batches.get(L.k)
        if got and got[0] == L.version[0]:
            return got[1]
        n = (CELLS + 1) ** 2
        g = (np.arange(CELLS + 1) - CELLS // 2) * L.cell
        x, y = np.meshgrid(L.ix * L.cell + g, L.iy * L.cell + g)
        vb = GPUVertBuf(self.fmt, n)
        vb.attr_fill("pos", np.ascontiguousarray(L.pos.reshape(n, 3)))
        vb.attr_fill("nrm", np.ascontiguousarray(L.nrm.reshape(n, 3)))
        vb.attr_fill("aux", np.column_stack([x.ravel(), y.ravel(), L.h[1:-1, 1:-1].ravel(), L.shade[1:-1, 1:-1].ravel()]).astype(np.float32))
        vb.attr_fill("trk", np.zeros((n, 2), np.float32))
        b = GPUBatch(type="TRIS", buf=vb, elem=self.index)
        self.batches[L.k] = (L.version[0], b)
        return b

    def _track_batch(self, exp):
        """Two ribbons pressed into the ground behind the rover."""
        key = (len(exp.tracks), exp.tracks[-1][2] if exp.tracks[-1] else 0)
        if self.track and self.track[0] == key:
            return self.track[1]
        T, V, A, K = exp.terrain, [], [], []
        o = next(q for q in exp.tracks if q)[0]
        prev = None
        for q in exp.tracks:
            if q and prev and op.norm(q[0] - prev[0]) < 3:
                for s in (-1.12, 1.12):
                    c = []
                    for p, side, d in (prev, q):
                        up = p / op.norm(p) * .012
                        c += [(p - o + side * (s + e) + up, e / .16, d) for e in (-.16, .16)]
                    for i in (0, 1, 3, 0, 3, 2):
                        V.append(c[i][0])
                        K.append((c[i][1], c[i][2] % 400))
                    A += [prev[0]] * 6
            prev = q
        if not V:
            return None
        n = len(V)
        up = np.array(A)
        up /= np.linalg.norm(up, axis=1, keepdims=True)
        vb = GPUVertBuf(self.fmt, n)
        vb.attr_fill("pos", np.array(V, np.float32))
        vb.attr_fill("nrm", up.astype(np.float32))
        vb.attr_fill("aux", np.tile(np.array([0, 0, 1, 1], np.float32), (n, 1)))
        vb.attr_fill("trk", np.array(K, np.float32))
        self.track = (key, (GPUBatch(type="TRIS", buf=vb), o))
        return self.track[1]

    # -- shading of the ground ------------------------------------------------------------------------
    def fill(self, u, cam):
        """Extra rows for the planet shader. See the GROUND part of planet.glsl."""
        exp, a = self.exp, u.a
        T = exp.terrain
        f = self.M @ T.frame(*T.to_xy(op.unit(self.eye)))
        r = op.norm(self.eye)
        a[24] = (*f[:, 0], (r - T.R) / 1000)
        a[25] = (*f[:, 1], exp.agl)
        a[26] = (*f[:, 2], self.fade(exp))
        if self.cast:
            a[28:31] = self.rows
            a[31] = (self.texel, 1.0 / self.R.p["shadow"], 1, 0)
        c = exp.craft
        if exp.lamps and exp.agl < 400:
            m = op.quat_matrix(c.q)
            at, aim = ((0, 1.98, .80), (0, 1, -.10)) if exp.driving else ((0, 2.2, 2.66), (0, .62, -.78))
            a[32] = (*(m @ np.array(at) - cam["off"]), 1.0 if exp.driving else 9.0)
            a[33] = (*(m @ op.unit(at if False else aim)), .80 if exp.driving else .72)

    def textures(self):
        return [("gATex", self.tex[0]), ("gBTex", self.tex[1]), ("gCTex", self.tex[2]), ("gsTex", self.shadow[0] if self.cast else self.R.black)]

    def light(self, exp):
        """Sunlight reaching the craft past hills and crater rims, 0..1."""
        T = exp.terrain
        L = T._find(*exp.xy) if T.levels else None
        if L is None or exp.agl > 3000:
            return 1.0
        i, j = (int(round(v / L.cell)) for v in exp.xy)
        s = float(L.shade[j - L.iy + CELLS // 2 + 1, i - L.ix + CELLS // 2 + 1])
        k = min(1.0, max(0.0, (exp.agl - 40) / 400))
        return s + (1 - s) * k

    # -- things on the ground --------------------------------------------------------------------------------
    def crafts(self, cam, active=True):
        """[(mesh name, instance rows (n, 16))] of the lander, rover and wheels. active: include the one being used."""
        exp, out = self.exp or self.R.sim.exp, []

        def row(m, p, k=0.0):
            r = np.zeros(16, np.float32)
            for i in range(3):
                r[i * 4:i * 4 + 3], r[i * 4 + 3] = m[i], p[i]
            r[12:] = (0, 0, 1, k)
            return r
        base = exp.craft
        for c, mesh in ((exp.lander, "landing/lander"), (exp.rover, "landing/rover")):
            if c is exp.rover and not exp.driving or c is base and not active:
                continue
            m = op.quat_matrix(c.q)
            p = (c.pos - base.pos) * 1000 - cam["off"]
            if op.norm(p) > 2e4:
                continue
            out.append((mesh, row(m, p)[None]))
            if c is exp.rover:
                w = []
                for i, hub in enumerate(c.WHEELS):
                    a = -c.steer if i < 2 else c.steer * .75 if i > 3 else 0.0
                    t, z = c.turn[i] % (2 * math.pi), a
                    ca, sa, ct, st = math.cos(z), math.sin(z), math.cos(-t), math.sin(-t)
                    q = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]]) @ np.array([[1.0, 0, 0], [0, ct, -st], [0, st, ct]])
                    w.append(row(m @ q, p + m @ (np.array(hub) + [0, 0, c.sink[i]])))
                out.append(("landing/wheel", np.array(w)))
        return out

    def rock_rows(self, cam, reach=None):
        """Instance rows of the boulders in view: (variant, rows (n, 16), pixel size)."""
        exp = self.exp
        d = exp.rocks.data
        if exp.agl > 1200 or not len(d):
            return None
        T = exp.terrain
        x0, y0 = exp.xy
        f = T.frame(x0, y0)
        o = f[:, 2] * (T.R + 0)
        q = np.column_stack([d[:, 0] - x0, d[:, 1] - y0, d[:, 2] - ((d[:, 0] - x0) ** 2 + (d[:, 1] - y0) ** 2) / (2 * T.R)])
        p = (q @ f.T + (o - self.eye)) @ self.M.T
        dist = np.sqrt((p * p).sum(1))
        keep = d[:, 3] / dist > (.0011 if reach is None else 0)
        if reach is not None:
            keep &= np.hypot(q[:, 0], q[:, 1]) < reach
        k = np.nonzero(keep)[0]
        if len(k) > 1400:
            k = k[np.argsort(-d[k, 3] / dist[k])[:1400]]
        if not len(k):
            return None
        a, b = d[k, 5] * 2 * math.pi, d[k, 6] * 2 * math.pi
        ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
        z = 0 * ca
        Rz = np.moveaxis(np.array([[ca, -sa, z], [sa, ca, z], [z, z, z + 1]]), 2, 0)
        Rx = np.moveaxis(np.array([[z + 1, z, z], [z, cb, -sb], [z, sb, cb]]), 2, 0)
        m = np.einsum("ij,njk,nkl->nil", self.M @ f, Rz, Rx) * d[k, 3, None, None]
        rows = np.zeros((len(k), 4, 4), np.float32)
        rows[:, :3, :3], rows[:, :3, 3] = m, p[k]
        rows[:, 3] = np.column_stack([np.full(len(k), 4.0), d[k, 4] + d[k, 5], .75 + .5 * d[k, 7] / max(exp.rocks.amount, .1), np.full(len(k), 1 - self.R.ship_shade)])
        return d[k, 4].astype(int), rows.reshape(-1, 16), dist[k]

    cast = False

    def cast_shadows(self, cam, frame):
        """Depth from the sun of everything near the craft, for the ground and for each other."""
        R, exp = self.R, self.exp
        self.cast = False
        if exp.agl > 60 or not R.ship_lights or R.ship_sun[0] < .001:
            return
        n = R.p["shadow"]
        if self.shadow is None or self.shadow[0].width != n:
            t = GPUTexture((n, n), format="DEPTH_COMPONENT32F")
            self.shadow = (t, GPUFrameBuffer(depth_slot=t))
        up = self.M @ op.unit(exp.craft.p)
        centre = -cam["off"] - up * exp.agl
        s = R.ship_lights[0][0]
        x = op.unit(np.cross(s, [0, 0, 1.0] if abs(s[2]) < .9 else [1.0, 0, 0]))
        rows = np.zeros((3, 4))
        for i, v in enumerate((x, np.cross(s, x), -s)):
            k = 1 / SHADOW_RADIUS if i < 2 else 1 / 140.0
            rows[i, :3], rows[i, 3] = v * k, -float(v @ centre) * k
        self.rows, self.texel = rows, 2 * SHADOW_RADIUS / n
        from renderer import MESH_ROWS, Uniform
        self.cast_u = getattr(self, "cast_u", None) or Uniform(MESH_ROWS)
        self.cast_u.a[4:7] = rows
        self.cast_u.push()
        sh = R.shader("mesh_shadow")
        with self.shadow[1].bind():
            gpu.state.viewport_set(0, 0, n, n)
            self.shadow[1].clear(depth=1.0)
            gpu.state.depth_test_set("LESS")
            gpu.state.depth_mask_set(True)
            gpu.state.blend_set("NONE")
            sh.bind()
            sh.uniform_block("md", self.cast_u.ubo)
            sh.uniform_block("fr", frame.ubo)
            for name, rows_ in self.crafts(cam):
                self._instances(sh, "s" + name, name, rows_)
            rk = self.rock_rows(cam, SHADOW_RADIUS)
            if rk:
                self._rocks(sh, "sr", *rk)
            gpu.state.depth_test_set("NONE")
            gpu.state.depth_mask_set(False)
        self.cast = True

    def _instances(self, sh, key, mesh, rows):
        from renderer import Instances
        store = self.R.rock_inst
        ring, cap = store.get(key, (None, 0))
        if cap < len(rows):
            ring, cap = store[key] = Instances(), max(4, int(len(rows) * 1.5))
        buf = np.zeros((cap, 16), np.float32)
        buf[:len(rows)] = rows
        sh.storage_block("inst", ring.push(buf))
        self.R.mesh(mesh).batch.draw_instanced(sh, instance_start=0, instance_count=len(rows))

    def _rocks(self, sh, tag, var, rows, dist):
        size = np.linalg.norm(rows[:, :3], axis=1) / dist
        lod = np.where(size > .10, 0, np.where(size > .022, 1, 2))
        for l in range(3):
            for v in np.unique(var):
                sel = np.nonzero((lod == l) & (var == v))[0]
                if len(sel):
                    self._instances(sh, (tag, l, int(v)), f"asteroids/rock_{v:02d}_lod{l}", rows[sel])

    def draw_objects(self, cam, frame, w, h):
        """Boulders, the parked lander and dust, into the bound scene."""
        R, exp = self.R, self.exp
        u = R._uniform()
        near = max(NEAR, exp.agl * .02)
        u.a[0, :2] = near, FAR
        gpu.state.depth_test_set("ALWAYS")
        gpu.state.depth_mask_set(True)
        gpu.state.color_mask_set(False, False, False, False)
        R._pass("ground_depth", frame, u, [("gATex", self.tex[0])])
        gpu.state.color_mask_set(True, True, True, True)
        gpu.state.depth_test_set("LESS_EQUAL")
        sh = R.shader("mesh")
        from renderer import MESH_ROWS, Uniform
        if not hasattr(self, "rock_u"):
            self.rock_u, self.craft_u = Uniform(MESH_ROWS), Uniform(MESH_ROWS)
        rk = self.rock_rows(cam)
        jobs = self.crafts(cam, active=False)
        for uu, rocks in ((self.rock_u, 1.0), (self.craft_u, 0.0)):
            R._mesh_common(uu, R.ship_lights, R.ship_sun, near, FAR)
            uu.a[7, 3], uu.a[9, 1] = rocks, 1.0
            sd = self.exp.body.shader
            uu.a[11, :3] = np.array(sd.get("rock", sd.get("c1"))) * .82
            if self.cast:
                uu.a[4:7], uu.a[8, 2:] = self.rows, (self.texel, 1.0 / R.p["shadow"])
            uu.push()
        tex = self.shadow[0] if self.cast else None
        if rk:
            R._bind_mesh(sh, frame, self.rock_u, tex)
            self._rocks(sh, "gr", *rk)
        if jobs:
            R._bind_mesh(sh, frame, self.craft_u, tex)
            for name, rows in jobs:
                rows = rows.copy()
                self._instances(sh, "p" + name, name, rows)
        if len(exp.puffs):
            self._draw_dust(cam, frame)
        gpu.state.blend_set("NONE")
        R.drawn["rocks"] = len(rk[0]) if rk else 0

    def _draw_dust(self, cam, frame):
        from renderer import _star_batch
        R, exp = self.R, self.exp
        q = exp.puffs
        p = (q[:, :3] - self.eye) @ self.M.T
        age = q[:, 6] / q[:, 7]
        sd = exp.body.shader
        c = np.array(sd.get("desert", sd.get("c2")), float)
        L = R.ship_lights
        lit = (L[0][1] * L[0][2] * R.ship_sun[0] * R.ship_shade * .55 * R.ship_sun[1] if L else 0) + .02
        a = np.clip((1 - age) * np.minimum(1, age * 9), 0, 1) * (.34 if exp.body.atmosphere else .26)
        o = np.argsort(-(p @ cam["f"]))
        pos = np.column_stack([p, q[:, 8]])[o]
        col = np.column_stack([np.tile(c * lit, (len(q), 1)), a])[o]
        on = (pos[:, :3] @ cam["f"]) > .3
        if not on.any():
            return
        gpu.state.depth_mask_set(False)
        gpu.state.blend_set("ALPHA_PREMULT")
        sh = R.shader("dust")
        sh.bind()
        sh.uniform_block("fr", frame.ubo)
        sh.uniform_block("md", self.craft_u.ubo)
        _star_batch(pos[on], col[on]).draw(sh)
        gpu.state.depth_mask_set(True)
