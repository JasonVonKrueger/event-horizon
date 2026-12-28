"""Real-time renderer built on Blender's gpu module.

Draws the universe camera-relative (floating origin): every body is sent to the GPU as
(centre - camera) / radius, so single precision is enough from 100 km altitude to light-years.
"""
import math
import os
import numpy as np
import gpu
from gpu.types import (GPUBatch, GPUOffScreen, GPUFrameBuffer, GPUShaderCreateInfo, GPUStageInterfaceInfo,
                       GPUStorageBuf, GPUTexture, GPUUniformBuf, GPUVertBuf, GPUVertFormat, Buffer)
import configuration as cfg
import orbital_physics as op
import procedural_generation as pg
import atmosphere as atm
from celestial_bodies import Body
from optimization import cull_instances
from configuration import AU, LY
from ground import Ground, dust_shader, ground_shader
from renderer_constants import ENGINES, LANDER_ENGINE, RINGS

SPACECRAFT = os.path.join(cfg.ROOT, "assets", "spacecraft")
_SRC = {}


def _src(name):
    if name not in _SRC:
        with open(os.path.join(cfg.SHADERS, name), encoding="utf-8") as fh:
            _SRC[name] = fh.read()
    return _SRC[name]


def fbuf(a):
    a = np.ascontiguousarray(a, dtype=np.float32).ravel()
    return Buffer("FLOAT", a.size, a)


FRAMES_IN_FLIGHT = 6


class Uniform:
    """A block of vec4 rows. Each push goes to the next buffer of a small ring: the driver may still
    be reading the previous frame's buffer, and overwriting it makes bodies flicker."""

    def __init__(self, rows):
        self.a = np.zeros((rows, 4), np.float32)
        self.ring = []
        self.i = -1

    def push(self):
        self.i = (self.i + 1) % FRAMES_IN_FLIGHT
        if self.i == len(self.ring):
            self.ring.append(GPUUniformBuf(fbuf(self.a)))
        else:
            self.ring[self.i].update(fbuf(self.a))

    @property
    def ubo(self):
        return self.ring[self.i]


class Instances:
    """Storage-buffer ring for instance rows, for the same reason."""

    def __init__(self):
        self.ring = [None] * FRAMES_IN_FLIGHT
        self.i = 0

    def push(self, a):
        self.i = (self.i + 1) % FRAMES_IN_FLIGHT
        b = self.ring[self.i]
        if b is None or b[1] != a.shape:
            self.ring[self.i] = b = (GPUStorageBuf(fbuf(a)), a.shape)
        else:
            b[0].update(fbuf(a))
        return b[0]

    @property
    def buf(self):
        return self.ring[self.i][0]


def _quad():
    f = GPUVertFormat()
    f.attr_add(id="pos", comp_type="F32", len=2, fetch_mode="FLOAT")
    vb = GPUVertBuf(f, 6)
    vb.attr_fill("pos", np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], np.float32))
    return GPUBatch(type="TRIS", buf=vb)


FULL_VERT = "void main(){ vec4 r = %s; gl_Position = vec4(mix(r.xy, r.zw, pos * 0.5 + 0.5), 0.0, 1.0); }"
FRAME_ROWS, BODY_ROWS, MESH_ROWS = 18, 34, 12


def make_shader(files, body=False, textures=(), defines=(), depth=False):
    """Fragment-only pass over a screen rectangle."""
    info = GPUShaderCreateInfo()
    info.typedef_source(f"struct Fr{{vec4 d[{FRAME_ROWS}];}};\nstruct Bd{{vec4 d[{BODY_ROWS}];}};")
    info.uniform_buf(0, "Fr", "fr")
    if body:
        info.uniform_buf(1, "Bd", "bd")
    for i, t in enumerate(textures):
        info.sampler(i, "FLOAT_3D" if t == "noiseTex" else "FLOAT_2D", t)
    for d in defines:
        info.define(d)
    info.vertex_in(0, "VEC2", "pos")
    info.fragment_out(0, "VEC4", "fragColor")
    if depth:
        info.depth_write("ANY")
    info.vertex_source(FULL_VERT % ("bd.d[27]" if body == "rect" else "vec4(-1.0, -1.0, 1.0, 1.0)"))
    info.fragment_source("\n".join(_src(f) for f in files))
    return gpu.shader.create_from_info(info)


def make_star_shader():
    info = GPUShaderCreateInfo()
    info.typedef_source(f"struct Fr{{vec4 d[{FRAME_ROWS}];}};")
    info.uniform_buf(0, "Fr", "fr")
    info.vertex_in(0, "VEC4", "pos")
    info.vertex_in(1, "VEC4", "col")
    info.vertex_in(2, "VEC2", "corner")
    info.sampler(0, "FLOAT_2D", "skyTex")
    i = GPUStageInterfaceInfo("star_if")
    i.smooth("VEC4", "vCol")
    i.smooth("VEC3", "vUV")
    i.flat("FLOAT", "vLen")
    info.vertex_out(i)
    info.fragment_out(0, "VEC4", "fragColor")
    info.vertex_source(_src("common.glsl").split("// --- hashing")[0] + _src("stars_vert.glsl"))
    info.fragment_source("#define sat(x) clamp(x, 0.0, 1.0)\n" + _src("stars_frag.glsl"))
    return gpu.shader.create_from_info(info)


def make_mesh_shader(shadow=False):
    info = GPUShaderCreateInfo()
    info.typedef_source(f"struct Fr{{vec4 d[{FRAME_ROWS}];}};\nstruct Md{{vec4 d[{MESH_ROWS}];}};\n"
                        "struct Inst{vec4 r0; vec4 r1; vec4 r2; vec4 c;};")
    info.uniform_buf(0, "Fr", "fr")
    info.uniform_buf(1, "Md", "md")
    info.storage_buf(0, "Inst", "inst[]", qualifiers={"READ"})
    for n, (t, name) in enumerate([("VEC3", "pos"), ("VEC3", "nrm"), ("VEC4", "col"), ("VEC4", "prm"), ("VEC4", "ext")]):
        info.vertex_in(n, t, name)
    i = GPUStageInterfaceInfo("mesh_sh_if" if shadow else "mesh_if")
    for t, name in [("VEC3", "vW"), ("VEC3", "vN"), ("VEC3", "vP"), ("VEC3", "vNo"), ("VEC4", "vCol"), ("VEC4", "vPrm"), ("VEC4", "vExt"), ("VEC4", "vInst")]:
        i.smooth(t, name)
    i.flat("INT", "vId")
    info.vertex_out(i)
    if shadow:
        info.define("SHADOW_PASS")
    head = _src("common.glsl")
    info.vertex_source(head.split("// --- hashing")[0] + _src("mesh_vert.glsl"))
    if shadow:
        info.fragment_source("void main() { }")
    else:
        info.fragment_out(0, "VEC4", "fragColor")
        for n, t in enumerate(["envTex", "irrTex", "shadowTex", "screenTex"]):
            info.sampler(n, "FLOAT_2D", t)
        info.fragment_source(head + _src("mesh_frag.glsl"))
    return gpu.shader.create_from_info(info)


GROUND_TEX = ("gATex", "gBTex", "gCTex", "gsTex")


class Mesh:
    """GPU mesh loaded from an exported .npz (flat triangle soup)."""

    def __init__(self, path):
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
        self.count = len(d["pos"])
        f = GPUVertFormat()
        for k, n in [("pos", 3), ("nrm", 3), ("col", 4), ("prm", 4), ("ext", 4)]:
            f.attr_add(id=k, comp_type="F32", len=n, fetch_mode="FLOAT")
        vb = GPUVertBuf(f, self.count)
        for k in ("pos", "nrm", "col", "prm", "ext"):
            vb.attr_fill(k, d[k].astype(np.float32))
        self.batch = GPUBatch(type="TRIS", buf=vb)
        self.radius = float(np.linalg.norm(d["pos"], axis=1).max())


def _star_batch(pos4, col4):
    n = len(pos4)
    f = GPUVertFormat()
    f.attr_add(id="pos", comp_type="F32", len=4, fetch_mode="FLOAT")
    f.attr_add(id="col", comp_type="F32", len=4, fetch_mode="FLOAT")
    f.attr_add(id="corner", comp_type="F32", len=2, fetch_mode="FLOAT")
    vb = GPUVertBuf(f, n * 6)
    vb.attr_fill("pos", np.repeat(pos4, 6, 0).astype(np.float32))
    vb.attr_fill("col", np.repeat(col4, 6, 0).astype(np.float32))
    c = np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], np.float32)
    vb.attr_fill("corner", np.tile(c, (n, 1)))
    return GPUBatch(type="TRIS", buf=vb)


def spectral_noise(size=128, seed=5):
    """Four independent tileable fBm volumes made by filtering white noise in Fourier space."""
    path = os.path.join(cfg.ROOT, "assets", "textures", f"noise_{size}.npy")
    if os.path.exists(path):
        return np.load(path)
    k = np.fft.fftfreq(size) * size
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    r = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    r[0, 0, 0] = 1
    amp = r ** -2.35
    amp[0, 0, 0] = 0
    amp[r > size * .42] = 0
    g = pg.rng("noise3d", seed)
    out = np.zeros((size, size, size, 4), np.float32)
    for c in range(4):
        n = np.fft.ifftn(np.fft.fftn(g.normal(size=(size,) * 3)) * amp).real
        out[..., c] = np.clip(n / n.std() * .28, -1, 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, out.astype(np.float16))
    return out


class Renderer:
    def __init__(self, sim, preset=None):
        self.sim = sim
        self.settings = sim.settings
        self.set_preset(preset or self.settings["graphics_preset"])
        self.quad = _quad()
        self.frame = Uniform(FRAME_ROWS)
        self.sky_frame = Uniform(FRAME_ROWS)
        self.env_frame = Uniform(FRAME_ROWS)
        self.pool = []
        self.pool_i = 0
        self.mesh_u = Uniform(MESH_ROWS)
        self.rock_u = Uniform(MESH_ROWS)
        self.obj_u = Uniform(MESH_ROWS)
        self.shaders = {}
        self.targets = {}
        self.meshes = {}
        self.sky = None
        self.sky_at = None
        self.frame_no = 0
        self.exposure = 1.0
        self.resolution_scale = 1.0
        self.screen_tex = None
        self.drawn = {"bodies": 0, "rocks": 0}
        n = spectral_noise().astype(np.float32)
        self.noise_tex = GPUTexture((128, 128, 128), format="RGBA16F", data=fbuf(n))
        self.noise_tex.filter_mode(True)
        self.noise_tex.extend_mode("REPEAT")
        self.ship_inst = Instances()
        self.obj_inst = Instances()
        self.rock_inst = {}
        self.ground = Ground(self)
        self.ship_shade = 1.0
        self.black = GPUTexture((1, 1), format="RGBA16F", data=fbuf(np.zeros(4)))

    # -- resources ---------------------------------------------------------------
    def set_preset(self, name):
        self.preset_name = name
        self.p = cfg.PRESETS[name]
        self.stars = None
        self.sky = None
        self.targets = {}
        self.shadow = None

    def shader(self, name):
        """Compile on first use."""
        if name not in self.shaders:
            c, a = "common.glsl", "atmosphere.glsl"
            table = {
                "terra": lambda: make_shader([c, a, "planet.glsl"], "rect", defines=["TERRA"]),
                "rocky": lambda: make_shader([c, a, "planet.glsl"], "rect", defines=["ROCKY"]),
                "terra_ground": lambda: make_shader([c, a, "planet.glsl"], "rect", GROUND_TEX, ["TERRA", "GROUND"]),
                "rocky_ground": lambda: make_shader([c, a, "planet.glsl"], "rect", GROUND_TEX, ["ROCKY", "GROUND"]),
                "ground": ground_shader, "dust": dust_shader,
                "ground_depth": lambda: make_shader([c, "ground_depth.glsl"], "rect", ["gATex"], depth=True),
                "gas": lambda: make_shader([c, a, "planet.glsl"], "rect", defines=["GAS"]),
                "star": lambda: make_shader([c, "star.glsl"], "rect"),
                "hole": lambda: make_shader([c, "black_hole.glsl"], "rect", ["skyTex"]),
                "sky": lambda: make_shader([c, "sky.glsl"]),
                "sky_view": lambda: make_shader([c, "sky_view.glsl"], textures=["skyTex"]),
                "nebula": lambda: make_shader([c, "nebula.glsl"], "rect", ["noiseTex"]),
                "copy": lambda: make_shader([c, "copy.glsl"], textures=["srcTex"]),
                "marks": lambda: make_shader([c, "marks.glsl"], textures=["srcTex", "meshTex"]),
                "comet": lambda: make_shader([c, a, "comet.glsl"], "rect"),
                "plume": lambda: make_shader([c, "plume.glsl"], "rect"),
                "irr": lambda: make_shader([c, "irradiance.glsl"], textures=["srcTex"]),
                "bloom": lambda: make_shader([c, "bloom.glsl"], True, ["srcTex", "addTex"]),
                "post": lambda: make_shader([c, "post.glsl"], textures=["sceneTex", "meshTex", "bloomTex"]),
                "stars": make_star_shader, "mesh": make_mesh_shader, "mesh_shadow": lambda: make_mesh_shader(True)}
            self.shaders[name] = table[name]()
        return self.shaders[name]

    def mesh(self, name):
        if name not in self.meshes:
            self.meshes[name] = Mesh(os.path.join(cfg.ROOT, "assets", *name.split("/")) + ".npz")
        return self.meshes[name]

    def target(self, key, w, h, fmt="RGBA16F"):
        t = self.targets.get(key)
        if t is None or t.width != w or t.height != h:
            t = GPUOffScreen(int(w), int(h), format=fmt)
            t.texture_color.filter_mode(True)
            self.targets[key] = t
        return t

    def _uniform(self):
        """Next body uniform block. Each draw in a frame gets its own buffer."""
        if self.pool_i == len(self.pool):
            self.pool.append(Uniform(BODY_ROWS))
        u = self.pool[self.pool_i]
        self.pool_i += 1
        u.a[:] = 0
        u.a[27] = (-1, -1, 1, 1)
        return u

    def _pass(self, name, frame, body=None, tex=()):
        sh = self.shader(name)
        sh.bind()
        sh.uniform_block("fr", frame.ubo)
        if body is not None:
            body.push()
            sh.uniform_block("bd", body.ubo)
        for k, t in tex:
            sh.uniform_sampler(k, t)
        self.quad.draw(sh)

    # -- frame uniforms --------------------------------------------------------------
    def frame_block(self, u, cam, w, h, equirect=False):
        a, sim, p, s = u.a, self.sim, self.p, self.settings
        ty = math.tan(cam["fov"] / 2)
        a[0] = (*cam["r"], ty * w / h)
        a[1] = (*cam["u"], ty)
        a[2] = (*cam["f"], sim.elapsed % 5000.0)
        a[3] = (w, h, (math.pi / h) if equirect else 2 * ty / h, self.exposure)
        wp = sim.warp
        sp = 0.0
        if wp.field > .3:
            sp = min(1.0, (wp.field - .3) / .55)
        a[4] = (wp.field, .30 * sp ** 2, .62 * sp, wp.flash)
        a[5] = (*sim.ship.forward, 0)
        a[6] = 0
        a[7] = (p["oct"], self.sky_gain, self.star_gain, s["nebula_enhancement"])
        a[8] = (1.0 if equirect else 0.0, p["atmo_steps"], p["bh_steps"], p["nebula_steps"])
        a[9, :3] = cam["ly"]
        g = pg.galactic_basis()
        a[10, :3], a[11, :3], a[12, :3] = g[:, 0], g[:, 1], g[:, 2]
        a[13] = (0, 0, 0, s["bloom"])
        a[14] = (1, 1, 1, cam.get("fade", 1.0))
        d = sim.ship.forward
        z = max(float(d @ cam["f"]), .12)
        a[15] = (.5 + .5 * float(d @ cam["r"]) / z / (ty * w / h), .5 + .5 * float(d @ cam["u"]) / z / ty, *cam.get("shake", (0, 0)))
        bh = sim.system.black_hole
        if bh is not None and not equirect:
            v = sim.states[bh][0] - cam["pos"]
            r = op.norm(v) / bh.radius
            if r > 2 and not sim.deep_space:
                a[6] = (*(v / op.norm(v)), 2.0 / r)
                a[5, 3] = 2.62 / r * 1.05
        u.push()

    # -- deep sky ------------------------------------------------------------------------
    def bake_sky(self, cam):
        """Galactic band plus every distant nebula, as seen from the current position."""
        w = self.p["sky"]
        h = w // 2
        if self.sky is None:
            self.sky = GPUOffScreen(w, h, format="RGBA16F")
            t = self.sky.texture_color
            t.filter_mode(True)
            t.extend_mode_x("REPEAT")
        self.frame_block(self.sky_frame, cam, w, h, True)
        near = self._near_nebula(cam["ly"])
        with self.sky.bind():
            self._begin(w, h)
            gpu.state.blend_set("NONE")
            self._pass("sky", self.sky_frame)
            gpu.state.blend_set("ALPHA_PREMULT")
            for n in sorted(self.sim.universe.nebulae, key=lambda n: -op.norm(n.pos_ly - cam["ly"])):
                if n is not near:
                    self._draw_nebula(self.sky_frame, n, cam)
        self.sky_at = (cam["ly"].copy(), near)

    def _near_nebula(self, ly):
        """A nebula close enough to need live volumetrics instead of the baked sky."""
        for n in self.sim.universe.nebulae:
            if op.norm(n.pos_ly - ly) < n.radius_ly * 1.9:
                return n
        return None

    def _draw_nebula(self, frame, n, cam):
        u = self._uniform()
        c = (n.pos_ly - cam["ly"]) / n.radius_ly
        d = n.d
        r = pg.rng("nebula", d["seed"]).random(3)
        u.a[0, :3] = c
        for i, (p, f, _) in enumerate(pg.nebula_stars(d)[:3]):          # the brightest ones light the gas
            u.a[8 + i] = (*p, f)
        u.a[1, 3] = ["emission", "reflection", "dark", "planetary", "supernova"].index(d["type"])
        u.a[2] = (*r, d["density"])
        u.a[4] = (*d["c1"], d["dust"])
        u.a[5, :3], u.a[6, :3] = d["c2"], d["c3"]
        if frame.a[8, 0] < .5:
            rect = self._rect(c, 1.02, frame)
            if rect is None:
                return
            u.a[27] = rect
        self._pass("nebula", frame, u, [("noiseTex", self.noise_tex)])

    @staticmethod
    def _begin(w, h, color=(0, 0, 0, 0)):
        fb = gpu.state.active_framebuffer_get()
        gpu.state.viewport_set(0, 0, int(w), int(h))
        fb.clear(color=color, depth=1.0)
        gpu.state.depth_test_set("NONE")
        gpu.state.depth_mask_set(False)

    @staticmethod
    def _rect(c, r, frame):
        """Screen rectangle (NDC) bounding a sphere, or None if it is outside the view."""
        a = frame.a
        x, y, z = float(c @ a[0, :3]), float(c @ a[1, :3]), float(c @ a[2, :3])
        d2 = x * x + y * y + z * z
        if d2 <= r * r * 1.02:
            return (-1, -1, 1, 1)
        if z < -r:
            return None
        out = []
        for p, t in ((x, a[0, 3]), (y, a[1, 3])):
            # Tangent planes of the sphere through the eye, in the (p, z) plane.
            q2 = p * p + z * z
            if q2 <= r * r or z <= r * 1.001:
                out.append((-1.0, 1.0))
                continue
            ang, half = math.atan2(p, z), math.asin(r / math.sqrt(q2))
            lo = math.tan(max(ang - half, -1.55)) / t
            hi = math.tan(min(ang + half, 1.55)) / t
            if hi < -1 or lo > 1:
                return None
            out.append((max(lo, -1.0), min(hi, 1.0)))
        pad = .004
        return (out[0][0] - pad, out[1][0] - pad, out[0][1] + pad, out[1][1] + pad)

    # -- lights ------------------------------------------------------------------------------
    def lights_at(self, body_or_pos):
        """[(direction, intensity, colour, angular radius, star body)] brightest first.

        Intensity uses (L/d^2)^0.25: the eye adapts, so outer worlds stay visible instead of
        being 900 times dimmer. This compression is a documented artistic choice.
        """
        sim = self.sim
        pos = sim.states[body_or_pos][0] if isinstance(body_or_pos, Body) else body_or_pos
        out = []
        for s in sim.system.stars + ([sim.system.black_hole] if sim.system.black_hole else []):
            if s is body_or_pos:
                continue
            v = sim.states[s][0] - pos
            d = op.norm(v)
            lum, rad, temp = s.luminosity, s.radius, s.temperature
            if s.kind == "black_hole":
                rad, temp = s.radius * 10, 6200
                lum = .35
            e = (max(lum, 1e-5) / max(d / AU, 1e-4) ** 2) ** .25
            col = pg.blackbody_rgb(temp)
            col = .55 + .45 * col
            out.append((v / d, min(2.3 * e, 5.0), col, math.asin(min(.9, rad / d)), s))
        out.sort(key=lambda x: -x[1])
        if len(out) > 1:
            k = (out[1][1] / out[0][1]) ** 3
            out[1] = (out[1][0], out[1][1] * k, *out[1][2:])
        return out

    # -- bodies --------------------------------------------------------------------------------
    def _planet_block(self, b, c, frame):
        sim, u = self.sim, self._uniform()
        a, sd = u.a, b.shader
        a[0] = (*(c / b.radius), b.radius)
        m = b.rotation(sim.t)
        a[1], a[2], a[3] = (*m[:, 0], b.seed % 61 + .37), (*m[:, 1], 0), (*m[:, 2], 0)
        L = self.lights_at(b)
        if L:
            a[4], a[5] = (*L[0][0], L[0][1]), (*L[0][2], L[0][3])
            if len(L) > 1 and L[1][1] > .02:
                a[6], a[7] = (*L[1][0], L[1][1]), (*L[1][2], 0)
        head, ray, mie = atm.pack(b)
        a[8], a[9, :3], a[10, :3] = head, ray, mie
        g = sd.get
        if sd["type"] == "terra":
            a[11], a[12], a[13], a[14] = (*sd["ocean"], sd["sea"]), (*sd["veg"], 1), (*sd["desert"], 0), (*sd["rock"], 0)
        else:
            a[11], a[12], a[13] = (*sd["c1"], 0), (*sd["c2"], g("relief", 1)), (*sd["c3"], g("maria", 0))
            a[14] = (*sd.get("c4", (0, 0, 0)), g("craters", 0))
        a[15] = (g("ice", 0), g("clouds", g("ash", 0)), g("lava", 0), g("caps", 0))
        a[16] = (g("dunes", 0), g("canyons", 0), g("rays", 0), g("cryo", 0))
        a[17] = (g("city", 0), g("eyeball", 0), g("humidity", 0), g("lightning", 0))
        st = g("storm", (0, .1, 0))
        a[18] = (g("bands", 0), g("turb", 0), st[0], st[1])
        a[19] = (st[2], g("aurora", .6 if b.atmosphere and sd["type"] == "terra" else 0), (sim.t / 86400.0) % 1000, 0)
        if sd["type"] == "rocky":
            a[18] = (g("volcanoes", 0), g("sulphur", 0), g("scarps", 0), g("haze", 0))
        extent = 1 + head[0]
        if g("sulphur", 0):
            extent = max(extent, 1.16)
        if g("cryo", 0):
            extent = 1.35
        if b.rings:
            r = b.rings
            a[20], a[21, :3] = (r["inner"], r["outer"], r["opacity"], 1), r["color"]
            extent = max(extent, r["outer"])
        # Up to two eclipsing bodies near the line to the primary light
        if L:
            occ = []
            p0, sun = sim.states[b][0], L[0][0]
            for o in sim.system.bodies:
                if o is b or o is L[0][4] or o.kind not in ("planet", "moon"):
                    continue
                v = sim.states[o][0] - p0
                al = float(v @ sun)
                if al > 0 and op.norm(v - sun * al) < b.radius + o.radius + al * L[0][3] * 1.5 and al < 5e7:
                    occ.append((o.radius / al, v / b.radius, o.radius / b.radius))
            for i, (_, v, r) in enumerate(sorted(occ, key=lambda x: -x[0])[:2]):
                a[22 + i] = (*v, r)
        return u, extent

    def _star_block(self, b, c, frame):
        u = self._uniform()
        d = op.norm(c)
        a = u.a
        a[0] = (*(c / b.radius), b.radius)
        m = b.rotation(self.sim.t)
        a[1], a[2], a[3] = (*m[:, 0], b.seed % 61 + .11), (*m[:, 1], 0), (*m[:, 2], 0)
        e = (max(b.luminosity, 1e-5) / max(d / AU, 1e-4) ** 2) ** .25
        glare = min(e, 2.4)
        # Occultation by a planet dims the glare smoothly instead of clipping it.
        glare *= self._visibility(b, c)
        a[4] = (b.temperature, b.shader.get("activity", .5), 42.0, glare)
        col = pg.blackbody_rgb(b.temperature)
        a[5, :3] = .25 + .75 * col
        return u, glare

    def _lens(self, dirn):
        """(direction of the main lensed image, how undistorted it is 0..1) of a star behind the black hole, or None."""
        bh = self.sim.system.black_hole
        if bh is None:
            return None
        v = self.sim.states[bh][0] - self.cam["pos"]
        r = op.norm(v)
        if r / bh.radius >= 4000:
            return None
        h = v / r
        te2 = 2 * bh.radius / r
        beta = math.acos(max(-1.0, min(1.0, float(dirn @ h))))
        th = .5 * (beta + math.sqrt(beta * beta + 4 * te2))
        e = op.unit(dirn - h * float(dirn @ h) + 1e-9)
        x = max(0.0, min(1.0, (beta / math.sqrt(te2) - .25) / 1.5))
        return h * math.cos(th) + e * math.sin(th), x * x * (3 - 2 * x)

    def _visibility(self, star, c):
        sim, cam, vis = self.sim, self.cam["pos"], 1.0
        d = op.norm(c)
        for o in sim.system.bodies:
            if o.kind in ("planet", "moon"):
                vis *= atm.sphere_visibility(cam, c / d, sim.states[o][0], o.radius, star.radius / d)
        return vis

    def draw_bodies(self, frame, cam, env=False):
        """Far-to-near painter's order. Sub-pixel bodies become point sources."""
        sim, px = self.sim, 1.0 / frame.a[3, 2]
        items = [(op.norm(sim.states[b][0] - cam["pos"]), b) for b in sim.system.bodies
                 if b.kind in ("star", "planet", "moon", "black_hole", "comet")]
        points, n = [], 0
        gpu.state.blend_set("ALPHA_PREMULT")
        for d, b in sorted(items, key=lambda x: -x[0]):
            c = sim.states[b][0] - cam["pos"]
            size = 2 * b.radius / d * px
            if b.kind == "star":
                if d > .02 * LY:
                    points.append((c / d, 12.0, pg.blackbody_rgb(b.temperature)))
                    continue
                lens = None if env else self._lens(c / d)
                if lens:
                    c = lens[0] * d
                u, glare = self._star_block(b, c, frame)
                if lens:                    # the disc itself is ray-traced with the black hole
                    u.a[4, 3] *= lens[1]
                    u.a[6, 0], u.a[6, 1] = 1.0, lens[1]
                if env:
                    u.a[4, 3] = 0           # direct starlight is a separate analytic light
                    u.a[4, 2] = 0
                self._pass("star", frame, u)
                n += 1
            elif b.kind == "black_hole":
                rs = d / b.radius
                if rs > 4000:
                    if rs < 1e8:
                        points.append((c / d, min(30.0, 3e5 / rs + 3), np.array([1, .86, .7])))
                    continue
                if not env:
                    continue            # drawn with the background, before the stars
                self._draw_hole(frame, b, c)
            elif b.kind == "comet":
                self._draw_comet(frame, b, c, cam)
            else:
                if size < 1.4 and not env:
                    L = self.lights_at(b)
                    if L:
                        ph = .5 * (1 - float(L[0][0] @ (c / d)))
                        alb = np.clip(np.array(b.shader.get("c1", [.3, .35, .45])), 0, 1)
                        f = ph * L[0][1] * size * size * 1.6 + (.5 if b.kind == "planet" else 0) * ph
                        points.append((c / d, min(f, 9.0) + .1, .4 + .6 * alb / alb.max()))
                    continue
                if size < .8:
                    continue
                u, ext = self._planet_block(b, c, frame)
                if self.ground.active and not env and b is self.ground.exp.body:
                    self.ground.fill(u, cam)
                    self._pass(b.shader["type"] + "_ground", frame, u, self.ground.textures())
                    n += 1
                    continue
                if frame.a[8, 0] < .5:
                    rect = self._rect(c / b.radius, ext, frame)
                    if rect is None:
                        continue
                    u.a[27] = rect
                self._pass(b.shader["type"], frame, u)
                n += 1
        if points and not env:
            gpu.state.blend_set("ADDITIVE_PREMULT")
            p4 = np.array([(*p[0], 1.0) for p in points])
            c4 = np.array([(*p[2], p[1]) for p in points])
            self._draw_stars(frame, _star_batch(p4, c4))
        if not env:
            self.drawn["bodies"] = n

    def _draw_hole(self, frame, b, c):
        u = self._uniform()
        k = b.d["disk"]
        m = b.rotation(0)
        u.a[0, :3] = c / b.radius
        for i in range(3):
            u.a[1 + i, :3] = m[:, i]
        u.a[4] = (k["inner_rs"], k["outer_rs"], k["temp_k"], k["jets"])
        u.a[5, 0] = 1.0
        for s in self.sim.system.stars[:1]:
            v = self.sim.states[s][0] - self.cam["pos"]
            d = op.norm(v)
            u.a[6] = (*(v / d), math.asin(min(.9, s.radius / d)))
            u.a[7] = (*(.25 + .75 * pg.blackbody_rgb(s.temperature)), s.temperature)
        self._pass("hole", frame, u, [("skyTex", self.sky.texture_color)])

    def comet_activity(self, b):
        d = op.norm(self.sim.states[b][0] - self.sim.states[self.sim.system.primary_light()][0]) / AU
        return max(0.0, min(1.6, 1.5 / d ** 1.6 - .03))

    def _draw_comet(self, frame, b, c, cam):
        act = self.comet_activity(b)
        if act < .01:
            return
        sim = self.sim
        coma = 2200.0 * (b.radius / 5) ** .5
        d = op.norm(c)
        if d > 5e8:
            return
        star = sim.states[sim.system.primary_light()][0]
        away = op.unit(sim.states[b][0] - star)
        vel = sim.states[b][1]
        lag = -(vel - away * float(vel @ away))
        u = self._uniform()
        L = self.lights_at(b)
        # Inside the coma it is nearly transparent, so brightness eases off near the nucleus.
        gain = min(1.0, .018 + d / (coma * 5))
        u.a[0] = (*(c / coma), act)
        u.a[1] = (*away, 60.0)
        u.a[2] = (*(op.unit(lag) * .55), gain)
        u.a[3] = (*L[0][2], b.radius / coma)
        gpu.state.blend_set("ADDITIVE_PREMULT")
        self._pass("comet", frame, u)
        gpu.state.blend_set("ALPHA_PREMULT")

    def _draw_stars(self, frame, batch):
        sh = self.shader("stars")
        sh.bind()
        sh.uniform_block("fr", frame.ubo)
        sh.uniform_sampler("skyTex", self.sky.texture_color)
        batch.draw(sh)

    # -- exposure ---------------------------------------------------------------------------------
    def update_exposure(self, cam, dt):
        """Metering from known scene geometry: no GPU read-back, so it never stalls or flickers."""
        sim = self.sim
        half = cam["fov"] / 2 * 1.25
        lum = 0.0
        for b in sim.system.bodies:
            if b.kind not in ("star", "planet", "moon", "black_hole"):
                continue
            v = sim.states[b][0] - cam["pos"]
            d = op.norm(v)
            ang = math.asin(min(1.0, b.radius / d))
            off = math.acos(max(-1, min(1, float(v @ cam["f"]) / d)))
            seen = max(0.0, min(1.0, (half + ang - off) / (min(ang, half) + .15)))
            cover = min(1.0, (ang / half) ** 2) * seen
            if b.kind == "star":
                vis = self._visibility(b, v) if d < .02 * LY else 0
                lum += vis * (seen * .16 * min(1.0, (b.luminosity / (d / AU) ** 2) ** .25) + 40.0 * cover ** .82)
            elif b.kind == "black_hole":
                dk = min(1.0, (math.asin(min(1, b.radius * 12 / d)) / half) ** 2) * seen
                lum += .75 * dk ** .7
            else:
                L = self.lights_at(b)
                if L:
                    ph = max(0.0, .5 * (1 - float(L[0][0] @ (v / d))))
                    alb = .55 if b.atmosphere else .32
                    lum += cover ** .8 * ph ** 1.4 * alb * L[0][1] * .42
        if cam.get("sunlit") is not None:
            lum += .055 * cam["sunlit"]
        target = max(.022, min(1.75, .42 / (lum + .24)))
        k = 1 - math.exp(-dt * (3.0 if target < self.exposure else 1.1))
        self.exposure += (target - self.exposure) * k
        return self.exposure

    # -- instanced rocks and objects ------------------------------------------------------------------
    def _mesh_common(self, u, L, sunvis, near, far):
        a = u.a
        a[:] = 0
        if L:
            a[0], a[1, :3] = (*L[0][0], L[0][1] * sunvis[0]), L[0][2] * sunvis[1]
            if len(L) > 1:
                a[2], a[3, :3] = (*L[1][0], L[1][1]), L[1][2]
        a[8, :2] = near, far
        a[9, 1] = 3.0

    def draw_rocks(self, frame, cam, w):
        sim, field = self.sim, self.sim.rocks
        self.drawn["rocks"] = 0
        if field.body is None or not len(field.data):
            return
        rel = cam["pos"] - sim.states[field.body][0]
        half = math.hypot(frame.a[0, 3], frame.a[1, 3])
        rows, px = cull_instances(field.data, rel, cam["f"], half, self.p["rocks"], 1 / frame.a[3, 2], 1.2)
        if not len(rows):
            return
        self.drawn["rocks"] = len(rows)
        ax, ang = rows[:, 4:7], rows[:, 8] + rows[:, 7] * (sim.t % 1e6)
        c, s = np.cos(ang), np.sin(ang)
        t = 1 - c
        x, y, z = ax.T
        R = np.stack([np.stack([t*x*x + c, t*x*y - s*z, t*x*z + s*y], 1),
                      np.stack([t*x*y + s*z, t*y*y + c, t*y*z - s*x], 1),
                      np.stack([t*x*z - s*y, t*y*z + s*x, t*z*z + c], 1)], 1)
        inst = np.zeros((len(rows), 4, 4), np.float32)
        inst[:, :3, :3] = R * rows[:, 3, None, None] * 1000
        inst[:, :3, 3] = (rows[:, :3] - rel) * 1000
        inst[:, 3, 0] = rows[:, 10]
        inst[:, 3, 1] = rows[:, 9] + rows[:, 8]
        inst[:, 3, 2] = rows[:, 11]
        self._mesh_common(self.rock_u, self.ship_lights, self.ship_sun, 5.0, 2e5)
        self.rock_u.a[7, 3] = 1.0
        self.rock_u.push()
        # Level of detail by projected size: three subdivision levels per variant.
        lod = np.where(px > 220, 0, np.where(px > 34, 1, 2))
        var = rows[:, 9].astype(int)
        sh = self.shader("mesh")
        self._bind_mesh(sh, frame, self.rock_u)
        for l in range(3):
            for v in range(pg.ROCK_VARIANTS):
                sel = np.nonzero((lod == l) & (var == v))[0]
                if not len(sel):
                    continue
                key = (l, v)
                ring, cap = self.rock_inst.get(key, (None, 0))
                if cap < len(sel):
                    ring, cap = self.rock_inst[key] = Instances(), max(16, int(len(sel) * 1.5))
                buf = np.zeros((cap, 16), np.float32)
                buf[:len(sel)] = inst[sel].reshape(len(sel), 16)
                sh.storage_block("inst", ring.push(buf))
                self.mesh(f"asteroids/rock_{v:02d}_lod{l}").batch.draw_instanced(sh, instance_start=0, instance_count=len(sel))

    def _bind_mesh(self, sh, frame, u, shadow=None):
        sh.bind()
        sh.uniform_block("fr", frame.ubo)
        sh.uniform_block("md", u.ubo)
        sh.uniform_sampler("envTex", self.env_tex)
        sh.uniform_sampler("irrTex", self.irr_tex)
        sh.uniform_sampler("shadowTex", shadow or self.black)
        sh.uniform_sampler("screenTex", self.screen_tex or self.black)

    def _objects(self, frame, cam):
        """Station, satellites and comet nuclei near the ship."""
        sim = self.sim
        for b in sim.system.bodies:
            if b.kind not in ("station", "comet"):
                continue
            c = sim.states[b][0] - cam["pos"]
            d = op.norm(c)
            if d > max(b.radius, .03) * 6000:
                continue
            name = {"satellite": "stations/satellite", "station": "stations/station"}.get(b.d.get("model"), "asteroids/nucleus")
            mesh = self.mesh(name)
            ang = sim.t * (.0035 if b.kind == "station" else .0008) % (2 * math.pi)
            R = op.quat_matrix(op.quat_mul(op.quat_axis([.3, .2, .93], ang), op.quat_axis([1, .3, 0], .5)))
            k = b.radius * 1000 / mesh.radius if b.kind == "comet" else 1.0
            inst = np.zeros((1, 4, 4), np.float32)
            inst[0, :3, :3] = R * k
            inst[0, :3, 3] = c * 1000
            inst[0, 3] = (2, 3, 1.5, 0)
            self.obj_inst.push(inst.reshape(1, 16))
            self._mesh_common(self.obj_u, self.ship_lights, self.ship_sun, max(1.0, d * 200), d * 1000 * 4 + 5000)
            self.obj_u.a[7, 3] = float(b.kind == "comet")
            self.obj_u.push()
            sh = self.shader("mesh")
            self._bind_mesh(sh, frame, self.obj_u)
            sh.storage_block("inst", self.obj_inst.buf)
            mesh.batch.draw_instanced(sh, instance_start=0, instance_count=1)
            return

    def _draw_mother(self, cam):
        """The Meridian, seen from the lander."""
        e = self.sim.exp
        p = (e.mother.pos - e.craft.pos) * 1000 - cam["off"]
        d = op.norm(p)
        if d > 6e4:
            return
        inst = np.zeros((1, 16), np.float32)
        m = op.quat_matrix(e.mother.q)
        for i in range(3):
            inst[0, i * 4:i * 4 + 3], inst[0, i * 4 + 3] = m[i], p[i]
        self._mesh_common(self.obj_u, self.ship_lights, self.ship_sun, max(.5, d * .002), d * 4 + 5000)
        self.obj_u.push()
        sh = self.shader("mesh")
        self._bind_mesh(sh, self.frame, self.obj_u)
        self.ground._instances(sh, "mother", "spacecraft/hull", inst)

    def update_ship_light(self, cam):
        """Sunlight reaching the ship: eclipses, atmospheric reddening, direction."""
        sim = self.sim
        at = self._above_ground(sim.ship_pos)
        self.ship_lights = L = self.lights_at(at)
        vis, tint = 1.0, np.ones(3)
        self.ship_shade = 1.0
        if L:
            for o in sim.system.bodies:
                if o.kind in ("planet", "moon"):
                    p = at - sim.states[o][0]
                    vis *= atm.sphere_visibility(p, L[0][0], np.zeros(3), o.radius, L[0][3])
                    tint = tint * atm.grazing_tint(p, L[0][0], o)
        cam["sunlit"] = vis
        if sim.exp:
            self.ship_shade = self.ground.light(sim.exp)
        self.ship_sun = (vis, tint)

    def _above_ground(self, pos):
        """*pos* lifted just clear of the mean globe, for the parts of the picture that use the smooth planet."""
        e = self.sim.exp
        if e is None:
            return pos
        c = self.sim.states[e.body][0]
        v = pos - c
        r, lo = op.norm(v), e.body.radius * 1.0004
        return c + v * (lo / r) if r < lo else pos

    # -- environment probe -------------------------------------------------------------------------------
    def update_env(self, cam):
        t = self.target("env", 256, 128)
        i = self.target("irr", 48, 24)
        t.texture_color.extend_mode_x("REPEAT")
        i.texture_color.extend_mode_x("REPEAT")
        self.env_tex, self.irr_tex = t.texture_color, i.texture_color
        if self.frame_no % 8 and self.env_done == self.sim.system.key:
            return
        self.env_done = self.sim.system.key
        c = dict(cam, pos=self._above_ground(self.sim.ship_pos))
        self.frame_block(self.env_frame, c, 256, 128, True)
        self.env_frame.a[7, 0] = -4
        self.env_frame.a[8, 1] = 6
        self.env_frame.a[8, 2] = 80
        self.env_frame.push()
        with t.bind():
            self._begin(256, 128)
            gpu.state.blend_set("NONE")
            self._pass("sky_view", self.env_frame, tex=[("skyTex", self.sky.texture_color)])
            self.draw_bodies(self.env_frame, c, env=True)
        self.env_small = self.env_small if hasattr(self, "env_small") else Uniform(FRAME_ROWS)
        self.env_small.a[3, :2] = (48, 24)
        self.env_small.push()
        with i.bind():
            self._begin(48, 24)
            gpu.state.blend_set("NONE")
            self._pass("irr", self.env_small, tex=[("srcTex", self.env_tex)])

    env_done = None

    # -- ship ------------------------------------------------------------------------------------------------
    def _shadow_map(self, mesh, centre, radius):
        """Orthographic depth from the sun. Returns the three clip rows."""
        n = self.p["shadow"]
        if self.shadow is None:
            tex = GPUTexture((n, n), format="DEPTH_COMPONENT32F")
            self.shadow = (tex, GPUFrameBuffer(depth_slot=tex))
        s = self.ship_lights[0][0]
        x = op.unit(np.cross(s, [0, 0, 1.0] if abs(s[2]) < .9 else [1.0, 0, 0]))
        y = np.cross(s, x)
        rows = np.zeros((3, 4))
        for i, v in enumerate((x, y, -s)):
            k = 1 / radius if i < 2 else 1 / (radius * 1.6)
            rows[i, :3] = v * k
            rows[i, 3] = -float(v @ centre) * k
        return rows, 2.0 * radius / n

    def draw_ship(self, frame, cam, w, h):
        """Ship or cockpit into its own supersampled layer."""
        sim, ship = self.sim, self.sim.ship
        inside = cam["mode"] == "COCKPIT"
        m = op.quat_matrix(ship.q)
        inst = np.zeros((1, 16), np.float32)
        for i in range(3):
            inst[0, i * 4:i * 4 + 3] = m[i]
            inst[0, i * 4 + 3] = -cam["off"][i]
        self.ship_inst.push(inst)
        # Any alternate camera far from the hull still needs a sane depth range.
        near, far = (.04, 60.0) if inside else (.5, max(400.0, op.norm(cam["off"]) + 120))
        craft = getattr(ship, "craft", "")
        if craft and not inside:
            near = .15
        self._mesh_common(self.mesh_u, self.ship_lights, (self.ship_sun[0] * self.ship_shade, self.ship_sun[1]), near, far)
        a = self.mesh_u.a
        a[10, :3] = ship.EYE
        parts = [("spacecraft/cockpit" if inside else "spacecraft/hull", inst)]
        centre, reach = (m @ np.array([0, 22.6, 1.3]), 3.4) if inside else (np.zeros(3), 44.0)
        if craft == "lander":
            parts = [("landing/cabin", inst)] if inside else [("landing/lander", inst)]
            centre, reach = m @ np.array([0, .6, 3.4 if inside else 2.8]), 2.9 if inside else 5.2
        elif craft == "rover":
            parts = [q for q in self.ground.crafts(cam) if q[0] != "landing/lander"]
            centre, reach = m @ np.array([0, 0, 1.2]), 3.0
        centre = centre - cam["off"]
        glass = "" if craft == "rover" else "landing/cabin_glass" if craft else "spacecraft/canopy"
        lit = bool(self.ship_lights) and self.ship_sun[0] * self.ship_shade > .001
        if lit:
            rows, texel = self._shadow_map(None, centre, reach)
            a[4:7] = rows
            a[8, 2:] = texel, 1.0 / self.p["shadow"]
        w_ = sim.warp
        a[7] = (max(0, min(1, abs(ship.throttle))), max(w_.field, w_.charge * .6), 2.6 if inside and craft != "rover" else 0.0, 0)
        a[9, 0] = 1.0 if (sim.proximity or sim.gravity_status()["level"] == "danger" or ship.integrity < .6) else 0.0
        if inside and craft != "rover":
            a[9, 1] = 1.6
        elif craft:
            a[9, 1] = 1.0 if self.ground.active else 1.6
        self.mesh_u.push()
        if lit:
            tex, fb = self.shadow
            with fb.bind():
                n = self.p["shadow"]
                gpu.state.viewport_set(0, 0, n, n)
                fb.clear(depth=1.0)
                gpu.state.depth_test_set("LESS")
                gpu.state.depth_mask_set(True)
                gpu.state.blend_set("NONE")
                sh = self.shader("mesh_shadow")
                sh.bind()
                sh.uniform_block("md", self.mesh_u.ubo)
                sh.uniform_block("fr", frame.ubo)
                for name, rows in parts:
                    self.ground._instances(sh, "c" + name, name, rows)
        t = self.target("mesh", w, h)
        with t.bind():
            self._begin(w, h)
            gpu.state.depth_test_set("LESS_EQUAL")
            gpu.state.depth_mask_set(True)
            gpu.state.blend_set("NONE")
            sh = self.shader("mesh")
            self._bind_mesh(sh, frame, self.mesh_u, self.shadow[0] if lit else None)
            for name, rows in parts:
                self.ground._instances(sh, "d" + name, name, rows)
            if inside and glass:
                sh.storage_block("inst", self.ship_inst.buf)
                gpu.state.depth_mask_set(False)
                gpu.state.blend_set("ALPHA_PREMULT")
                self.mesh(glass).batch.draw_instanced(sh, instance_start=0, instance_count=1)
            gpu.state.depth_test_set("NONE")
            gpu.state.depth_mask_set(False)
        return t

    def draw_plume(self, frame, cam):
        s, w = self.sim.ship, self.sim.warp
        thr, chg = max(0.0, s.throttle), max(w.field, .5 * w.charge)
        if cam["mode"] == "COCKPIT" or (thr < .01 and chg < .01):
            return
        craft = getattr(s, "craft", "")
        if craft == "rover":
            return
        u = self._uniform()
        m = op.quat_matrix(s.q)
        if craft:                       # the lander's engine points down, and is much smaller
            m = m @ np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]).T
            k, e = LANDER_ENGINE
            u.a[0] = (*(m.T @ cam["off"] / k), thr * .8)
            for i in range(3):
                u.a[1 + i, :3] = m[:, i]
                u.a[5 + i, :3] = (0, e / k, 0) if i == 0 else (0, 1e6, 0)
            gpu.state.blend_set("ADDITIVE_PREMULT")
            self._pass("plume", frame, u)
            return
        u.a[0] = (*(m.T @ cam["off"]), thr)
        for i in range(3):
            u.a[1 + i, :3] = m[:, i]
        u.a[4, 0] = chg
        for i, e in enumerate(ENGINES):
            u.a[5 + i, :3] = e
        for i, r in enumerate(RINGS):
            u.a[8 + i, :2] = r
        gpu.state.blend_set("ADDITIVE_PREMULT")
        self._pass("plume", frame, u)

    # -- full frame ---------------------------------------------------------------------------------------------
    def _visibility_gains(self, cam):
        e = self.exposure
        s = self.settings["star_brightness"]
        # Faint light is lifted when the eye is dark-adapted.
        k = min(1.0, e / 1.5)
        self.star_gain = 2.3 * s * (.35 + .65 * k)
        self.sky_gain = 2.6 * (.30 + .70 * k)

    star_gain = sky_gain = 1.0

    def render(self, cam, width, height, dt=1 / 60, ship=True, linear=False, out="final"):
        """Render one frame into an RGBA8 offscreen and return it."""
        sim, p = self.sim, self.p
        self.cam = cam
        self.frame_no += 1
        self.pool_i = 0
        self.update_ship_light(cam)
        self.update_exposure(cam, dt)
        self._visibility_gains(cam)
        if self.stars is None:
            pos, flux, col = pg.star_catalogue(p["stars"], sim.settings["universe_seed"])
            self.stars = _star_batch(np.column_stack([pos, np.zeros(len(pos))]), np.column_stack([col, flux]))
        near = self._near_nebula(cam["ly"])
        if self.sky is None or self.sky_at is None or near is not self.sky_at[1] or \
                op.norm(cam["ly"] - self.sky_at[0]) > (.35 if sim.warp.active else .01):
            self.bake_sky(cam)
        k = p["render_scale"] * self.resolution_scale
        w, h = max(64, int(width * k)), max(64, int(height * k))
        self.update_env(cam)
        self.frame_block(self.frame, cam, w, h)
        if self.ground.prepare(cam, self.frame, w, h):
            self.ground.cast_shadows(cam, self.frame)
        neb = None
        if near is not None:
            nw, nh = max(32, width // p["nebula_div"]), max(32, height // p["nebula_div"])
            neb = self.target("neb", nw, nh)
            self.neb_frame = getattr(self, "neb_frame", None) or Uniform(FRAME_ROWS)
            self.frame_block(self.neb_frame, cam, nw, nh)
            with neb.bind():
                self._begin(nw, nh)
                gpu.state.blend_set("NONE")
                self._draw_nebula(self.neb_frame, near, cam)
        scene = self.target("scene", w, h)
        with scene.bind():
            self._begin(w, h)
            gpu.state.blend_set("NONE")
            bh = sim.system.black_hole
            d = op.norm(sim.states[bh][0] - cam["pos"]) / bh.radius if bh else 1e30
            if d < 4000:
                self._draw_hole(self.frame, bh, sim.states[bh][0] - cam["pos"])
            else:
                self._pass("sky_view", self.frame, tex=[("skyTex", self.sky.texture_color)])
            gpu.state.blend_set("ADDITIVE_PREMULT")
            self._draw_stars(self.frame, self.stars)
            self._draw_markers(self.frame, cam)
            self._draw_nebula_stars(self.frame, cam, near, False)
            if neb:
                gpu.state.blend_set("ALPHA_PREMULT")
                self._pass("copy", self.frame, tex=[("srcTex", neb.texture_color)])
                gpu.state.blend_set("ADDITIVE_PREMULT")
                self._draw_nebula_stars(self.frame, cam, near, True)
                gpu.state.blend_set("ALPHA_PREMULT")
            self.draw_bodies(self.frame, cam)
            gpu.state.blend_set("NONE")
            gpu.state.depth_test_set("LESS_EQUAL")
            gpu.state.depth_mask_set(True)
            self.draw_rocks(self.frame, cam, w)
            self._objects(self.frame, cam)
            if self.ground.active:
                self.ground.draw_objects(cam, self.frame, w, h)
            elif sim.exp:
                self._draw_mother(cam)
            gpu.state.depth_test_set("NONE")
            gpu.state.depth_mask_set(False)
            if ship:
                self.draw_plume(self.frame, cam)
        if ship:
            ss = p["mesh_ss"]
            mt = self.draw_ship(self.frame, cam, int(width * ss), int(height * ss)).texture_color
        else:
            mt = self.black
        bloom = self._bloom(scene.texture_color, mt, w, h)
        self.post_frame = getattr(self, "post_frame", None) or Uniform(FRAME_ROWS)
        self.frame_block(self.post_frame, cam, width, height)
        self._flare(self.post_frame, cam)
        t = self.target(out, width, height, "RGBA8")
        if ship:            # made now: creating a target or shader while the frame is bound would unbind it
            self.target("marks", width, height, "RGBA8")
            self.shader("marks")
        with t.bind():
            self._begin(width, height)
            gpu.state.blend_set("NONE")
            self._pass("post", self.post_frame, tex=[("sceneTex", scene.texture_color), ("meshTex", mt), ("bloomTex", bloom)])
        return t

    def _draw_markers(self, frame, cam):
        """Other known star systems as real points in the sky."""
        ms = [m for m in self.sim.nav.markers if m.kind == "system" and m.key != self.sim.system.key]
        if ms:
            p = np.array([(*(m.pos_ly - cam["ly"]), 1.0) for m in ms])
            r2 = (p[:, :3] ** 2).sum(1)
            f = np.clip(2.0 * np.array([m.luminosity for m in ms]) ** .6 * 40 / np.maximum(r2, .01), .4, 14)
            c = np.array([(*pg.blackbody_rgb(m.temp), x) for m, x in zip(ms, f)])
            p[:, :3] /= np.sqrt(r2)[:, None]
            self._draw_stars(frame, _star_batch(p, c))

    def _draw_nebula_stars(self, frame, cam, near, inside):
        """Young clusters and remnant stars that light the nebulae. They have real positions, so they shift as you fly past."""
        rows, cols = [], []
        for n in self.sim.universe.nebulae:
            if (n is near) != inside:
                continue
            c = (n.pos_ly - cam["ly"]) / n.radius_ly
            for p, f, col in pg.nebula_stars(n.d):
                v = c + p
                d = max(op.norm(v), .02)
                rows.append((*(v / d), 1.0))
                cols.append((*col, min(f * 1.6 / d ** 1.5, 16.0)))
        if rows:
            self._draw_stars(frame, _star_batch(np.array(rows), np.array(cols)))

    def draw_marks(self, w, h, draw):
        """Run *draw* into its own layer, then lay that over the bound frame except where the cockpit covers it."""
        t = self.target("marks", w, h, "RGBA8")
        with t.bind():
            gpu.state.active_framebuffer_get().clear(color=(0, 0, 0, 0))
            gpu.state.viewport_set(0, 0, w, h)
            draw()
        gpu.state.viewport_set(0, 0, w, h)
        gpu.state.blend_set("ALPHA_PREMULT")
        self._pass("marks", self.post_frame, tex=[("srcTex", t.texture_color), ("meshTex", self.targets["mesh"].texture_color)])

    def _flare(self, frame, cam):
        L = self.ship_lights
        if not L or not self.settings["lens_flare"]:
            return
        v = L[0][0]
        z = float(v @ cam["f"])
        if z < .1 or L[0][4].kind != "star":
            return
        x, y = float(v @ cam["r"]) / z / frame.a[0, 3], float(v @ cam["u"]) / z / frame.a[1, 3]
        if max(abs(x), abs(y)) > 1.1:
            return
        # Hidden behind cockpit frames is not detected; planets are.
        k = self.settings["lens_flare"] * self.ship_sun[0] * max(0, 1.1 - max(abs(x), abs(y))) * min(1.0, L[0][1] / 3)
        frame.a[13, :3] = (.5 + .5 * x, .5 + .5 * y, k)
        frame.a[14, :3] = L[0][2]
        frame.push()

    def _bloom(self, scene, mesh, w, h):
        src, levels = scene, []
        sw, sh_ = w, h
        for i in range(6):
            tw, th = max(4, sw // 2), max(4, sh_ // 2)
            t = self.target(f"bd{i}", tw, th)
            u = self._uniform()
            u.a[0] = (1 / sw, 1 / sh_, 0 if i == 0 else 1, 120.0)
            u.a[1, :2] = tw, th
            with t.bind():
                self._begin(tw, th)
                gpu.state.blend_set("NONE")
                self._pass("bloom", self.frame, u, [("srcTex", src), ("addTex", mesh)])
            levels.append((t, tw, th))
            src, sw, sh_ = t.texture_color, tw, th
        for i in range(4, -1, -1):
            t, tw, th = levels[i]
            up = self.target(f"bu{i}", tw, th)
            u = self._uniform()
            u.a[0] = (1 / sw, 1 / sh_, 2, .62)
            u.a[1, :2] = tw, th
            with up.bind():
                self._begin(tw, th)
                gpu.state.blend_set("NONE")
                self._pass("bloom", self.frame, u, [("srcTex", src), ("addTex", t.texture_color)])
            src, sw, sh_ = up.texture_color, tw, th
        return src


def camera_dict(sim, rig, **extra):
    """Assemble the camera record the renderer needs from the rig and ship."""
    off, r, u, f = rig.pose(sim.ship)
    if sim.exp and rig.mode != "COCKPIT":          # keep outside cameras above the ground
        e = sim.exp
        m = e.rotation()
        p = e.craft.p + m.T @ off
        x, y = e.terrain.to_xy(op.unit(p))
        low = e.terrain.R + e.terrain.height(x, y) + .7 - op.norm(p)
        if low > 0:
            off = off + m @ op.unit(p) * low
    pos = sim.ship_pos + off / 1000.0
    return dict(pos=pos, off=off, r=r, u=u, f=f, fov=rig.fov, mode=rig.mode,
                ly=sim.system.pos_ly + pos / LY, **extra)


def read_pixels(offscreen):
    """RGBA8 offscreen as a (h, w, 4) uint8 array, bottom row first."""
    b = offscreen.texture_color.read()
    b.dimensions = offscreen.width * offscreen.height * 4
    return np.array(b, dtype=np.uint8).reshape(offscreen.height, offscreen.width, 4)


def save_png(offscreen, path):
    save_array(read_pixels(offscreen), path)


def save_array(px, path):
    """Write an RGBA8 (h, w, 4) array, bottom row first, as PNG."""
    import bpy
    px = px.astype(np.float32) / 255
    px[..., 3] = 1
    img = bpy.data.images.new("eh_shot", px.shape[1], px.shape[0])
    img.pixels.foreach_set(px.ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
