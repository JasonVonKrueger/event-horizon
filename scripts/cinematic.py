"""Cinematic stills: Cycles ray traces the ship, the space renderer supplies the scene around it.

    blender -b EventHorizon.blend --python scripts/cinematic.py -- [--shot NAME|all] [--size 3840x2160] [--samples 160] [--save]

Cycles has no way to hold a 12,000 km planet beside a 90 m ship, so the planet, sky and black hole come
from the same shaders as the simulation (CINEMATIC preset). A high-range panorama of that scene lights
the ship in Cycles, together with a sun lamp of the matching direction, colour and size. The two layers
are then composited. --save uses the quicksave position instead of a prepared shot.
"""
import math
import os
import sys
import time

import bpy
import gpu
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import configuration as cfg
import orbital_physics as op
import renderer as rn
import save_system
from camera import CameraRig, CHASE
from simulation import Simulation

# system, body, distance (radii), sun phase, camera elevation, body offset in frame (x, y), ship offset in frame (x, y),
# camera distance (m), ship heading (0 = to frame right, 90 = away), climb, lens. Angles in degrees.
SHOTS = {
    "aurelia": ("helios", "Aurelia", 2.35, 48, 16, (17, -9), (-12, 1), 118, -24, 5, 42),
    "selene_orbit": ("helios", "Selene", 1.75, 62, 8, (-14, -24), (7, 5), 112, 24, 3, 42),
    "seraphine": ("helios", "Seraphine", 5.4, 42, 13, (-9, 3), (13, -6), 150, 52, 4, 42),
    "abyss": ("abyss", "Abyss", 46.0, 60, 8, (11, 3), (-13, -5), 128, -26, 6, 42),
}


def pose(sim, R, spec):
    """Place camera and ship so that the body and the ship take their chosen places in the frame."""
    key, name, radii, phase, lift, body_at, ship_at, dist, heading, climb, lens = spec
    if sim.system.key != key:
        sim._load_system(key)
        sim.ship.ref = sim.system.root
        sim.nav.refresh_markers(True)
    b = sim.system.by_name[name]
    p = sim.states[b][0]
    L = R.lights_at(b)
    s = L[0][0] if L else np.array([1.0, 0, 0])
    pole = b.spin_axis() if b.rings or b.kind == "black_hole" else np.array([0, 0, 1.0])
    side = op.unit(np.cross(pole, s))
    up = np.cross(s, side)
    a, l = math.radians(phase), math.radians(lift)
    d = (s * math.cos(a) + side * math.sin(a)) * math.cos(l) + up * math.sin(l)
    sim.ship.ref, sim.ship.pos, sim.ship.vel = b, d * b.radius * radii, np.zeros(3)
    q = op.quat_matrix(op.quat_look(-d, up))
    tx, ty = (math.tan(math.radians(x)) for x in body_at)
    f = op.unit(-d - q[:, 0] * tx - q[:, 2] * ty)
    c = op.quat_matrix(op.quat_look(f, up))
    r, u = c[:, 0], c[:, 2]
    tx, ty = (math.tan(math.radians(x)) for x in ship_at)
    off = -dist * (f + r * tx + u * ty)
    h, k = math.radians(heading), math.radians(climb)
    sim.ship.q = op.quat_look(r * math.cos(h) * math.cos(k) + f * math.sin(h) * math.cos(k) + u * math.sin(k), u)
    sim.ship.throttle = .8
    pos = sim.ship_pos + off / 1000
    return dict(pos=pos, off=off, r=r, u=u, f=f, fov=math.radians(lens), mode=CHASE, ly=sim.system.pos_ly + pos / rn.LY)


def panorama(sim, R, cam, m, n=1024):
    """Linear light arriving at the ship, resampled to Blender's equirectangular layout in ship space."""
    f = rn.Uniform(rn.FRAME_ROWS)
    c = dict(cam, pos=sim.ship_pos)
    R.pool_i = 0
    R.frame_block(f, c, n, n // 2, True)
    f.push()
    t = R.target("pano", n, n // 2)
    with t.bind():
        R._begin(n, n // 2)
        gpu.state.blend_set("NONE")
        R._pass("sky_view", f, tex=[("skyTex", R.sky.texture_color)])
        R.draw_bodies(f, c, env=True)
        px = gpu.state.active_framebuffer_get().read_color(0, 0, n, n // 2, 4, 0, "FLOAT")
    px.dimensions = n * n // 2 * 4
    src = np.array(px, np.float32).reshape(n // 2, n, 4)
    v, u = np.mgrid[0:n // 2, 0:n]
    th, la = ((u + .5) / n - .5) * 2 * math.pi, ((v + .5) / (n // 2) - .5) * math.pi
    d = np.stack([-np.cos(th) * np.cos(la), np.sin(th) * np.cos(la), np.sin(la)], -1) @ m.T      # ship to world
    su = ((np.arctan2(d[..., 0], d[..., 1]) / (2 * math.pi) + .5) * n).astype(int) % n
    sv = np.clip(((np.arcsin(np.clip(d[..., 2], -1, 1)) / math.pi + .5) * (n // 2)).astype(int), 0, n // 2 - 1)
    out = np.nan_to_num(src[sv, su])
    out[..., 3] = 1
    return out


def setup_cycles(sim, R, cam, m, w, h, samples):
    sc = bpy.context.scene
    for c in bpy.data.collections:
        c.hide_render = c.name != "Spacecraft Exterior" and not any(k.name == "Spacecraft Exterior" for k in c.children_recursive)
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    cy.samples, cy.use_denoising, cy.use_adaptive_sampling = samples, True, True
    cy.max_bounces = 6
    pref = bpy.context.preferences.addons["cycles"].preferences            # this background process only; never saved
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            pref.compute_device_type = kind
        except TypeError:
            continue
        pref.refresh_devices()
        if any(d.type == kind for d in pref.devices):
            for d in pref.devices:
                d.use = d.type == kind
            cy.device = "GPU"
            break
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.film_transparent = True
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = "PNG", "RGBA", "16"
    vs = sc.view_settings
    vs.view_transform, vs.look, vs.exposure = "AgX", "AgX - Medium High Contrast", math.log2(max(R.exposure, 1e-3))
    # World panorama
    n = 1024
    img = bpy.data.images.new("eh_pano", n, n // 2, float_buffer=True)
    img.colorspace_settings.name = "Linear Rec.709"
    img.pixels.foreach_set(panorama(sim, R, cam, m, n).ravel())
    img.pack()
    nt = sc.world.node_tree
    bg = next(k for k in nt.nodes if k.type == "BACKGROUND")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = img
    nt.links.new(env.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = 1.6                                         # same fill gain as the real-time ship shader, halved
    # Sun
    sun = bpy.data.objects["EH_Sun"]
    L = R.ship_lights
    if L and R.ship_sun[0] > 0:
        from mathutils import Vector
        d = m.T @ L[0][0]
        sun.rotation_euler = Vector(d).to_track_quat("Z", "Y").to_euler()
        sun.data.energy = math.pi * L[0][1] * R.ship_sun[0]
        sun.data.color = [float(x) for x in L[0][2] * R.ship_sun[1]]
        sun.data.angle = 2 * L[0][3] if L[0][3] < .5 else .5
    else:
        sun.data.energy = 0
    # Camera, in ship space (the ship object sits at the origin)
    from mathutils import Matrix
    co = sc.camera
    rot = np.stack([m.T @ cam["r"], m.T @ cam["u"], -(m.T @ cam["f"])], 1)
    mat = Matrix([[float(x) for x in row] for row in rot]).to_4x4()
    mat.translation = [float(x) for x in m.T @ cam["off"]]
    co.matrix_world = mat
    co.data.sensor_fit = "VERTICAL"
    co.data.angle_y = cam["fov"]
    co.data.clip_start, co.data.clip_end = .5, 5000


def load_px(path):
    im = bpy.data.images.load(path)
    im.colorspace_settings.name = "Non-Color"
    a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(im.size[1], im.size[0], 4)
    bpy.data.images.remove(im)
    return a


def render(name, w, h, samples, use_save=False):
    t0 = time.time()
    sim = Simulation()
    R = rn.Renderer(sim, "CINEMATIC")
    rig = CameraRig(sim.settings["fov_deg"])
    rig.mode = CHASE
    spec = SHOTS.get(name)
    if use_save:
        save_system.load(sim)
        rig.update(sim.ship, 1.0)
        cam = rn.camera_dict(sim, rig)
    else:
        cam = pose(sim, R, spec)
    # Settle the exposure at small size, then draw the 4K background once. Supersampling 2x is the preset's own.
    for _ in range(4):
        R.render(cam, 640, 360, dt=10, ship=False)
    R.draw_ship = lambda *a: type("T", (), {"texture_color": R.black})       # keep the plume, leave the hull to Cycles
    space = rn.read_pixels(R.render(cam, w, h, dt=1e-4, ship=True)).astype(np.float32) / 255
    del R.draw_ship
    m = op.quat_matrix(sim.ship.q)
    setup_cycles(sim, R, cam, m, w, h, samples)
    folder = os.path.join(cfg.ROOT, "renders", "cinematic")
    os.makedirs(folder, exist_ok=True)
    layer = os.path.join(folder, f"_{name}_ship.png")
    bpy.context.scene.render.filepath = layer
    t1 = time.time()
    bpy.ops.render.render(write_still=True)
    ship = load_px(layer)
    os.remove(layer)
    a = ship[..., 3:]
    out = space.copy()
    out[..., :3] = space[..., :3] * (1 - a) + ship[..., :3] * a             # Image pixels are straight alpha
    path = os.path.join(folder, name + ".png")
    rn.save_array(np.clip(out * 255 + .5, 0, 255).astype(np.uint8), path)
    print(f"CINEMATIC {name}: {w}x{h}, space {t1 - t0:.1f} s, Cycles {time.time() - t1:.1f} s, exposure {R.exposure:.2f}, ship covers {float(a.mean()) * 100:.1f}% -> {path}", flush=True)


def main():
    gpu.init()
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

    def opt(k, d):
        return args[args.index(k) + 1] if k in args else d
    w, h = (int(x) for x in opt("--size", "3840x2160").split("x"))
    n = int(opt("--samples", "160"))
    if "--save" in args:
        render("quicksave", w, h, n, True)
        return
    shot = opt("--shot", "all")
    names = list(SHOTS) if shot == "all" else [shot]
    if shot != "all" and shot not in SHOTS:
        sys.exit(f"Unknown shot {shot}. Choose from: {', '.join(SHOTS)}")
    for s in names:
        render(s, w, h, n)


if __name__ == "__main__":
    main()
