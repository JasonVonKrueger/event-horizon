"""Headless render probe: blender -b --factory-startup --python tests/shot.py -- <outdir> <W> <H> <preset> <shot>...

Runs with a real GPU context, so shader errors and timings are genuine.
"""
import math
import os
import sys
import time
import numpy as np
import gpu
gpu.init()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import orbital_physics as op
from simulation import Simulation
from camera import CameraRig
import renderer as rn

out, W, H, preset, *shots = sys.argv[sys.argv.index("--") + 1:]
W, H = int(W), int(H)
sim = Simulation()
R = rn.Renderer(sim, preset)
import hud as hud_mod
HUD = hud_mod.Hud(sim)


def view(name, radii, phase=60, lift=12, aim=0.0, fov=50, system=None, roll_up=None):
    """Camera dict looking at a body from *radii* away at a given sun phase angle."""
    if system and sim.system.key != system:
        sim._load_system(system)
        sim.ship.ref = sim.system.root
        sim.nav.refresh_markers(True)
    b = sim.system.by_name[name]
    p = sim.states[b][0]
    L = R.lights_at(b)
    s = L[0][0] if L else np.array([1.0, 0, 0])
    side = op.unit(np.cross([0, 0, 1.0], s))
    up = np.cross(s, side)
    a, l = math.radians(phase), math.radians(lift)
    d = (s * math.cos(a) + side * math.sin(a)) * math.cos(l) + up * math.sin(l)
    pos = p + d * b.radius * radii
    sim.ship.ref = b
    sim.ship.pos = pos - p
    f = op.unit(-d + side * aim)
    m = op.quat_matrix(op.quat_look(f, up if roll_up is None else roll_up))
    sim.ship.q = op.quat_look(f, up)
    return dict(pos=pos, off=np.zeros(3), r=m[:, 0], u=m[:, 2], f=m[:, 1], fov=math.radians(fov), mode="NONE",
                ly=sim.system.pos_ly + pos / rn.LY)


exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "shots.py")).read())

for s in shots:
    t = time.time()
    cam, ship = SHOTS[s]()
    for _ in range(3):
        o = R.render(cam, W, H, dt=10, ship=ship)
    rn.read_pixels(o)
    first = time.time() - t
    n, t = 12, time.time()
    for _ in range(n):
        o = R.render(cam, W, H, ship=ship)
    rn.read_pixels(o)
    ms = (time.time() - t) / n * 1000
    if s in HUD_SHOTS:
        HUD_SHOTS[s]()
        HUD.screens.full = True
        HUD.draw_mfd(R)
        o = R.render(cam, W, H, ship=ship)
        with o.bind():
            gpu.state.viewport_set(0, 0, W, H)
            HUD.draw(cam, W, H, R)
        HUD.map = None; HUD.paused = HUD.show_help = False
    rn.save_png(o, os.path.join(out, s + ".png"))
    print(f"SHOT {s}: {ms:.1f} ms/frame (setup {first:.1f}s) exposure {R.exposure:.2f} bodies {R.drawn}")
