"""GPU frame times per preset and place, one after another, at a fixed size without vsync.

    blender -b --factory-startup --python tests/benchmark.py -- [WIDTHxHEIGHT]
"""
import json
import os
import sys
import time
import gpu
gpu.init()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import configuration as cfg
import hud
import orbital_physics as op
import renderer as rn
from camera import CameraRig
from optimization import memory_mb
from simulation import Simulation

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
W, H = (int(x) for x in (args[0] if args else "1920x1080").split("x"))
sim = Simulation()
rig = CameraRig(68)
H_ = hud.Hud(sim)
PLACES = {"Aurelia": ("helios", "Aurelia", 2.0), "Selene low": ("helios", "Selene", 1.1), "Seraphine rings": ("helios", "Seraphine Ring Plane", 0),
          "Ignis": ("nyx", "Ignis", 2.0), "Abyss": ("abyss", "Abyss", 30.0), "Veil nebula": ("nyx", None, 0)}
out = {}
for preset in cfg.PRESETS:
    R = rn.Renderer(sim, preset)
    row = {}
    for place, (key, name, radii) in PLACES.items():
        if sim.system.key != key:
            sim._load_system(key)
            sim.ship.ref = sim.system.root
            sim.nav.refresh_markers(True)
        if name:
            b = next(x for x in sim.system.bodies if x.name == name)
            L = R.lights_at(b)
            s = L[0][0] if L else np.array([1.0, 0, 0])
            sim.ship.ref = b
            sim.ship.pos = op.unit(s + np.array([.3, .5, .35])) * (b.radius * radii if radii else max(b.radius, 1) * 1.0 + 18)
        else:
            veil = next(n for n in sim.universe.nebulae if "Veil" in n.name)
            sim.ship.ref = sim.system.root
            sim.ship.pos = (veil.pos_ly - sim.system.pos_ly) * cfg.LY * .8
        sim.ship.vel = np.zeros(3)
        sim.ship.q = op.quat_look(-sim.ship.pos, [0, 0, 1])
        sim.rocks.clear()
        for _ in range(12):
            sim.rocks.update(sim)
        cam = rn.camera_dict(sim, rig)
        n = 40 if preset != "CINEMATIC" else 10
        for i in range(n + 8):
            if i == 8:
                rn.read_pixels(o)           # finish queued work before timing
                t = time.perf_counter()
            H_.draw_mfd(R)
            o = R.render(cam, W, H, dt=.1)
            with o.bind():
                gpu.state.viewport_set(0, 0, W, H)
                H_.draw(cam, W, H, R)
        rn.read_pixels(o)
        row[place] = round((time.perf_counter() - t) / n * 1000, 2)
    out[preset] = row
    print("BENCH", preset, row, f"{memory_mb():.0f} MB", flush=True)
json.dump({"size": [W, H], "ms": out}, open(os.path.join(ROOT, "tests", "benchmark_result.json"), "w"), indent=1)
