"""In-window frame rates for every preset, then a soak: memory and frame time over repeated trips.

    blender EventHorizon.blend --enable-event-simulate --python tests/soak.py -- [soak seconds, default 45]
"""
import json
import os
import sys
import time
import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import configuration as cfg
import main
from optimization import memory_mb
cfg.save_json = lambda *a: None             # never touch the player's settings
main.register()
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
SOAK = float(args[0]) if args else 45
out = {"presets": {}, "soak": []}


def go():
    bpy.ops.event_horizon.start()
    while not (main.running and main.running.ready):
        yield .2
    s = main.running
    s.settings["adaptive_resolution"] = False
    s.mouse = lambda *a: None
    yield 1
    for p in cfg.PRESETS:
        s.set_preset(p)
        yield 1.2
        s.stats.times.clear()
        yield 3
        out["presets"][p] = [round(s.stats.fps, 1), round(s.stats.worst_ms, 1)]
        print("SOAK", p, out["presets"][p], flush=True)
    s.set_preset("HIGH")
    stops = ["Selene", "Rhodan", "The Girdle", "Aurelia"]
    t0, i = time.time(), 0
    while time.time() - t0 < SOAK:
        if not s.sim.warp.active and not s.sim.autopilot.engaged:
            s.sim.nav.select(s.sim.nav.search(stops[i % 4])[0])
            s.sim.command("autopilot")
            s.rig.cycle()
            i += 1
        yield 5
        out["soak"].append([round(time.time() - t0), round(memory_mb()), round(s.stats.fps, 1), round(s.stats.worst_ms, 1), s.sim.ship.ref.name])
        print("SOAK", out["soak"][-1], flush=True)
        if s.error:
            break
    out["error"] = s.error
    with open(os.path.join(ROOT, "tests", "soak_result.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    s.quit = True
    yield 1
    sys.stdout.flush(); os._exit(0)     # a normal quit would replace the user's quit.blend recovery file


g = go()


def step():
    try:
        return next(g)
    except StopIteration:
        return None


bpy.app.timers.register(step, first_interval=1.5)
