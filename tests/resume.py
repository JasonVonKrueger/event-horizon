"""Save, quit Blender, start it again and resume. Run twice; uses its own save slot, not the player's.

    blender EventHorizon.blend --enable-event-simulate --python tests/resume.py -- write
    blender EventHorizon.blend --enable-event-simulate --python tests/resume.py -- read

"read" starts the way a player does from inside Blender: it runs the START_EVENT_HORIZON.py text block.
"""
import json
import os
import sys
import time
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import save_system
mode = sys.argv[sys.argv.index("--") + 1]
SLOT, EXPECT = "resume_test", os.path.join(ROOT, "saves", "resume_test_expected.json")
bad = 0


def check(name, ok, note=""):
    global bad
    bad += not ok
    print("RESUME", "PASS" if ok else "FAIL", name, note, flush=True)


def wait(s, cond, limit):
    t = time.time()
    while not cond() and time.time() - t < limit:
        yield .1
    return cond()


def go():
    import main
    if mode == "write":
        main.register()
    else:
        with open(os.path.join(ROOT, "scripts", "project_setup.py")) as fh:
            assert "START_EVENT_HORIZON.py" in fh.read()
        exec(compile(bpy.data.texts["START_EVENT_HORIZON.py"].as_string(), os.path.join(bpy.data.filepath, "START_EVENT_HORIZON.py"), "exec"), {"__name__": "__main__"})
        check("start text block registers the start operator", hasattr(bpy.types, "EVENT_HORIZON_OT_start"))
    yield 2
    if not main.running:
        bpy.ops.event_horizon.start()
    yield from wait(None, lambda: main.running and main.running.ready, 30)
    s = main.running
    check("session starts", bool(s and s.ready))
    s.mouse = lambda *a: None
    sim = s.sim
    if mode == "write":
        sim.nav.select(sim.nav.search("Selene")[0])
        sim.command("autopilot")
        yield from wait(s, lambda: sim.ship.ref.name == "Selene" and sim.ship.coasting, 60)
        check("reached lunar orbit", sim.ship.coasting)
        save_system.save(sim, SLOT)
        d = save_system.state_dict(sim)
        json.dump(d, open(EXPECT, "w"))
        check("saved", save_system.exists(SLOT))
    else:
        want = json.load(open(EXPECT))
        check("fresh session differs", sim.ship.ref.name != want["ship"]["ref"], sim.ship.ref.name)
        save_system.load(sim, SLOT)
        got = save_system.state_dict(sim)
        for k in ("time", "system", "ship", "flight", "warp", "target", "discoveries"):
            check(f"{k} restored", got[k] == want[k])
        yield 4
        r = float(np.linalg.norm(sim.ship.pos)) / float(np.linalg.norm(want["ship"]["pos"]))
        check("orbit continues", sim.ship.coasting and abs(r - 1) < 1e-3, f"radius ratio {r:.6f}")
        check("no error", not s.error, str(s.error or ""))
        os.remove(EXPECT)
        os.remove(os.path.join(save_system.SAVES, SLOT + ".json"))
    print("RESUME DONE", mode, "failures:", bad, flush=True)
    s.quit = True
    yield 1
    sys.stdout.flush(); os._exit(0)     # a normal quit would replace the user's quit.blend recovery file


g = go()


def step():
    try:
        return next(g)
    except StopIteration:
        return None
    except Exception:
        import traceback
        traceback.print_exc()
        print("RESUME FAIL exception", flush=True)
        sys.stdout.flush(); os._exit(0)     # a normal quit would replace the user's quit.blend recovery file


bpy.app.timers.register(step, first_interval=1.5)
