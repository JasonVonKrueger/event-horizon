"""Interactive test in a real Blender window, driven by simulated keyboard and mouse events.

    blender EventHorizon.blend --enable-event-simulate --python tests/play.py -- <outdir> [preset] [destination | land BODY]

Every step goes through Blender's own event queue and the modal operator, exactly as for a player.
"""
import json
import os
import sys
import time
import bpy
import gpu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
args = sys.argv[sys.argv.index("--") + 1:]
out = os.path.abspath(args[0])
os.makedirs(out, exist_ok=True)
import save_system
SAVE = os.path.join(save_system.SAVES, "quicksave.json")
kept = open(SAVE, encoding="utf-8").read() if os.path.exists(SAVE) else None      # the player's own save is put back afterwards
import main
main.register()

# Count frames in which the reference body is in plain view but its surface was not drawn.
watch = {"frames": 0, "missing": 0}
_present = main.Session._present


def present(self, out_, w, h):
    sim, R = self.sim, self.renderer
    b = sim.ship.ref
    if self.ready and b.kind in ("planet", "moon") and not sim.warp.cruising:
        v = sim.states[b][0] - R.cam["pos"]
        x, y, front = self.hud.project(v) if hasattr(self.hud, "cam") else (0, 0, False)
        t = R.targets["scene"]
        px, py = int(x / w * t.width), int(y / h * t.height)
        if front and 0 < px < t.width - 1 and 0 < py < t.height - 1:
            with t.bind():
                a = gpu.state.active_framebuffer_get().read_color(px, py, 1, 1, 4, 0, "FLOAT")[0][0][3]
            watch["frames"] += 1
            watch["missing"] += a < .9
    _present(self, out_, w, h)


main.Session._present = present
wm = bpy.context.window_manager
wm.eh_preset = args[1] if len(args) > 1 else "HIGH"
leg = " ".join(args[2:])
log, results, perf = [], [], {}
NAMES = {" ": "SPACE", "/": "SLASH"}


def say(*a):
    print("PLAY", *a, flush=True)


def win():
    return bpy.context.window_manager.windows[0]


def area():
    a = max((a for a in win().screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
    return a, next(r for r in a.regions if r.type == "WINDOW")


pos = [0, 0]


def ev(t, v="PRESS", x=None, y=None, ch=None):
    if x is not None:
        pos[:] = int(x), int(y)
    kw = {"unicode": ch} if ch and v == "PRESS" else {}
    win().event_simulate(type=t, value=v, x=pos[0], y=pos[1], **kw)


def tap(t, ch=None):
    ev(t, "PRESS", ch=ch)
    ev(t, "RELEASE")


def check(name, ok, info=""):
    results.append((name, bool(ok), str(info)))
    say("PASS" if ok else "FAIL", name, info)


quiet = [0.0]


def shot(name):
    with bpy.context.temp_override(window=win()):
        bpy.ops.screen.screenshot(filepath=os.path.join(out, name + ".png"))
    quiet[0] = time.perf_counter() + .4


def S():
    return main.running


def measure(name):
    s = S()
    perf[name] = dict(fps=round(s.stats.fps, 1), worst_ms=round(s.stats.worst_ms, 1), scale=s.renderer.resolution_scale, mb=round(s.memory[0]))
    say("PERF", name, perf[name])


def until(cond, limit):
    t = time.time()
    while not cond():
        if time.time() - t > limit:
            return False
        yield .1
    return True


def play():
    a, _ = area()
    before = (a.spaces.active.overlay.show_overlays, a.spaces.active.shading.type, a.spaces.active.show_region_header, win().screen.show_fullscreen)
    bpy.ops.event_horizon.start()
    ok = yield from until(lambda: S() and S().ready, 25)
    check("starts and compiles every shader", ok)
    s = S()
    sim = s.sim
    a, r = area()
    ev("MOUSEMOVE", "NOTHING", r.x + r.width / 2, r.y + r.height / 2)
    yield 4
    measure("cockpit, Aurelia")
    shot("01_start")
    if leg.startswith("land "):
        yield from expedition(s, leg[5:])
        return
    if leg:
        yield from tour(s, leg)
        return
    # Flight
    ev("W")
    yield 2
    check("W accelerates", sim.ship.speed > .05, f"{sim.ship.speed:.3f} km/s")
    ev("W", "RELEASE")
    v0 = sim.ship.speed
    ev("SPACE")
    yield 2
    ev("SPACE", "RELEASE")
    check("Space brakes", sim.ship.speed < v0 * .01, f"{v0:.0f} to {sim.ship.speed:.2f} km/s")
    q = sim.ship.q.copy()
    ev("Q")
    yield .5
    ev("Q", "RELEASE")
    check("Q rolls", abs(q @ sim.ship.q) < .999)
    yield 1
    q = sim.ship.q.copy()
    x0, y0 = pos
    for i in range(8):
        ev("MOUSEMOVE", "NOTHING", x0 + 12 * (i + 1), y0)
        yield .02
    yield .4
    check("mouse steers", abs(q @ sim.ship.q) < .9999, f"{abs(q @ sim.ship.q):.6f}")
    # Destination by search, then autopilot
    tap("SLASH", "/")
    yield .2
    check("search opens", s.hud.search == "")
    for ch in "selene":
        tap(ch.upper(), ch)
        yield .05
    yield .3
    shot("02_search")
    tap("RET")
    yield .3
    check("search selects Selene", sim.nav.target and sim.nav.target.name == "Selene")
    tap("P")
    ok = yield from until(lambda: sim.warp.state == "COUNTDOWN" or sim.warp.cruising, 25)
    check("warp sequence reaches countdown", ok, sim.warp.state)
    shot("03_countdown")
    ok = yield from until(lambda: sim.warp.cruising, 6)
    t = time.time()
    yield 3
    shot("04_warp")
    measure("warp")
    ok = yield from until(lambda: not sim.warp.active, 40)
    check("warp to the moon completes", ok, f"{time.time() - t:.1f} s")
    shot("05_arrival")
    ok = yield from until(lambda: sim.ship.coasting and sim.autopilot.mode is None, 60)
    import orbital_physics as op
    el = op.orbit_elements(sim.ship.pos, sim.ship.vel, sim.ship.ref.mu)
    check("lunar orbit established", ok and sim.ship.ref.name == "Selene" and el[1] < .02 and el[2] > sim.ship.ref.radius, f"e={el[1]:.4f} periapsis alt {el[2] - sim.ship.ref.radius:.0f} km")
    yield 2
    shot("06_orbit")
    measure("lunar orbit")
    # Views and interface
    tap("C")
    yield 2.5
    check("C selects chase", s.rig.mode == "CHASE")
    shot("07_chase")
    measure("chase")
    tap("C")
    yield .3
    p = s.rig.free_pos.copy()
    ship_v = sim.ship.vel.copy()
    ev("D")
    yield .6
    ev("D", "RELEASE")
    check("free camera flies without moving the ship", abs(s.rig.free_pos - p).max() > 3 and sim.ship.coasting)
    tap("C")
    tap("H")
    yield .4
    check("H hides the interface", not s.hud.visible)
    shot("08_no_hud")
    tap("H")
    tap("M")
    yield .6
    check("M opens the map", s.hud.map == "SYSTEM")
    shot("09_map")
    x, y0_, x1, y1, o = next(q for q in s.hud.map_rows if q[4].name == "Goliath")
    ev("MOUSEMOVE", "NOTHING", r.x + (x + x1) / 2, r.y + (y0_ + y1) / 2)
    ev("LEFTMOUSE")
    ev("LEFTMOUSE", "RELEASE")
    yield .3
    check("map click selects", sim.nav.target.name == "Goliath")
    tap("TWO")
    yield .4
    check("star map", s.hud.map == "STARS")
    tap("M")
    yield .2
    # Save, move, load
    tap("F5")
    yield .4
    check("F5 writes a save", os.path.exists(SAVE) and json.load(open(SAVE))["ship"]["ref"] == "Selene")
    sp = sim.ship.pos.copy()
    ev("W")
    yield 1.5
    ev("W", "RELEASE")
    d1 = op.norm(sim.ship.pos - sp)
    tap("F9")
    yield .15
    d2 = op.norm(sim.ship.pos - sp)
    check("F9 restores the position", d2 < d1 * .5 and sim.nav.target.name == "Goliath", f"{d1:.1f} km, then {d2:.2f} km")
    n = len(os.listdir(os.path.join(ROOT, "renders", "previews"))) if os.path.isdir(os.path.join(ROOT, "renders", "previews")) else 0
    tap("F12")
    yield 4
    files = sorted(f for f in os.listdir(os.path.join(ROOT, "renders", "previews")) if f.startswith("capture_"))
    check("F12 writes a 4K image", len(os.listdir(os.path.join(ROOT, "renders", "previews"))) == n + 1)
    if files:
        os.replace(os.path.join(ROOT, "renders", "previews", files[-1]), os.path.join(out, "10_capture.png"))
    if watch["frames"]:
        check("planet surface present in every frame", watch["missing"] == 0, watch)
    # Pause and exit through the menu
    tap("ESC")
    yield .5
    t0 = sim.t
    yield .5
    check("Esc pauses", s.hud.paused and sim.t == t0)
    shot("11_pause")
    x, y0_, x1, y1, _ = next(q for q in s.hud.menu_rows if q[4] == "exit")
    ev("MOUSEMOVE", "NOTHING", r.x + (x + x1) / 2, r.y + (y0_ + y1) / 2)
    ev("LEFTMOUSE")
    ev("LEFTMOUSE", "RELEASE")
    yield 1.5
    a, _ = area()
    after = (a.spaces.active.overlay.show_overlays, a.spaces.active.shading.type, a.spaces.active.show_region_header, win().screen.show_fullscreen)
    check("exit restores Blender", S() is None and before == after, (before, after))
    shot("12_blender_restored")


def tour(s, name):
    """Fly to a destination by search and autopilot, as a player would."""
    sim = s.sim
    tap("SLASH", "/")
    yield .2
    for ch in name:
        tap("SPACE" if ch == " " else ch.upper(), ch)
        yield .03
    yield .2
    tap("RET")
    yield .2
    target = sim.nav.target
    check(f"search finds {name}", target is not None, target and target.name)
    tap("P")
    ok = yield from until(lambda: sim.warp.cruising, 30)
    t = time.time()
    yield 6
    shot(name + "_warp")
    measure("warp to " + name)
    ok = yield from until(lambda: not sim.warp.active, 150)
    check(f"arrives at {target.name}", ok, f"{time.time() - t:.0f} s in warp, now at {sim.ship.ref.name} in {sim.system.name}, {sim.altitude:.4g} km")
    yield 4
    shot(name + "_arrival")
    measure(target.name)
    tap("C")
    yield 3
    shot(name + "_chase")
    measure(target.name + " chase")
    tap("C")
    tap("C")
    if watch["frames"]:
        check("planet surface present in every frame", watch["missing"] == 0, watch)


def expedition(s, name):
    """From orbit to the ground, a drive, and back aboard, all with the keyboard."""
    import numpy as np
    import orbital_physics as op
    sim = s.sim
    b = next(o for n, o in sim.system.by_name.items() if n.lower() == name)
    d = op.unit([.5, .8, .33])
    sim.ship.ref, sim.ship.pos = b, d * b.safe_distance
    sim.ship.vel = op.unit(np.cross([0, 0, 1.0], d)) * op.circular_velocity(b.mu, b.safe_distance)
    sim.ship.coasting = True
    yield 1
    gaps, last, draw = [], [None], s.draw

    def timed(w, h):                                        # waits between frames, without those caused by screenshots
        now = time.perf_counter()
        if last[0] and now > quiet[0]:
            gaps.append(now - last[0])
        last[0] = now
        draw(w, h)
    s.draw = timed

    def part(label):
        measure(label)
        g = sorted(gaps) or [0]
        perf[label]["frame_ms"] = [round(1000 * g[min(len(g) - 1, int(len(g) * k))]) for k in (.5, .95, .99, 1)]
        gaps.clear()
        say("FRAME ms: median, 95 %, 99 %, longest", label, perf[label]["frame_ms"], len(g))
    shot(name + "_1_orbit")
    part("orbit")
    tap("L")
    yield 1
    e = sim.exp
    check("L releases the lander", e and sim.ship.craft == "lander" and s.rig.of == "lander")
    yield 1.5
    shot(name + "_2_released")
    part("released")
    tap("P")
    ok = yield from until(lambda: e.agl < 30000, 90)
    shot(name + "_3_descent")
    part("high descent")
    ok = yield from until(lambda: e.agl < 300, 60)
    shot(name + "_4_low")
    part("low descent")
    tap("C")
    ok = yield from until(lambda: e.agl < 9, 40)
    shot(name + "_5_flare")
    ok = yield from until(lambda: e.landed or sim.destroyed, 40)
    check("lands by itself", e.landed and not sim.destroyed, f"slope {e.incline:.1f} deg, hull {e.lander.integrity:.2f}")
    yield 1
    shot(name + "_6_landed")
    part("landed, chase")
    tap("L")
    yield 1.5
    check("L brings out the rover", sim.ship.craft == "rover")
    ev("W")
    yield 5
    shot(name + "_7_drive")
    check("W drives", op.norm(e.rover.v) > 3, f"{op.norm(e.rover.v) * 3.6:.0f} km/h, {e.rover.odometer:.0f} m")
    h = e.heading
    ev("D")
    yield 1.5
    ev("D", "RELEASE")
    turned = (e.heading - h + 180) % 360 - 180
    check("D steers right", 5 < turned < 170, f"{turned:.0f} deg")
    part("driving, chase")
    tap("C")
    tap("C")
    yield 3
    shot(name + "_8_seat")
    part("driving, seat")
    y = s.rig.yaw
    x0, y0 = pos
    for i in range(6):
        ev("MOUSEMOVE", "NOTHING", x0 - 10 * (i + 1), y0)
        yield .03
    check("mouse looks around", s.rig.yaw > y + .02, f"{s.rig.yaw - y:.2f}")
    ev("W", "RELEASE")
    ev("SPACE")
    ok = yield from until(lambda: e.rover.fixed, 15)
    ev("SPACE", "RELEASE")
    check("Space stops and parks", ok)
    tap("F5")
    yield .5
    p = e.rover.p.copy()
    tap("F9")
    yield 1.5
    e = sim.exp
    check("save and load on the ground", e and e.driving and op.norm(e.rover.p - p) < .3)
    e._stand(e.rover, *(v + 6 for v in e.terrain.to_xy(op.unit(e.lander.p))), op.quat_matrix(e.rover.b)[:, 1])
    yield .5
    shot(name + "_9_home")
    tap("L")
    yield .5
    check("L boards the lander", not e.driving)
    gaps.clear()
    tap("O")
    yield 8
    shot(name + "_10_ascent")
    ok = yield from until(lambda: sim.exp is None or op.norm(e.lander.pos - e.mother.pos) < .16, 90)
    shot(name + "_11_meridian")
    ok = yield from until(lambda: sim.exp is None, 40)
    check("docks with the Meridian", ok and sim.ship.craft == "" and not sim.destroyed)
    part("return")
    yield 1
    shot(name + "_12_aboard")
    if watch["frames"]:
        check("planet surface present in every frame", watch["missing"] == 0, watch)


gen = play()


def step():
    try:
        s = S()
        if s and s.error:
            raise RuntimeError(s.error)
        return next(gen)
    except StopIteration:
        pass
    except Exception as e:
        import traceback
        traceback.print_exc()
        results.append(("script", False, repr(e)))
    if kept is not None:
        open(SAVE, "w", encoding="utf-8").write(kept)
    elif os.path.exists(SAVE):
        os.remove(SAVE)
    bad = [r for r in results if not r[1]]
    json.dump({"results": results, "perf": perf}, open(os.path.join(out, f"play_{leg or 'main'}.json"), "w"), indent=1)
    say(f"DONE {len(results) - len(bad)}/{len(results)} passed")
    sys.stdout.flush(); os._exit(0)     # a normal quit would replace the user's quit.blend recovery file


bpy.app.timers.register(step, first_interval=2.0)
