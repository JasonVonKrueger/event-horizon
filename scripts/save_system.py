"""Save and restore the complete simulation state as readable JSON."""
import json
import os
import time
import numpy as np
from configuration import SAVES
from expedition import Expedition
from navigation import Waypoint

VERSION = 1


def state_dict(sim):
    s, w, nav = sim.exp.mother if sim.exp else sim.ship, sim.warp, sim.nav
    if w.active:
        raise RuntimeError("Cannot save during a warp sequence")
    t = nav.target
    return {
        "version": VERSION, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "time": sim.t, "elapsed": sim.elapsed, "system": sim.system.key,
        "ship": {"ref": s.ref.name, "pos": s.pos.tolist(), "vel": s.vel.tolist(), "q": s.q.tolist(),
                 "omega": s.omega.tolist(), "coasting": s.coasting, "integrity": s.integrity, "accel_scale": s.accel_scale},
        "flight": {"assisted": sim.flight.assisted},
        "warp": {"factor": w.factor, "smart": w.smart},
        "target": None if t is None else ({"waypoint": [t.ref.name, t.offset.tolist(), t.name]} if type(t) is Waypoint
                                          else {"key": getattr(t, "key", None), "name": t.name}),
        "expedition": sim.exp.state() if sim.exp else None,
        "history": nav.history, "discoveries": sim.discoveries,
    }


def save(sim, name="quicksave"):
    """Write atomically, so an interrupted save never destroys the previous one."""
    os.makedirs(SAVES, exist_ok=True)
    path = os.path.join(SAVES, name + ".json")
    data = state_dict(sim)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    os.replace(path + ".tmp", path)
    return path


def exists(name="quicksave"):
    return os.path.exists(os.path.join(SAVES, name + ".json"))


def load(sim, name="quicksave"):
    with open(os.path.join(SAVES, name + ".json"), encoding="utf-8") as fh:
        d = json.load(fh)
    if d.get("version") != VERSION:
        raise ValueError(f"Unsupported save version {d.get('version')}")
    sim._end_expedition()
    sim.warp.reset()
    sim.autopilot.mode = None
    sim.destroyed = None
    sim.time_index = 0
    sim.t, sim.elapsed = d["time"], d["elapsed"]
    sim._load_system(d["system"])
    s, sd = sim.ship, d["ship"]
    s.ref = sim.system.by_name[sd["ref"]]
    s.pos, s.vel, s.q, s.omega = (np.array(sd[k], float) for k in ("pos", "vel", "q", "omega"))
    s.coasting, s.integrity, s.accel_scale = sd["coasting"], sd["integrity"], sd["accel_scale"]
    sim.flight.assisted = d["flight"]["assisted"]
    sim.warp.factor, sim.warp.smart = d["warp"]["factor"], d["warp"]["smart"]
    sim.nav.history = [tuple(h) for h in d["history"]]
    sim.discoveries = d["discoveries"]
    sim.nav.refresh_markers(True)
    t = d["target"]
    sim.nav.target = None
    if t and "waypoint" in t:
        ref, off, nm = t["waypoint"]
        sim.nav.target = Waypoint(sim.system.by_name[ref], np.array(off), nm)
    elif t:
        sim.nav.target = sim.system.by_name.get(t["name"]) or next((m for m in sim.nav.markers if m.key == t["key"]), None)
    sim.save_checkpoint()
    if d.get("expedition"):
        Expedition.restore(sim, d["expedition"], sim.threaded)
        e = sim.exp
        sim.nav.target = sim.nav.target or e.marks["lander" if e.driving else "ship"]
