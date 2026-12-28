"""Target selection, search, waypoints, history and target information."""
import math
import numpy as np
import orbital_physics as op
from configuration import LY, fmt_distance, fmt_speed, fmt_time


class Navigation:
    def __init__(self, sim):
        self.sim = sim
        self.target = None          # Body, SystemMarker, NebulaMarker or Waypoint
        self.history = []           # [(system key, body name)]
        self.markers = []
        self._markers_at = None
        self._cycle = -1

    # -- geometry ------------------------------------------------------------
    def vector_to(self, obj):
        """km vector from the ship to *obj*."""
        s = self.sim
        if hasattr(obj, "pos_ly"):
            return (obj.pos_ly - s.system.pos_ly) * LY - s.ship_pos
        if isinstance(obj, Waypoint):
            return s.states[obj.ref][0] + obj.offset - s.ship_pos
        return s.states[obj][0] - s.ship_pos

    def distance(self, obj):
        return op.norm(self.vector_to(obj))

    def relative_velocity(self, obj):
        if hasattr(obj, "pos_ly"):
            return np.zeros(3)
        if hasattr(obj, "ship"):                    # another craft
            return self.sim.ship.vel - obj.ship.vel
        ref = obj.ref if isinstance(obj, Waypoint) else obj
        return self.sim.ship_vel - self.sim.states[ref][1]

    def refresh_markers(self, force=False):
        p = self.sim.pos_ly
        if force or self._markers_at is None or op.norm(p - self._markers_at) > 3.0:
            self.markers = self.sim.universe.markers(p)
            self._markers_at = p.copy()

    def candidates(self):
        """Everything selectable, nearest first."""
        far = [m for m in self.markers if m.key != self.sim.system.key]
        near = list(self.sim.system.selectable)
        if self.sim.deep_space:
            near = near[:1]
        e = self.sim.exp
        crafts = [m for m in e.marks.values() if m.ship is not self.sim.ship] if e else []
        return crafts + sorted(near, key=self.distance) + sorted(far, key=self.distance)

    # -- selection -------------------------------------------------------------
    def select(self, obj):
        self.target = obj

    def select_reticle(self, forward, cone_deg=9.0):
        """Pick the object nearest the reticle, allowing for its apparent size."""
        best, score = None, math.radians(cone_deg)
        for o in self.candidates():
            v = self.vector_to(o)
            d = op.norm(v)
            if d <= 0:
                continue
            ang = math.acos(max(-1, min(1, float(v @ forward) / d)))
            size = math.asin(min(1.0, o.radius / d)) if o.radius else 0.0
            pen = 0.03 if hasattr(o, "pos_ly") else 0.0
            a = max(0.0, ang - size) + pen + 0.02 * ang
            if a < score:
                best, score = o, a
        if best:
            self.target = best
        return best

    def cycle(self, step=1):
        c = self.candidates()
        if not c:
            return None
        i = c.index(self.target) + step if self.target in c else 0
        self.target = c[i % len(c)]
        return self.target

    def search(self, text):
        """Case-insensitive name search over the local system, then interstellar space."""
        q = text.strip().lower()
        if not q:
            return []
        c = self.candidates()
        hits = [o for o in c if o.name.lower().startswith(q)]
        return hits + [o for o in c if q in o.name.lower() and o not in hits]

    def set_waypoint(self):
        s = self.sim
        self.target = Waypoint(s.ship.ref, s.ship.pos.copy(), f"Waypoint {fmt_distance(op.norm(s.ship.pos))} {s.ship.ref.name}")
        return self.target

    def record_visit(self, obj):
        key = (self.sim.system.key, obj.name)
        if self.history and self.history[-1] == key:
            return
        self.history.append(key)
        del self.history[:-40]

    def previous(self):
        """Select the previously visited location (its system if it lies elsewhere)."""
        if len(self.history) < 2:
            return None
        key, name = self.history[-2]
        if key == self.sim.system.key and name in self.sim.system.by_name:
            self.target = self.sim.system.by_name[name]
        else:
            self.target = next((m for m in self.markers if m.key == key or m.name == name), None)
        return self.target

    # -- information -------------------------------------------------------------
    def target_info(self):
        t = self.target
        if t is None:
            return None
        d = self.distance(t)
        rel = self.relative_velocity(t)
        los = op.unit(self.vector_to(t))
        eta, rec = self.sim.trip_estimate(t)
        rows = list(t.info())
        return {"name": t.name, "distance": d, "closing": float(rel @ los), "rel_speed": op.norm(rel),
                "eta": eta, "factor": rec, "rows": rows}


class Waypoint:
    kind = "waypoint"
    is_massive = False
    radius = 0.0
    cls = "Navigation waypoint"
    d = {}

    def __init__(self, ref, offset, name):
        self.ref, self.offset, self.name = ref, offset, name

    def info(self):
        return [("CLASS", self.cls), ("ANCHOR", self.ref.name)]
