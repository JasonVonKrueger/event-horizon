"""Universe: star systems, active-system loading, interstellar catalogue, nebulae."""
import math
import numpy as np
from collections import OrderedDict
import configuration as cfg
from configuration import LY, AU
from celestial_bodies import Body
import procedural_generation as pg


class StarSystem:
    """An instantiated star system. Local coordinates are km from its root body."""

    def __init__(self, key, d):
        self.key = key
        self.d = d
        self.name = d["name"]
        self.pos_ly = np.array(d["pos_ly"], float)
        self.bodies = []
        self.by_name = {}
        for bd in d["bodies"]:
            b = Body(bd, self.by_name.get(bd.get("parent")))
            self.bodies.append(b)
            self.by_name[b.name] = b
        self.root = self.bodies[0]
        self.stars = [b for b in self.bodies if b.kind == "star"]
        self.black_hole = next((b for b in self.bodies if b.kind == "black_hole"), None)
        self.selectable = [b for b in self.bodies if b.kind != "barycenter"]
        self.max_orbit = max([b.a for b in self.bodies if b.parent is self.root] + [AU])

    def positions(self, t):
        """{body: (pos, vel)} for all bodies, parents evaluated once."""
        out = {}
        for b in self.bodies:
            p, v = b.local_state(t)
            if b.parent:
                pp, pv = out[b.parent]
                p, v = p + pp, v + pv
            out[b] = (p, v)
        return out

    def dominant(self, pos, states):
        """Smallest sphere of influence containing *pos* (patched-conic reference body)."""
        best = self.root
        for b in self.bodies:
            if b.parent and b.soi > 0 and b.soi < best.soi:
                d = pos - states[b][0]
                if float(d @ d) < b.soi ** 2:
                    best = b
        return best

    def primary_light(self):
        """Brightest star, else the root."""
        return max(self.stars, key=lambda s: s.luminosity) if self.stars else self.root


class SystemMarker:
    """Interstellar destination: an unloaded star system."""
    kind = "system"
    is_massive = False
    radius = 0.0

    def __init__(self, key, d):
        self.key, self.d = key, d
        self.name = d["name"]
        self.pos_ly = np.array(d["pos_ly"], float)
        prim = next((b for b in d["bodies"] if b["kind"] in ("star", "black_hole")), d["bodies"][0])
        self.cls = f"Star system - {prim.get('class', '')}"
        self.temp = prim.get("temp_k") or 6000
        self.luminosity = sum(b.get("luminosity", 0) for b in d["bodies"]) or .05

    def info(self):
        kinds = [b["kind"] for b in self.d["bodies"]]
        stars = kinds.count("star")
        return [("CLASS", self.cls.split(" - ")[-1])] + ([("STARS", f"{stars}, binary")] if stars > 1 else []) + [("PLANETS", str(kinds.count("planet"))),
                ("MOONS", str(kinds.count("moon"))), ("LUMINOSITY", f"{self.luminosity:.3g} solar")]


class NebulaMarker:
    """Interstellar destination inside a nebula."""
    kind = "nebula"
    is_massive = False
    radius = 0.0

    def __init__(self, d):
        self.d, self.key, self.name, self.cls = d, "neb:" + d["name"], d["name"], d["class"]
        self.pos_ly = np.array(d["pos_ly"], float)
        self.radius_ly = d["radius_ly"]

    def info(self):
        return [("CLASS", self.cls), ("EXTENT", f"{2 * self.radius_ly:.1f} light-years"),
                ("DENSITY", "~10^2 atoms per cm3")]


class Universe:
    """Owns all systems. Only the active one is instantiated; recent ones are cached."""

    def __init__(self, seed=7401):
        self.seed = seed
        data = cfg.load_json("star_systems.json", {})
        self.records = OrderedDict(data["systems"])
        self.nebulae = [NebulaMarker(n) for n in data["nebulae"]]
        self.pois = cfg.load_json("celestial_objects.json", {})["points_of_interest"]
        self._cache = OrderedDict()
        self._cells = {}

    def record(self, key):
        if key in self.records:
            return self.records[key]
        cell = tuple(int(x) for x in key.split(":")[1].split(","))
        return self._cell(cell)

    def _cell(self, cell):
        if cell not in self._cells:
            self._cells[cell] = pg.generate_system(cell, self.seed)
        return self._cells[cell]

    def load(self, key):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        s = StarSystem(key, self.record(key))
        self._cache[key] = s
        while len(self._cache) > 4:
            self._cache.popitem(last=False)
        return s

    def markers(self, pos_ly, radius=24.0):
        """Known and procedurally generated systems and nebulae around a point."""
        out = [SystemMarker(k, d) for k, d in self.records.items()]
        lo = [math.floor((p - radius) / pg.CELL_LY) for p in pos_ly]
        hi = [math.floor((p + radius) / pg.CELL_LY) for p in pos_ly]
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                for k in range(lo[2], hi[2] + 1):
                    d = self._cell((i, j, k))
                    if d and math.dist(d["pos_ly"], pos_ly) < radius:
                        out.append(SystemMarker(f"proc:{i},{j},{k}", d))
        return out + self.nebulae
