"""Celestial body model and its derived physical quantities."""
import math
import numpy as np
from configuration import G, G0, AU, M_SUN, M_EARTH, R_SUN, R_EARTH, DAY, LY
import orbital_physics as op


class Body:
    """A star, planet, moon, black hole, comet, station or asteroid region.

    Orbits are analytic Kepler ellipses about ``parent`` so positions are exact at any
    simulation time and never accumulate integration error.
    """

    def __init__(self, d, parent=None, star_luminosity=1.0):
        self.d = d
        self.name = d["name"]
        self.kind = d["kind"]                       # star, planet, moon, black_hole, comet, station, belt, poi
        self.cls = d.get("class", self.kind.title())
        self.parent = parent
        self.children = []
        if parent:
            parent.children.append(self)
        self.radius = float(d.get("radius_km", d.get("radius_sun", 0) * R_SUN or
                                  d.get("radius_earth", 0) * R_EARTH or 1.0))
        self.mass = float(d.get("mass_kg", d.get("mass_sun", 0) * M_SUN or d.get("mass_earth", 0) * M_EARTH or 1e12))
        if self.kind == "black_hole":
            self.radius = op.schwarzschild_radius(self.mass)
        self.mu = G * self.mass
        o = d.get("orbit", {})
        self.a = float(o.get("a_au", 0) * AU or o.get("a_km", 0.0))
        self.ecc = o.get("e", 0.0)
        self.inc = math.radians(o.get("i", 0.0))
        self.node = math.radians(o.get("node", 0.0))
        self.peri = math.radians(o.get("peri", 0.0))
        self.m0 = math.radians(o.get("m0", 0.0))
        # For comparable masses (binaries) the relative orbit uses the total mass and the
        # body moves about the barycentre by the mass fraction.
        self.bary_scale = o.get("bary_scale", 1.0)
        self.mu_orbit = o.get("mu_mass_sun", 0) * M_SUN * G or (parent.mu + self.mu if parent else 0)
        self.rotation_period = d.get("day_h", 24.0) * 3600.0
        self.tilt = math.radians(d.get("tilt", 0.0))
        self.temperature = d.get("temp_k", 0)
        self.luminosity = d.get("luminosity", 0.0)
        self.atmosphere = d.get("atmosphere", {})
        self.rings = d.get("rings")
        self.shader = d.get("shader", {})
        self.seed = d.get("seed", sum(ord(c) * (i + 1) for i, c in enumerate(self.name)) % 997)
        self.soi = math.inf
        if parent and self.kind in ("star", "planet", "moon") and self.a:
            self.soi = op.sphere_of_influence(self.a, self.mass, parent.mass)
        elif parent:
            # Small bodies get a co-moving anchor zone instead of a gravitational SOI.
            self.soi = {"belt": 4.0 * self.radius, "comet": 4000.0, "station": 60.0}.get(self.kind, 0.0)

    # -- kinematics --------------------------------------------------------
    @property
    def period(self):
        return op.orbital_period(self.a, self.mu_orbit) if self.a and self.mu_orbit else 0.0

    def local_state(self, t):
        if not self.a or not self.mu_orbit:
            return np.zeros(3), np.zeros(3)
        p, v = op.kepler_state(self.a, self.ecc, self.inc, self.node, self.peri, self.m0, self.mu_orbit, t)
        return p * self.bary_scale, v * self.bary_scale

    def state(self, t):
        p, v = self.local_state(t)
        if self.parent:
            pp, pv = self.parent.state(t)
            return p + pp, v + pv
        return p, v

    def spin_axis(self):
        return np.array([math.sin(self.tilt), 0.0, math.cos(self.tilt)])

    def rotation(self, t):
        """Columns = body-fixed axes in world space (z = spin axis)."""
        if self.d.get("tidally_locked") and self.parent and self.a:
            p, v = self.local_state(t)
            x = op.unit(-p)
            z = op.unit(op.cross(p, v))
            return np.column_stack([x, op.cross(z, x), z])
        ang = 2 * math.pi * math.fmod(t / self.rotation_period, 1.0) + math.radians(self.d.get("lon0", 0))
        c, s = math.cos(ang), math.sin(ang)
        ct, st = math.cos(self.tilt), math.sin(self.tilt)
        spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        tilt = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
        return tilt @ spin

    # -- derived quantities --------------------------------------------------
    @property
    def is_massive(self):
        return self.kind in ("star", "planet", "moon", "black_hole")

    @property
    def is_compact(self):
        """White dwarf: a star's mass in a planet's size."""
        return self.kind == "star" and self.radius < .1 * R_SUN

    @property
    def surface_gravity(self):
        return self.mu / self.radius ** 2 / G0 if self.is_massive else 0.0

    @property
    def atmo_height(self):
        """Visible atmosphere thickness in km."""
        return self.atmosphere.get("height_km", 0.0)

    @property
    def safe_distance(self):
        """Closest permitted warp arrival distance from the centre, km."""
        if self.kind == "star":
            # A white dwarf is planet-sized with a star's mass: stay out where the engines can still cope.
            return math.sqrt(self.mu / .012) if self.is_compact else self.radius * 4.5
        if self.kind == "black_hole":
            return self.radius * 60.0
        if self.kind in ("planet", "moon"):
            return self.radius * (3.6 if self.rings else 2.6) + self.atmo_height
        return self.d.get("arrival_km", 5.0)

    @property
    def exclusion_radius(self):
        """Radius inside which warp may not be engaged or routed."""
        if self.kind == "star":
            return math.sqrt(self.mu / .03) if self.is_compact else self.radius * 2.0
        if self.kind == "black_hole":
            return self.radius * 25.0
        if self.kind in ("planet", "moon"):
            return self.radius * 1.03 + self.atmo_height
        return 0.0

    def info(self):
        """Static information panel rows."""
        from configuration import fmt_distance, fmt_mass, fmt_time
        rows = [("CLASS", self.cls)]
        if self.is_massive:
            rows += [("RADIUS", fmt_distance(self.radius)), ("MASS", fmt_mass(self.mass))]
            if self.kind != "black_hole":
                rows.append(("GRAVITY", f"{self.surface_gravity:.2f} g"))
        if self.temperature:
            rows.append(("TEMPERATURE", f"{self.temperature:,.0f} K"))
        comp = self.atmosphere.get("composition")
        if comp or self.kind in ("planet", "moon"):
            rows.append(("ATMOSPHERE", comp or "None"))
        if self.period:
            rows.append(("PERIOD", fmt_time(self.period)))
        return rows
