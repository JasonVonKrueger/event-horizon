"""Deterministic procedural generation: star catalogue, extra star systems, asteroid chunks.

Everything is a pure function of integer seeds, so any location can be unloaded and
regenerated identically.
"""
import hashlib
import math
import numpy as np


def seed_from(*parts):
    """Stable 63-bit seed from any printable parts (Python's hash() is salted, so not used)."""
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") >> 1


def rng(*parts):
    return np.random.default_rng(seed_from(*parts))


def blackbody_rgb(temp):
    """Linear-sRGB chromaticity of a Planckian radiator, normalised to max 1.

    Uses the Kim et al. cubic fit to the Planckian locus (1667-25000 K).
    """
    t = np.clip(np.asarray(temp, float), 1700.0, 25000.0)
    x = np.where(t < 4000,
                 -0.2661239e9 / t ** 3 - 0.2343589e6 / t ** 2 + 0.8776956e3 / t + 0.179910,
                 -3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + 0.2226347e3 / t + 0.240390)
    y = np.where(t < 2222, -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683,
        np.where(t < 4000, -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867,
                 3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483))
    X, Z = x / y, (1 - x - y) / y
    m = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    rgb = np.stack([m[i, 0] * X + m[i, 1] + m[i, 2] * Z for i in range(3)], -1)
    rgb = np.clip(rgb, 0.0, None)
    return rgb / rgb.max(-1, keepdims=True)


GALACTIC_POLE = np.array([0.35, -0.48, 0.80]) / np.linalg.norm([0.35, -0.48, 0.80])
GALACTIC_CENTRE = np.cross(GALACTIC_POLE, [0.2, 0.9, 0.35])
GALACTIC_CENTRE /= np.linalg.norm(GALACTIC_CENTRE)


def galactic_basis():
    return np.column_stack([GALACTIC_CENTRE, np.cross(GALACTIC_POLE, GALACTIC_CENTRE), GALACTIC_POLE])


def star_catalogue(count, seed):
    """Background stars with 3-D positions in light-years, so near ones show true parallax.

    Returns (positions[N,3], luminous flux at origin[N], colour[N,3]). Fluxes follow the
    Euclidean number-count law N(>F) ~ F^-1.5, softened at the faint end.
    """
    r = rng("stars", seed)
    n_disk, n_clus = int(count * 0.62), int(count * 0.05)
    n_iso = count - n_disk - n_clus
    iso = r.normal(size=(n_iso, 3))
    iso /= np.linalg.norm(iso, axis=1, keepdims=True)
    # Thin disk: concentrated on the galactic plane and towards the centre.
    lon = np.concatenate([r.normal(0, 0.9, n_disk // 2), r.uniform(-math.pi, math.pi, n_disk - n_disk // 2)])
    lat = r.laplace(0, 0.13, n_disk)
    disk = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1) @ galactic_basis().T
    parts = [iso, disk]
    left = n_clus
    while left > 0:
        k = min(left, int(r.integers(50, 340)))
        lon0, lat0 = r.uniform(-math.pi, math.pi), r.normal(0, 0.22)
        c = np.array([math.cos(lat0) * math.cos(lon0), math.cos(lat0) * math.sin(lon0), math.sin(lat0)])
        c = galactic_basis() @ c
        s = c + r.standard_t(3, size=(k, 3)) * r.uniform(0.003, 0.013)
        parts.append(s / np.linalg.norm(s, axis=1, keepdims=True))
        left -= k
    d = np.concatenate(parts)
    flux = 0.018 * (1 - r.random(count)) ** (-1 / 1.42)
    flux[-n_clus:] *= 1.5
    flux = np.minimum(flux, 14.0)
    dist = np.where(flux > 0.6, r.uniform(18, 160, count), r.uniform(120, 3000, count))
    # Bright naked-eye stars are mostly hot or giant; faint ones follow a cooler mix.
    hot = r.random(count) < 0.38
    temp = np.where(hot, r.normal(9500, 3000, count), r.normal(5000, 950, count))
    col = blackbody_rgb(np.clip(temp, 3000, 22000))
    lum = col @ np.array([0.2126, 0.7152, 0.0722])
    col = lum[:, None] + (col - lum[:, None]) * 0.8
    return d * dist[:, None], flux, col


_NEB_STARS = {}


def nebula_stars(d):
    """[(position in nebula radii, brightness, colour)] of the stars inside a nebula, brightest first."""
    if d["name"] not in _NEB_STARS:
        r = rng("nebula stars", d["seed"])
        kind = d["type"]
        if kind in ("planetary", "supernova"):          # the hot core that shed the gas
            rows = [(np.zeros(3), 5.0 if kind == "planetary" else 1.2, 24000.0)]
        else:
            n, spread, hot = {"emission": (34, .15, 21000), "reflection": (7, .24, 14000), "dark": (5, .3, 3300)}[kind]
            f = np.sort(.35 * (1 - r.random(n)) ** (-1 / 1.1))[::-1]
            f = np.minimum(f, 7.0) * (.35 if kind == "dark" else 1.0)
            rows = [(r.normal(0, spread, 3), float(f[i]), float(hot * r.uniform(.6, 1.1))) for i in range(n)]
        _NEB_STARS[d["name"]] = [(p, f, blackbody_rgb(t)) for p, f, t in rows]
    return _NEB_STARS[d["name"]]


# --- procedural star systems --------------------------------------------------
_SYL = ("al ar be ca da el en er fa ga ha ia il ir ka la lo ma me na ne no or os pha qi ra re ri sa se sha "
        "ta te thu ur va ve vor xa yl ze").split()
_ROMAN = "I II III IV V VI VII VIII IX".split()
CELL_LY = 9.0

_STAR_TYPES = [  # class, temperature, mass, radius, luminosity, weight
    ("M4V red dwarf", 3200, 0.24, 0.27, 0.008, 0.40), ("K2V orange dwarf", 4900, 0.78, 0.76, 0.32, 0.24),
    ("G5V yellow dwarf", 5600, 0.95, 0.94, 0.85, 0.16), ("F5V white star", 6550, 1.35, 1.4, 3.3, 0.10),
    ("A2V blue-white star", 8900, 2.1, 1.9, 18.0, 0.06), ("K1III orange giant", 4650, 1.3, 11.0, 55.0, 0.04)]


def system_name(r):
    return "".join(r.choice(_SYL) for _ in range(int(r.integers(2, 4)))).capitalize()


def _companion(r, primary, first_orbit_au):
    """Second star of a close binary and its separation in AU, or None if no stable orbit fits.

    Main-sequence values follow the usual mass-luminosity and mass-radius power laws. Planets circle
    both stars, which is stable beyond about three separations (Holman and Wiegert 1999).
    """
    m1 = primary["mass_sun"]
    sep = first_orbit_au * float(r.uniform(.17, .29))
    if r.random() < .45 and sep > .04:                      # room for a safe arrival distance
        # the burnt-out core of a once heavier star
        m, rad, temp, cls = float(r.uniform(.5, .75)), .0125, float(r.uniform(9000, 24000)), "White dwarf"
        lum = rad ** 2 * (temp / 5772) ** 4
    else:
        m = m1 * float(r.uniform(.35, .97))
        lum = min(.23 * m ** 2.3 if m < .43 else m ** 3.8, primary["luminosity"] * .97)
        rad = min(m ** .85, primary["radius_sun"])
        temp = 5772 * (lum / rad ** 2) ** .25
        cls = next(c for t, c in ((3850, "Red dwarf"), (5200, "Orange dwarf"), (6000, "Yellow dwarf"), (7500, "White star"), (1e9, "Blue-white star")) if temp < t)
    if sep < 3.2 * (primary["radius_sun"] + rad) * .00465:
        return None
    return dict(kind="star", mass_sun=m, radius_sun=rad, temp_k=round(temp), luminosity=lum,
                day_h=float(r.uniform(30, 500)), shader={"activity": float(r.uniform(.3, 1)) if rad > .1 else 0.0},
                **{"class": f"{cls} companion"}), sep


def _make_binary(cell, universe_seed, name, bodies):
    """Turn some single-star records into binaries.

    Uses its own random stream, so names, places and planets stay the same as without it.
    """
    r = rng("binary", universe_seed, *cell)
    star = bodies[0]
    if r.random() > .42 or star["radius_sun"] > 5:
        return bodies
    found = _companion(r, star, bodies[1]["orbit"]["a_au"])
    if not found:
        return bodies
    b, sep = found
    bary = f"{name} Barycentre"
    m1, m2 = star["mass_sun"], b["mass_sun"]
    orbit = dict(a_au=sep, e=float(r.uniform(0, .12)), i=float(r.normal(0, 3)), node=float(r.uniform(0, 360)), m0=float(r.uniform(0, 360)),
                 mu_mass_sun=m1 + m2)
    # Orbits widen with the added light, which keeps every world at its original temperature.
    k = math.sqrt(1 + b["luminosity"] / star["luminosity"])
    for d in bodies[1:]:
        if d.get("parent") == name:
            d["parent"] = bary
            d["orbit"]["a_au"] *= k
            for q in ("belt_inner_au", "belt_outer_au"):
                if q in d:
                    d[q] *= k
    star.update(name=f"{name} A", parent=bary, orbit=dict(orbit, bary_scale=m2 / (m1 + m2)))
    b.update(name=f"{name} B", parent=bary, orbit=dict(orbit, bary_scale=-m1 / (m1 + m2)))
    return [{"name": bary, "kind": "barycenter", "mass_sun": m1 + m2, "radius_km": 1}, star, b] + bodies[1:]


def generate_system(cell, universe_seed):
    """Star system record for an integer cell, or None if the cell is empty."""
    r = rng("system", universe_seed, *cell)
    if r.random() > 0.30:
        return None
    pos = [float((c + 0.1 + 0.8 * r.random()) * CELL_LY) for c in cell]
    if math.dist(pos, (0, 0, 0)) < 7:
        return None
    w = np.array([s[5] for s in _STAR_TYPES])
    cls, temp, mass, rad, lum, _ = _STAR_TYPES[int(r.choice(len(w), p=w / w.sum()))]
    j = lambda s: float(r.uniform(1 - s, 1 + s))
    name = system_name(r)
    star = {"name": name, "kind": "star", "class": cls, "radius_sun": rad * j(.12), "mass_sun": mass * j(.1),
            "temp_k": round(temp * j(.05)), "luminosity": lum * j(.2), "day_h": 300 * j(.7),
            "shader": {"activity": float(r.uniform(.2, 1))}}
    bodies = [star]
    a = max(0.06, 0.28 * math.sqrt(lum)) * j(.3) + star["radius_sun"] * 0.02
    for i in range(int(r.integers(2, 8))):
        teq = 278 * star["luminosity"] ** 0.25 / math.sqrt(a)
        pname = f"{name} {_ROMAN[i]}"
        p = _planet(r, pname, name, a, teq, j)
        bodies.append(p)
        for m in range(int(r.integers(0, 4 if p["shader"]["type"] == "gas" else 2))):
            bodies.append(_moon(r, f"{pname}{'abcd'[m]}", p, m, teq, j))
        a *= float(r.uniform(1.45, 2.3))
    if r.random() < 0.6:
        bodies.append({"name": f"{name} Belt", "kind": "belt", "class": "Asteroid belt cluster", "parent": name,
                       "arrival_km": 16, "radius_km": 130, "belt_inner_au": a * .85, "belt_outer_au": a * 1.15,
                       "orbit": {"a_au": a, "e": 0.03, "i": 2, "m0": float(r.uniform(0, 360))},
                       "rocks": {"density": float(r.uniform(.6, 1.8)), "types": [0.4, 0.2, 0.25, 0.15]}})
    seed, first = int(r.integers(1, 9999)), bodies[1]["name"]
    bodies = _make_binary(cell, universe_seed, name, bodies)
    pair = f" Binary, with a {bodies[2]['class'].lower()}." if bodies[0]["kind"] == "barycenter" else ""
    return {"name": name.upper(), "pos_ly": pos, "description": f"Uncharted system. Primary: {cls}.{pair}", "seed": seed,
            "procedural": True, "arrival": {"body": first, "distance_radii": 4.5}, "bodies": bodies}


def _rocky_shader(r, teq):
    base = np.array([0.30, 0.25, 0.21]) * r.uniform(.6, 1.3) * (1 + r.normal(0, .12, 3))
    if teq < 190:
        base = np.array([0.66, 0.69, 0.71]) * r.uniform(.7, 1.15)
    rgb = lambda v: [float(x) for x in np.clip(v, .015, .92)]
    return {"type": "rocky", "c1": rgb(base), "c2": rgb(base * 1.45), "c3": rgb(base * r.uniform(.3, .55) * [1.05, .95, .9]),
            "craters": float(r.uniform(.2, 1)), "relief": float(r.uniform(.5, 1.5)), "maria": float(r.uniform(0, .6)),
            "ice": float(r.uniform(.3, 1)) if teq < 190 else 0.0, "lava": float(r.uniform(.5, 1)) if teq > 850 else 0.0,
            "canyons": float(r.random() < .3), "rays": float(r.random() < .4), "cryo": float(teq < 120 and r.random() < .4)}


def _planet(r, name, star, a, teq, j):
    orbit = {"a_au": float(a), "e": float(r.uniform(0, .1)), "i": float(r.normal(0, 2)), "node": float(r.uniform(0, 360)),
             "peri": float(r.uniform(0, 360)), "m0": float(r.uniform(0, 360))}
    d = {"name": name, "kind": "planet", "parent": star, "orbit": orbit, "day_h": float(r.uniform(9, 60)),
         "tilt": float(abs(r.normal(0, 18))), "temp_k": round(teq * j(.06))}
    roll = r.random()
    if roll < (0.6 if teq < 230 else 0.12):
        re = float(r.uniform(3.6, 12.5))
        cold = teq < 90
        pal = [[.50, .64, .70], [.36, .52, .62], [.66, .76, .79], [.42, .56, .66]] if cold else \
              [[.68, .58, .46], [.46, .31, .21], [.82, .76, .66], [.55, .30, .20]]
        k = r.normal(1, .07, 3)
        pal = [[float(np.clip(c * k[i], .02, .95)) for i, c in enumerate(p)] for p in pal]
        d.update({"class": "Ice giant" if cold else "Gas giant", "radius_earth": re, "mass_earth": re ** 2.15 * j(.2),
                  "atmosphere": dict(height_km=700, scale_km=75, rayleigh=[.3e-3, .6e-3, 1.3e-3], mie=.4e-3, mie_g=.7,
                                     composition="H2, He, CH4"),
                  "shader": dict(type="gas", c1=pal[0], c2=pal[1], c3=pal[2], c4=pal[3], bands=float(r.uniform(4, 11)),
                                 turb=float(r.uniform(.2, 1)), storm=[float(r.uniform(-.7, .7)), float(r.uniform(.06, .22)), float(r.uniform(.2, 1))],
                                 lightning=float(r.uniform(0, .7)))})
        if r.random() < .45:
            d["rings"] = {"inner": float(r.uniform(1.2, 1.5)), "outer": float(r.uniform(1.8, 2.6)),
                          "color": [.72, .66, .58], "opacity": float(r.uniform(.3, 1))}
        return d
    re = float(r.uniform(.35, 1.7))
    d.update({"radius_earth": re, "mass_earth": re ** 3.3})
    if 225 < teq < 330 and re > .6 and r.random() < .75:
        sea = float(r.uniform(-.25, .32))
        d.update({"class": "Ocean world" if sea > .22 else "Terrestrial planet",
                  "atmosphere": dict(height_km=110, scale_km=9, rayleigh=[5.6e-3, 13e-3, 30e-3], mie=3.5e-3, mie_g=.77,
                                     composition="N2, CO2, H2O"),
                  "shader": dict(type="terra", sea=sea, humidity=float(r.uniform(.2, .9)), ice=float(np.interp(teq, [225, 330], [.55, .97])),
                                 clouds=float(r.uniform(.4, .7)), city=0.0, ocean=[.004, .024, .05],
                                 veg=[float(x) for x in r.uniform([.03, .04, .02], [.09, .09, .06])],
                                 desert=[float(x) for x in r.uniform([.30, .20, .11], [.45, .32, .22])], rock=[.19, .16, .13])})
        return d
    d["class"] = "Volcanic planet" if teq > 850 else "Frozen planet" if teq < 190 else "Barren rocky planet"
    d["shader"] = _rocky_shader(r, teq)
    if re > .6 and r.random() < .6:
        d["atmosphere"] = dict(height_km=90, scale_km=11, rayleigh=[1e-3, 1.6e-3, 2.6e-3], mie=float(r.uniform(1, 7)) * 1e-3, mie_g=.72,
                               mie_color=[1.0, .82, .62], composition="CO2, N2")
    return d


def _moon(r, name, planet, idx, teq, j):
    pr = planet["radius_earth"] * 6371.0
    rad = float(min(r.uniform(300, 2500), pr * .35))
    return {"name": name, "kind": "moon", "class": "Ice moon" if teq < 190 else "Rocky moon", "parent": planet["name"],
            "radius_km": rad, "mass_earth": (rad / 6371) ** 3 * .6, "temp_k": round(teq * j(.05)), "tidally_locked": True,
            "orbit": {"a_km": pr * (6 + 5.5 * idx + r.uniform(0, 3)), "e": float(r.uniform(0, .04)), "i": float(r.normal(0, 3)),
                      "m0": float(r.uniform(0, 360))},
            "shader": _rocky_shader(r, teq)}


# --- asteroid chunks ----------------------------------------------------------
ROCK_VARIANTS = 12


def asteroid_chunk(key, size, density, types, field_radius, seed):
    """Rocks in one cubic chunk of a cluster.

    Returns an array [n, 12]: position km (3), radius km, spin axis (3), spin rate rad/s,
    phase, mesh variant, composition (0 rock, 1 metal, 2 carbon, 3 ice), brightness jitter.
    """
    r = rng("rocks", seed, *key)
    centre = (np.asarray(key, float) + 0.5) * size
    falloff = math.exp(-1.6 * (np.linalg.norm(centre) / field_radius) ** 2)
    n = r.poisson(38 * density * falloff)
    out = np.zeros((n, 12))
    if n == 0:
        return out
    out[:, :3] = (np.asarray(key) + r.random((n, 3))) * size
    # Collisional size distribution N(>D) ~ D^-2.3, from 8 m fragments to 3.5 km planetesimals.
    out[:, 3] = np.minimum(0.008 * (1 - r.random(n)) ** (-1 / 1.15), 3.5)
    ax = r.normal(size=(n, 3))
    out[:, 4:7] = ax / np.linalg.norm(ax, axis=1, keepdims=True)
    out[:, 7] = r.uniform(.004, .09, n) / np.sqrt(np.maximum(out[:, 3] * 20, .5))
    out[:, 8] = r.uniform(0, 2 * math.pi, n)
    out[:, 9] = r.integers(0, ROCK_VARIANTS, n)
    out[:, 10] = r.choice(4, n, p=np.array(types) / np.sum(types))
    out[:, 11] = r.uniform(.75, 1.25, n)
    return out


def ring_chunk(key, size, density, types, field_radius, seed):
    """Ring particles in one square cell of a thin sheet (key[2] is always 0).

    Same record layout as asteroid_chunk; ice-dominated, metres to boulders in size.
    """
    r = rng("ring", seed, *key)
    centre = (np.asarray(key[:2], float) + .5) * size
    n = r.poisson(130 * density * math.exp(-.8 * (np.linalg.norm(centre) / field_radius) ** 2))
    out = np.zeros((n, 12))
    if n:
        out[:, :2] = (np.asarray(key[:2]) + r.random((n, 2))) * size
        out[:, 2] = r.normal(0, .05, n)
        out[:, 3] = np.minimum(.0035 * (1 - r.random(n)) ** (-1 / 1.7), .06)
        ax = r.normal(size=(n, 3))
        out[:, 4:7] = ax / np.linalg.norm(ax, axis=1, keepdims=True)
        out[:, 7] = r.uniform(.01, .15, n)
        out[:, 8] = r.uniform(0, 6.28, n)
        out[:, 9] = r.integers(0, ROCK_VARIANTS, n)
        out[:, 10] = r.choice(4, n, p=np.array(types) / np.sum(types))
        out[:, 11] = r.uniform(.8, 1.2, n)
    return out
