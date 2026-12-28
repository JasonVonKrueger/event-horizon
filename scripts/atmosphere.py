"""Packs physical atmosphere descriptions into shader coefficients, and light seen by the ship."""
import math
import numpy as np
import orbital_physics as op


def pack(body):
    """(top height, scale height, mie g, enabled), rayleigh rgb, mie rgb - all per planet radius."""
    a = body.atmosphere
    if not a:
        return (0, 0, 0, 0), np.zeros(3), np.zeros(3)
    R = body.radius
    return ((a["height_km"] / R, a["scale_km"] / R, a.get("mie_g", .76), 1.0),
            np.array(a["rayleigh"]) * R,
            np.array(a.get("mie_color", [1, 1, 1])) * a["mie"] * R)


def sphere_visibility(p, sun_dir, centre, radius, sun_ang):
    """Same soft occlusion as the shader, so ship lighting agrees with the picture."""
    v = centre - p
    along = float(v @ sun_dir)
    if along <= 0:
        return 1.0
    miss = op.norm(v - sun_dir * along)
    pen = max(along * sun_ang, 1e-6)
    x = min(1.0, max(0.0, (miss - radius + pen) / (2 * pen)))
    s = x * x * (3 - 2 * x)
    return max(s, 1 - min(1.0, radius ** 2 / pen ** 2))


def grazing_tint(p, sun_dir, body):
    """Colour of sunlight that has skimmed *body*'s atmosphere on its way to *p*."""
    if not body.atmosphere:
        return np.ones(3)
    (top, h, _, _), ray, mie = pack(body)
    v = -p / body.radius          # p is relative to the body
    along = float(v @ sun_dir)
    if along <= 0:
        return np.ones(3)
    miss = op.norm(v - sun_dir * along) - 1
    if miss > top * 1.5:
        return np.ones(3)
    path = math.sqrt(2 * math.pi * h)
    od = (ray * math.exp(-max(miss, 0) / h) + mie * .3 * math.exp(-max(miss, 0) / (h * .22))) * path
    return np.exp(-od)
