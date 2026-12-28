"""Celestial mechanics: Kepler orbits, two-body propagation, integration, relativity helpers.

Pure numpy/double precision. No Blender imports.
"""
import math
from functools import lru_cache
import numpy as np
from configuration import G, C


def norm(v):
    return math.sqrt(float(v[0]) ** 2 + float(v[1]) ** 2 + float(v[2]) ** 2)


def unit(v):
    n = norm(v)
    return np.asarray(v, float) / n if n > 0 else np.array([0.0, 1.0, 0.0])


def cross(a, b):
    """Cross product of two 3-vectors, many times faster than numpy's general one."""
    a0, a1, a2 = a
    b0, b1, b2 = b
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], float)


def solve_kepler(mean_anomaly, ecc):
    """Eccentric anomaly by Newton iteration."""
    m = math.fmod(mean_anomaly, 2 * math.pi)
    e = m if ecc < 0.8 else math.pi * (1 if m >= 0 else -1)
    for _ in range(40):
        d = (e - ecc * math.sin(e) - m) / (1 - ecc * math.cos(e))
        e -= d
        if abs(d) < 1e-13:
            break
    return e


@lru_cache(4096)
def _orbit_axes(inc, node, peri):
    """Directions of periapsis and of motion there."""
    co, so = math.cos(node), math.sin(node)
    cw, sw = math.cos(peri), math.sin(peri)
    ci, si = math.cos(inc), math.sin(inc)
    return (np.array([co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si]),
            np.array([-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si]))


def kepler_state(a, ecc, inc, node, peri, m0, mu, t):
    """Position (km) and velocity (km/s) on a Kepler ellipse at time *t* seconds."""
    n = math.sqrt(mu / a ** 3)
    e = solve_kepler(m0 + n * t, ecc)
    ce, se = math.cos(e), math.sin(e)
    b = math.sqrt(1 - ecc * ecc)
    x, y = a * (ce - ecc), a * b * se
    f = n * a / (1 - ecc * ce)
    vx, vy = -f * se, f * b * ce
    p, q = _orbit_axes(inc, node, peri)
    return p * x + q * y, p * vx + q * vy


def orbital_period(a, mu):
    return 2 * math.pi * math.sqrt(a ** 3 / mu)


def circular_velocity(mu, r):
    return math.sqrt(mu / r)


def escape_velocity(mu, r):
    return min(C, math.sqrt(2 * mu / r))


def schwarzschild_radius(mass):
    return 2 * G * mass / C ** 2


def sphere_of_influence(a, m, m_parent):
    return a * (m / m_parent) ** 0.4


def gravity(r_vec, mu):
    r = norm(r_vec)
    return -mu * np.asarray(r_vec) / r ** 3


def pseudo_newtonian_gravity(r_vec, mu, rs):
    """Paczynski-Wiita potential: reproduces the ISCO at 3 rs and diverges at the horizon."""
    r = norm(r_vec)
    d = max(r - rs, 1e-3 * rs)
    return -mu * np.asarray(r_vec) / (r * d * d)


def time_dilation(r, rs):
    """dτ/dt for a static observer in the Schwarzschild metric."""
    return math.sqrt(max(1e-6, 1 - rs / r)) if r > rs else 0.0


def leapfrog(pos, vel, accel, dt):
    """Kick-drift-kick symplectic step. *accel* is a callable of position."""
    v = vel + 0.5 * dt * accel(pos)
    p = pos + dt * v
    return p, v + 0.5 * dt * accel(p)


def _stumpff(z):
    if z > 1e-6:
        s = math.sqrt(z)
        return (1 - math.cos(s)) / z, (s - math.sin(s)) / s ** 3
    if z < -1e-6:
        s = math.sqrt(-z)
        return (math.cosh(s) - 1) / -z, (math.sinh(s) - s) / s ** 3
    return 0.5 - z / 24, 1 / 6 - z / 120


def propagate(r0, v0, mu, dt):
    """Exact two-body propagation (universal variables). Used for time acceleration."""
    r0 = np.asarray(r0, float)
    v0 = np.asarray(v0, float)
    rn = norm(r0)
    vr = float(r0 @ v0) / rn
    alpha = 2 / rn - float(v0 @ v0) / mu
    sm = math.sqrt(mu)
    if alpha > 0:
        dt = math.fmod(dt, 2 * math.pi / (sm * alpha ** 1.5))
    # Bracketed Newton: monotonic in x, so this always converges.
    def f(x):
        c, s = _stumpff(alpha * x * x)
        val = rn * vr / sm * x * x * c + (1 - alpha * rn) * x ** 3 * s + rn * x - sm * dt
        der = rn * vr / sm * x * (1 - alpha * x * x * s) + (1 - alpha * rn) * x * x * c + rn
        return val, der, c, s
    x = sm * dt * (abs(alpha) if alpha > 1e-12 else 1 / rn)
    for _ in range(60):
        val, der, c, s = f(x)
        d = val / der
        x -= d
        if abs(d) < 1e-9 * max(1.0, abs(x)):
            break
    c, s = _stumpff(alpha * x * x)
    ff = 1 - x * x / rn * c
    g = dt - x ** 3 / sm * s
    r = ff * r0 + g * v0
    n = norm(r)
    fd = sm / (n * rn) * (alpha * x ** 3 * s - x)
    gd = 1 - x * x / n * c
    return r, fd * r0 + gd * v0


def orbit_elements(r, v, mu):
    """Semi-major axis, eccentricity, periapsis, apoapsis (km) of the osculating orbit."""
    rn = norm(r)
    energy = 0.5 * float(np.dot(v, v)) - mu / rn
    h = cross(r, v)
    e = norm(cross(v, h) / mu - np.asarray(r) / rn)
    if abs(energy) < 1e-12:
        return math.inf, e, norm(h) ** 2 / (2 * mu), math.inf
    a = -mu / (2 * energy)
    return a, e, a * (1 - e), (a * (1 + e) if e < 1 else math.inf)


def segment_sphere_clearance(p0, p1, centre):
    """Closest distance from *centre* to the segment p0-p1 and the segment parameter."""
    d = np.asarray(p1) - p0
    l2 = float(d @ d)
    t = 0.0 if l2 == 0 else max(0.0, min(1.0, float((np.asarray(centre) - p0) @ d) / l2))
    return norm(p0 + d * t - centre), t


# --- quaternions (w, x, y, z), body axes: +X right, +Y forward, +Z up --------
def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def quat_axis(axis, angle):
    s = math.sin(angle / 2)
    a = unit(axis)
    return np.array([math.cos(angle / 2), a[0] * s, a[1] * s, a[2] * s])


def quat_integrate(q, omega_body, dt):
    a = norm(omega_body) * dt
    if a < 1e-12:
        return q
    q = quat_mul(q, quat_axis(omega_body, a))
    return q / math.sqrt(float(q @ q))


def quat_matrix(q):
    """3x3 matrix whose columns are the body axes expressed in world space."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_look(forward, up):
    """Orientation with body +Y along *forward* and +Z as near *up* as possible."""
    f = unit(forward)
    r = cross(f, up)
    if norm(r) < 1e-6:
        r = cross(f, [1.0, 0, 0] if abs(f[0]) < 0.9 else [0, 1.0, 0])
    r = unit(r)
    m = np.column_stack([r, f, cross(r, f)])
    # Shepperd's method: divide by the largest component, so half-turns keep the right signs.
    k = np.array([1 + m[0, 0] + m[1, 1] + m[2, 2], 1 + m[0, 0] - m[1, 1] - m[2, 2],
                  1 - m[0, 0] + m[1, 1] - m[2, 2], 1 - m[0, 0] - m[1, 1] + m[2, 2]])
    a, b, c = m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]
    d, e, g = m[0, 1] + m[1, 0], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1]
    q = np.array([[k[0], a, b, c], [a, k[1], d, e], [b, d, k[2], g], [c, e, g, k[3]]][int(np.argmax(k))])
    if q[0] < 0:
        q = -q
    return q / math.sqrt(float(q @ q))
