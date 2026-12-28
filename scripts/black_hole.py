"""Black hole physics used by the simulation and the renderer.

PHYSICALLY CALCULATED
  * Schwarzschild radius, escape velocity and static-observer time dilation.
  * Photon paths: the shader integrates the exact Schwarzschild null-geodesic equation
    x'' = -(3/2) r_s h^2 x / r^5, so the shadow, photon ring and the disk's images over and
    under the hole all emerge from the integration; none are drawn in.
  * Disk orbital speed v/c = sqrt(r_s / (2 (r - r_s))) and the combined Doppler and
    gravitational shift g, applied as g^3 beaming and as a colour-temperature shift.
  * Disk temperature profile T ~ r^-3/4 (1 - sqrt(r_in/r))^1/4.
  * Gravity uses the Paczynski-Wiita potential (correct ISCO, divergence at the horizon).

VISUAL APPROXIMATIONS
  * The hole does not spin (no Kerr frame dragging), although jets normally imply spin.
  * Disk turbulence is animated procedural noise, not magnetohydrodynamics. Its brightness
    and temperature are compressed to be viewable; a real 12-solar-mass disk peaks in X-rays.
  * Point stars are lensed with the two-image weak-field formula rather than by tracing.
  * Observer motion adds no aberration outside warp; time dilation is displayed, not applied.

FICTION
  * ``compensation``: the warp hull attenuates gravity so a visitor can approach at all.
    True gravity at 60 r_s would be over 10^7 g.
"""
import math
import orbital_physics as op

APPLIED_AT_60RS = 0.05      # km/s^2 felt by the hull at 60 Schwarzschild radii


def compensation(body):
    r = 60.0 * body.radius
    return APPLIED_AT_60RS / op.norm(op.pseudo_newtonian_gravity([r, 0, 0], body.mu, body.radius))


def point_of_no_return(body, max_accel_at):
    """Radius (km) where attenuated gravity beats the engines. *max_accel_at* maps altitude to km/s^2."""
    lo, hi = 1.05, 60.0
    k = compensation(body)
    for _ in range(40):
        x = .5 * (lo + hi)
        r = x * body.radius
        g = op.norm(op.pseudo_newtonian_gravity([r, 0, 0], body.mu, body.radius)) * k
        if g > max_accel_at(r - body.radius):
            lo = x
        else:
            hi = x
    return hi * body.radius


def danger(body, r, applied, max_accel):
    x = r / body.radius
    load = applied / max_accel
    out = {"danger": max(0.0, min(1.0, 1.25 - math.log(max(x, 1.01)) / math.log(60))),
           "dilation": op.time_dilation(r, body.radius), "rs": x}
    if load > 1:
        out.update(level="danger", text="POINT OF NO RETURN PASSED")
    elif load > .45 or x < 9:
        out.update(level="danger", text="POINT OF NO RETURN AHEAD")
    elif x < 25:
        out.update(level="caution", text="GRAVITATIONAL SHEAR - WARP INHIBITED")
    elif x < 60:
        out.update(level="caution", text="DEEP GRAVITY WELL")
    return out
