"""Configuration, physical constants, unit formatting and portable project paths.

Units used by the whole simulation: kilometres, km/s, seconds, kilograms.
Nothing in this module depends on Blender.
"""
import copy
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
SAVES = os.path.join(ROOT, "saves")
SHADERS = os.path.join(ROOT, "assets", "shaders")
ROCK_FILES = [f"asteroids/rock_{i:02d}_lod{l}.npz" for i in range(12) for l in range(3)] + ["asteroids/nucleus.npz"]
ASSET_FILES = ROCK_FILES + ["spacecraft/hull.npz", "spacecraft/cockpit.npz", "spacecraft/canopy.npz", "stations/station.npz",
                            "stations/satellite.npz", "textures/noise_128.npy",
                            *(f"landing/{n}.npz" for n in ("lander", "cabin", "cabin_glass", "rover", "wheel"))]


def missing_assets():
    """Files the simulator will need later in a flight, so that a broken copy is reported before take-off."""
    return [n for n in ASSET_FILES if not os.path.exists(os.path.join(ROOT, "assets", *n.split("/")))]

# --- physical constants ------------------------------------------------------
G = 6.67430e-20                 # km^3 kg^-1 s^-2
C = 299792.458                  # km/s
AU = 149597870.7                # km
LY = 9.4607304725808e12         # km
LIGHT_SECOND = C                # km
M_SUN = 1.98847e30              # kg
M_EARTH = 5.9722e24             # kg
R_SUN = 695700.0                # km
R_EARTH = 6371.0                # km
G0 = 9.80665e-3                 # km/s^2
DAY = 86400.0

PRESETS = {
    # render_scale: space pass, mesh_ss: supersampling of ship/cockpit,
    # oct: extra procedural octaves, nebula_div: volumetric resolution divisor
    "LOW":       dict(render_scale=0.50, mesh_ss=1.0, oct=-3, atmo_steps=6,  nebula_div=4, nebula_steps=28,
                      bh_steps=90,  shadow=1024, sky=2048, stars=16000, rocks=250),
    "MEDIUM":    dict(render_scale=0.75, mesh_ss=1.0, oct=-1, atmo_steps=8,  nebula_div=4, nebula_steps=42,
                      bh_steps=130, shadow=2048, sky=3072, stars=30000, rocks=450),
    "HIGH":      dict(render_scale=1.00, mesh_ss=1.5, oct=0,  atmo_steps=12, nebula_div=3, nebula_steps=60,
                      bh_steps=180, shadow=2048, sky=4096, stars=45000, rocks=800),
    "ULTRA":     dict(render_scale=1.25, mesh_ss=2.0, oct=1,  atmo_steps=16, nebula_div=2, nebula_steps=88,
                      bh_steps=240, shadow=4096, sky=4096, stars=60000, rocks=1400),
    "CINEMATIC": dict(render_scale=2.00, mesh_ss=2.0, oct=2,  atmo_steps=28, nebula_div=1, nebula_steps=130,
                      bh_steps=360, shadow=4096, sky=8192, stars=80000, rocks=2000),
}

DEFAULT_SETTINGS = {
    "graphics_preset": "HIGH",
    "adaptive_resolution": True,
    "target_fps": 60,
    "fov_deg": 68.0,
    "mouse_sensitivity": 1.0,
    "invert_y": False,
    "bloom": 0.055,
    "lens_flare": 0.35,
    "nebula_enhancement": 1.0,
    "star_brightness": 1.0,
    "ui_scale": 1.0,
    "fixed_timestep": 1.0 / 120.0,
    "physics": {
        "main_accel_kms2": 0.045,
        "rcs_accel_kms2": 0.018,
        "boost_multiplier": 6.0,
        "max_rate_deg": 52.0,
        "gravity_compensation": True,
    },
    "warp": {
        "factors_c": [0, 1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8],
        "smart_cruise": True,
        "charge_seconds": 3.0,
        "countdown_seconds": 3.0,
        "target_times_s": {
            "moon": [5, 15], "planet": [15, 45], "system": [30, 90],
            "interstellar": [30, 120], "distant": [60, 180],
        },
    },
    "universe_seed": 7401,
}

DEFAULT_CONTROLS = {
    "forward": ["W"], "reverse": ["S"], "left": ["A"], "right": ["D"],
    "up": ["R"], "down": ["F"], "roll_left": ["Q"], "roll_right": ["E"],
    "boost": ["LEFT_SHIFT", "RIGHT_SHIFT"], "brake": ["SPACE"],
    "match_velocity": ["X"], "toggle_assist": ["G"], "target_reticle": ["T"],
    "cycle_target": ["TAB"], "map": ["M"], "autopilot": ["P"], "orbit": ["O"],
    "warp": ["J"],
    "warp_up": ["EQUAL", "PLUS", "NUMPAD_PLUS"], "warp_down": ["MINUS", "NUMPAD_MINUS"],
    "smart_cruise": ["K"], "camera": ["C"], "hud": ["H"], "help": ["F1"],
    "save": ["F5"], "load": ["F9"], "screenshot": ["F12"],
    "pause": ["ESC"], "scan": ["V"], "search": ["SLASH"], "return_previous": ["BACK_SPACE"],
    "time_faster": ["PERIOD"], "time_slower": ["COMMA"],
    "accel_up": ["RIGHT_BRACKET"], "accel_down": ["LEFT_BRACKET"],
    "look": ["RIGHTMOUSE", "LEFT_ALT"], "zoom_in": ["WHEELUPMOUSE"], "zoom_out": ["WHEELDOWNMOUSE"],
    "lander": ["L"], "lamps": ["N"],
}


def _merge(base, extra):
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_json(name, default):
    """Load data/<name>, overlaying it on *default*; write the default if missing."""
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        save_json(name, default)
        return copy.deepcopy(default)
    with open(path, encoding="utf-8") as fh:
        return _merge(default, json.load(fh))


def save_json(name, data):
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, name), "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def load_settings():
    return load_json("settings.json", DEFAULT_SETTINGS)


def load_controls():
    return load_json("controls.json", DEFAULT_CONTROLS)


# --- formatting --------------------------------------------------------------
def fmt_distance(km):
    a = abs(km)
    if a < 1.0:
        return f"{km * 1000:.0f} m"
    if a < 100:
        return f"{km:.2f} km"
    if a < 1.0e7:
        return f"{km:,.0f} km"
    if a < 0.1 * AU:
        return f"{km / 1e6:,.2f} M km"
    if a < 0.1 * LY:
        return f"{km / AU:,.2f} AU"
    return f"{km / LY:,.2f} light-years"


def fmt_speed(kms):
    a = abs(kms)
    if a < 1.0:
        return f"{kms * 1000:.0f} m/s"
    if a < 1000:
        return f"{kms:.2f} km/s"
    if a < 0.01 * C:
        return f"{kms:,.0f} km/s"
    if a < 1000 * C:
        return f"{kms / C:,.2f} c"
    return f"{kms / C:,.0f} c"


def fmt_time(s):
    if s is None or not math.isfinite(s):
        return "--"
    s = max(0.0, s)
    if s < 60:
        return f"{s:.0f} s"
    if s < 3600:
        return f"{int(s // 60)} m {int(s % 60):02d} s"
    if s < DAY:
        return f"{int(s // 3600)} h {int(s % 3600 // 60):02d} m"
    if s < 730 * DAY:
        return f"{s / DAY:,.1f} d"
    return f"{s / (365.25 * DAY):,.1f} yr"


def fmt_mass(kg):
    if kg > 0.05 * M_SUN:
        return f"{kg / M_SUN:.2f} solar masses"
    if kg > 0.001 * M_EARTH:
        return f"{kg / M_EARTH:.3g} Earth masses"
    return f"{kg:.2e} kg"
