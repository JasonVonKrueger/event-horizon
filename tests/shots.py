def over(name, lon, lat, radii, sun=62, fov=50, tilt=0.0):
    """Camera above a body-fixed longitude and latitude (radians) while the Sun stands *sun* degrees from its zenith."""
    b = sim.system.by_name[name]
    view(name, 3.0)
    c = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    s = R.lights_at(b)[0][0]
    b.d["lon0"] = min(range(0, 360, 2), key=lambda q: (b.d.__setitem__("lon0", q), abs(math.degrees(math.acos(float(b.rotation(sim.t) @ c @ s))) - sun))[1])
    m = b.rotation(sim.t)
    d, up = m @ c, m[:, 2]
    pos = sim.states[b][0] + d * b.radius * radii
    f = op.unit(-d + up * tilt)
    k = op.quat_matrix(op.quat_look(f, up))
    sim.ship.pos = d * b.radius * radii
    return dict(pos=pos, off=np.zeros(3), r=k[:, 0], u=k[:, 2], f=k[:, 1], fov=math.radians(fov), mode="NONE", ly=sim.system.pos_ly + pos / 9.4607304725808e12)


def facing(name, lon, lat, *a, **k):
    """As view(), with the planet turned so that a body-fixed longitude and latitude (radians) face the camera."""
    b = sim.system.by_name[name]
    c = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    cam = view(name, *a, **k)
    d = op.unit(cam["pos"] - sim.states[b][0])
    b.d["lon0"] = max(range(0, 360, 3), key=lambda q: (b.d.__setitem__("lon0", q), float(b.rotation(sim.t) @ c @ d))[1])
    return cam


# Shot list for tests/shot.py: name -> () -> (camera, draw ship?)
SHOTS = {
    "earth": lambda: (view("Aurelia", 3.2, 55), False),
    "earth_close": lambda: (view("Aurelia", 1.09, 62, aim=.75, fov=62), False),
    "earth_night": lambda: (view("Aurelia", 2.6, 142), False),
    "moon": lambda: (view("Selene", 3.0, 58), False),
    "moon_close": lambda: (view("Selene", 1.12, 68, aim=.8, fov=60), False),
    "cinder": lambda: (view("Cinder", 3.0, 50), False),
    "mars": lambda: (view("Rhodan", 3.0, 45), False),
    "jupiter": lambda: (view("Goliath", 3.4, 40), False),
    "brask": lambda: (view("Brask", 3.0, 50), False),
    "ysolde": lambda: (view("Ysolde", 3.0, 50), False),
    "mirelle": lambda: (view("Mirelle", 3.2, 110, lift=-10), False),
    "boreal": lambda: (view("Boreal", 3.0, 50), False),
    "saturn": lambda: (view("Seraphine", 5.4, 48, lift=22), False),
    "saturn_back": lambda: (view("Seraphine", 4.2, 135, lift=-14), False),
    "cinder_close": lambda: (view("Cinder", 1.12, 62, aim=.8, fov=60), False),
    "mars_close": lambda: (view("Rhodan", 1.10, 60, aim=.78, fov=60), False),
    "jupiter_close": lambda: (view("Goliath", 1.25, 55, aim=.75, fov=60), False),
    "brask_close": lambda: (view("Brask", 1.3, 45, aim=.45, fov=60), False),
    "ysolde_close": lambda: (view("Ysolde", 1.12, 60, aim=.8, fov=60), False),
    "orrin": lambda: (view("Orrin", 3.0, 50), False),
    "boreal_close": lambda: (view("Boreal", 1.12, 62, aim=.8, fov=60), False),
    "saturn_close": lambda: (view("Seraphine", 1.6, 60, lift=12, aim=.6, fov=65), False),
    "rift": lambda: (facing("Rhodan", -.35, 0, 2.6, 45, lift=0), False),
    "rift_close": lambda: (over("Rhodan", 0, -.1, 1.45), False),
    "rift_low": lambda: (over("Rhodan", .25, -.32, 1.09, sun=70, fov=62, tilt=1.3), False),
    "shields": lambda: (over("Rhodan", -1.05, .12, 1.55, sun=66), False),
    "red_storm": lambda: (facing("Goliath", 0, -.38, 2.6, 38, lift=-10), False),
    "storm_close": lambda: (over("Goliath", .12, -.38, 1.55, sun=40), False),
    "brask_night": lambda: (view("Brask", 2.6, 118), False),
    "calder": lambda: (view("Calder", 3.0, 50), False),
    "thole": lambda: (view("Thole", 3.0, 70), False),
    "thole_close": lambda: (view("Thole", 1.2, 75, aim=.8, fov=60), False),
    "sun": lambda: (view("Helios", 3.4, 0), False),
    "sun_far": lambda: (view("Aurelia", 6.0, 172, aim=.05, fov=60), False),
    "ignis": lambda: (view("Ignis", 3.0, 78, system="nyx"), False),
    "janus": lambda: (view("Janus", 3.2, 60, system="nyx"), False),
    "ocean": lambda: (view("Thalassa", 3.2, 60, system="nyx"), False),
    "nereis": lambda: (view("Nereis", 3.0, 55, system="nyx"), False),
    "tartarus": lambda: (view("Tartarus", 3.0, 65, system="abyss"), False),
    "hole": lambda: (view("Abyss", 62, 80, lift=2, system="abyss", fov=48), False),
    "hole_close": lambda: (view("Abyss", 34, 30, lift=-6, system="abyss", fov=62), False),
    "hole_far": lambda: (view("Abyss", 170, 60, lift=5, system="abyss", fov=60), False),
    "ck": lambda: ck(),
    "ck_moon": lambda: ck("Selene"),
    "ck_down": lambda: ck(pitch=-.42),
    "ck_up": lambda: ck(pitch=.62),
    "ck_left": lambda: ck(pitch=-.12, yaw=.95),
    "ck_right": lambda: ck(pitch=-.25, yaw=-.75),
    "ck_back": lambda: ck(yaw=2.4),
    "ck_warp": lambda: ck(warp=1.0),
    "chase": lambda: chase(.65, .22, 78),
    "chase_side": lambda: chase(1.6, .12, 72),
    "chase_front": lambda: chase(2.55, .20, 62),
    "chase_warp": lambda: chase(.5, .16, 85, warp=1.0),
    "belt": lambda: rocks("The Girdle", [3, -11, 2]),
    "ringplane": lambda: rocks("Seraphine Ring Plane", None),
    "station": lambda: near("Erebus Station", .21, "nyx"),
    "relay": lambda: near("Wayfarer Relay", .022, "helios"),
    "comet": lambda: near("Comet Veyra", 90000, "helios"),
    "nucleus": lambda: near("Comet Veyra", 22, "helios"),
    "binary": lambda: pair("nyx", 14),
    "binary_far": lambda: pair("nyx", 60),
    "dwarf": lambda: pair("proc:1,1,-2", 14),
    "companion": lambda: behind("Abyss", "Leucothea", 170, 14),
    "einstein": lambda: behind("Abyss", "Leucothea", 170, .3),
    "arcs": lambda: behind("Abyss", "Leucothea", 170, 2.2),
    "proc1": lambda: (generated(0), False),
    "proc2": lambda: (generated(1), False),
    "proc3": lambda: (generated(2), False),
    "proc4": lambda: (generated(3), False),
    "neb_edge": lambda: (neb("Veil", 1.2, 62), False),
    "neb_blue_in": lambda: (neb("Cobalt", .55, 62), False),
    "neb_dark_in": lambda: (neb("Hollow", 1.1, 62), False),
    "neb_pn_in": lambda: (neb("Iris", .8, 62), False),
    "neb_snr_in": lambda: (neb("Cassandra", .7, 62), False),
    "neb_veil": lambda: (neb("Veil", 2.6), False),
    "neb_in": lambda: (neb("Veil", .5), False),
    "neb_blue": lambda: (neb("Cobalt", 2.4), False),
    "neb_dark": lambda: (neb("Hollow", 2.4), False),
    "neb_pn": lambda: (neb("Iris", 2.6), False),
    "neb_snr": lambda: (neb("Cassandra", 2.6), False),
    "h_ck": lambda: ck(),
    "h_orbit": lambda: orbit(0),
    "h_hidden": lambda: orbit(62),
    "h_side": lambda: orbit(0, .55),
    "h_chase": lambda: chase(.65, .22, 125),
    "h_map": lambda: ck(),
    "h_stars": lambda: ck(),
    "h_pause": lambda: ck(),
    "h_help": lambda: ck(),
}


def _tgt(n="Selene"):
    sim.nav.select(sim.nav.search(n)[0])


HUD_SHOTS = {
    "h_ck": lambda: (_tgt(), sim.notify("TARGET: SELENE")),
    "h_orbit": _tgt, "h_hidden": _tgt, "h_side": _tgt, "h_chase": _tgt,
    "h_map": lambda: (_tgt("Goliath"), HUD.toggle_map()),
    "h_stars": lambda: (_tgt("Nyx"), setattr(HUD, "map", "STARS")),
    "h_pause": lambda: setattr(HUD, "paused", True),
    "h_help": lambda: setattr(HUD, "show_help", True),
    **{k: lambda: None for k in ("i_moon", "i_moon_seat", "i_rover", "i_rover_seat", "i_20km", "i_600m", "r_night_seat")},
    "i_help": lambda: setattr(HUD, "show_help", True),
}


def neb(name, d, fov=50):
    n = next(n for n in sim.universe.nebulae if name in n.name)
    a = op.unit([.8, .5, .25])
    ly = n.pos_ly - a * n.radius_ly * d
    sim.ship.ref = sim.system.root
    sim.ship.pos = (ly - sim.system.pos_ly) * rn.LY
    m = op.quat_matrix(op.quat_look(a, [0, 0, 1]))
    return dict(pos=sim.ship.pos.copy(), off=np.zeros(3), r=m[:, 0], u=m[:, 2], f=m[:, 1], fov=math.radians(fov), mode="NONE", ly=ly)


def go_system(key):
    if sim.system.key != key:
        sim._load_system(key)
        sim.ship.ref = sim.system.root
        sim.nav.refresh_markers(True)


def look(pos, f, fov):
    """Free camera at a system position (km), looking along *f*."""
    sim.ship.ref = sim.system.root
    sim.ship.pos = pos - sim.states[sim.system.root][0]
    m = op.quat_matrix(op.quat_look(f, [0, 0, 1]))
    return dict(pos=pos, off=np.zeros(3), r=m[:, 0], u=m[:, 2], f=m[:, 1], fov=math.radians(fov), mode="NONE", ly=sim.system.pos_ly + pos / rn.LY)


def pair(key, radii, fov=50):
    """Both stars of a binary, seen from the side, *radii* combined star radii away or far enough to frame them."""
    go_system(key)
    a, b = sim.system.stars[:2]
    pa, pb = sim.states[a][0], sim.states[b][0]
    s = pb - pa
    d = max(op.norm(s) * .9, radii * (a.radius + b.radius))
    v = op.unit(np.cross(s, [0, 0, 1.0]) + np.array([0, 0, .25]) * op.norm(s))
    mid = (pa + pb) / 2
    return look(mid + v * d, -v, fov), False


def behind(hole, star, rs, deg, fov=50):
    """Black hole in the centre with a star *deg* degrees from directly behind it."""
    go_system("abyss")
    h, s = sim.system.by_name[hole], sim.system.by_name[star]
    to = op.unit(sim.states[s][0] - sim.states[h][0])
    side = op.unit(np.cross(to, [0, 0, 1.0]))
    f = to * math.cos(math.radians(deg)) + side * math.sin(math.radians(deg))
    return look(sim.states[h][0] - f * h.radius * rs, f, fov), False


def generated(i):
    """Arrival world of the i-th nearest generated system."""
    ms = sorted((m for m in sim.universe.markers(np.zeros(3)) if m.key.startswith("proc")), key=lambda m: op.norm(m.pos_ly))
    go_system(ms[i].key)
    return view(sim.system.d["arrival"]["body"], 3.0, 55)


from camera import CameraRig
rig = CameraRig(68)


def ck(target=None, pitch=0.0, warp=0.0, yaw=0.0):
    rig.mode, rig.pitch, rig.yaw = "COCKPIT", pitch, yaw
    HUD.draw_mfd(R)
    sim.warp.field = warp
    if warp:
        sim.ship.throttle = .5
    return rn.camera_dict(sim, rig), True


def orbit(up, yaw=0.0):
    """Cockpit over Selene with the nose raised *up* degrees above the moon."""
    b = sim.system.by_name["Selene"]
    d = op.unit(R.lights_at(b)[0][0] + np.array([.3, -.4, .3]))        # sunlit side
    sim.ship.ref, sim.ship.pos = b, d * b.radius * 2.6
    t = op.unit(np.cross([0, 0, 1.0], d))
    a = math.radians(up)
    sim.ship.q = op.quat_look(-d * math.cos(a) + np.cross(d, t) * math.sin(a), np.cross(d, t) * math.cos(a) + d * math.sin(a))
    rig.mode, rig.yaw, rig.pitch = "COCKPIT", yaw, 0.0
    return rn.camera_dict(sim, rig), True


def chase(az, el, d, warp=0.0):
    rig.mode, rig.orbit, rig.dist, rig.q = "CHASE", [az, el], d, sim.ship.q.copy()
    sim.ship.throttle, sim.warp.field = .7, warp
    return rn.camera_dict(sim, rig), True


def rocks(name, pos):
    b = sim.system.by_name[name]
    sim.ship.ref = b
    sim.ship.pos = np.array(pos, float) if pos else op.unit([.3, -.8, .25]) * .9
    sim.rocks.update(sim)
    s = R.lights_at(b)[0][0]
    side = op.unit(np.cross(s, [0, 0, 1]))
    sim.ship.q = op.quat_look(side + s * .25 if pos else -sim.ship.pos, [0, 0, 1])
    rig.mode, rig.orbit, rig.dist, rig.q = "CHASE", [.5, .18], 110, sim.ship.q.copy()
    return rn.camera_dict(sim, rig), True


def near(name, d, system):
    if sim.system.key != system:
        sim._load_system(system)
        sim.ship.ref = sim.system.root
        sim.nav.refresh_markers(True)
    b = sim.system.by_name[name]
    s = R.lights_at(b)[0][0]
    v = op.unit(s * .55 + op.unit(np.cross(s, [.1, .1, 1])) * .8 + np.array([0, 0, .25]))
    sim.ship.ref, sim.ship.pos = b, v * d
    m = op.quat_matrix(op.quat_look(-v, [0, 0, 1]))
    pos = sim.states[b][0] + sim.ship.pos
    return dict(pos=pos, off=np.zeros(3), r=m[:, 0], u=m[:, 2], f=m[:, 1], fov=math.radians(45), mode="NONE", ly=sim.system.pos_ly + pos / rn.LY), False


def landing(name, system="helios", what="chase", drive=0.0, lamps=False, az=.6, el=.18, dist=None, agl=None, yaw=0.0, pitch=None, night=False):
    """Run a real landing without a window, then look at it. what: chase, cabin, rover, seat, descent."""
    from camera import CameraRig
    sim.threaded = False
    key = (system, name)
    if landing.at != key or sim.exp is None:
        sim._end_expedition()
        if sim.system.key != system:
            sim._load_system(system)
        b = sim.system.by_name[name]
        r = b.safe_distance
        d = op.unit([.5, .8, .33])
        sim.ship.ref, sim.ship.pos = b, d * r
        sim.ship.vel = op.unit(np.cross([0, 0, 1.0], d)) * op.circular_velocity(b.mu, r)
        sim.ship.coasting = True
        sim.nav.refresh_markers(True)
        sim.command("lander")
        sim.command("autopilot")
        landing.at = key
    e = sim.exp
    if not agl and not e.landed and not e.driving:              # skip the way down: start 40 m above the chosen site
        T, L = e.terrain, e.lander
        L.p = e.site * (T.R + 9000)
        e._ground(True)
        L.p = e.site * (T.R + T.height(*T.to_xy(e.site)) + 40)
        e._ground(True)
        L.v[:] = 0
        spot = T.flat_spot(*T.to_xy(e.site))
        e.site, e.fine_site = np.array(T.direction(*spot)), True
    stop = (lambda: e.agl < agl) if agl else (lambda: e.landed)
    for _ in range(60 * 200):
        if stop() or sim.destroyed or e.driving:
            break
        sim.update(1 / 60)
    if drive and not e.driving:
        sim.command("lander")
        sim.controls.held.add("forward")
        for i in range(int(drive * 60)):
            sim.controls.held.discard("right")
            if i % 200 > 120:
                sim.controls.held.add("right")
            sim.update(1 / 60)
        sim.controls.clear()
    if night:
        while float(e.sun() @ op.unit(e.craft.p)) > -.25:
            sim.t += e.body.period / 40 if e.body.d.get("tidally_locked") else e.body.rotation_period / 40
            sim.states = sim.system.positions(sim.t)
        for _ in range(8):
            sim.update(1 / 60)
        landing.at = None
    e.lamps = lamps
    rig = landing.rig = CameraRig(68)
    rig.board(sim.ship)
    rig.mode = "COCKPIT" if what == "seat" else "CHASE"
    rig.orbit = [az, el]
    rig.yaw = yaw
    if pitch is not None:
        rig.pitch = pitch
    if dist:
        rig.dist = dist
    for _ in range(3):
        rig.update(sim.ship, .5)
        rig.yaw, rig.pitch = yaw, pitch if pitch is not None else rig.pitch
    R.sky = None if system != "helios" else R.sky
    HUD.screens.full = True
    if what == "seat":
        HUD.draw_mfd(R)
    return rn.camera_dict(sim, rig), True


landing.at = None
SHOTS.update({
    "l_moon": lambda: landing("Selene"),
    "l_moon_seat": lambda: landing("Selene", what="seat"),
    "r_moon": lambda: landing("Selene", drive=9, el=.25),
    "r_moon_seat": lambda: landing("Selene", what="seat", drive=9),
    "r_moon_wide": lambda: landing("Selene", drive=9, az=2.4, el=.12, dist=30),
    "d_moon_200km": lambda: landing("Selene", what="seat", agl=2.0e5, pitch=-.2),
    "d_moon_20km": lambda: landing("Selene", what="seat", agl=2.0e4, pitch=-.2),
    "d_moon_600m": lambda: landing("Selene", what="seat", agl=600, pitch=-.3),
    "d_moon_12m": lambda: landing("Selene", agl=12, dist=30),
    "l_earth": lambda: landing("Aurelia"),
    "r_earth": lambda: landing("Aurelia", drive=9, el=.2),
    "r_earth_seat": lambda: landing("Aurelia", what="seat", drive=9),
    "d_earth_20km": lambda: landing("Aurelia", what="seat", agl=2.0e4, pitch=-.2),
    "l_mars": lambda: landing("Rhodan"),
    "r_mars": lambda: landing("Rhodan", drive=9, el=.2),
    "r_mars_seat": lambda: landing("Rhodan", what="seat", drive=9),
    "l_ice": lambda: landing("Ysolde"),
    "r_ignis": lambda: landing("Ignis", "nyx", drive=7, el=.2),
    "r_thole": lambda: landing("Thole", drive=7, el=.2),
    "i_20km": lambda: landing("Selene", what="seat", agl=2.0e4, pitch=0),        # with the interface
    "i_600m": lambda: landing("Selene", what="seat", agl=600, pitch=0),
    "i_moon": lambda: landing("Selene"),
    "i_moon_seat": lambda: landing("Selene", what="seat", pitch=0),
    "i_rover": lambda: landing("Selene", drive=9, el=.25),
    "i_rover_seat": lambda: landing("Selene", what="seat", drive=9),
    "i_help": lambda: landing("Selene", drive=9, el=.25),
    "r_night": lambda: landing("Selene", what="chase", drive=6, lamps=True, el=.3, night=True),
    "r_night_seat": lambda: landing("Selene", what="seat", drive=6, lamps=True, night=True),
})
