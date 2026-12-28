"""Headless simulation tests. Run: python tests/run_tests.py (needs numpy; Blender's python works)."""
import math
import os
import sys
import unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import configuration as cfg
import orbital_physics as op
import procedural_generation as pg
import warp_drive as wd
import black_hole
import save_system
from configuration import C, LY, AU
from simulation import Simulation

DT = 1 / 60


def run(sim, seconds, until=None):
    t = 0
    while t < seconds:
        sim.update(DT)
        t += DT
        if until and until():
            return t
    return None if until else t


class Physics(unittest.TestCase):
    def test_kepler_matches_propagation(self):
        mu = 398600.4
        p0, v0 = op.kepler_state(12000, .4, .5, 1, 2, .3, mu, 0)
        p1, v1 = op.kepler_state(12000, .4, .5, 1, 2, .3, mu, 50000)
        r, v = op.propagate(p0, v0, mu, 50000)
        self.assertLess(op.norm(r - p1), 1e-3)
        self.assertLess(op.norm(v - v1), 1e-6)

    def test_leapfrog_orbit_energy(self):
        mu, p = 398600.4, np.array([7000.0, 0, 0])
        v = np.array([0, op.circular_velocity(mu, 7000), 0])
        for _ in range(60000):
            p, v = op.leapfrog(p, v, lambda x: op.gravity(x, mu), .1)
        self.assertAlmostEqual(op.norm(p) / 7000, 1, places=5)

    def test_schwarzschild(self):
        self.assertAlmostEqual(op.schwarzschild_radius(cfg.M_SUN), 2.953, places=2)

    def test_quaternion_look(self):
        # Half-turns (facing -Y) used to come back mirrored in elevation.
        for f in ([0, 1, 0], [1, 2, 3], [0, 0, 1], [0, -1, 0], [0, -.97, -.24], [-0.0, -.97, -.24], [1e-9, -.97, .24], [-1e-9, -1, .5]):
            m = op.quat_matrix(op.quat_look(f, [0, 0, 1]))
            np.testing.assert_allclose(m[:, 1], op.unit(f), atol=1e-9)
            self.assertAlmostEqual(np.linalg.det(m), 1)

    def test_units(self):
        self.assertEqual(cfg.fmt_distance(850), "850 km")
        self.assertEqual(cfg.fmt_distance(384400), "384,400 km")
        self.assertEqual(cfg.fmt_distance(1.52 * AU), "1.52 AU")
        self.assertEqual(cfg.fmt_distance(4.37 * LY), "4.37 light-years")


class Procedural(unittest.TestCase):
    def test_determinism(self):
        a, b = (pg.asteroid_chunk((1, -2, 0), 14, 1, [1, 1, 1, 1], 160, 5) for _ in range(2))
        np.testing.assert_array_equal(a, b)
        found = [pg.generate_system((i, 1, 2), 7401) for i in range(12)]
        self.assertEqual(found, [pg.generate_system((i, 1, 2), 7401) for i in range(12)])
        self.assertTrue(any(found))

    def test_generated_systems_load(self):
        sim = Simulation()
        n = 0
        for m in sim.nav.markers:
            if m.kind == "system" and m.key.startswith("proc"):
                s = sim.universe.load(m.key)
                self.assertTrue(all(np.isfinite(p).all() for p, _ in s.positions(1e7).values()))
                n += 1
        self.assertGreater(n, 5)


    def binaries(self, radius=45):
        u = Simulation().universe
        for m in u.markers(np.zeros(3), radius):
            if m.key.startswith("proc") and m.d["bodies"][0]["kind"] == "barycenter":
                yield u.load(m.key)

    def test_generated_binaries(self):
        n = dwarfs = 0
        for s in self.binaries():
            n += 1
            a, b = s.stars
            dwarfs += b.is_compact
            self.assertGreaterEqual(a.luminosity, b.luminosity, s.name)
            self.assertLess(a.radius + b.radius, a.a * (1 - a.ecc) * .5, f"{s.name}: stars too close")
            for t in (0, 1e6, 3e7):
                p = s.positions(t)
                balance = p[a][0] * a.mass + p[b][0] * b.mass
                self.assertLess(op.norm(balance) / (a.mass * op.norm(p[a][0])), 1e-9, f"{s.name}: barycentre moves")
            for q in s.bodies:
                if q.kind == "planet":
                    self.assertGreater(q.a * (1 - q.ecc), 2.5 * a.a * (1 + a.ecc), f"{q.name}: unstable orbit")
            if b.is_compact:
                self.assertLess(b.safe_distance, a.a, s.name)
        self.assertGreater(n, 15)
        self.assertGreater(dwarfs, 2)

    def test_binary_step_keeps_the_rest(self):
        """The binary step may change orbits' size and parents, but no name, place or planet."""
        u = Simulation().universe
        real = pg._make_binary
        try:
            for m in u.markers(np.zeros(3), 40):
                if not m.key.startswith("proc"):
                    continue
                cell = tuple(int(x) for x in m.key[5:].split(","))
                pg._make_binary = lambda c, s, name, bodies: bodies
                plain = pg.generate_system(cell, 7401)
                pg._make_binary = real
                full = pg.generate_system(cell, 7401)
                self.assertEqual((plain["name"], plain["pos_ly"], plain["seed"], plain["arrival"]), (full["name"], full["pos_ly"], full["seed"], full["arrival"]))
                worlds = [[(b["name"], b.get("shader"), b.get("temp_k")) for b in r["bodies"] if b["kind"] in ("planet", "moon")] for r in (plain, full)]
                self.assertEqual(*worlds)
        finally:
            pg._make_binary = real

    def test_nebula_stars(self):
        for n in Simulation().universe.nebulae:
            a = pg.nebula_stars(n.d)
            pg._NEB_STARS.clear()
            b = pg.nebula_stars(n.d)
            self.assertTrue(a)
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x[0], y[0])
                self.assertEqual(x[1], y[1])
            self.assertTrue(all(np.isfinite(p).all() and f > 0 for p, f, _ in a), n.name)


class Warp(unittest.TestCase):
    def test_factor_table(self):
        t = cfg.DEFAULT_SETTINGS["warp"]["factors_c"]
        for f in range(1, 10):
            self.assertAlmostEqual(wd.factor_to_speed(f, t) / C / 10 ** (f - 1), 1)
        self.assertAlmostEqual(wd.speed_to_factor(wd.factor_to_speed(4.6, t), t), 4.6)

    def test_eta_matches_integration(self):
        w = wd.WarpDrive(cfg.DEFAULT_SETTINGS)
        w.set_path(np.array([[0, 0, 0], [1e8, 0, 0.0]]), 1000, 100, "planet")
        eta = w.time_to_go()
        w.timer = 9
        t = 0
        while not w.advance(DT):
            t += DT
        self.assertLess(abs(t - eta) / eta, .05)

    def test_detour(self):
        pts, names, ok = wd.plan_path([-100, 0, 0], [100, 0, 0], [(np.zeros(3), 10, "X")])
        self.assertTrue(ok)
        self.assertEqual(names, ["X"])
        self.assertGreater(min(op.segment_sphere_clearance(pts[i], pts[i + 1], np.zeros(3))[0] for i in range(len(pts) - 1)), 10)


class Camera(unittest.TestCase):
    def test_pose_right_after_switching(self):
        from camera import CameraRig
        sim, rig = Simulation(), CameraRig(68)
        for _ in range(6):
            off, r, u, f = rig.pose(sim.ship)           # drawn before any update
            self.assertAlmostEqual(float(np.linalg.norm(f)), 1, 6)
            self.assertAlmostEqual(float(r @ f), 0, 6)
            rig.cycle()


class Voyage(unittest.TestCase):
    def test_new_course_right_after_arrival(self):
        """Turning to face the last destination must not fight the next alignment."""
        sim = Simulation()
        self.travel(sim, "Goliath", 15, 95)
        self.travel(sim, "Aurelia", 15, 95)

    def travel(self, sim, name, tmin, tmax):
        sim.nav.select(sim.nav.search(name)[0])
        t = sim.nav.target
        self.assertTrue(sim.engage_warp(), sim.messages)
        self.assertIsNotNone(run(sim, 40, lambda: sim.warp.cruising), "never cruised")
        lowest = [1e30]

        def done():
            for b in sim.system.bodies:
                if b.is_massive:
                    self.assertGreater(op.norm(sim.states[b][0] - sim.ship_pos), b.radius, f"passed through {b.name}")
            return not sim.warp.cruising
        took = run(sim, 260, done)
        self.assertIsNotNone(took)
        self.assertTrue(tmin <= took <= tmax, f"{name}: {took:.1f}s outside {tmin}-{tmax}")
        run(sim, 2.5)
        self.assertFalse(sim.warp.active)
        self.assertLess(sim.ship.speed, 1000)
        return t

    def test_first_objective_moon_orbit(self):
        sim = Simulation()
        moon = self.travel(sim, "Selene", 5, 16)
        self.assertIs(sim.ship.ref, moon)
        d = op.norm(sim.ship.pos)
        self.assertLess(abs(d - moon.safe_distance) / moon.safe_distance, .05)
        self.assertTrue(sim.command("orbit"))
        self.assertIsNotNone(run(sim, 60, lambda: sim.ship.coasting), "orbit not reached")
        r0 = op.norm(sim.ship.pos)
        run(sim, 20)
        self.assertLess(abs(op.norm(sim.ship.pos) - r0) / r0, 1e-3)
        a, e, *_ = op.orbit_elements(sim.ship.pos, sim.ship.vel, moon.mu)
        self.assertLess(e, .01)
        # A full orbit at x100 comes back to the same radius.
        sim.set_time_index(3)
        run(sim, 20)
        self.assertLess(abs(op.norm(sim.ship.pos) - r0) / r0, .02)

    def test_autopilot_full_trip(self):
        sim = Simulation()
        sim.nav.select(sim.system.by_name["Selene"])
        sim.command("autopilot")
        self.assertIsNotNone(run(sim, 90, lambda: sim.ship.coasting))
        self.assertEqual(sim.ship.ref.name, "Selene")

    # Every world of Helios: autopilot flies there from Aurelia and settles into a safe circular orbit.
    def orbits(self, *names, system="helios"):
        for name in names:
            sim = Simulation() if system == "helios" else self.leg(system, None, [])
            b = sim.system.by_name[name]
            sim.nav.select(b)
            sim.command("autopilot")
            self.assertIsNotNone(run(sim, 230, lambda: sim.ship.coasting), f"{name}: no orbit")
            self.assertIs(sim.ship.ref, b)
            _, e, pe, ap = op.orbit_elements(sim.ship.pos, sim.ship.vel, b.mu)
            self.assertLess(e, .02, name)
            self.assertGreater(pe, b.radius + b.atmo_height, name)
            self.assertLess(ap, b.soi, name)

    def test_helios_orbits_1(self):
        self.orbits("Cinder", "Rhodan", "Calder")

    def test_helios_orbits_2(self):
        self.orbits("Goliath", "Brask", "Ysolde")

    def test_helios_orbits_3(self):
        self.orbits("Orrin", "Seraphine", "Mirelle")

    def test_helios_orbits_4(self):
        self.orbits("Thole", "Boreal")

    def test_nyx_orbits_1(self):
        self.orbits("Ignis", "Janus", "Thalassa", system="nyx")

    def test_nyx_orbits_2(self):
        self.orbits("Nereis", "Phorcys", "Galene", system="nyx")

    def test_abyss_orbits(self):
        self.orbits("Tartarus", system="abyss")       # at stars the autopilot holds position instead

    def generated(self, dwarf):
        """Fly from Helios to a generated binary, orbit its first world, then visit both stars."""
        sim = Simulation()
        pick = next(m for m in sorted(sim.universe.markers(np.zeros(3), 26), key=lambda m: op.norm(m.pos_ly)) if m.key.startswith("proc") and
                    len(s := sim.universe.load(m.key).stars) == 2 and s[1].is_compact == dwarf)
        sim.nav.markers = [m for m in sim.nav.markers if m.key != pick.key] + [pick]
        sim.nav.select(pick)
        self.assertTrue(sim.engage_warp(), sim.messages)
        self.assertIsNotNone(run(sim, 40, lambda: sim.warp.cruising), "never cruised")
        self.assertIsNotNone(run(sim, 185, lambda: not sim.warp.active), "never arrived")
        self.assertEqual(sim.system.key, pick.key)
        a, b = sim.system.stars
        for star in (a, b):
            self.travel(sim, star.name, 3, 95)
            self.assertGreater(op.norm(sim.ship.pos), star.radius * 2)
            d = op.norm(sim.states[star][0] - sim.ship_pos)
            run(sim, 20)
            self.assertIsNone(sim.destroyed)
            self.assertLess(abs(op.norm(sim.states[star][0] - sim.ship_pos) - d) / d, .1, f"{star.name}: hover does not hold")
        w = sim.system.by_name[sim.system.d["arrival"]["body"]]
        sim.nav.select(w)
        sim.command("autopilot")
        self.assertIsNotNone(run(sim, 230, lambda: sim.ship.coasting), f"{w.name}: no orbit")

    def test_generated_binary(self):
        self.generated(False)

    def test_generated_white_dwarf(self):
        self.generated(True)

    def nebula(self, name):
        sim = Simulation()
        n = next(n for n in sim.universe.nebulae if name in n.name)
        self.travel(sim, n.name, 30, 185)
        ly = sim.system.pos_ly + sim.ship_pos / LY
        self.assertLess(op.norm(ly - n.pos_ly), n.radius_ly * 2.2, "arrives too far away to see it")

    def test_nebula_veil(self):
        self.nebula("Veil")

    def test_nebula_cobalt(self):
        self.nebula("Cobalt")

    def test_nebula_hollow(self):
        self.nebula("Hollow")

    def test_nebula_iris(self):
        self.nebula("Iris")

    def test_nebula_cassandra(self):
        self.nebula("Cassandra")

    # One test per destination, so they run side by side.
    def matches(self, name):
        sim = Simulation()
        b = sim.system.by_name[name]
        sim.nav.select(b)
        sim.command("autopilot")
        self.assertIsNotNone(run(sim, 230, lambda: sim.autopilot.mode is None and not sim.warp.active), f"{name}: autopilot did not finish")
        self.assertLess(op.norm(sim.nav.relative_velocity(b)), .05, name)

    def test_matches_girdle(self):
        self.matches("The Girdle")

    def test_matches_ring_plane(self):
        self.matches("Seraphine Ring Plane")

    def test_matches_veyra(self):
        self.matches("Comet Veyra")

    def test_matches_ishtal(self):
        self.matches("Comet Ishtal")

    def test_matches_relay(self):
        self.matches("Wayfarer Relay")

    def test_helios_orbital_motion(self):
        sim = Simulation()
        for b in sim.system.bodies:
            if b.parent is None or b.period in (None, 0):
                continue
            p0, p1, half = (np.asarray(b.local_state(t)[0]) for t in (0, b.period, b.period / 2))
            self.assertLess(op.norm(p1 - p0) / op.norm(p0), 1e-3, f"{b.name} does not close its orbit")
            self.assertGreater(op.norm(half - p0) / op.norm(p0), .3, f"{b.name} does not move")
            if b.kind == "moon":
                self.assertLess(op.norm(p0), b.parent.soi, f"{b.name} is outside the reach of {b.parent.name}")
                self.assertGreater(op.norm(p0), b.parent.radius * 2, b.name)

    # The grand tour, split into legs that each start where the previous one ends.
    def leg(self, system, start, stops):
        sim = Simulation()
        if system != "helios":
            sim._load_system(system)
        if start is None:
            sim.ship.ref = sim.system.root
            sim.ship.pos = np.array([1.9, -1.1, .4]) * AU
        elif start == "deep":
            veil = next(n for n in sim.universe.nebulae if "Veil" in n.name)
            sim.ship.ref = sim.system.root
            sim.ship.pos = (veil.pos_ly - sim.system.pos_ly) * LY * .8
        else:
            body = sim.system.by_name[start]
            sim.ship.ref = body
            sim.ship.pos = op.unit([1, -.6, .3]) * body.safe_distance
        sim.nav.refresh_markers(True)
        for name, a, b in stops:
            self.travel(sim, name, a, b)
        return sim

    def test_tour_1_inner(self):
        sim = self.leg("helios", "Aurelia", [("Rhodan", 15, 48), ("The Girdle", 15, 60), ("Goliath", 15, 95)])
        self.assertIn("Goliath", sim.discoveries)

    def test_tour_2_outer(self):
        self.leg("helios", "Goliath", [("Seraphine Ring", 25, 95), ("Boreal", 30, 95)])

    def test_tour_3_comet_star(self):
        self.leg("helios", "Boreal", [("Comet Veyra", 15, 95), ("Helios", 15, 95)])

    def test_tour_4_interstellar(self):
        sim = self.leg("helios", "Helios", [("Nyx", 30, 125), ("Ignis", 15, 50)])
        self.assertEqual(sim.system.key, "nyx")

    def test_tour_5_station_nebula(self):
        self.leg("nyx", "Ignis", [("Erebus Station", 15, 50), ("Veil", 30, 125)])

    def test_tour_6_abyss(self):
        sim = self.leg("nyx", "deep", [("Abyss", 30, 185), ("Remnant", 5, 45), ("Leucothea", 10, 50)])
        self.assertEqual(sim.system.key, "abyss")

    def test_blocked_route_is_curved(self):
        sim = Simulation()
        e, m = sim.system.by_name["Aurelia"], sim.system.by_name["Selene"]
        sim.ship.pos = -op.unit(sim.states[m][0] - sim.states[e][0]) * 20000
        self.travel(sim, "Selene", 5, 17)

    def test_emergency_cancel(self):
        sim = Simulation()
        sim.nav.select(sim.nav.search("Goliath")[0])
        sim.engage_warp()
        run(sim, 40, lambda: sim.warp.cruising)
        run(sim, 6)
        sim.command("warp")
        run(sim, 2)
        self.assertFalse(sim.warp.active)
        self.assertLess(sim.ship.speed, 10)

    def test_free_warp_cannot_enter_planet(self):
        sim = Simulation()
        e = sim.system.by_name["Aurelia"]
        sim.ship.q = op.quat_look(-sim.ship.pos, [0, 0, 1])
        sim.nav.target = None
        sim.warp.factor = 5
        sim.engage_warp()
        run(sim, 30, lambda: sim.warp.state == wd.EXIT)
        self.assertGreater(op.norm(sim.ship.pos), e.exclusion_radius)

    def test_inhibited_in_well(self):
        sim = Simulation()
        sim.ship.pos = op.unit(sim.ship.pos) * 6400
        self.assertFalse(sim.engage_warp())


class Flight(unittest.TestCase):
    def test_newtonian_conserves_momentum(self):
        sim = Simulation()
        sim.command("toggle_assist")
        sim.ship.ref = sim.system.root
        sim.ship.pos = np.array([30 * AU, 5 * AU, 3 * AU])
        sim.controls.held.add("forward")
        run(sim, 2)
        sim.controls.held.clear()
        v = sim.ship.vel.copy()
        self.assertGreater(op.norm(v), .05)
        sim.controls.mouse = [.3, .1]
        run(sim, 5)
        np.testing.assert_allclose(sim.ship.vel, v, atol=1e-6)

    def test_assisted_brakes(self):
        sim = Simulation()
        sim.controls.held.add("forward")
        run(sim, 2)
        self.assertGreater(sim.ship.speed, 50)
        sim.controls.held.clear()
        run(sim, 12)
        self.assertLess(sim.ship.speed, 1)

    def test_impact_and_recovery(self):
        sim = Simulation()
        sim.ship.pos = op.unit(sim.ship.pos) * 6300
        run(sim, .1)
        self.assertTrue(sim.destroyed)
        run(sim, 6)
        self.assertIsNone(sim.destroyed)
        self.assertGreater(op.norm(sim.ship.pos), 6400)

    def test_black_hole_capture(self):
        sim = Simulation()
        sim._load_system("abyss")
        bh = sim.system.black_hole
        sim.ship.ref = bh
        sim.ship.pos = np.array([bh.radius * 60, 0, 20.0])
        sim.save_checkpoint()
        run(sim, 3)
        self.assertGreater(op.norm(sim.ship.pos), bh.radius * 55, "hover should hold at 60 rs")
        pnr = black_hole.point_of_no_return(bh, sim.flight.max_acceleration) / bh.radius
        self.assertTrue(1.5 < pnr < 12, pnr)
        sim.ship.pos = np.array([bh.radius * pnr * .7, 0, 0])
        sim.controls.held.update({"boost", "up"})
        self.assertIsNotNone(run(sim, 60, lambda: sim.destroyed), "should be captured")
        self.assertIn("HORIZON", sim.destroyed[0])

    def test_rock_collision(self):
        sim = Simulation()
        belt = sim.system.by_name["The Girdle"]
        sim.ship.ref = belt
        sim.ship.pos = np.array([5.0, 0, 0])
        sim.rocks.update(sim)
        self.assertGreater(len(sim.rocks.data), 300)
        rock = sim.rocks.data[np.argmax(sim.rocks.data[:, 3])]
        sim.ship.pos = rock[:3] + np.array([rock[3] + .2, 0, 0])
        sim.ship.vel = np.array([-.1, 0, 0])
        sim.command("toggle_assist")
        run(sim, .2)
        self.assertIsNotNone(sim.proximity)
        self.assertIsNotNone(run(sim, 6, lambda: sim.ship.integrity < 1))
        self.assertGreater(op.norm(sim.ship.pos - rock[:3]), rock[3] * .9)


def in_orbit(name, system="helios"):
    """The Meridian in a circular orbit, with terrain built in step with the simulation."""
    s = Simulation()
    s.threaded = False
    if system != "helios":
        s._load_system(system)
    b = s.system.by_name[name]
    d = op.unit([.5, .8, .33])
    s.ship.ref, s.ship.pos = b, d * b.safe_distance
    s.ship.vel = op.unit(np.cross([0, 0, 1.0], d)) * op.circular_velocity(b.mu, b.safe_distance)
    s.ship.coasting = True
    return s


def grounded(name="Selene"):
    """Lander just above its chosen site, then down by itself."""
    s = in_orbit(name)
    s.command("lander")
    s.command("autopilot")
    e = s.exp
    for h in (9000, 60):
        e.lander.p = e.site * (e.terrain.R + e.terrain.height(*e.terrain.to_xy(e.site)) + h)
        e._ground(True)
    e.lander.v[:] = 0
    run(s, 60, lambda: e.landed or s.destroyed)
    return s


class Landing(unittest.TestCase):
    def there_and_back(self, name, system="helios"):
        s = in_orbit(name, system)
        ship = s.ship
        s.nav.target = s.system.root
        self.assertTrue(s.command("lander"))
        e = s.exp
        s.command("autopilot")
        self.assertIsNotNone(run(s, 200, lambda: e.landed or s.destroyed))
        self.assertIsNone(s.destroyed)
        self.assertFalse(e.terrain.is_water(*e.xy))
        self.assertGreater(e.lander.integrity, .99)
        tilt = math.degrees(math.acos(float(op.quat_matrix(e.lander.b)[:, 2] @ op.unit(e.lander.p))))
        self.assertLess(tilt, 15)
        s.command("lander")
        self.assertEqual(s.ship.craft, "rover")
        s.controls.held.add("forward")
        run(s, 6)
        self.assertGreater(e.rover.odometer, 12)
        self.assertGreater(float(op.quat_matrix(e.rover.b)[:, 2] @ op.unit(e.rover.p)), .8)
        s.controls.clear()
        s.controls.held.add("brake")
        self.assertIsNotNone(run(s, 20, lambda: e.rover.fixed))
        s.controls.clear()
        s.command("lander")                                    # too far away to board
        self.assertTrue(e.driving)
        x, y = e.terrain.to_xy(op.unit(e.lander.p))
        e._stand(e.rover, x + 6, y + 6, op.quat_matrix(e.rover.b)[:, 1])
        s.command("lander")
        self.assertFalse(e.driving)
        s.command("orbit")
        self.assertIsNotNone(run(s, 200, lambda: s.exp is None or s.destroyed))
        self.assertIsNone(s.destroyed)
        self.assertIs(s.ship, ship)
        self.assertIs(s.nav.target, s.system.root)
        a, ecc, *_ = op.orbit_elements(ship.pos, ship.vel, ship.ref.mu)
        self.assertLess(ecc, .01)                              # the Meridian never left her orbit

    def test_moon(self): self.there_and_back("Selene")
    def test_earth(self): self.there_and_back("Aurelia")
    def test_mars(self): self.there_and_back("Rhodan")
    def test_ice(self): self.there_and_back("Ysolde")
    def test_other_star(self): self.there_and_back("Ignis", "nyx")

    def test_only_from_orbit_of_solid_ground(self):
        s = Simulation()
        for name in ("Goliath", "Helios"):
            s.ship.ref = s.system.by_name[name] if name in s.system.by_name else s.system.root
            s.ship.pos, s.ship.coasting = np.array([s.ship.ref.radius * 3, 0, 0]), True
            s.command("lander")
            self.assertIsNone(s.exp, name)
        s.ship.ref = s.system.by_name["Selene"]
        s.ship.pos, s.ship.vel, s.ship.coasting = np.array([3000.0, 0, 0]), np.array([0, 5.0, 0]), False
        s.command("lander")
        self.assertIsNone(s.exp)

    def test_ground_is_the_same_every_time(self):
        from terrain import Terrain
        b = Simulation().system.by_name["Selene"]
        d, h = op.unit([.3, -.5, .4]), []
        for first in (d, op.unit([.32, -.5, .4])):              # arriving by another way
            t = Terrain(b, False)
            t._set_anchor(d)
            t.update(first, 5000, d, True)
            t.update(d, 2, d, True)
            h.append(t.height(*t.to_xy(d)))
        self.assertAlmostEqual(*h, places=2)

    def test_parked_things_stay_put(self):
        s = grounded()
        e = s.exp
        s.command("lander")
        run(s, 3)
        p, q = e.rover.p.copy(), e.lander.p.copy()
        for _ in range(4):
            s.command("time_faster")
        self.assertGreater(s.time_scale, 1)
        run(s, 5)
        s.set_time_index(0)
        run(s, 1)
        self.assertLess(op.norm(e.rover.p - p), .05)
        self.assertLess(op.norm(e.lander.p - q), .01)

    def test_crash_brings_you_back(self):
        s = grounded()
        e = s.exp
        e._lift()
        e.lander.p = op.unit(e.lander.p) * (op.norm(e.lander.p) + 40)
        e.lander.v = -op.unit(e.lander.p) * 40
        e.mode, e.lander.coasting = None, True
        run(s, 5, lambda: s.destroyed)
        self.assertTrue(s.destroyed)
        run(s, 7)
        self.assertIsNone(s.exp)
        self.assertIsNone(s.destroyed)
        self.assertEqual(s.ship.craft, "")

    def test_rover_avoids_water(self):
        s = grounded("Aurelia")
        e = s.exp
        s.command("lander")
        wet = e.terrain.is_water
        x0, y0 = e.terrain.to_xy(op.unit(e.rover.p))
        e.terrain.is_water = lambda x, y: math.hypot(x - x0, y - y0) > 20
        s.controls.held.add("forward")
        run(s, 12)
        x, y = e.terrain.to_xy(op.unit(e.rover.p))
        self.assertLess(math.hypot(x - x0, y - y0), 21)
        e.terrain.is_water = wet

    def test_new_voyage_during_expedition(self):
        s = grounded()
        s.new_game()
        self.assertIsNone(s.exp)
        run(s, 1)
        self.assertEqual((s.ship.craft, s.ship.ref.name), ("", "Aurelia"))

    def test_save_on_the_ground(self):
        s = grounded()
        s.command("lander")
        s.controls.held.add("forward")
        run(s, 4)
        s.controls.clear()
        z = Simulation()
        z.threaded = False
        path = save_system.save(s, "test_landing")
        save_system.load(z, "test_landing")
        os.remove(path)
        a, b = s.exp, z.exp
        self.assertTrue(b.driving and b.landed)
        self.assertIs(z.nav.target, b.marks["lander"])
        self.assertLess(op.norm(a.rover.p - b.rover.p), .1)
        self.assertLess(op.norm(a.mother.pos - b.mother.pos), 1e-3)
        run(z, 2)
        self.assertIsNone(z.destroyed)
        self.assertLess(op.norm(z.exp.lander.p - a.lander.p), .1)


class SaveLoad(unittest.TestCase):
    def test_round_trip(self):
        sim = Simulation()
        sim.nav.select(sim.nav.search("Goliath")[0])
        run(sim, 1)
        save_system.save(sim, "_test")
        b = Simulation()
        run(b, 2)
        save_system.load(b, "_test")
        os.remove(os.path.join(cfg.SAVES, "_test.json"))
        np.testing.assert_array_equal(b.ship.pos, sim.ship.pos)
        self.assertEqual(b.t, sim.t)
        self.assertEqual(b.nav.target.name, "Goliath")


if __name__ == "__main__":
    unittest.main()
