# EVENT HORIZON

A space exploration simulator that runs inside Blender. You fly the ISV Meridian by hand or by autopilot, between moons, planets, star systems, nebulae and a black hole, at true scale and without loading screens.

There is no sound by design.

## Start

**Windows:** double-click `EVENT HORIZON.bat`.

**From Blender:** open `EventHorizon.blend`, go to the Scripting tab, choose `START_EVENT_HORIZON.py` and press Run Script. A **Start Event Horizon** button appears in the 3D viewport header, and an *Event Horizon* tab in the sidebar (N).

**Command line:** `blender EventHorizon.blend --python scripts/main.py`

Needs Blender 5.3 and a graphics card with about 2 GB of free memory. Nothing else has to be installed, and the folder can be moved anywhere. Shaders compile for a few seconds at the start.

Esc opens the pause menu, which has Exit. Blender's own shortcuts are never changed.

## First flight

1. You start above Aurelia. Selene, its moon, is a small disc left of the centre of the window.
2. Point at Selene and press **T**, or press **/**, type `selene`, then Enter.
3. Press **P**. The ship aligns, charges, counts down, warps and settles into lunar orbit in about 30 seconds.
4. Press **C** for the outside view. Hold the right mouse button to look around.
5. Press **M** for the map. The STARS tab leads to Nyx (binary stars, volcanic and ocean worlds, an abandoned station) and Abyss (the black hole).

### Landing

1. In orbit around a planet or moon with solid ground, press **L**. The lander Halcyon drops away from the ship.
2. Press **P** for an automatic landing, which takes about a minute and a half. Any flight key takes over.
3. On the ground press **L** again for the rover. Drive with **W A S D**, brake with **Space**, light the lamps with **N**.
4. The green mark on the rover's compass points back to the lander. Stop beside it and press **L**, then **O** to return to the ship.

All keys are in [CONTROLS.md](CONTROLS.md), and F1 shows them in flight.

## Places

| System | What is there |
|---|---|
| HELIOS | Yellow star; scorched Cinder; Earth-like Aurelia with Selene; desert Rhodan; The Girdle asteroid belt with dwarf planet Calder; gas giant Goliath with volcanic Brask and two more moons; ringed Seraphine with geysers on Mirelle and haze-covered Thole; icy Boreal; comets |
| NYX, 6 ly | Orange and red binary; volcanic Ignis; tidally locked and ocean worlds; dense asteroid clusters; Erebus Station; The Veil of Nyx nebula nearby |
| ABYSS, 10 ly | 12 solar-mass black hole with accretion disk and lensing; companion star; debris and survivors |
| Others | Seeded systems, the same on every visit, some of them binaries or with a white dwarf; five kinds of nebula with their own stars |

Press V to scan a target. Some places hold something to find.

## Stills

F12 saves the current view in 4K to `renders/previews`. Hide the interface first with H.

Ray-traced stills with the ship rendered in Cycles:

    blender -b EventHorizon.blend --python scripts/cinematic.py -- --shot all
    blender -b EventHorizon.blend --python scripts/cinematic.py -- --save

`--save` uses your F5 position. Options: `--size 3840x2160 --samples 160`.

## How it works

- `scripts/simulation.py` and the modules it uses know nothing about Blender. Units are kilometres, seconds and kilograms, in double precision.
- The ship's position is kept relative to the body it is near, and everything is sent to the graphics card relative to the camera. That is what stops jitter light-years from the origin.
- The live view is drawn by this project's own shaders through Blender's GPU module, **not by EEVEE**. EEVEE works in single precision and cannot hold a cockpit switch and a 150-million-kilometre orbit in one scene, nor bend light around a black hole.
- The ship, cockpit, station, satellite and asteroids are Blender meshes (asteroids by Geometry Nodes) in `EventHorizon.blend`, exported to `assets/` with baked occlusion. Planets, stars, nebulae and sky have no image textures. They are computed, so they never tile.
- The ground is the same mathematics as the planet seen from orbit, computed on the processor in nested grids (cells of 0.5 m and up) around the craft. The planet's own shader then colours it, so nothing changes on the way down.
- Asteroids are instanced, with three levels of detail and culling by view and distance.

| Change | File |
|---|---|
| Graphics, field of view, warp speeds and trip times | `data/settings.json` |
| Keys | `data/controls.json` |
| Planets, orbits, nebulae, discoveries | `data/star_systems.json`, `data/celestial_objects.json` |
| Cockpit | `scripts/cockpit_model.py` (shape), `scripts/cockpit_screens.py` (displays) |
| Lander and rover | `scripts/landing_model.py` (shape), `scripts/expedition.py` (flight and driving), `scripts/terrain.py` (ground) |
| Ship and station models | `scripts/build_assets.py`. After changing any model, run it with `blender -b --python scripts/build_assets.py` |

Running `build_assets.py` overwrites `EventHorizon.blend`.

## Physics: what is real

**Calculated:** Kepler orbits, gravity of the body you are near, orbital and escape velocity, light bending around a non-rotating black hole (each pixel follows its light path, including the light of the companion star), the disk's Doppler shift and beaming, gravitational time dilation, Rayleigh and Mie scattering, eclipse shadows, blackbody star colours.

**Approximated:** one gravity source at a time (patched conics); pseudo-Newtonian gravity close to the black hole; single-scattering atmospheres; disk structure is procedural.

**Invented, for playability:** warp drive; the hull's gravity compensation near the black hole; engine power that grows with altitude in Assisted mode; a lander that comes down from thousands of kilometres in ninety seconds and never runs out of fuel; light intensity is compressed so that distant planets are not black; nebulae are far brighter than an eye would see.

## Performance

Measured on an RTX 4060 Laptop GPU and i7-13650HX, in the 1920x1111 viewport above Aurelia, with adaptive resolution off.

| Preset | Frames per second, two runs |
|---|---|
| LOW | 213, 203 |
| MEDIUM | 207, 201 |
| HIGH (default) | 173, 190 |
| ULTRA | 120, 64 |
| CINEMATIC | 60, 45 |

These figures are from version 1.2.0. Compared side by side on HIGH, version 1.3.0 takes 5 to 25 % longer per frame in normal flight and 23 to 34 % longer during warp.

In version 1.4.0, landing and driving on Aurelia and Selene ran at a median of 8 to 17 ms per frame on HIGH, depending on the laptop's power state. In the later of two runs no frame took longer than 51 ms. The first landing ever made on a computer can pause for a second or two while the graphics driver prepares the ground shaders.

Speed depends on the laptop's power state. When it held the graphics card near 45 W, HIGH ran at 42 to 80. Adaptive resolution lowers the resolution when the rate falls below 45 frames per second. In a two-minute soak, memory stayed between 789 and 791 MB.

## Known limitations

- An early test run showed Aurelia without its surface for some frames. Several possible causes were removed and it has not come back, but the fault could not be reproduced afterwards, so no single cause is proven. `tests/play.py` now checks every frame for it.
- Not built: meteor showers, solar particle storms, and a rotating (Kerr) black hole.
- Planets and rocks near the black hole are not lensed; the companion star, background stars, sky and disk are.
- Only the lander can land. For the Meridian, touching the ground is a collision. Gas giants, stars, black holes and open water cannot be landed on.
- There are no plants, buildings or animals on the ground, and surface finds are limited to what V scans.
- Rhodan's rift, Cinder's cliffs and the vents of Brask have a simplified shape at ground level.
- Collisions treat rocks as spheres. The station has no collision shape.
- Time acceleration is off during warp and close to the black hole.
- Tested only on Windows with an NVIDIA card and the Vulkan backend.
- The cockpit's keys, knobs and levers are scenery. Only the displays are live.
- The warp visuals are a stylised effect, not a relativistic calculation.

## Tests

    python tests/run_tests.py                                                       53 simulation tests (needs numpy)
    blender EventHorizon.blend --enable-event-simulate --python tests/play.py -- out          a whole flight with simulated keys
    blender EventHorizon.blend --enable-event-simulate --python tests/play.py -- out HIGH nyx  fly to a named place
    blender EventHorizon.blend --enable-event-simulate --python tests/resume.py -- write      save and quit; then run again with "read"
    blender EventHorizon.blend --enable-event-simulate --python tests/soak.py -- 120          speed per preset, memory
    blender -b --factory-startup --python tests/shot.py -- out 1280 720 HIGH earth hole        single views (tests/shots.py lists them)

Progress and open work are in [DEVLOG.md](DEVLOG.md).
