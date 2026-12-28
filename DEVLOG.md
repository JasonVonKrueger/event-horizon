# Development log

Read this first when continuing the project.

## State, 2026-12-27: version 1.4.0

| Phase | Result |
|---|---|
| 1 Foundation | Project, simulation core, ship, cockpit, flight, cameras. Done. |
| 2 First journey | Aurelia, Selene, warp, orbit, HUD. Done, flown in a real window. |
| 3 Three systems | Helios, Nyx, Abyss, belts, comets, nebulae, black hole. Done. Belt, Nyx, Abyss and the Veil flown in a window. Helios second pass in 1.2.0: new geology, Calder, Thole; Goliath, Brask, Thole, Calder, Rhodan and Comet Veyra flown in a window. 1.3.0 (the specification's Phase 4, interstellar): new nebulae with their own stars, generated binaries and white dwarfs, lensed companion star. |
| 4 Performance | Presets, LOD, culling, adaptive resolution, soak test. Done. |
| 5 Polish | Cycles stills, discoveries, documentation. Done except the list below. |

Results for 1.4.0: 65/65 simulation tests; 22/22 in the full playthrough; 12/12 in the landing flights to Aurelia, Selene and Rhodan (`tests/play.py -- <out> HIGH land selene`).

Results for 1.3.0: 53/53 simulation tests; 22/22 checks in the full playthrough; 4/4 to Nyx, both with the new cockpit and warp
view; 4/4 to the Veil, Abyss and the generated system Lonaga, flown before those two were changed.

Results for 1.2.0: 22/22 checks in the full playthrough, also from a copied folder with spaces in its path;
4/4 in each of the ten destination flights; save, quit, restart and resume restores the exact state; the launcher and the
start text block both work; a missing asset is reported before take-off.

Versioned copies start at 1.0.0 (`versions/`). None were kept for the earlier phases.

## Decisions
- Landing: `sim.exp` (an `Expedition`) exists while the lander is away, and `sim.ship` is then the lander or rover. The Meridian keeps orbiting as `exp.mother`. Craft are simulated in metres in the planet's rotating frame and exported to the usual state.
- `scripts/terrain.py` is a double-precision port of the height functions in `planet.glsl`. Change both together, or the ground will no longer match the view from orbit.
- Terrain grids hang on an anchor from a fixed lattice. Heights differ by metres between anchors, so the anchor is saved with the game and is not changed below 3 km.
- Terrain is drawn into a G-buffer and shaded by the planet shader compiled with `GROUND`. Tests set `sim.threaded = False` for reproducible terrain.
- Use `op.cross` for single vectors. `np.cross` took a third of the physics time.
- A full asset build changes `hull`, `satellite` and `station.npz` only by bake noise; restore them from git. `build_assets.py -- landing` rebuilds just the landing craft.
- The cockpit is built in `scripts/cockpit_model.py`. Its four displays share one texture, drawn by `scripts/cockpit_screens.py` in zones laid out in `renderer_constants.py` (`SCREENS`, `PANELS`); one zone is redrawn every 1/30 s. 1.1 and 1.2 had a single curved touchscreen; for 1.3 the user asked for a busier, worn cockpit after a film reference. The keys show state only and cannot be clicked, because the mouse steers.
- Cockpit triangles are exported nearest first from the pilot's eye, which cancels the cost of the added detail.
- The warp streaks are `warpTunnel()` in `post.glsl`, drawn only while the warp field is active.
- Generated binaries draw from their own random stream, so names, places and planets of existing systems do not change.
- Real-time view uses custom GLSL through `gpu`, not EEVEE: single precision and no light bending. Cycles is used for stills.
- Bodies are ray-traced analytic spheres, so there are no mesh seams and no terrain LOD popping.
- Ship state is relative to `ship.ref`. Change it only through `Spacecraft.set_ref`.
- Exposure is computed from scene geometry, never read back from the GPU.
- Rocky worlds reuse the gas giants' shader slots `d[18]`: volcanoes, sulphur, scarps, haze. The rift and shields sit at fixed body longitudes, so `tests/shots.py` has `over()` and `facing()` to look at them.
- Autopilot orbits where it arrives. The orbit radius is only lowered above 0.75 of the sphere of influence.
- Never call `pow()` in a shader. Use `sq` or `pw` from `common.glsl`.
- Every per-frame buffer goes through `Uniform` or `Instances` (rings of six).
- Never call `self.report` when the modal operator ends. It crashes Blender after a full-area toggle.
- Setting a hidden Blender region to hidden again brings the tool header back. Change regions only when needed.

## Traps when testing
- Quitting Blender normally replaces the shared `quit.blend` recovery file. Tests leave with `os._exit` for that reason.
- In-window tests need `--enable-event-simulate`. Without it the real mouse steers the ship and results drift.
- Frame rates depend on laptop power. Compare variants alternately within one process, and check for a second Blender window using the card.
- The map and search reach 24 light-years. No white dwarf system lies that close to Helios, so travel outward first to visit one.

## Open
1. The missing planet surface seen in the first in-window run (README, Known limitations). Watch `planet surface present in every frame`.
2. Meteor showers, solar particle storms.
3. Kerr black hole; lensing of planets near the hole.
4. Surface finds and places to visit on the ground.
5. Collision shape for Erebus Station.
6. Test on AMD, Intel, Linux and macOS (Metal).

## Next milestone
1.5: surface discoveries and solar weather.
