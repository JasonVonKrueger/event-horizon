# Development log

Read this first when continuing the project.

## State, 2026-12-25: version 1.2.0

| Phase | Result |
|---|---|
| 1 Foundation | Project, simulation core, ship, cockpit, flight, cameras. Done. |
| 2 First journey | Aurelia, Selene, warp, orbit, HUD. Done, flown in a real window. |
| 3 Three systems | Helios, Nyx, Abyss, belts, comets, nebulae, black hole. Done. Belt, Nyx, Abyss and the Veil flown in a window. Helios second pass in 1.2.0: new geology, Calder, Thole; Goliath, Brask, Thole, Calder, Rhodan and Comet Veyra flown in a window. |
| 4 Performance | Presets, LOD, culling, adaptive resolution, soak test. Done. |
| 5 Polish | Cycles stills, discoveries, documentation. Done except the list below. |

Results: 36/36 simulation tests; 22/22 checks in the full playthrough, also from a copied folder with spaces in its path;
4/4 in each of the ten destination flights; save, quit, restart and resume restores the exact state; the launcher and the
start text block both work; a missing asset is reported before take-off.

Versioned copies start at 1.0.0 (`versions/`). None were kept for the earlier phases.

## Decisions
- The cockpit is built in `scripts/cockpit_model.py`. Its one curved touchscreen is drawn by `scripts/cockpit_screens.py`, in zones laid out in `renderer_constants.py`; one zone is redrawn every 1/30 s. The user prefers this single screen to many small gadgets. Its keys show state only and cannot be clicked, because the mouse steers.
- Cockpit triangles are exported nearest first from the pilot's eye, which cancels the cost of the added detail.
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
- Frame rates depend on laptop power. Compare variants alternately within one process.

## Open
1. The missing planet surface seen in the first in-window run (README, Known limitations). Watch `planet surface present in every frame`.
2. Meteor showers, solar particle storms.
3. Kerr black hole; lensed companion star.
4. Terrain detail below 100 km; landing.
5. Collision shape for Erebus Station.
6. Test on AMD, Intel, Linux and macOS (Metal).

## Next milestone
1.3: low-altitude terrain and solar weather.
