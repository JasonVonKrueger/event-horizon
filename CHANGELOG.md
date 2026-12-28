# Changelog

## 1.4.0 - 2026-12-27
Landing. Go down to a planet or moon from orbit and drive on it.
- The lander HALCYON: press L in orbit, P for an automatic landing or fly it by hand, O to return to the Meridian and dock
- The rover SANDPIPER: press L after landing. Six sprung wheels, steering, lamps, wheel tracks and dust that hangs in air and falls in arcs without it
- Real ground on every solid world: the hills and craters seen from orbit are the ones you drive over, down to half-metre detail, with rocks and long shadows
- Both craft have their own cabin with live displays: height and sink rate, a map of the surroundings, a compass that points back to the lander
- The landing autopilot picks level, dry, sunlit ground. Hard landings damage the lander; if it is lost you are back aboard the Meridian
- Saving works on the ground
- Faster physics: a simulated landing now computes in about a third of the time
- 12 more simulation tests, and a landing flight in the window test

## 1.3.0 - 2026-12-27
Phase 4, interstellar exploration, second pass, with a new cockpit and a new warp view.
- New cockpit: worn grey-green Y-shaped struts, overhead boxes with loose cables, and a console that wraps around the seat with keypads, knobs, vents, a keyboard, gauges and a twin throttle
- Four live displays replace the single touchscreen: flight, local space and functions in the centre, warp on the left, destination on the right, orbit on a tablet
- New warp view: muted coloured streaks rush out of a dark, ragged centre, and their light flickers into the cabin
- Nebulae rebuilt: crisp billows and filaments, dust lit from inside or from one side, clearer space around the ship
- Nebulae hold their own stars: young clusters, or the hot remnant that shed the gas. They shift as you fly past
- Dark and dusty clouds dim and redden the background stars behind them
- The companion star of the black hole is lensed: arcs, a second image, and an Einstein ring when it passes behind
- The accretion disk no longer turns to noise when seen from far away
- Some generated systems are now binaries, a few with a white dwarf. Names, places and worlds are unchanged
- Fixed: the companion star was drawn in front of the black hole when it was behind it
- Fixed: turning to face almost exactly backwards could aim the ship too high or too low
- 17 more simulation tests: Nyx and Abyss worlds, all five nebulae, generated binaries. Slow ones are split to run side by side

## 1.2.0 - 2026-12-25
Phase 3, the Helios system, second pass.
- Rhodan has a rift valley and four shield volcanoes
- Brask has sulphur vents, coloured fallout, glowing pits and plumes on its limb
- Goliath has a visible great storm with a turbulent wake, finer cloud detail and blue-grey festoons
- Cinder has its own colours, long cliffs and pale hollows; Ysolde's fractures stay sharp from low orbit
- Comets have a brighter, curved dust tail and jets at the nucleus
- New worlds: Calder, a dwarf planet in the belt, and Thole, a haze-covered moon of Seraphine
- Three new discoveries
- Fixed: autopilot never finished orbiting Brask and Mirelle
- Fixed: the off-screen target arrow was drawn over the cockpit
- Six new tests: every Helios world, the belt, the ring plane, two comets and the relay

## 1.1.0 - 2026-12-25
- New cockpit: wraparound glazing, kinked struts with copper conduits, throttle and side-stick pods, a plain overhead beam with light panels, and a new seat
- One wide curved touchscreen shows live flight data: speed, throttle, altitude, warp drive, local space, destination, orbit and the state of the main functions
- The speed and warp overlays step aside while the touchscreen is in view
- New cabin lighting and worn-paint shading

## 1.0.1 - 2026-12-25
- Target brackets, body names and the reticle no longer show through the cockpit. When the cockpit hides the target completely, the direction arrow appears.

## 1.0.0 - 2026-12-25
First complete version.

- Playable front end, start panel and Windows launcher
- Three hand-built systems, seeded extra systems, five nebula types, a black hole with traced light paths
- Assisted and Newtonian flight, autopilot, orbit insertion, warp with route planning
- Cockpit, chase and free cameras; HUD, maps, search, live cockpit displays
- Five graphics presets, adaptive resolution, save and load, 4K capture, Cycles stills

Fixed during in-window testing
- Uniform buffers were rewritten while the graphics card could still be reading them
- Shaders called pow() with negative bases, which is undefined
- An error popup could crash Blender when the simulation stopped
- Switching camera could stop the simulation if a frame was drawn first
- Turning toward a new arrival could block the next warp from aligning
- Lunar orbit left the moon below the window; Abyss arrival faced away from the black hole
- The click on Exit also selected an object in Blender
