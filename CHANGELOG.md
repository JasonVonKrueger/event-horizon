# Changelog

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
