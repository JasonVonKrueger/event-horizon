"""Ship reference points shared by the modeller and the real-time renderer (metres, ship space)."""
ENGINES = [(0, -33.2, 1.9), (-1.75, -33.2, -1.0), (1.75, -33.2, -1.0)]
LANDER_ENGINE = (.16, .50)       # plume scale compared with the Meridian's, height of the nozzle
RINGS = [(-3.5, 13.5), (-15.5, 13.5)]

# One texture holds every cockpit display. name: (x, y, width, height) in pixels, origin bottom left.
SCREEN_ATLAS = (2048, 512)
SCREENS = {
    "flight": (0, 102, 430, 410), "nav": (430, 102, 448, 410), "touch": (0, 0, 878, 102),
    "warp": (878, 102, 370, 410), "target": (1248, 102, 420, 410), "orbit": (1668, 102, 380, 410),
}
# What each physical display shows, as a rectangle of the texture.
PANELS = {"centre": (0, 0, 878, 512), "left": SCREENS["warp"], "right": SCREENS["target"], "tablet": SCREENS["orbit"]}
