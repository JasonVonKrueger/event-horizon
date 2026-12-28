"""Ship reference points shared by the modeller and the real-time renderer (metres, ship space)."""
ENGINES = [(0, -33.2, 1.9), (-1.75, -33.2, -1.0), (1.75, -33.2, -1.0)]
RINGS = [(-3.5, 13.5), (-15.5, 13.5)]

# The cockpit touchscreen and the zones on it. name: (x, y, width, height) in pixels, origin bottom left.
SCREEN_ATLAS = (2048, 488)
SCREENS = {
    "wide": (0, 0, 2048, 488),
    "flight": (0, 78, 430, 410), "warp": (430, 78, 370, 410), "nav": (800, 78, 448, 410),
    "target": (1248, 78, 420, 410), "orbit": (1668, 78, 380, 410), "touch": (0, 0, 2048, 78),
}
