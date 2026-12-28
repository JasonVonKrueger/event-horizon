"""Runtime optimisation: chunk streaming, culling, frame-time measurement, adaptive resolution."""
import math
import time
from collections import OrderedDict, deque
import numpy as np
import orbital_physics as op
import procedural_generation as pg


class RockField:
    """Streams deterministic asteroid chunks around the ship while it is near a belt body."""

    def __init__(self, settings):
        self.cache = OrderedDict()
        self.clear()

    def clear(self):
        self.body = None
        self.key = None
        self.data = np.zeros((0, 12))
        self.generated = 0
        self.cache.clear()

    def update(self, sim):
        ref = sim.ship.ref
        belt = ref if ref.kind == "belt" else None
        if belt is None:
            # Arriving under warp the reference is already the belt; otherwise nothing is near.
            if self.body is not None:
                self.clear()
            return
        if belt is not self.body:
            self.clear()
            self.body = belt
        spec = belt.d["rocks"]
        flat = spec.get("flat", False)
        size = 1.0 if flat else 14.0
        span = 5 if flat else 3
        p = sim.ship.pos
        self.basis = self._plane(belt) if flat else np.eye(3)
        p = self.basis.T @ p
        k = tuple(int(math.floor(x / size)) for x in p)
        if flat:
            k = (k[0], k[1], 0)
        if k == self.key:
            return
        self.key = k
        parts = []
        rz = (0,) if flat else range(-span, span + 1)
        gen = pg.ring_chunk if flat else pg.asteroid_chunk
        for i in range(-span, span + 1):
            for j in range(-span, span + 1):
                for m in rz:
                    if i * i + j * j + m * m > (span + .5) ** 2:
                        continue
                    ck = (k[0] + i, k[1] + j, k[2] + m)
                    if ck not in self.cache:
                        self.cache[ck] = gen(ck, size, spec["density"], spec["types"], belt.radius, belt.seed)
                        self.generated += 1
                    self.cache.move_to_end(ck)
                    parts.append(self.cache[ck])
        while len(self.cache) > 1500:
            self.cache.popitem(last=False)
        self.data = np.concatenate(parts).copy() if parts else np.zeros((0, 12))
        self.data[:, :3] = self.data[:, :3] @ self.basis.T

    @staticmethod
    def _plane(belt):
        n = belt.parent.spin_axis()
        x = op.unit(np.cross([0, 1.0, 0], n))
        return np.column_stack([x, np.cross(n, x), n])

    def nearest(self, pos, vel):
        """(gap km, outward normal, name, closing speed, rock radius) for the most urgent rock."""
        if pos is None or len(self.data) == 0:
            return None
        d = pos - self.data[:, :3]
        dist = np.sqrt((d * d).sum(1))
        gap = dist - self.data[:, 3] * .92
        closing = -(d @ vel) / np.maximum(dist, 1e-9)
        # Ignore rocks that will be missed: compare lateral offset with combined radii.
        speed = op.norm(vel)
        if speed > 1e-6:
            along = -(d @ vel) / speed
            miss = np.sqrt(np.maximum(dist ** 2 - along ** 2, 0)) - self.data[:, 3] - .06
            urgent = np.where((closing > 1e-6) & (miss < 0), gap / np.maximum(closing, 1e-6), 1e9)
            i = int(np.argmin(urgent)) if urgent.min() < 1e8 else int(np.argmin(gap))
        else:
            i = int(np.argmin(gap))
        j = int(np.argmin(gap))
        if gap[j] < .04:
            i = j
        return float(gap[i]), d[i] / max(dist[i], 1e-9), "ASTEROID", float(closing[i]), float(self.data[i, 3])


def cull_instances(data, cam, forward, tan_half_diag, limit, px_per_rad, min_px=.6):
    """Frustum, size and count culling for instanced rocks. Returns kept rows and pixel sizes."""
    if len(data) == 0:
        return data, np.zeros(0)
    rel = data[:, :3] - cam
    dist = np.sqrt((rel * rel).sum(1))
    depth = rel @ forward
    cone = math.sqrt(1 + tan_half_diag ** 2)
    lateral = np.sqrt(np.maximum(dist ** 2 - depth ** 2, 0))
    rad = data[:, 3] * 1.4
    inside = lateral < np.maximum(depth, 0) * tan_half_diag + rad * cone
    px = rad * 2 / np.maximum(dist, 1e-6) * px_per_rad
    keep = np.nonzero(inside & (px > min_px))[0]
    if len(keep) > limit:
        keep = keep[np.argpartition(-px[keep], limit)[:limit]]
    return data[keep], px[keep]


class FrameStats:
    """Rolling frame-time statistics from real timestamps."""

    def __init__(self):
        self.times = deque(maxlen=120)
        self.last = None

    def tick(self):
        now = time.perf_counter()
        if self.last is not None and now - self.last < 1:
            self.times.append(now - self.last)
        self.last = now

    @property
    def fps(self):
        return len(self.times) / sum(self.times) if self.times else 0.0

    @property
    def worst_ms(self):
        return max(self.times) * 1000 if self.times else 0.0


class AdaptiveResolution:
    """Scales the space pass between 50% and 100% of the preset to hold the target rate."""

    def __init__(self, target):
        self.scale = 1.0
        self.target = target
        self.cool = 0

    def update(self, fps, count):
        if count < 60:
            return self.scale
        self.cool -= 1
        if self.cool > 0:
            return self.scale
        if fps < self.target * .75 and self.scale > .5:
            self.scale = max(.5, self.scale - .125)
            self.cool = 90
        elif fps > self.target * .95 and self.scale < 1:
            self.scale = min(1.0, self.scale + .125)
            self.cool = 300
        return self.scale


def memory_mb():
    """Resident memory of this process in MB (Windows and Linux), or None."""
    try:
        import ctypes
        import ctypes.wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD)] + [(n, ctypes.c_size_t) for n in (
                "peak", "working", "qpp", "qp", "qnpp", "qnp", "page", "peakpage")]
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wt.HANDLE
        k.K32GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.working / 1048576
    except Exception:
        try:
            with open("/proc/self/statm") as fh:
                return int(fh.read().split()[1]) * 4096 / 1048576
        except OSError:
            return None
