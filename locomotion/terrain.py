"""Procedural curriculum terrain stored as a MuJoCo heightfield.

Layout: a grid of square tiles. Row = difficulty level (0 = easiest), column = terrain type.
The robot spawns at a tile centre (flat platform) and must walk outwards.
"""
import numpy as np

TYPES = ("smooth_slope", "rough_slope", "stairs_down", "stairs_up", "obstacles")
# share of columns per type (len == n_cols)
DEFAULT_COLS = ("smooth_slope", "rough_slope", "rough_slope", "stairs_down", "stairs_up", "obstacles")


class Terrain:
    def __init__(self, n_levels=10, cols=DEFAULT_COLS, tile=8.0, res=0.05, border=4.0, seed=0, flat=False):
        self.n_levels, self.cols, self.tile, self.res, self.border = n_levels, cols, tile, res, border
        self.flat = flat
        rng = np.random.default_rng(seed)
        tpx = int(round(tile / res))
        bpx = int(round(border / res))
        h = np.zeros((n_levels * tpx + 2 * bpx, len(cols) * tpx + 2 * bpx), np.float32)  # [y, x]
        if not flat:
            for lv in range(n_levels):
                d = lv / max(1, n_levels - 1)
                for ci, kind in enumerate(cols):
                    y0, x0 = bpx + lv * tpx, bpx + ci * tpx
                    h[y0:y0 + tpx, x0:x0 + tpx] = self._tile(kind, d, tpx, rng)
        self.heights = h
        self.ny, self.nx = h.shape
        # world frame: heightfield centred at origin
        self.half_x = (self.nx - 1) * res / 2
        self.half_y = (self.ny - 1) * res / 2

    # ---------- tile generators ----------
    def _tile(self, kind, d, n, rng):
        res = self.res
        c = (n - 1) / 2
        yy, xx = np.mgrid[0:n, 0:n]
        cheb = np.maximum(np.abs(xx - c), np.abs(yy - c)) * res  # distance (m) from centre, square rings
        platform = 1.0  # flat spawn platform half-width (m)
        if kind in ("smooth_slope", "rough_slope"):
            slope = 0.05 + 0.35 * d
            sign = 1 if rng.random() < 0.5 else -1
            t = sign * slope * np.maximum(cheb - platform, 0)  # pyramid (up or down), centre at 0
            if kind == "rough_slope":
                amp = 0.01 + 0.05 * d
                noise = rng.uniform(-amp, amp, size=(n // 2 + 1, n // 2 + 1))
                noise = np.kron(noise, np.ones((2, 2)))[:n, :n]  # 10 cm blobs
                t = t + noise
            return t
        if kind in ("stairs_down", "stairs_up"):
            step_h = 0.04 + 0.12 * d
            step_w = 0.30
            k = np.floor(np.maximum(cheb - platform, 0) / step_w + (cheb > platform)).astype(np.float32)
            # stairs_down: centre high, walking out goes down; stairs_up: centre low, walking out goes up
            return (-step_h * k) if kind == "stairs_down" else (step_h * k)
        if kind == "obstacles":
            t = np.zeros((n, n), np.float32)
            hmax = 0.03 + 0.15 * d
            for _ in range(int(25 + 25 * d)):
                w, l = rng.integers(int(0.3 / res), int(1.0 / res), size=2)
                x, y = rng.integers(0, n - w), rng.integers(0, n - l)
                t[y:y + l, x:x + w] = rng.uniform(-hmax, hmax)
            t[cheb <= platform] = 0
            return t
        raise ValueError(kind)

    # ---------- geometry helpers ----------
    def tile_center(self, level, col):
        """World (x, y) of tile centre."""
        x = -self.half_x + self.border + (col + 0.5) * self.tile
        y = -self.half_y + self.border + (level + 0.5) * self.tile
        return x, y

    def height_at(self, x, y):
        """Bilinear terrain height at world points (arrays)."""
        fx = np.clip((np.asarray(x) + self.half_x) / self.res, 0, self.nx - 1.001)
        fy = np.clip((np.asarray(y) + self.half_y) / self.res, 0, self.ny - 1.001)
        x0, y0 = fx.astype(np.int64), fy.astype(np.int64)
        ax, ay = fx - x0, fy - y0
        h = self.heights
        return ((h[y0, x0] * (1 - ax) + h[y0, x0 + 1] * ax) * (1 - ay)
                + (h[y0 + 1, x0] * (1 - ax) + h[y0 + 1, x0 + 1] * ax) * ay)

    def hfield_xml(self):
        hmin, hmax = float(self.heights.min()), float(self.heights.max())
        zrange = max(hmax - hmin, 1e-3)
        self.hmin, self.zrange = hmin, zrange
        return (f'<hfield name="terrain" nrow="{self.ny}" ncol="{self.nx}" '
                f'size="{self.half_x} {self.half_y} {zrange} 1.0"/>',
                f'<geom name="terrain" type="hfield" hfield="terrain" pos="0 0 {hmin}" '
                f'condim="3" friction="1.0 0.005 0.0001"/>')

    def normalized(self):
        return ((self.heights - self.hmin) / self.zrange).astype(np.float32).ravel()
