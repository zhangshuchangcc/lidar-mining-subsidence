"""North-up ENU forward operators. Distances, elevations and displacement are metres."""

import logging
from dataclasses import dataclass

import numpy as np
from scipy import fft
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.special import erf, huber
from scipy.stats import qmc

NAMES = ("w_max", "tan_beta", "b", "alpha_d", "kappa_g")
BOUNDS = np.array([(0.8, 2.2), (1.2, 3.8), (0.1, 0.55), (0.02, 0.28), (0.0, 0.25)])
TRUTH = np.array([1.42, 2.35, 0.32, 0.11, 0.045])
LOG = logging.getLogger(__name__)


def gradient(z, dx):
    return np.gradient(z, dx, axis=1), -np.gradient(z, dx, axis=0)


def nearest_fill(a):
    valid = np.isfinite(a)
    if not valid.any():
        raise ValueError("Empty elevation grid")
    if valid.all():
        return a
    return a[
        tuple(
            ndi.distance_transform_edt(
                ~valid, return_distances=False, return_indices=True
            )
        )
    ]


def pullback(z, w, ux, uy, dx):
    row, col = np.ogrid[: z.shape[0], : z.shape[1]]
    coords = (row + uy / dx, col - ux / dx)
    # First iteration starts at the receiver. Second evaluates u at its departure guess.
    lookup = lambda a: ndi.map_coordinates(a, coords, order=1, mode="nearest")
    coords = (row + lookup(uy) / dx, col - lookup(ux) / dx)
    return lookup(z - w) - z


def strain(ux, uy, dx):
    xx, xy1 = gradient(ux, dx)
    xy2, yy = gradient(uy, dx)
    xy = 0.5 * (xy1 + xy2)
    return xx, yy, xy, 0.5 * (xx + yy) + np.hypot(0.5 * (xx - yy), xy)


@dataclass
class Field:
    dz: np.ndarray
    w: np.ndarray
    ux: np.ndarray
    uy: np.ndarray


def _sample_bilinear(a, row, col):
    row = min(max(row, 0.0), a.shape[0] - 1.0)
    col = min(max(col, 0.0), a.shape[1] - 1.0)
    r, c = int(row), int(col)
    r1, c1 = min(r + 1, a.shape[0] - 1), min(c + 1, a.shape[1] - 1)
    dr, dc = row - r, col - c
    return (1 - dr) * ((1 - dc) * a[r, c] + dc * a[r, c1]) + dr * (
        (1 - dc) * a[r1, c] + dc * a[r1, c1]
    )


def _horizontal_at(r, c, h, w, wx, wy, gx, gy, scale, kappa):
    drift = kappa * w[r, c]
    return h[r, c] * (scale * wx[r, c] - drift * gx[r, c]), h[r, c] * (
        scale * wy[r, c] - drift * gy[r, c]
    )


def _sample_picard(z, w, wx, wy, h, gx, gy, theta, dx, rows, cols):
    """Two Picard steps, computing horizontal motion only where it is sampled."""
    amp, beta, b, _, kappa = theta
    scale = b * amp / beta
    result = np.empty(len(rows))
    for i in range(len(rows)):
        r, c = rows[i], cols[i]
        ux, uy = _horizontal_at(r, c, h, w, wx, wy, gx, gy, scale, kappa)
        rr = min(max(r + uy / dx, 0.0), z.shape[0] - 1.0)
        cc = min(max(c - ux / dx, 0.0), z.shape[1] - 1.0)
        r0, c0 = int(rr), int(cc)
        r1, c1 = min(r0 + 1, z.shape[0] - 1), min(c0 + 1, z.shape[1] - 1)
        dr, dc = rr - r0, cc - c0
        ux = uy = 0.0
        for ri, rw in ((r0, 1 - dr), (r1, dr)):
            for ci, cw in ((c0, 1 - dc), (c1, dc)):
                x, y = _horizontal_at(ri, ci, h, w, wx, wy, gx, gy, scale, kappa)
                ux += rw * cw * x
                uy += rw * cw * y
        depart_r, depart_c = r + uy / dx, c - ux / dx
        result[i] = (
            _sample_bilinear(z, depart_r, depart_c)
            - amp * _sample_bilinear(w, depart_r, depart_c)
            - z[r, c]
        )
    return result


try:
    from numba import njit
except ImportError:
    _compiled_picard = None
else:
    _sample_bilinear = njit(inline="always")(_sample_bilinear)
    _horizontal_at = njit(inline="always")(_horizontal_at)
    _compiled_picard = njit(cache=True)(_sample_picard)


class Scene:
    """Cache per-panel EDTs on compact windows and the last vertical solution."""

    def __init__(self, z, depth, labels, dx, source_weight=None):
        self.dx = float(dx)
        self.h = nearest_fill(np.asarray(depth, dtype=float))
        self.labels = np.asarray(labels, dtype=np.int32)
        self.source_weight = source_weight
        if (
            dx <= 0
            or z.shape != depth.shape
            or labels.shape != z.shape
            or self.h.min() <= 0
        ):
            raise ValueError("Invalid terrain, depth or panel geometry")
        self.z = ndi.gaussian_filter(nearest_fill(np.asarray(z, dtype=float)), 15 / dx)
        self.gx, self.gy = gradient(self.z, dx)
        active = self.labels > 0
        margin = int(np.ceil(800 / dx))
        bounds = ndi.find_objects(active, max_label=1)[0]
        self.window = (
            tuple(
                slice(max(0, a.start - margin), min(n, a.stop + margin))
                for a, n in zip(bounds, z.shape)
            )
            if bounds
            else (slice(0, 2), slice(0, 2))
        )
        self._z = self.z[self.window]
        self._h = self.h[self.window]
        self._gx, self._gy = self.gx[self.window], self.gy[self.window]
        self._support = (
            ndi.distance_transform_edt(~active[self.window]) * dx <= 800
            if bounds
            else np.zeros(self._z.shape, bool)
        )
        self._mean_depth = self.h.mean()
        self.parts = []
        self._parts = []
        pad = int(np.ceil(24 / dx)) + 2
        for idx, box in enumerate(ndi.find_objects(self.labels), 1):
            if box is None:
                continue
            window = tuple(
                slice(max(0, s.start - pad), min(n, s.stop + pad))
                for s, n in zip(box, z.shape)
            )
            mask = np.pad(self.labels[window] == idx, 1)
            dist = ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
            signed = ((dist - 0.5 * np.sign(dist))[1:-1, 1:-1] * dx).astype(float)
            self.parts.append((window, signed))
            local = tuple(
                slice(a.start - b.start, a.stop - b.start)
                for a, b in zip(window, self.window)
            )
            self._parts.append((local, signed))
        self._key = None
        self._vertical = None

        self._stencils = {}
        self._recent_vertical = {}

    def _embed(self, a):
        if a.shape == self.z.shape:
            return a
        full = np.zeros(self.z.shape, dtype=a.dtype)
        full[self.window] = a
        return full

    def _source(self, offset, depth):
        src = np.zeros(self._z.shape)
        for window, signed in self._parts:
            if np.ndim(depth):
                h_loc = depth[window]
                h = self._mean_depth * (h_loc / self._mean_depth) ** 0.25
            else:
                h = depth
            src[window] += 0.5 * (1 + erf((signed - offset * h) / 8)) * (signed > -24)
        return np.clip(src, 0, 1, out=src)

    def source(self, offset, depth=None):
        depth = (
            self._h
            if depth is None
            else depth[self.window]
            if np.ndim(depth)
            else depth
        )
        return self._embed(self._source(offset, depth))

    def _depth_stencil(self, flat):
        if flat in self._stencils:
            return self._stencils[flat]
        h = self._mean_depth if flat else self._h
        lo, hi = float(np.min(h)), float(np.max(h))
        if lo == hi:
            stencil = [(lo, None, 1.0)]
        else:
            n_nodes = 14 if h.size <= 500_000 else 9
            nodes = np.geomspace(lo, hi, n_nodes)
            coord = np.log(h / lo) / np.log(nodes[1] / lo)
            start = np.clip(np.floor(coord).astype(int) - 1, 0, len(nodes) - 4)
            w_dtype = np.float64 if h.size <= 500_000 else np.float32
            dense_all = np.zeros((n_nodes, *h.shape), dtype=w_dtype)
            for j in range(4):
                idx = start + j
                wt = np.ones(h.shape, dtype=w_dtype)
                for m_j in range(4):
                    if m_j != j:
                        wt *= (coord - (start + m_j)) / (j - m_j)
                for i in range(n_nodes):
                    mask = idx == i
                    if mask.any():
                        dense_all[i][mask] = wt[mask]
            stencil = [
                (float(node), None, dense_all[i])
                for i, node in enumerate(nodes)
                if np.any(dense_all[i])
            ]
        self._stencils[flat] = stencil
        return stencil

    def vertical(self, tan_beta, offset, flat_depth):
        """Unit-amplitude solution on the padded active computation window."""
        key = (tan_beta, offset, flat_depth)
        if key == self._key:
            return self._vertical
        if key in self._recent_vertical:
            return self._recent_vertical[key]
        h = self._mean_depth if flat_depth else self._h
        src = self._source(offset, h)
        if self.source_weight is not None:
            src *= self.source_weight[self.window]
        use_f32 = src.size > 500_000
        fft_dtype = np.float32 if use_f32 else np.float64
        stencil = self._depth_stencil(flat_depth)
        pad = int(np.ceil(3.6 * stencil[-1][0] / (tan_beta * self.dx)))
        bounds = ndi.find_objects(src != 0, max_label=1)[0]
        if bounds:
            size = tuple(fft.next_fast_len(a.stop - a.start + 2 * pad) for a in bounds)
            roi = tuple(
                slice(max(0, a.start - pad), min(n, a.stop + pad))
                for a, n in zip(bounds, src.shape)
            )
            src_roi = src[roi].astype(fft_dtype, copy=False)
            spectrum = fft.rfft2(src_roi, s=size, workers=-1)
            take = tuple(slice(0, a.stop - a.start) for a in roi)
        w = np.zeros(src.shape, dtype=fft_dtype)
        for depth, _, weight in stencil if bounds else []:
            radius = depth / tan_beta / self.dx
            k = int(np.ceil(3.6 * radius))
            axis = np.arange(-k, k + 1)
            g = np.exp(-np.pi * (axis / radius) ** 2)
            g /= g.sum()
            # Fold kernel lags onto the padded lattice, including wide kernels.
            fy, fx = [
                np.bincount(axis % n, g, minlength=n).astype(fft_dtype, copy=False)
                for n in size
            ]
            product = spectrum * fft.fft(fy)[:, None] * fft.rfft(fx)
            plane = fft.irfft2(product, s=size, workers=-1)
            w[roi] += plane[take] * (weight[roi] if np.ndim(weight) else weight)
        np.maximum(w, 0, out=w)
        w_out = w.astype(np.float64) if not use_f32 else w.astype(np.float64)
        wx, wy = gradient(w, self.dx)
        if use_f32:
            wx, wy = wx.astype(np.float64), wy.astype(np.float64)
        self._key = key
        self._vertical = (w_out, wx, wy, h / tan_beta, h)
        # Finite differences in the other parameters revisit the same vertical map.
        if w.size <= 25_000_000:
            self._recent_vertical[key] = self._vertical
            if len(self._recent_vertical) > 3:
                del self._recent_vertical[next(iter(self._recent_vertical))]
        return self._vertical

    def predict_at(self, theta, indices, mode="exact", flat_depth=False):
        rows, cols = np.unravel_index(indices, self.z.shape)
        rows, cols = rows - self.window[0].start, cols - self.window[1].start
        valid = (
            (rows >= 0)
            & (rows < self._z.shape[0])
            & (cols >= 0)
            & (cols < self._z.shape[1])
        )
        valid[valid] &= self._support[rows[valid], cols[valid]]
        if valid.all():
            return self._predict_local(theta, rows, cols, mode, flat_depth)
        values = np.zeros(rows.shape)
        values[valid] = self._predict_local(
            theta, rows[valid], cols[valid], mode, flat_depth
        )
        return values

    def _predict_local(self, theta, row, col, mode, flat_depth):
        amp, beta, b, offset, kappa = theta
        unit, wx, wy, radius, h = self.vertical(beta, offset, flat_depth)
        if (
            mode == "exact"
            and _compiled_picard is not None
            and row.ndim == 1
            and len(row) >= 4096
        ):
            depth = np.broadcast_to(h, unit.shape)
            return _compiled_picard(
                self._z,
                unit,
                wx,
                wy,
                depth,
                self._gx,
                self._gy,
                theta,
                self.dx,
                row,
                col,
            )
        base = unit[row, col] * amp
        if mode == "no_advection":
            return -base

        def horizontal(r, c):
            depth = h[r, c] if np.ndim(h) else h
            rad = radius[r, c] if np.ndim(radius) else radius
            drift = kappa * depth * unit[r, c]
            return np.array(
                [
                    b * amp * rad * wx[r, c] - drift * self._gx[r, c],
                    b * amp * rad * wy[r, c] - drift * self._gy[r, c],
                ]
            )

        ux, uy = horizontal(row, col)
        if mode == "linearized":
            return -base - ux * self._gx[row, col] - uy * self._gy[row, col]
        if mode != "exact":
            raise ValueError(mode)
        rr = np.clip(row + uy / self.dx, 0, self._z.shape[0] - 1)
        cc = np.clip(col - ux / self.dx, 0, self._z.shape[1] - 1)
        r0, c0 = rr.astype(int), cc.astype(int)
        r1, c1 = (
            np.minimum(r0 + 1, self._z.shape[0] - 1),
            np.minimum(c0 + 1, self._z.shape[1] - 1),
        )
        dr, dc = rr - r0, cc - c0
        ux, uy = (1 - dr) * (
            (1 - dc) * horizontal(r0, c0) + dc * horizontal(r0, c1)
        ) + dr * ((1 - dc) * horizontal(r1, c0) + dc * horizontal(r1, c1))
        dep = [row + uy / self.dx, col - ux / self.dx]

        def sample(a):
            return ndi.map_coordinates(a, dep, order=1, mode="nearest")

        return sample(self._z) - amp * sample(unit) - self._z[row, col]

    def forward(self, theta, mode="exact", flat_depth=False):
        amplitude, beta, b, offset, kappa = theta
        unit, wx, wy, r, h = self.vertical(beta, offset, flat_depth)
        w = amplitude * unit
        ux = b * r * amplitude * wx - kappa * h * unit * self._gx
        uy = b * r * amplitude * wy - kappa * h * unit * self._gy
        if mode == "exact":
            dz = pullback(self._z, w, ux, uy, self.dx)
        elif mode == "linearized":
            dz = -w - ux * self._gx - uy * self._gy
        elif mode == "no_advection":
            dz = -w
        else:
            raise ValueError(mode)
        return Field(
            *(self._embed(np.where(self._support, a, 0.0)) for a in (dz, w, ux, uy))
        )


def okada_rectangle(x, y, depth, opening, width=25.0, length=25.0):
    """Eq. 27 of Okada (1985), four-corner difference, horizontal tensile source.

    x and y are east/north offsets from centre. q=-depth. All terms involving
    (1-2*nu) vanish at zero dip, including for nu=0.25. Positive opening uplifts.
    Rationalized R+a avoids cancellation on the negative coordinate axes.
    """
    if np.any(np.asarray(depth) <= 0):
        raise ValueError("Okada source must lie below the surface")
    return _okada_terms(np, x, y, -np.asarray(depth), opening, width, length)


def _okada_terms(xp, x, y, q, opening, width, length):
    ux = uy = uz = 0.0
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        a, b = x + sx * length / 2, y + sy * width / 2
        rad = xp.sqrt(a * a + b * b + q * q)
        inv_a = xp.where(
            a < 0, (rad - a) / (b * b + q * q), 1 / (rad + xp.maximum(a, 0))
        )
        inv_b = xp.where(
            b < 0, (rad - b) / (a * a + q * q), 1 / (rad + xp.maximum(b, 0))
        )
        sign = sx * sy
        ux = ux + sign * q * q / rad * inv_b
        uy = uy + sign * q * q / rad * inv_a
        uz = uz + sign * (
            q / rad * (b * inv_a + a * inv_b) - xp.arctan(a * b / (q * rad))
        )
    scale = opening / (2 * np.pi)
    return ux * scale, uy * scale, uz * scale


def okada_closing_direct_patches(scene, w_max_okada, alpha_d_okada, indices=None):
    """Independent direct sum of native square sources, including elastic far field."""
    src = scene._source(alpha_d_okada, scene._h)
    pr, pc = np.nonzero(src)
    h, opening = scene._h[pr, pc], -w_max_okada * src[pr, pc]
    ids = np.arange(scene.z.size) if indices is None else np.asarray(indices)
    rows, cols = np.unravel_index(ids.ravel(), scene.z.shape)
    pr, pc = pr + scene.window[0].start, pc + scene.window[1].start
    out = np.zeros((3, len(rows)))
    for i in range(0, len(rows), 128):
        receivers = slice(i, i + 128)
        for j in range(0, len(pr), 256):
            sources = slice(j, j + 256)
            terms = okada_rectangle(
                (cols[receivers, None] - pc[sources]) * scene.dx,
                (pr[sources] - rows[receivers, None]) * scene.dx,
                h[sources],
                opening[sources],
                scene.dx,
                scene.dx,
            )
            for component, term in enumerate(terms):
                out[component, receivers] += term.sum(axis=1)
    shape = scene.z.shape if indices is None else ids.shape
    return tuple(v.reshape(shape) for v in out)


class OkadaConvolution:
    """Linear convolution on a source/receiver lag lattice, with source-depth interpolation."""

    def __init__(self, scene, indices=None, calibration=False):
        self.scene = scene
        ids = None if indices is None else np.asarray(indices)
        self.shape = scene.z.shape if ids is None else ids.shape
        # Source support is independent of fitted parameters over nonnegative offsets.
        self.pr, self.pc = np.nonzero(scene._source(0, scene._h))
        self.empty = not len(self.pr) or (ids is not None and not ids.size)
        self.components = (2,) if calibration else (0, 1, 2)
        if self.empty:
            return
        h = scene._h[self.pr, self.pc]
        origin = (
            scene.window[0].start + self.pr.min(),
            scene.window[1].start + self.pc.min(),
        )
        self.r, self.c = self.pr - self.pr.min(), self.pc - self.pc.min()
        if ids is None:
            limits = [(0, n - 1) for n in self.shape]
        else:
            rr, cc = np.unravel_index(ids, scene.z.shape)
            limits = [(v.min(), v.max()) for v in (rr, cc)]
        self.lags, self.size, output = [], [], []
        for (lo, hi), first, span in zip(limits, origin, (self.r.max(), self.c.max())):
            start = lo - first - span
            n = fft.next_fast_len(hi - first - start + 1)
            self.lags.append(((np.arange(n) - start) % n + start) * scene.dx)
            self.size.append(n)
            output.append((np.arange(lo, hi + 1) - first) % n)
        self.select = (
            np.ix_(*output)
            if ids is None
            else ((rr - origin[0]) % self.size[0], (cc - origin[1]) % self.size[1])
        )
        nodes = np.geomspace(h.min(), h.max(), 12) if h.min() != h.max() else [h[0]]
        self.stencil = []
        if len(nodes) == 1:
            self.stencil.append((nodes[0], slice(None), 1.0))
        else:
            x = np.log(h / nodes[0]) / np.log(nodes[1] / nodes[0])
            left = np.clip(np.floor(x).astype(int) - 1, 0, len(nodes) - 4)
            for i, depth in enumerate(nodes):
                use = np.flatnonzero((left <= i) & (i < left + 4))
                if not len(use):
                    continue
                weight = np.ones(len(use))
                for j in range(4):
                    other = left[use] + j
                    k = other != i
                    weight[k] *= (x[use[k]] - other[k]) / (i - other[k])
                self.stencil.append((depth, use, weight))
        cache_bytes = 16 * self.size[0] * (self.size[1] // 2 + 1) * len(self.stencil)
        self.spectra = {} if calibration and cache_bytes <= 12 * 1024**3 else None

    def kernels(self, depth):
        if self.spectra is not None and depth in self.spectra:
            return self.spectra[depth]
        dx = self.scene.dx
        # Strip evaluation bounds scratch space for the exact four-corner formula.
        kernels = [np.empty(self.size) for _ in self.components]
        for row in range(0, self.size[0], 128):
            rows = slice(row, row + 128)
            terms = okada_rectangle(
                self.lags[1][None, :], -self.lags[0][rows, None], depth, 1.0, dx, dx
            )
            for kernel, k in zip(kernels, self.components):
                kernel[rows] = terms[k]
        spectra = [fft.rfft2(kernel, workers=-1) for kernel in kernels]
        if self.spectra is not None:
            self.spectra[depth] = spectra
        return spectra

    def evaluate(self, amplitude, offset):
        if self.empty:
            return tuple(np.zeros(self.shape) for _ in self.components)
        strength = (
            -amplitude * self.scene._source(offset, self.scene._h)[self.pr, self.pc]
        )
        weighted = np.zeros(self.size)
        sums = [0 for _ in self.components]
        for depth, use, weight in self.stencil:
            weighted.fill(0)
            weighted[self.r[use], self.c[use]] = strength[use] * weight
            spectrum = fft.rfft2(weighted, workers=-1)
            for k, kernel in enumerate(self.kernels(depth)):
                sums[k] += spectrum * kernel
        return tuple(
            fft.irfft2(part, s=self.size, workers=-1)[self.select] for part in sums
        )


def okada_closing_grid(scene, w_max_okada, alpha_d_okada, indices=None):
    """All ENU components, including elastic far-field contributions at every receiver."""
    return OkadaConvolution(scene, indices).evaluate(w_max_okada, alpha_d_okada)


def fit_huber(residual, initial, bounds=BOUNDS, seed=2026, starts=2, delta=0.20):
    """Bounded, dimensionless optimization. Objective is mean Huber loss in m²."""
    bounds = np.asarray(bounds)
    low, high = bounds.T
    span = high - low

    box = [(0.0, 1.0)] * len(low)
    init = np.clip((initial - low) / span, 0, 1)
    r0 = residual(low + span * init)
    large = len(r0) > 20_000

    def loss(unit):
        return float(np.mean(huber(delta, residual(low + span * unit))))

    n_lhs = 3 if large else 5
    coarse = np.vstack([init, qmc.LatinHypercube(len(low), seed=seed).random(n_lhs)])
    losses = np.array(
        [float(np.mean(huber(delta, r0))), *(loss(point) for point in coarse[1:])]
    )

    # Scale squared metres to squared centimetres so absolute stopping tolerances preserve noiseless recovery.
    def objective(unit):
        return 10000 * loss(unit)

    n_starts = 1 if large else max(1, min(2, starts))
    opts = (
        dict(maxiter=25, ftol=1e-5, gtol=1e-5, eps=2e-4)
        if large
        else dict(maxiter=45, ftol=1e-6, gtol=1e-7, eps=1e-6)
    )
    trials = [
        minimize(
            objective,
            coarse[i],
            method="L-BFGS-B",
            bounds=box,
            options=opts,
        )
        for i in np.argsort(losses)[:n_starts]
    ]
    usable = [t for t in trials if np.isfinite(t.fun) and (t.success or t.status == 1)]
    if not usable:
        raise RuntimeError(f"Calibration failed: {trials[0].message}")
    best = min(usable, key=lambda t: t.fun)
    return low + span * best.x


def fisher_information(residual, theta, blocks=None, bounds=BOUNDS, delta=0.20):
    """Numerical sensitivity and CR1 covariance using untruncated residual scores.

    blocks are physical blocks nested in mines. Unidentifiable parameter SEs
    are undefined. Condition is for J'J in the published parameter units.
    """
    theta = np.asarray(theta, dtype=float)
    err = residual(theta)
    rel_step = 5e-4 if len(err) > 20_000 else 1e-4
    cols = []
    for i, (a, b) in enumerate(bounds):
        l, r = theta.copy(), theta.copy()
        step = rel_step * (b - a)
        l[i], r[i] = max(a, l[i] - step), min(b, r[i] + step)
        cols.append((residual(r) - residual(l)) / (r[i] - l[i]))
    J = np.column_stack(cols)
    info = J.T @ J
    _, sig, vt = np.linalg.svd(J, full_matrices=False)
    rank = int(np.count_nonzero(sig > sig[0] * 1e-8))
    n, p = J.shape
    if blocks is None:
        blocks = np.arange(n)
    _, ids = np.unique(blocks, return_inverse=True)
    ng = ids.max() + 1
    # CR1 cluster sandwich for the local linearized residual model.
    bread = np.linalg.pinv(info, hermitian=True)
    sums = np.column_stack([np.bincount(ids, weights=v * err) for v in J.T])
    sandwich = bread @ (sums.T @ sums) @ bread
    sandwich *= ng / max(1, ng - 1) * (n - 1) / max(1, n - rank)
    robust = np.sqrt(np.maximum(np.diag(sandwich), 0))
    se = np.sqrt(np.maximum(np.diag(bread) * (err @ err) / max(1, n - rank), 0))
    singular = np.sum(vt[rank:] ** 2, axis=0) > 1e-8
    se[singular] = np.nan
    robust[singular] = np.nan
    if ng < 2:
        robust[:] = np.nan
    return dict(
        rank=rank,
        condition=(sig[0] / sig[-1]) ** 2 if rank == p else np.inf,
        n_clusters=int(ng),
        se=se,
        cluster_se=robust,
        information=info,
    )
