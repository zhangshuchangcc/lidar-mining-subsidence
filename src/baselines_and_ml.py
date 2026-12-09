"""Mine-held-out predictors, terrain registration and pooled error metrics."""

import os
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import LinearNDInterpolator
from scipy.signal import correlate
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .physics_models import (
    BOUNDS,
    fit_huber,
    gradient,
    nearest_fill,
    okada_rectangle,
    OkadaConvolution,
)

FULL = "EL-TGIM"
FLAT = "Flat-PIM"
VD = "VD-PIM"
OKADA = "Okada-1985"
NCC = "Terrain-NCC"
GBR = "Spatial-GBR"
ABLATIONS = (
    FULL,
    "w/o Topographic Advection",
    "w/o Variable Overburden",
    "w/o Cantilever Rib Offset",
    "w/o Downslope Shear Drift",
    "Linearized Advection",
)
INITIAL = np.array([1.55, 2.55, 0.30, 0.14, 0.065])


def configuration(method):
    fixed = {}
    flat = method in (FLAT, ABLATIONS[2])
    mode = "exact"
    if method in (FLAT, VD, ABLATIONS[1]):
        fixed = {2: 0.30, 4: 0.0}
        mode = "no_advection"
    elif method == ABLATIONS[3]:
        fixed = {3: 0.0}
    elif method == ABLATIONS[4]:
        fixed = {4: 0.0}
    elif method == ABLATIONS[5]:
        mode = "linearized"
    elif method not in (FULL, ABLATIONS[2]):
        raise ValueError(method)
    return mode, flat, fixed


def predict(scene, method, theta):
    mode, flat, fixed = configuration(method)
    theta = np.array(theta, dtype=float, copy=True)
    for i, value in fixed.items():
        theta[i] = value
    return scene.forward(theta, mode, flat)


def sample_ids(mine, limit, rng):
    ids = np.flatnonzero(mine.evaluation)
    if not len(ids):
        raise ValueError(f"No eligible pixels in {mine.name}")
    return np.sort(rng.choice(ids, min(len(ids), limit), replace=False))


def spatial_blocks(grid, ids, mine_index):
    r, c = np.unravel_index(ids, grid.shape)
    x, y = grid.xy(r, c)
    _, block = np.unique(
        np.column_stack((x // 1500, y // 1500)), axis=0, return_inverse=True
    )
    return mine_index * 10**10 + block


def residual_system(train, scenes, method, seed=2026):
    mode, flat, fixed = configuration(method)
    free = [i for i in range(5) if i not in fixed]

    def expand(t):
        theta = INITIAL.copy()
        theta[free] = t
        for i, value in fixed.items():
            theta[i] = value
        return theta

    sample, blocks = [], []
    rng = np.random.default_rng(seed)
    for k, m in enumerate(train):
        ids = sample_ids(m, 80000, rng)
        sample.append(ids)
        blocks.append(spatial_blocks(m.grid, ids, k))

    def residual(t):
        theta = expand(t)
        return np.concatenate(
            [
                s.predict_at(theta, ids, mode, flat) - m.obs.ravel()[ids]
                for m, s, ids in zip(train, scenes, sample)
            ]
        )

    return residual, expand, free, np.concatenate(blocks)


def fit_physics(train, scenes, method):
    residual, expand, free, blocks = residual_system(train, scenes, method)
    estimate = fit_huber(residual, INITIAL[free], BOUNDS[free])
    return expand(estimate), (residual, estimate, blocks, BOUNDS[free])


def geomorphology(scene):
    labels = scene.labels
    mask = labels > 0
    dist = (
        ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
    ) * scene.dx
    dist -= 0.5 * scene.dx * np.sign(dist)
    # Preserve internal rib margins of adjacent labelled panels.
    for window, local in scene.parts:
        view = dist[window]
        np.copyto(view, local, where=local > 0)
    nx, ny = gradient(dist, scene.dx)
    norm = np.hypot(nx, ny)
    nx /= np.where(norm > 0, norm, 1)
    ny /= np.where(norm > 0, norm, 1)
    slope = np.degrees(np.arctan(np.hypot(scene.gx, scene.gy)))
    dot = nx * scene.gx + ny * scene.gy
    cross = nx * scene.gy - ny * scene.gx
    psi = np.degrees(np.arctan2(cross, dot)) % 360
    psi[(norm < 1e-6) | (slope < 1e-6)] = np.nan
    return dist, slope, dot, psi


def features(mine, scene, ids):
    dist, slope, dot, _ = geomorphology(scene)
    gx, gy = scene.gx, scene.gy
    aspect = np.arctan2(gx, gy)
    arrays = [dist, dist / scene.h]
    output = [a.ravel()[ids] for a in arrays]
    for radius in (50, 100, 160, 240):
        coverage = ndi.gaussian_filter(
            (scene.labels > 0).astype("float32"), radius / scene.dx, mode="constant"
        )
        output.append(coverage.ravel()[ids])
    for a in (
        scene.h,
        mine.z1,
        gx,
        gy,
        slope,
        ndi.laplace(scene.z) / scene.dx**2,
        dot,
        np.sin(aspect) * np.cos(aspect),
    ):
        output.append(a.ravel()[ids])
    return np.column_stack(output).astype("float32")


@contextmanager
def _gbr_threads():
    # On Windows, automatic physical-core discovery in some joblib versions
    # invokes the retired WMIC executable. Keep the fallback local to this fit.
    if os.name != "nt" or "OMP_NUM_THREADS" in os.environ:
        yield
        return
    budget = min(6, os.cpu_count() or 1)
    os.environ["OMP_NUM_THREADS"] = str(budget)
    try:
        with threadpool_limits(limits=budget, user_api="openmp"):
            yield
    finally:
        os.environ.pop("OMP_NUM_THREADS", None)


def spatial_gbr(train, train_scenes, test, test_scene):
    if len({m.name for m in train}) != 4 or test.name in {m.name for m in train}:
        raise ValueError(
            "Spatial-GBR requires four distinct training mines and one held-out mine"
        )
    rng = np.random.default_rng(2026)
    x, y = [], []
    for mine, scene in zip(train, train_scenes, strict=True):
        ids = sample_ids(mine, 80000, rng)
        x.append(features(mine, scene, ids))
        y.append(mine.obs.ravel()[ids])
    model = HistGradientBoostingRegressor(
        max_iter=300,
        max_depth=6,
        learning_rate=0.05,
        loss="squared_error",
        random_state=42,
        early_stopping=False,
    )
    ids = np.flatnonzero(test.evaluation)
    pred = np.full(test.z1.size, np.nan, dtype="float32")
    with _gbr_threads():
        model.fit(np.concatenate(x), np.concatenate(y))
        pred[ids] = model.predict(features(test, test_scene, ids))
    return pred.reshape(test.grid.shape)


def okada_design(scene, ids):
    """Exact Green coefficients cached for sampled calibration receivers only."""
    dx = scene.dx
    rr, cc = np.nonzero(scene._source(0, scene._h))
    h = scene._h[rr, cc]
    rr += scene.window[0].start
    cc += scene.window[1].start
    uv = np.stack((rr, cc))
    r, c = np.unravel_index(ids, scene.z.shape)
    matrix = np.empty((len(r), len(rr)), dtype=float)
    for j in range(0, len(rr), 128):
        s = slice(j, j + 128)
        matrix[:, s] = okada_rectangle(
            (c[:, None] - cc[s]) * dx, (rr[s] - r[:, None]) * dx, h[s], -1.0, dx, dx
        )[2]
    return matrix, uv


def fit_okada(train, scenes, *, return_system=False):
    basis, blocks = [], []
    for k, (m, scene) in enumerate(zip(train, scenes, strict=True)):
        ids = sample_ids(m, 1024, np.random.default_rng(2026 + k))
        if return_system:
            blocks.append(spatial_blocks(m.grid, ids, k))
        basis.append(
            (OkadaConvolution(scene, ids, calibration=True), m.obs.ravel()[ids])
        )
    cache = {}

    def residual(t):
        amp, offset = t
        if offset not in cache:
            cache[offset] = [op.evaluate(1.0, offset)[0] for op, _ in basis]
            if len(cache) > 4:
                del cache[next(iter(cache))]
        return np.concatenate(
            [amp * field - obs for field, (_, obs) in zip(cache[offset], basis)]
        )

    bounds = BOUNDS[[0, 3]]
    theta = fit_huber(residual, INITIAL[[0, 3]], bounds)
    if return_system:
        return theta, (residual, theta, np.concatenate(blocks), bounds)
    return theta


def normalized_correlation(template, search):
    """Channel-wise zero-mean normalized sliding correlation, valid placements only."""
    sums = None
    count = 0
    for a, b in zip(template, search):
        a = a.astype(float) - a.mean(dtype=float)
        power = np.sum(a * a)
        if power < 1e-18:
            continue
        n = a.size

        def integral(v):
            s = np.pad(v.astype(float).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            h, w = a.shape
            return s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]

        variance = np.maximum(integral(b * b) - integral(b) ** 2 / n, 1e-24)
        value = correlate(b, a, mode="valid", method="fft") / np.sqrt(variance * power)
        sums = value if sums is None else sums + value
        count += 1
    return None if count == 0 else sums / count


@dataclass
class Ties:
    row: np.ndarray
    col: np.ndarray
    ux: np.ndarray
    uy: np.ndarray
    snr: np.ndarray
    uz_window: np.ndarray
    uz_ncc: np.ndarray


def terrain_ncc(
    mine, stride_m=40.0, search_m=18.0, windows_m=(30.0, 54.0), region=None
):
    dx = mine.grid.dx
    valid = np.isfinite(mine.z1) & np.isfinite(mine.z2)

    def maps(z):
        smooth = ndi.gaussian_filter(nearest_fill(z), max(0.7, 2 / dx))
        gx, gy = gradient(smooth, dx)
        return [
            f - ndi.gaussian_filter(f, 16 / dx)
            for f in (gx, gy, ndi.laplace(smooth) / dx**2)
        ]

    region = mine.evaluation if region is None else region
    before, after = maps(mine.z1), maps(mine.z2)
    reach = max(3, round(search_m / dx))
    halves = [max(3, round(v / (2 * dx))) for v in windows_m]
    pad = max(halves) + reach + 1
    step = max(1, round(stride_m / dx))
    gx, gy = gradient(nearest_fill(mine.z1), dx)
    rows = []

    def patch(a, r, c, h):
        return a[r - h : r + h + 1, c - h : c + h + 1]

    for r in range(pad, mine.z1.shape[0] - pad, step):
        for c in range(pad, mine.z1.shape[1] - pad, step):
            if not region[r, c] or not patch(valid, r, c, pad).all():
                continue
            scores = []
            for h in halves:
                a = [patch(b, r, c, h) for b in before]
                b = [patch(f, r, c, h + reach) for f in after]
                score = normalized_correlation(a, b)
                if score is not None:
                    scores.append(score)
            if not scores:
                continue
            cc = np.mean(scores, axis=0)
            i, j = np.unravel_index(cc.argmax(), cc.shape)
            if min(i, j) == 0 or i == 2 * reach or j == 2 * reach:
                continue

            def refine(a, b, c):
                den = a - 2 * b + c
                return np.clip(0.5 * (a - c) / den, -0.5, 0.5) if den < -1e-12 else 0.0

            dr = i - reach + refine(cc[i - 1, j], cc[i, j], cc[i + 1, j])
            dc = j - reach + refine(cc[i, j - 1], cc[i, j], cc[i, j + 1])
            side = cc.copy()
            side[max(0, i - 1) : i + 2, max(0, j - 1) : j + 2] = np.nan
            snr = (cc[i, j] - np.nanmedian(side)) / max(
                1e-8, 1.4826 * np.nanmedian(abs(side - np.nanmedian(side)))
            )
            # Vertical offset of the matched patch in the datum-corrected second epoch.
            h = halves[0]
            ry, cx = np.mgrid[r - h : r + h + 1, c - h : c + h + 1]
            z2 = ndi.map_coordinates(mine.z2, [ry + dr, cx + dc], order=1)
            c0, sx, sy, xc, yc = mine.plane
            x, y = mine.grid.xy(ry + dr, cx + dc)
            uz = np.median(z2 - (c0 + sx * (x - xc) + sy * (y - yc)) - mine.z1[ry, cx])
            ux, uy = dc * dx, -dr * dx
            rows.append(
                (r, c, ux, uy, snr, uz, mine.obs[r, c] + ux * gx[r, c] + uy * gy[r, c])
            )
    arr = np.asarray(rows, float).reshape(-1, 7)
    return Ties(arr[:, 0].astype(int), arr[:, 1].astype(int), *arr[:, 2:].T)


def ncc_reconstruction(mine, scene, ties):
    """Observation-assisted benchmark: interpolate matched patch offsets, then advect."""
    pred = np.full(mine.grid.shape, np.nan, dtype="float32")
    xy = np.column_stack((ties.row, ties.col))
    if len(xy) < 3 or np.linalg.matrix_rank(xy - xy.mean(0)) < 2:
        return pred
    interp = LinearNDInterpolator(
        xy, np.column_stack((ties.ux, ties.uy, ties.uz_window))
    )
    r, c = np.nonzero(mine.evaluation)
    ux, uy, uz = interp(r, c).T
    pred[r, c] = uz - ux * scene.gx[r, c] - uy * scene.gy[r, c]
    return pred
