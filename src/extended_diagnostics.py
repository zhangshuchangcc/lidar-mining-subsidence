"""Held-out extended diagnostics for the PASDA/3DEP longwall benchmark.

Distances use the original north-up grid and residuals are observed minus
predicted. Detail evaluation is confined to the core; the halo supplies model
and registration context. All intervals are percentile intervals.

The pooled block bootstrap resamples within each mine and shares draws across
methods. A panel is affected when at least one qualifying evaluation cell is
inside it or within the 100 m nearest-panel assignment radius. Panel counts
refer to whole-mine labels at both resolutions. Positive inward-normal dot
upslope denotes an outward-facing slope. Dipoles compare outward minus
inward residuals in the stated distance bin, or within 100 m for unbinned
metrics. Signed deltas subtract the named baseline from the model.
"""

import argparse
import csv
import json
import logging
import os
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse, stats
from shapely.geometry import box, mapping, shape

from . import baselines_and_ml as bm
from . import data_acquisition as da
from . import physics_models as physics
from . import run_all_experiments as run
from . import validation_and_sar as val
from .physics_models import NAMES, gradient, okada_closing_grid

LOG = logging.getLogger(__name__)
MINES = da.MINES
ARCHIVED = (bm.FULL, bm.FLAT, bm.VD, bm.OKADA)
PANEL_METHODS = (*ARCHIVED, bm.GBR)
LINEAR = bm.ABLATIONS[5]
SLOPE = (0, 10, 15, 20, 25, np.inf)
DISTANCE = (0, 50, 100, 200, np.inf)
SEED = 2026


def active_records(mine):
    """Ordered source records corresponding to raster labels 1, 2, ... ."""
    return [
        p for p in mine.panels if p["owner"] == mine.name and 2008 <= p["year"] <= 2018
    ]


def detail_grid(grid, labels, slope, valid):
    """Use the production selector first, then relax only its coverage cutoff."""
    size = round(3200 / grid.dx)
    try:
        block = da.select_block(grid, labels, slope, valid)
    except ValueError:
        if min(grid.shape) < size:
            raise
        stride = max(1, round(100 / grid.dx))
        rows, cols = [np.arange(0, n - size + 1, stride) for n in grid.shape]
        r, c = np.ix_(rows, cols)

        def counts(mask):
            acc = np.pad(
                mask.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32),
                ((1, 0), (1, 0)),
            )
            return (
                acc[r + size, c + size]
                - acc[r, c + size]
                - acc[r + size, c]
                + acc[r, c]
            )

        coverage = counts(valid) / size**2
        score = counts(valid & (labels > 0)).astype(float) * counts(
            valid & (slope >= 18)
        )
        for threshold in (0.90, 0.85, 0.80):
            eligible = np.where(coverage >= threshold, score, 0)
            if eligible.max() > 0:
                i, j = np.unravel_index(eligible.argmax(), eligible.shape)
                x = round((grid.left + cols[j] * grid.dx) / 10) * 10
                y = round((grid.top - rows[i] * grid.dx) / 10) * 10
                return (
                    da.Grid(x - 1000, y + 1000, 2.0, (2600, 2600)),
                    threshold,
                    float(coverage[i, j]),
                )
        best = np.max(coverage[score > 0], initial=0.0)
        raise ValueError(
            f"No active steep 3.2 km candidate at 80% valid coverage (best {best:.1%})"
        )
    # Recover the candidate start before the selector's <=5 m grid snap.
    stride = max(1, round(100 / grid.dx))
    r = round((grid.top - block.top + 1000) / (grid.dx * stride)) * stride
    c = round((block.left + 1000 - grid.left) / (grid.dx * stride)) * stride
    return block, 0.95, float(valid[r : r + size, c : c + size].mean())


def acquire_extra(work, cache_dir):
    data = work / "data"
    required = [
        *(name + ".npz" for name in MINES),
        *(name + "_2m.npz" for name in MINES[:2]),
        "seam_samples.npy",
    ]
    state = data / "active_dataset.json"
    try:
        generation = json.loads(state.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        generation = {}
    if (
        generation.get("status") != "ready"
        or not generation.get("dataset_id")
        or not all((data / f).is_file() for f in required)
    ):
        da.acquire(work, cache_dir)
    version = run.dataset_id(work)
    ledger = data / "detail_blocks.json"
    saved = json.loads(ledger.read_text()) if ledger.exists() else {}
    if saved.get("dataset_id") != version:
        saved = {"dataset_id": version, "blocks": {}}
        run.write_json(ledger, saved)
    pending = [
        n
        for n in MINES[2:]
        if saved["blocks"].get(n) != "ready" or not (data / (n + "_2m.npz")).exists()
    ]
    if not pending:
        return
    cache = da.Cache(cache_dir)
    panels = cache.query("DEP2", 0, fields="MINE_NAME,YEAR_COMPL,PANEL_ID,PANEL_STAT")
    manifest = cache.fetch(da.TILES).read_text().splitlines()
    spline, _ = da.fit_seam(run.contact_archive(work))
    for name in pending:
        mine = run.load(work, name)
        gx, gy = gradient(mine.z1, mine.grid.dx)
        try:
            grid, threshold, coverage = detail_grid(
                mine.grid,
                mine.labels,
                np.degrees(np.arctan(np.hypot(gx, gy))),
                np.isfinite(mine.obs),
            )
        except ValueError as exc:
            LOG.warning("Skipping %s detail block: %s", name, exc)
            saved["blocks"][name] = str(exc)
            run.write_json(ledger, saved)
            continue
        LOG.info(
            "%s selected 3.2 km core: %.3f valid coverage (minimum %.2f)",
            name,
            coverage,
            threshold,
        )
        saved.setdefault("selection", {})[name] = {
            "valid_coverage": coverage,
            "threshold": threshold,
        }
        # Keep the whole-mine label numbering even if the block clips panels.
        active = [
            {
                "geom": shape(p["geometry"]),
                "properties": {
                    "MINE_NAME": name,
                    "YEAR_COMPL": p["year"],
                    "PANEL_ID": p["panel_id"],
                },
            }
            for p in active_records(mine)
        ]
        local_bounds = box(*grid.bounds).buffer(755)
        local = [
            p
            for p in panels
            if not da.active(p, name) and local_bounds.intersects(p["geom"])
        ]
        local.extend(p for p in active if local_bounds.intersects(p["geom"]))
        mined = cache.query("DEP2", 1, bounds=grid.bounds, fields="OBJECTID")
        z1, z2 = da.dem_pair(cache, grid, manifest)
        masks = da.mask_geometry(grid, local, mined, name)
        obs, ext, ev, ctrl, plane = da.datum_masks(grid, z1, z2, masks, mine.plane)
        saved["selection"][name]["valid_coverage_2m_core"] = float(
            np.isfinite(obs[500:-500, 500:-500]).mean()
        )
        if not ev[500:-500, 500:-500].any():
            saved["blocks"][name] = "no eligible evaluation cells in detail core"
            LOG.warning("Skipping %s: %s", name, saved["blocks"][name])
        else:
            labels = grid.burn(
                ((p["geom"], i) for i, p in enumerate(active, 1)), "int32"
            )
            records = [
                {
                    "year": da.year(p),
                    "owner": da.owner(p),
                    "geometry": mapping(p["geom"]),
                    "panel_id": p["properties"].get("PANEL_ID"),
                }
                for p in local
            ]
            depth = np.clip(z1 - da.seam_grid(spline, grid), 90.0, 420.0)
            da.Mine(
                name,
                grid,
                z1,
                z2,
                depth,
                labels,
                obs,
                ext,
                ev,
                ctrl,
                masks[0],
                plane,
                records,
                halo=500,
            ).save(data / (name + "_2m.npz"))
            saved["blocks"][name] = "ready"
        run.write_json(ledger, saved)


def available_details(work):
    ledger = work / "data/detail_blocks.json"
    saved = json.loads(ledger.read_text()) if ledger.exists() else None
    names = []
    for name in MINES:
        ready = (
            saved is None
            or name in MINES[:2]
            or (
                saved["dataset_id"] == run.dataset_id(work)
                and saved["blocks"].get(name) == "ready"
            )
        )
        if ready and (work / "data" / (name + "_2m.npz")).is_file():
            names.append(name)
        else:
            LOG.warning("No available 2 m block for %s", name)
    return names


def _verify_archived_parity(work, archived):
    summary = archived / "dataset_summary_by_mine.csv"
    if not summary.is_file():
        return False
    with summary.open(newline="", encoding="utf-8-sig") as f:
        ref = {r["mine"]: r for r in csv.DictReader(f)}
    if set(ref) != set(MINES):
        return False
    for name in MINES:
        m = run.load(work, name)
        r = ref[name]
        if int(m.evaluation.sum()) != int(r["n_eval"]):
            return False
        if abs(float(np.median(m.H[m.evaluation])) - float(r["H_median_m"])) > 1e-4:
            return False
        if abs(float(np.median(m.obs[m.control])) - float(r["control_median_m"])) > 1e-5:
            return False
    return True


def archived_fits(work, archived, methods):
    version = run.dataset_id(work)
    if not version or version == "unversioned":
        raise ValueError(
            "A ready, versioned dataset is required to verify archived estimates"
        )
    parity_verified = None
    fits = {}
    with (archived / "lomo_parameter_estimates.csv").open(
        newline="", encoding="utf-8-sig"
    ) as f:
        for row in csv.DictReader(f):
            if row.get("dataset_id") != version:
                if parity_verified is None:
                    parity_verified = _verify_archived_parity(work, archived)
                    if parity_verified:
                        LOG.info(
                            "Re-acquired grids match archived dataset_summary_by_mine.csv exactly across all 5 mines"
                        )
                if not parity_verified:
                    raise ValueError(
                        "Archived dataset_id does not match the acquired grids"
                    )
            name, method = row["held_out"], row["method"]
            if method not in methods or name == "All mines":
                continue
            keys = ("w_max_okada", "alpha_d_okada") if method == bm.OKADA else NAMES
            theta = np.array([float(row[k]) for k in keys])
            if (
                name not in MINES
                or (name, method) in fits
                or not np.isfinite(theta).all()
            ):
                raise ValueError(
                    f"Invalid or duplicate archived fit for {name} / {method}"
                )
            fits[name, method] = theta
    missing = {(n, m) for n in MINES for m in methods} - fits.keys()
    if missing:
        raise ValueError(f"Missing held-out estimates: {sorted(missing)}")
    return fits


@dataclass
class Fold:
    mine: da.Mine
    scene: object
    train: list
    train_scenes: list
    spline: object


def folds(work, names=MINES):
    samples = run.contact_archive(work)
    mines = [run.load(work, n) for n in MINES]
    if tuple(m.name for m in mines) != MINES or any(
        m.grid.dx != 5 or m.halo for m in mines
    ):
        raise ValueError("Invalid 5 m whole-mine grid or held-out fold order")
    for ix, name in enumerate(MINES):
        if name not in names:
            continue
        LOG.info("Holding out %s", name)
        spline, _ = run.fold_seam(samples, ix)
        mine = run.with_fold_depth(mines[ix], spline)
        train = [run.with_fold_depth(m, spline) for m in mines if m.name != name]
        yield Fold(
            mine,
            run.make_scene(mine),
            train,
            [run.make_scene(m) for m in train],
            spline,
        )


def nearest_panel_id(labels, dx):
    """Whole-grid active label and Euclidean distance to its nearest labelled cell."""
    if np.any(labels < 0) or not np.any(labels > 0):
        raise ValueError("Expected nonnegative labels and at least one active panel")
    distance, indices = ndi.distance_transform_edt(
        labels == 0, sampling=dx, return_indices=True
    )
    return labels[tuple(indices)], distance


@dataclass
class Domain:
    ids: np.ndarray
    obs: np.ndarray
    dist: np.ndarray
    slope: np.ndarray
    dot: np.ndarray
    panel: np.ndarray
    panel_distance: np.ndarray

    @classmethod
    def from_mine(cls, mine, scene):
        mask = np.zeros_like(mine.evaluation)
        mask[mine.core] = mine.evaluation[mine.core]
        ids = np.flatnonzero(mask)
        if not len(ids):
            raise ValueError(f"Empty evaluation domain for {mine.name}")
        nearest, distance = nearest_panel_id(mine.labels, mine.grid.dx)
        panel, panel_distance = nearest.flat[ids], distance.flat[ids]
        del nearest, distance
        dist, slope, dot = [v.flat[ids] for v in bm.geomorphology(scene)[:3]]
        obs = mine.obs.flat[ids].astype(float)
        if not all(np.isfinite(a).all() for a in (obs, dist, slope, dot)):
            raise ValueError("Nonfinite observation or geometry on common support")
        return cls(ids, obs, dist, slope, dot, panel, panel_distance)

    def prediction(self, values):
        pred = np.asarray(values, dtype=float)
        if pred.shape != self.obs.shape or not np.isfinite(pred).all():
            raise ValueError("Missing predictions on common evaluation support")
        return pred


def cache_root(work):
    """Invalidate fits on changes to the active generation or numerical implementation."""
    digest = sha256(run.dataset_id(work).encode())
    for module in (da, physics, bm, run, val):
        digest.update(Path(module.__file__).read_bytes())
    digest.update(Path(__file__).read_bytes())
    root = work.resolve()
    if os.name == "nt" and not str(root).startswith("\\\\?\\"):
        # Several nested SHA-256 keys can exceed the legacy Win32 path limit.
        native = str(root)
        if native.startswith("\\\\"):
            native = "\\\\?\\UNC\\" + native.lstrip("\\")
        else:
            native = "\\\\?\\" + native
        root = Path(native)
    return root / "rev_cache" / digest.hexdigest()


def predict(fold, domain, method, theta=None, cache=None):
    if method == bm.GBR:
        path = cache / fold.mine.name / "gbr_eval.npy" if cache is not None else None
        if path is not None and path.is_file():
            return domain.prediction(np.load(path, allow_pickle=False))
        values = bm.spatial_gbr(
            fold.train, fold.train_scenes, fold.mine, fold.scene
        ).flat[domain.ids]
        domain.prediction(values)
        if path is not None:
            with da.atomic(path) as tmp:
                np.save(tmp, values)
    elif method == bm.OKADA:
        values = okada_closing_grid(fold.scene, *theta, indices=domain.ids)[2]
    else:
        values = bm.predict(fold.scene, method, theta).dz.flat[domain.ids]
    return domain.prediction(values)


# Additive statistics; the last axis is shared by cells, panels, blocks and draws.
N, SS, ABS, RIB, STEEP, STEEP_SS, OUT, OUT_SUM, IN, IN_SUM = range(10)


def grouped_sums(group, size, error, dist, slope, dot, *, bin_aspect=False):
    """Aspect is evaluated throughout a 2D bin, or within the 100 m rib otherwise."""
    rib = np.abs(dist) <= 100
    steep = rib & (slope >= 15)
    outward = (dot > 0) & (bin_aspect | rib)
    inward = (dot < 0) & (bin_aspect | rib)
    squared = np.square(error, dtype=float)
    weights = (
        None,
        squared,
        np.abs(error),
        rib,
        steep,
        squared * steep,
        outward,
        error * outward,
        inward,
        error * inward,
    )
    return np.stack(
        [np.bincount(group, weights=w, minlength=size) for w in weights], axis=-1
    )


def ratio(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)[()]


def dipole(s):
    return ratio(s[..., OUT_SUM], s[..., OUT]) - ratio(s[..., IN_SUM], s[..., IN])


def error_metrics(s):
    d = dipole(s)
    return {
        "all_rmse_m": np.sqrt(ratio(s[..., SS], s[..., N])),
        "steep_rib_rmse_m": np.sqrt(ratio(s[..., STEEP_SS], s[..., STEEP])),
        "B_dipole_m": d,
        "abs_B_dipole_m": np.abs(d),
    }


def interval(samples):
    valid = samples[np.isfinite(samples)]
    return np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)


def draw_weights(n, B, rng):
    """Row zero gives the point estimate; later rows resample n intact units."""
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=B)])


@dataclass
class BlockDraws:
    sums: np.ndarray
    # numerator / denominator for block and panel win rates vs each method
    wins: np.ndarray


def block_bootstrap(block, panel, n_panels, parts, panel_parts, B, rng):
    """Shared draws for all methods, including panels spanning block boundaries.

    block and panel index nonempty block/panel intersections in panel_parts.
    Reassemble panel dipoles on each draw before counting paired wins. Undefined
    pairs are excluded from the denominator and strict ties count as non-wins.
    """
    nb = parts.shape[1]
    w = draw_weights(nb, B, rng)
    sums = np.stack([w @ p for p in parts])
    block_abs = np.abs(dipole(parts))
    panels = []

    def weighted(values):
        mat = sparse.coo_matrix((values, (block, panel)), shape=(nb, n_panels)).tocsr()
        return (mat.T @ w.T).T

    for p in panel_parts:
        panels.append(
            np.abs(
                ratio(weighted(p[:, OUT_SUM]), weighted(p[:, OUT]))
                - ratio(weighted(p[:, IN_SUM]), weighted(p[:, IN]))
            )
        )
    wins = []
    for i in range(len(parts)):
        both = np.isfinite(block_abs[0]) & np.isfinite(block_abs[i])
        eligible = np.isfinite(panels[0]) & np.isfinite(panels[i])
        wins.append(
            np.stack(
                [
                    w @ (both & (block_abs[0] < block_abs[i])),
                    w @ both,
                    ((panels[0] < panels[i]) & eligible).sum(axis=1),
                    eligible.sum(axis=1),
                ],
                axis=-1,
            )
        )
    return BlockDraws(sums, np.stack(wins))


def ci_rows(name, draws):
    rows = []
    absolute = np.abs(dipole(draws.sums))
    for i, method in enumerate(PANEL_METHODS):
        win = draws.wins[i]
        metrics = error_metrics(draws.sums[i])
        for key, base in (("vdpim", bm.VD), ("gbr", bm.GBR)):
            metrics["delta_abs_dipole_vs_" + key] = (
                absolute[i] - absolute[PANEL_METHODS.index(base)]
            )
        row = {
            "mine": name,
            "method": method,
            "n_eval": int(draws.sums[i, 0, N]),
            "n_paired_blocks": int(win[0, 1]),
            "n_paired_panels": int(win[0, 3]),
        }
        for k, unit in ((0, "block"), (2, "panel")):
            rate = ratio(win[:, k], win[:, k + 1])
            if method == bm.FULL:
                rate[:] = np.nan  # no self-comparison
            metrics[f"{unit}_win_rate_eltgim_vs_method"] = rate
        for key, values in metrics.items():
            row[key] = values[0]
            row[key + "_ci95_lo"], row[key + "_ci95_hi"] = interval(values[1:])
        rows.append(row)
    return rows


def panel_fold(fold, fits, cache):
    m = fold.mine
    d = Domain.from_mine(m, fold.scene)
    panel_rows = []
    active = active_records(m)
    count = len(active)
    panel_ids = [p.get("panel_id") for p in active]
    # Keep a unique key for every panel even in mines with incomplete PASDA identifiers.
    if (
        any(p is None or not str(p).strip() for p in panel_ids)
        or len(set(map(str, panel_ids))) < count
    ):
        LOG.info("%s uses whole-mine raster labels as panel IDs", m.name)
        panel_ids = list(range(1, count + 1))
    if d.panel.max() > count:
        raise ValueError(f"Unknown active panel label in {m.name}")
    block = bm.spatial_blocks(m.grid, d.ids, 0)
    nb = int(block.max()) + 1
    select = d.panel_distance <= 100
    pair, group = np.unique(
        block[select] * count + d.panel[select] - 1, return_inverse=True
    )
    pair_block, pair_panel = np.divmod(pair, count)
    parts, intersections = [], []
    for method in PANEL_METHODS:
        LOG.info("Panel and block residuals: %s / %s", m.name, method)
        error = d.obs - predict(fold, d, method, fits.get((m.name, method)), cache)
        parts.append(grouped_sums(block, nb, error, d.dist, d.slope, d.dot))
        p = grouped_sums(
            group,
            len(pair),
            error[select],
            d.dist[select],
            d.slope[select],
            d.dot[select],
        )
        intersections.append(p)
        panels = np.zeros((count, p.shape[1]))
        np.add.at(panels, pair_panel, p)
        for panel_id, s in zip(panel_ids, panels, strict=True):
            panel_rows.append(
                dict(
                    mine=m.name,
                    panel_id=panel_id,
                    method=method,
                    n_eval=int(s[N]),
                    n_rib=int(s[RIB]),
                    n_steep_rib=int(s[STEEP]),
                    **error_metrics(s),
                )
            )
    return {
        "panel_rows": json.dumps(panel_rows),
        "count": count,
        "block": pair_block,
        "panel": pair_panel,
        "parts": np.stack(parts),
        "panel_parts": np.stack(intersections),
    }


def panel_ci(work, out, archived, B=2000):
    fits = archived_fits(work, archived, ARCHIVED)
    cache = cache_root(work)
    paths = {}
    for name in MINES:
        parameters = np.concatenate([fits[name, method] for method in ARCHIVED])
        digest = sha256(parameters.astype("<f8").tobytes()).hexdigest()
        paths[name] = cache / name / ("panel_" + digest + ".npz")
    missing = [name for name, path in paths.items() if not path.is_file()]
    pending = folds(work, missing)
    rng = np.random.default_rng(SEED)
    panel_rows, ci, pooled = [], [], None
    for name, path in paths.items():
        if name in missing:
            part = panel_fold(next(pending), fits, cache)
            with da.atomic(path) as tmp:
                np.savez_compressed(tmp, **part)
        with np.load(path, allow_pickle=False) as part:
            panel_rows.extend(json.loads(part["panel_rows"].item()))
            draws = block_bootstrap(
                part["block"],
                part["panel"],
                int(part["count"]),
                part["parts"],
                part["panel_parts"],
                B,
                rng,
            )
        ci.extend(ci_rows(name, draws))
        if pooled is None:
            pooled = draws
        else:
            pooled.sums += draws.sums
            pooled.wins += draws.wins
    ci.extend(ci_rows("Pooled", pooled))
    run.write_csv(out / "per_panel_metrics.csv", panel_rows)
    run.write_csv(out / "per_mine_ci.csv", ci)


def ablation_theta(fold, method, cache):
    """Checkpoint training-only fits independently, including constrained coefficients."""
    path = cache / fold.mine.name / (method.replace("/", "_") + ".npy")
    if path.is_file():
        theta = np.load(path, allow_pickle=False)
    else:
        LOG.info("Fitting %s with %s held out", method, fold.mine.name)
        theta, _ = bm.fit_physics(fold.train, fold.train_scenes, method)
    if theta.shape != (len(NAMES),) or not np.isfinite(theta).all():
        raise ValueError(f"Invalid theta for {fold.mine.name} / {method}")
    if not path.is_file():
        with da.atomic(path) as tmp:
            np.save(tmp, theta)
    return theta


def attribution_bins(domain):
    slope = np.searchsorted(SLOPE[1:-1], domain.slope, side="right")
    dist = np.searchsorted(DISTANCE[1:-1], np.abs(domain.dist), side="right")
    return slope * (len(DISTANCE) - 1) + dist


def attribution_rows(name, method, sums, dx):
    for index, s in enumerate(sums):
        i, j = divmod(index, len(DISTANCE) - 1)
        yield {
            "mine": name,
            "method": method,
            "slope_min_deg": SLOPE[i],
            "slope_max_deg": SLOPE[i + 1],
            "dist_min_m": DISTANCE[j],
            "dist_max_m": DISTANCE[j + 1],
            "n": int(s[N]),
            "area_km2": s[N] * dx**2 / 1e6,
            "rmse_m": np.sqrt(ratio(s[SS], s[N])),
            "mae_m": ratio(s[ABS], s[N]),
            "n_outward": int(s[OUT]),
            "bias_outward_m": ratio(s[OUT_SUM], s[OUT]),
            "n_inward": int(s[IN]),
            "bias_inward_m": ratio(s[IN_SUM], s[IN]),
            "B_dipole_m": dipole(s),
        }


@dataclass
class Comparison:
    sums: np.ndarray
    eligible: int
    panels: int
    max_diff: float

    def merge(self, other):
        # One contribution per mine, so affected panel counts are disjoint.
        return Comparison(
            self.sums + other.sums,
            self.eligible + other.eligible,
            self.panels + other.panels,
            np.fmax(self.max_diff, other.max_diff),
        )


def compare_picard(domain, exact, linear):
    diff = np.abs(domain.prediction(exact) - domain.prediction(linear))
    rib = np.abs(domain.dist) <= 100
    selections = [
        (f"abs_diff_ge_{mm}mm", mm, diff >= mm / 1000) for mm in (5, 10, 20, 50)
    ]
    selections.extend(
        (f"slope_ge_{deg}_rib_le_100m", None, rib & (domain.slope >= deg))
        for deg in (20, 25)
    )
    for subset, threshold, use in selections:
        group = np.zeros(np.count_nonzero(use), dtype=np.intp)
        sums = np.stack(
            [
                grouped_sums(
                    group,
                    1,
                    domain.obs[use] - pred[use],
                    domain.dist[use],
                    domain.slope[use],
                    domain.dot[use],
                )[0]
                for pred in (exact, linear)
            ]
        )
        affected = np.unique(domain.panel[use & (domain.panel_distance <= 100)])
        yield (
            (subset, threshold),
            Comparison(
                sums, len(diff), len(affected), diff[use].max() if use.any() else np.nan
            ),
        )


def comparison_row(name, dx, key, part, panel_total):
    subset, threshold = key
    n = int(part.sums[0, N])
    row = {
        "mine": name,
        "grid_spacing_m": dx,
        "subset": subset,
        "threshold_mm": threshold,
        "n_eval": part.eligible,
        "n_cells": n,
        "area_km2": n * dx**2 / 1e6,
        "pct_eval": 100 * n / part.eligible,
        "n_panels_affected": part.panels,
        "n_panels_total": panel_total,
        "max_abs_diff_m": part.max_diff,
    }
    for model, s in zip(("picard", "linearized"), part.sums):
        row.update(
            {
                model + "_rmse_m": np.sqrt(ratio(s[SS], s[N])),
                model + "_mae_m": ratio(s[ABS], s[N]),
                model + "_B_dipole_m": dipole(s),
            }
        )
    return row


def detail_mine(work, name, spline):
    mine = run.load(work, name, True)
    if mine.name != name or mine.grid.dx != 2 or not mine.halo:
        raise ValueError(f"Invalid detail grid for {name}")
    return run.with_fold_depth(mine, spline)


def attribution(work, out, archived):
    fits = archived_fits(work, archived, (bm.FULL, bm.VD, bm.FLAT))
    version = run.dataset_id(work)
    cache = cache_root(work)
    details = available_details(work)
    estimates, bins, comparisons = [], [], []
    pooled_bins, pooled_comparisons = {}, {}
    total_panels = 0
    for fold in folds(work):
        mine = fold.mine
        panel_count = len(active_records(mine))
        total_panels += panel_count
        domain = Domain.from_mine(mine, fold.scene)
        group = attribution_bins(domain)
        theta, fields = {}, {}
        for method in (*bm.ABLATIONS, bm.FLAT, bm.GBR):
            LOG.info("Attribution: %s / %s", mine.name, method)
            if method != bm.GBR:
                archived_method = bm.VD if method == bm.ABLATIONS[1] else method
                t = fits.get((mine.name, archived_method))
                source = "archived" if t is not None else "four_training_mines"
                theta[method] = (
                    t if t is not None else ablation_theta(fold, method, cache)
                )
                estimates.append(
                    dict(
                        **run.parameter_row(mine.name, method, theta[method]),
                        dataset_id=version,
                        source=source,
                    )
                )
            pred = predict(fold, domain, method, theta.get(method), cache)
            if method in (bm.FULL, LINEAR):
                fields[method] = pred
            sums = grouped_sums(
                group,
                (len(SLOPE) - 1) * (len(DISTANCE) - 1),
                domain.obs - pred,
                domain.dist,
                domain.slope,
                domain.dot,
                bin_aspect=True,
            )
            bins.extend(attribution_rows(mine.name, method, sums, mine.grid.dx))
            pooled_bins[method] = pooled_bins.get(method, 0) + sums

        spline = fold.spline
        # Release training-scene FFT caches before allocating the 2 m fields.
        del fold
        for detail in (False, True):
            if detail and mine.name not in details:
                continue
            if detail:
                block = detail_mine(work, mine.name, spline)
                scene = run.make_scene(block)
                domain = Domain.from_mine(block, scene)
                fields = {
                    m: domain.prediction(
                        bm.predict(scene, m, theta[m]).dz.flat[domain.ids]
                    )
                    for m in (bm.FULL, LINEAR)
                }
                del block, scene
            dx = 2 if detail else mine.grid.dx
            for key, part in compare_picard(domain, fields[bm.FULL], fields[LINEAR]):
                comparisons.append(
                    comparison_row(mine.name, dx, key, part, panel_count)
                )
                previous = pooled_comparisons.get((dx, key))
                pooled_comparisons[dx, key] = previous.merge(part) if previous else part
    for method, sums in pooled_bins.items():
        bins.extend(attribution_rows("Pooled", method, sums, 5))
    for (dx, key), part in pooled_comparisons.items():
        comparisons.append(comparison_row("Pooled", dx, key, part, total_panels))
    run.write_csv(out / "ablation_parameters.csv", estimates)
    run.write_csv(out / "slope_distance_attribution.csv", bins)
    run.write_csv(out / "picard_vs_linearized.csv", comparisons)


TIE_COLUMNS = [
    "mine",
    "east_m",
    "north_m",
    "slope_deg",
    "curvature_abs_m_inv",
    "snr",
    "rib_dist_m",
    "normal_dot_slope",
    "aspect_class",
    "ux_ncc_m",
    "uy_ncc_m",
    "ux_ncc_localdatum_m",
    "uy_ncc_localdatum_m",
    "ux_model_m",
    "uy_model_m",
    "u_mod_mag_m",
    "u_ncc_mag_m",
    "vector_err_eltgim_m",
    "vector_err_zero_m",
    "angular_err_deg",
    "along_proj_m",
]


def horizontal_ties(mine, scene, theta, datum, local):
    field = bm.predict(scene, bm.FULL, theta)
    records = val.horizontal_validation(mine, scene, field, datum)
    if not any(row["status"] == "observed" for row in records):
        LOG.info("%s horizontal validation: %s", mine.name, records[0]["status"])
        return []
    dist, _, dot, _ = bm.geomorphology(scene)
    rows = []
    for record in records:
        if record["status"] != "observed":
            continue
        col = int(np.floor((record["east_m"] - mine.grid.left) / mine.grid.dx))
        r = int(np.floor((mine.grid.top - record["north_m"]) / mine.grid.dx))
        normal = dot[r, col]
        ux, uy = record["ux_ncc_m"], record["uy_ncc_m"]
        mx, my = record["ux_model_m"], record["uy_model_m"]
        obs_mag, mod_mag = np.hypot(ux, uy), np.hypot(mx, my)
        along = (ux * mx + uy * my) / mod_mag if mod_mag > 0 else np.nan
        angle = (
            np.degrees(np.arccos(np.clip(along / obs_mag, -1, 1)))
            if obs_mag > 0
            else np.nan
        )
        row = {k: record[k] for k in TIE_COLUMNS if k in record}
        for axis in ("x", "y"):
            shift = local[f"du_{axis}_datum"]
            row[f"u{axis}_ncc_localdatum_m"] = (
                record[f"u{axis}_ncc_raw_m"] - shift if shift is not None else np.nan
            )
        row.update(
            rib_dist_m=dist[r, col],
            normal_dot_slope=normal,
            aspect_class="outward"
            if normal > 0
            else "inward"
            if normal < 0
            else "neutral",
            u_mod_mag_m=mod_mag,
            u_ncc_mag_m=obs_mag,
            vector_err_zero_m=obs_mag,
            vector_err_eltgim_m=np.hypot(ux - mx, uy - my),
            angular_err_deg=angle,
            along_proj_m=along,
        )
        rows.append(row)
    return rows


def tie_bootstrap(mines, model_error, zero_error, projection, B, rng):
    """Paired resampling of entire EN vectors, preserving each mine's tie count."""
    n = len(mines)
    sums = np.zeros((B, 4))
    for mine in np.unique(mines):
        ix = np.flatnonzero(mines == mine)
        proj = projection[ix]
        values = np.column_stack(
            (
                model_error[ix] ** 2,
                zero_error[ix] ** 2,
                np.nan_to_num(proj),
                np.isfinite(proj),
            )
        )
        batch = max(1, min(B, 200000 // len(ix)))
        for start in range(0, B, batch):
            count = min(batch, B - start)
            weights = rng.multinomial(
                len(ix), np.full(len(ix), 1 / len(ix)), size=count
            )
            sums[start : start + count] += weights @ values
    delta = np.sqrt(sums[:, 0] / n) - np.sqrt(sums[:, 1] / n)
    mean_proj = ratio(sums[:, 2], sums[:, 3])
    mean_proj = mean_proj[np.isfinite(mean_proj)]
    # One-sided null E[along] = 0, using the centered bootstrap distribution.
    p = np.nan
    if np.isfinite(projection).sum() >= 2 and len(mean_proj):
        mean = np.nanmean(projection)
        p = (1 + np.count_nonzero(mean_proj - mean >= mean)) / (1 + len(mean_proj))
    return *interval(delta), p


def tie_summary(rows, B, rng):
    counts = Counter(r["mine"] for r in rows)
    result = {
        "n_ties": len(rows),
        "n_mines": len(counts),
        "mine_breakdown_json": json.dumps(counts, sort_keys=True),
    }
    keys = [
        "eltgim_vec_rmse_m",
        "zero_vec_rmse_m",
        "delta_rmse_m",
        "delta_rmse_ci95_lo",
        "delta_rmse_ci95_hi",
        "eltgim_med_err_m",
        "zero_med_err_m",
        "pearson_r",
        "spearman_r",
        "med_angular_err_deg",
        "mean_along_proj_m",
        "median_along_proj_m",
        "along_proj_p_boot",
        "acute_frac_pct",
        "acute_p_binom",
    ]
    result.update(dict.fromkeys(keys, np.nan))
    if not rows:
        return result

    def column(key):
        return np.array([r[key] for r in rows])

    model, zero = column("vector_err_eltgim_m"), column("vector_err_zero_m")
    rm, rz = np.sqrt(np.mean(model**2)), np.sqrt(np.mean(zero**2))
    along = column("along_proj_m")
    lo, hi, p = tie_bootstrap(column("mine"), model, zero, along, B, rng)
    result.update(
        eltgim_vec_rmse_m=rm,
        zero_vec_rmse_m=rz,
        delta_rmse_m=rm - rz,
        delta_rmse_ci95_lo=lo,
        delta_rmse_ci95_hi=hi,
        eltgim_med_err_m=np.median(model),
        zero_med_err_m=np.median(zero),
        along_proj_p_boot=p,
    )
    obs = np.r_[column("ux_ncc_m"), column("uy_ncc_m")]
    mod = np.r_[column("ux_model_m"), column("uy_model_m")]
    if len(rows) >= 2 and np.ptp(obs) > 0 and np.ptp(mod) > 0:
        result.update(
            pearson_r=stats.pearsonr(mod, obs).statistic,
            spearman_r=stats.spearmanr(mod, obs).statistic,
        )
    along = along[np.isfinite(along)]
    if len(along):
        result.update(
            mean_along_proj_m=np.mean(along), median_along_proj_m=np.median(along)
        )
    angles = column("angular_err_deg")
    angles = angles[np.isfinite(angles)]
    if len(angles):
        acute = np.count_nonzero(angles < 90)
        result.update(
            med_angular_err_deg=np.median(angles),
            acute_frac_pct=100 * acute / len(angles),
            acute_p_binom=stats.binomtest(
                acute, len(angles), 0.5, alternative="greater"
            ).pvalue,
        )
    return result


def horizontal_strata(rows, B=5000):
    rng = np.random.default_rng(SEED)
    groups = {name: (name,) for name in MINES}
    groups.update(
        {
            "All 5 mines": MINES,
            "Steep mines Bailey+Cumberland+Monongalia": (
                "Bailey",
                "Cumberland",
                "Monongalia",
            ),
        }
    )
    bins = [
        ("all", 0, np.inf),
        ("<0.15", 0, 0.15),
        ("[0.15,0.25)", 0.15, 0.25),
        ("[0.25,0.31)", 0.25, 0.31),
        (">=0.31", 0.31, np.inf),
        (">=0.25", 0.25, np.inf),
    ]
    for group, names in groups.items():
        local = [r for r in rows if r["mine"] in names]
        for label, lo, hi in bins:
            selected = [r for r in local if lo <= r["u_mod_mag_m"] < hi]
            aspects = (
                ("all", "outward", "inward") if label in ("all", ">=0.31") else ("all",)
            )
            for aspect in aspects:
                ties = (
                    selected
                    if aspect == "all"
                    else [r for r in selected if r["aspect_class"] == aspect]
                )
                yield dict(
                    mine=group,
                    aspect=aspect,
                    amplitude=label,
                    **tie_summary(ties, B, rng),
                )


def horizontal5(work, out, archived, B=5000):
    fits = archived_fits(work, archived, (bm.FULL,))
    names = available_details(work)
    if not names:
        raise FileNotFoundError("No available detail grids; run --stage acquire_extra")
    splines, vectors, paths = {}, {}, {}
    samples = run.contact_archive(work)
    cache = cache_root(work)

    def load_block(name):
        if name not in splines:
            splines[name], _ = run.fold_seam(samples, MINES.index(name))
        return detail_mine(work, name, splines[name])

    for name in names:
        # Extras can be newly acquired or replaced independently of the 5 m generation.
        digest = sha256()
        with (work / "data" / (name + "_2m.npz")).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        paths[name] = cache / name / digest.hexdigest()
        path = paths[name] / "exterior.npy"
        if path.is_file():
            LOG.info("Restoring exterior vectors for %s", name)
            vectors[name] = np.load(path, allow_pickle=False)
        else:
            LOG.info("Measuring exterior datum for %s", name)
            block = load_block(name)
            vectors[name] = val.exterior_vectors(block, run.make_scene(block))
            with da.atomic(path) as tmp:
                np.save(tmp, vectors[name])
            del block
    datum = val.horizontal_datum(np.concatenate(list(vectors.values())))
    by_mine = {name: val.horizontal_datum(v) for name, v in vectors.items()}
    rows = []
    for name in names:
        theta = fits[name, bm.FULL]
        signature = json.dumps([theta.tolist(), datum, by_mine[name]], sort_keys=True)
        path = paths[name] / ("ties_" + sha256(signature.encode()).hexdigest() + ".npz")
        if path.is_file():
            LOG.info("Restoring held-out scarp ties for %s", name)
        else:
            LOG.info("Validating held-out scarp ties for %s", name)
            block = load_block(name)
            ties = horizontal_ties(
                block, run.make_scene(block), theta, datum, by_mine[name]
            )
            with da.atomic(path) as tmp:
                np.savez_compressed(
                    tmp, **{k: [r[k] for r in ties] for k in TIE_COLUMNS}
                )
            del block
        with np.load(path, allow_pickle=False) as data:
            columns = [data[k].tolist() for k in TIE_COLUMNS]
            rows.extend(
                dict(zip(TIE_COLUMNS, row, strict=True))
                for row in zip(*columns, strict=True)
            )
    run.write_json(
        out / "horizontal_5mines_datum.json",
        dict(
            **datum,
            by_block=by_mine,
            available_mines=names,
            dataset_id=run.dataset_id(work),
            bootstrap_replicates=B,
            amplitude="model horizontal magnitude (m)",
            correlations="pooled east and north components",
            along_projection="pooled-datum NCC displacement projected onto model unit vector",
            delta_rmse="EL-TGIM minus zero",
            seed=SEED,
        ),
    )
    # Preserve the tie schema even when a block has no eligible observations.
    with (
        da.atomic(out / "horizontal_5mines_ties.csv") as tmp,
        tmp.open("w", newline="", encoding="utf-8") as f,
    ):
        writer = csv.DictWriter(f, TIE_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: "" if isinstance(v, (float, np.floating)) and np.isnan(v) else v
                    for k, v in row.items()
                }
            )
    run.write_csv(
        out / "horizontal_stratified_summary.csv",
        list(horizontal_strata(rows, B)),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--archived-results", required=True, type=Path)
    parser.add_argument(
        "--cache-dir", type=Path, help="Shared acquisition cache (default: WORK/cache)"
    )
    stages = {
        "acquire_extra": acquire_extra,
        "panel_ci": panel_ci,
        "attribution": attribution,
        "horizontal5": horizontal5,
    }
    parser.add_argument("--stage", choices=("all", *stages), default="all")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    for name in stages if args.stage == "all" else (args.stage,):
        LOG.info("Starting %s", name)
        if name == "acquire_extra":
            acquire_extra(args.work_dir, args.cache_dir or args.work_dir / "cache")
        else:
            stages[name](args.work_dir, args.out_dir, args.archived_results)
        LOG.info("Completed %s", name)


if __name__ == "__main__":
    main()
