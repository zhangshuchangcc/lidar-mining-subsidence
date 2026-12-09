# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.24", "scipy>=1.11", "scikit-learn>=1.3", "rasterio>=1.4",
#   "numba>=0.59", "affine>=2.4", "shapely>=2", "pyproj>=3.6", "requests>=2.31",
#   "pystac-client>=0.8", "planetary-computer>=1.0",
# ]
# ///
"""Run with python -m src.run_all_experiments --stage all --work-dir reproduction."""

import argparse
import csv
import json
import logging
import sys
import threading
import time
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from shapely.geometry import box, shape

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from . import baselines_and_ml as bm
from . import validation_and_sar as val
from .data_acquisition import (
    MINES,
    Grid,
    Mine,
    acquire,
    atomic,
    line_parts,
    fit_seam,
    seam_grid,
)
from .physics_models import NAMES, Scene, fisher_information, okada_closing_grid, strain

LOG = logging.getLogger("g05")
METHODS = (bm.FULL, bm.FLAT, bm.VD, bm.OKADA, bm.GBR, bm.NCC)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No records for {path.name}")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with atomic(path) as tmp, tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: (
                        "" if isinstance(v, (float, np.floating)) and np.isnan(v) else v
                    )
                    for k, v in row.items()
                }
            )


def write_json(path, obj):
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf-8")


def dataset_id(work):
    state = work / "data" / "active_dataset.json"
    if not state.exists():
        return "unversioned"
    version = json.loads(state.read_text(encoding="utf-8"))
    if version["status"] != "ready":
        raise RuntimeError(
            "The acquired grid set is incomplete; resume --stage acquire"
        )
    return version["dataset_id"]


def load(work, name, high=False):
    dataset_id(work)
    f = work / "data" / (name + ("_2m" if high else "") + ".npz")
    if not f.exists():
        raise FileNotFoundError(f"Run --stage acquire first; missing {f}")
    return Mine.load(f)


def make_scene(m):
    return Scene(m.z1, m.H, m.labels, m.grid.dx)


def fold_seam(samples, ix):
    if (
        samples.ndim != 2
        or samples.shape[1] != 5
        or not np.isin(samples[:, 4], range(len(MINES))).all()
    ):
        raise ValueError("Reacquire seam samples with mine ownership")
    held = samples[:, 4] == ix
    train = samples[~held]
    if len(np.unique(train[:, 4])) != 4 or not held.any():
        raise ValueError("Seam fold requires observations in five distinct mines")
    spline, _ = fit_seam(train)
    test = samples[held]
    err = spline(test[:, :2] / 1000) - test[:, 2]
    contacts = test[:, 3] == 0
    report = dict(
        held_out=MINES[ix],
        n_train=len(train),
        n_held_out=len(test),
        held_out_rmse_m=float(np.sqrt(np.mean(err**2))),
        held_out_contact_rmse_m=float(np.sqrt(np.mean(err[contacts] ** 2)))
        if contacts.any()
        else None,
    )
    LOG.info("Held-out seam validation %s", report)
    return spline, report


def with_fold_depth(mine, spline):
    return replace(mine, H=np.clip(mine.z1 - seam_grid(spline, mine.grid), 90.0, 420.0))


def contact_archive(work):
    path = work / "data/seam_samples.npy"
    if not path.exists():
        raise FileNotFoundError(
            "Run --stage acquire to generate pre-mining, mine-tagged seam observations"
        )
    return np.load(path, allow_pickle=False)


def dataset_summary(work, out):
    rows = []
    for name in MINES:
        m = load(work, name)
        panels = [
            p for p in m.panels if p["owner"] == name and 2008 <= p["year"] <= 2018
        ]
        gx, gy = np.gradient(m.z1, m.grid.dx)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))[m.evaluation]
        h = m.H[m.evaluation]
        control = m.obs[m.control]
        rows.append(
            dict(
                mine=name,
                n_panels=len(panels),
                panel_area_km2=sum(shape(p["geometry"]).area for p in panels) / 1e6,
                n_eval=int(m.evaluation.sum()),
                n_unmined_exterior=int(m.exterior.sum()),
                n_control=len(control),
                control_mean_m=control.mean() if len(control) else np.nan,
                control_median_m=float(np.median(control)) if len(control) else np.nan,
                control_iqr_m=float(np.subtract(*np.percentile(control, [75, 25])))
                if len(control)
                else np.nan,
                control_rmse_m=np.mean(control**2) ** 0.5 if len(control) else np.nan,
                H_min_m=h.min(),
                H_median_m=np.median(h),
                H_max_m=h.max(),
                slope_median_deg=np.median(slope),
                slope_p90_deg=np.quantile(slope, 0.9),
                **dict(
                    zip(
                        (
                            "datum_intercept_m",
                            "datum_cx",
                            "datum_cy",
                            "datum_xc_m",
                            "datum_yc_m",
                        ),
                        m.plane,
                    )
                ),
            )
        )
    write_csv(out / "dataset_summary_by_mine.csv", rows)
    write_json(
        out / "seam_cross_validation.json",
        json.loads((work / "data/seam_cv.json").read_text()),
    )


def metric_parts(mine, scene, pred, geom, paired=False):
    dist, slope, dot, _ = geom
    use = mine.evaluation & np.isfinite(pred)
    if not paired and not np.array_equal(use, mine.evaluation):
        raise ValueError("Predictor missing values on common support")
    obs = mine.obs[use].astype(float)
    trimmed = abs(obs) <= 3.5
    err = obs - pred[use]
    steep = slope[use] >= 15
    rib = abs(dist[use]) <= 100
    steep_rib = steep & rib
    pos = rib & (dot[use] > 0)
    neg = rib & (dot[use] < 0)
    return (
        np.array(
            [
                len(err),
                obs.sum(),
                obs @ obs,
                err.sum(),
                err @ err,
                abs(err).sum(),
                steep.sum(),
                err[steep] @ err[steep],
                pos.sum(),
                err[pos].sum(),
                neg.sum(),
                err[neg].sum(),
                mine.evaluation.sum(),
                trimmed.sum(),
                err[trimmed] @ err[trimmed],
                steep_rib.sum(),
                err[steep_rib] @ err[steep_rib],
            ]
        ),
        abs(err).astype("float32"),
    )


def metrics(parts):
    s = sum(v[0] for v in parts)
    n, ys, yy, es, ss, sa, ns, ssteep, np_, ep, nn, en, total, nt, sstrim, nsr, sssr = s

    def ratio(a, b):
        return a / b if b > 0 else np.nan

    sst = yy - ys * ys / n if n else 0
    return dict(
        n=int(n),
        eligible=int(total),
        coverage=ratio(n, total),
        rmse_m=np.sqrt(ratio(ss, n)),
        mae_m=ratio(sa, n),
        median_ae_m=float(np.median(np.concatenate([v[1] for v in parts])))
        if n
        else np.nan,
        trimmed_n=int(nt),
        trimmed_rmse_m=np.sqrt(ratio(sstrim, nt)),
        r2=(1 - ss / sst if sst > 0 else np.nan),
        p90_abs_error_m=np.quantile(np.concatenate([v[1] for v in parts]), 0.9)
        if n
        else np.nan,
        bias_obs_minus_pred_m=ratio(es, n),
        steep_rmse_m=np.sqrt(ratio(ssteep, ns)),
        steep_rib_rmse_m=np.sqrt(ratio(sssr, nsr)),
        B_dipole_m=ratio(ep, np_) - ratio(en, nn),
    )


def parameter_row(name, method, theta, system=None):
    keys = ("w_max_okada", "alpha_d_okada") if method == bm.OKADA else NAMES
    row = dict(held_out=name, method=method, **dict(zip(keys, theta)))
    if system:
        residual, t, blocks, bounds = system
        info = fisher_information(residual, t, blocks, bounds)
        row.update(
            n_clusters=info["n_clusters"],
            rank=info["rank"],
            fisher_condition=info["condition"],
        )
        fixed = {} if method == bm.OKADA else bm.configuration(method)[2]
        free = [key for i, key in enumerate(keys) if i not in fixed]
        for prefix in ("se", "cluster_se"):
            row.update({prefix + "_" + k: v for k, v in zip(free, info[prefix])})
    return row


def fit_file(out):
    p = out / "lomo_parameter_estimates.csv"
    if not p.exists():
        raise FileNotFoundError("Run --stage lomo before validate or export")
    with p.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    version = dataset_id(out.parent)
    if any(r.get("dataset_id", "unversioned") != version for r in rows):
        raise RuntimeError(
            "LOMO estimates belong to another data generation; rerun --stage lomo"
        )
    return {
        (r["held_out"], r["method"]): np.array([float(r[k]) for k in NAMES])
        for r in rows
        if r["method"] != bm.OKADA
    }


def pooled_bins(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(
            (row["method"], row[key + "_min_deg"], row[key + "_max_deg"]), []
        ).append(row)
    for (method, lo, hi), group in groups.items():
        n = sum(r["n"] for r in group)

        def aggregate(metric, power=1):
            if not n:
                return np.nan
            return (sum(r["n"] * r[metric] ** power for r in group if r["n"]) / n) ** (
                1 / power
            )

        yield dict(
            mine="Pooled",
            method=method,
            **{key + "_min_deg": lo, key + "_max_deg": hi},
            n=n,
            bias_m=aggregate("bias_m"),
            rmse_m=aggregate("rmse_m", 2),
            mae_m=aggregate("mae_m"),
        )


def paradigm(method):
    return "paired_epoch_registration" if method == bm.NCC else "held_out_prediction"


def lomo(work, out, ablation=False):
    mines = [load(work, name) for name in MINES]
    samples = contact_archive(work)
    seam_reports = []
    held_depths = []
    methods = bm.ABLATIONS if ablation else METHODS
    results, estimates, azimuth, slopes = [], [], [], []
    pool = {method: [] for method in methods}
    version = dataset_id(work)
    implementation = sha256(
        b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))
    ).hexdigest()
    checkpoints = work / "checkpoints" / version / implementation
    for ix in range(len(mines)):
        spline, report = fold_seam(samples, ix)
        seam_reports.append(report)
        fold = [with_fold_depth(m, spline) for m in mines]
        mine = fold[ix]
        if not ablation:
            held_depths.append(mine)
        train = fold[:ix] + fold[ix + 1 :]
        scene = make_scene(mine)
        tr_scene = [make_scene(m) for m in train]
        geom = bm.geomorphology(scene)
        for method in methods:
            key = sha256(f"{mine.name}/{method}".encode()).hexdigest()
            checkpoint = checkpoints / (key + ".npz")
            if version != "unversioned" and checkpoint.exists():
                with np.load(checkpoint, allow_pickle=False) as d:
                    meta = json.loads(d["meta"].item())
                    pool[method].append((d["sums"], d["absolute_errors"]))
                results.append(meta["row"])
                if meta["estimate"] is not None:
                    estimates.append(meta["estimate"])
                azimuth.extend(meta["azimuth"])
                slopes.extend(meta["slopes"])
                LOG.info("Restored held-out %s / %s", mine.name, method)
                continue
            LOG.info(
                "Held out %s; fitting %s on %s",
                mine.name,
                method,
                [m.name for m in train],
            )
            estimate = None
            if method == bm.GBR:
                pred = bm.spatial_gbr(train, tr_scene, mine, scene)
            elif method == bm.NCC:
                pred = bm.ncc_reconstruction(mine, scene, bm.terrain_ncc(mine))
            elif method == bm.OKADA:
                t, system = bm.fit_okada(train, tr_scene, return_system=True)
                estimate = parameter_row(mine.name, method, t, system)
                rr, cc = np.nonzero(mine.evaluation)
                r0, c0 = max(0, rr.min() - 1), max(0, cc.min() - 1)
                roi = np.s_[
                    r0 : min(rr.max() + 2, scene.z.shape[0]),
                    c0 : min(cc.max() + 2, scene.z.shape[1]),
                ]
                r, c = np.mgrid[roi]
                ids = np.ravel_multi_index((r, c), scene.z.shape)
                ux, uy, uz = okada_closing_grid(scene, *t, indices=ids)
                pred = np.full(scene.z.shape, np.nan)
                pred[roi] = uz
                principal = strain(ux, uy, scene.dx)[-1][mine.evaluation[roi]]
                dist, _, dot, _ = geom
                rib = mine.evaluation[roi] & (abs(dist[roi]) <= 100)
                pos, neg = rib & (dot[roi] > 0), rib & (dot[roi] < 0)
                adv = -ux * scene.gx[roi] - uy * scene.gy[roi]
                estimate["horizontal_advection_dipole_m"] = (
                    float(adv[pos].mean() - adv[neg].mean())
                    if pos.any() and neg.any()
                    else np.nan
                )
                estimate.update(
                    horizontal_rms_m=float(
                        np.sqrt(np.mean((ux**2 + uy**2)[mine.evaluation[roi]]))
                    ),
                    principal_strain_p05_mm_m=float(
                        1000 * np.quantile(principal, 0.05)
                    ),
                    principal_strain_p95_mm_m=float(
                        1000 * np.quantile(principal, 0.95)
                    ),
                )
            else:
                canonical = bm.VD if method == bm.ABLATIONS[1] else method
                param_path = checkpoints / (
                    sha256(f"theta/{mine.name}/{canonical}".encode()).hexdigest()
                    + ".npy"
                )
                if version != "unversioned" and param_path.exists():
                    theta = np.load(param_path, allow_pickle=False)
                    res, _, free, blocks = bm.residual_system(
                        train, tr_scene, canonical
                    )
                    system = (res, theta[free], blocks, bm.BOUNDS[free])
                else:
                    theta, system = bm.fit_physics(train, tr_scene, canonical)
                    if version != "unversioned":
                        with atomic(param_path) as tmp:
                            np.save(tmp, theta)
                estimate = parameter_row(
                    mine.name,
                    method,
                    theta,
                    system if method in (bm.FULL, bm.FLAT, bm.VD) else None,
                )
                pred = bm.predict(scene, method, theta).dz
            if estimate is not None:
                estimates.append(estimate)
            part = metric_parts(mine, scene, pred, geom, paired=method == bm.NCC)
            pool[method].append(part)
            row = dict(
                mine=mine.name,
                method=method,
                paradigm=paradigm(method),
                **metrics([part]),
            )
            if method == bm.NCC:
                row["evaluation_type"] = "paired-epoch registration reconstruction"
            else:
                row["evaluation_type"] = "held-out mine prediction"
            results.append(row)
            a, s = [], []
            if not ablation or method == bm.FULL:
                a, s = val.stratified(mine, scene, pred, method, geom)
                azimuth.extend(a)
                slopes.extend(s)
            if version != "unversioned":
                meta = dict(row=row, estimate=estimate, azimuth=a, slopes=s)
                with atomic(checkpoint) as tmp:
                    np.savez_compressed(
                        tmp,
                        meta=json.dumps(meta, default=lambda n: n.item()),
                        sums=part[0],
                        absolute_errors=part[1],
                    )
    for method, parts in pool.items():
        results.append(
            dict(
                mine="Pooled",
                method=method,
                paradigm=paradigm(method),
                **metrics(parts),
                evaluation_type=(
                    "paired-epoch registration reconstruction"
                    if method == bm.NCC
                    else "held-out mine prediction"
                ),
            )
        )
    if ablation:
        write_csv(out / "ablation_study.csv", results)
        return
    cv = json.loads((work / "data/seam_cv.json").read_text())
    write_json(out / "seam_cross_validation.json", dict(**cv, lomo=seam_reports))
    theta, system = bm.fit_physics(
        held_depths, [make_scene(m) for m in held_depths], bm.FULL
    )
    estimates.append(parameter_row("All mines", bm.FULL, theta, system))
    diagnostics = []
    vertical_dipole = {
        r["mine"]: r["B_dipole_m"] for r in results if r["method"] == bm.OKADA
    }
    for estimate in estimates:
        if estimate["method"] == bm.OKADA:
            mine_name = estimate["held_out"]
            diagnostics.append(
                dict(
                    mine=mine_name,
                    vertical_residual_dipole_m=vertical_dipole[mine_name],
                    **{
                        k: estimate.pop(k)
                        for k in (
                            "horizontal_rms_m",
                            "principal_strain_p05_mm_m",
                            "principal_strain_p95_mm_m",
                            "horizontal_advection_dipole_m",
                        )
                    },
                )
            )
    write_csv(out / "okada_horizontal_diagnostics.csv", diagnostics)
    for row in estimates:
        row["dataset_id"] = dataset_id(work)
    azimuth += list(pooled_bins(azimuth, "psi"))
    slopes += list(pooled_bins(slopes, "slope"))
    for name, rows in (
        ("lomo_main_benchmark", results),
        ("lomo_parameter_estimates", estimates),
        ("azimuthal_dipole_bins", azimuth),
        ("slope_stratified_metrics", slopes),
    ):
        write_csv(out / (name + ".csv"), rows)


def validate(work, out, cache):
    fits = fit_file(out)
    samples = contact_archive(work)
    splines = {name: fold_seam(samples, ix)[0] for ix, name in enumerate(MINES)}
    rows = val.synthetic_stress(
        with_fold_depth(load(work, MINES[0], True), splines[MINES[0]])
    )
    write_csv(out / "synthetic_identifiability_stress.csv", rows)
    horizontal, sar, eco, items = [], [], [], []
    for name in MINES:
        mine = with_fold_depth(load(work, name), splines[name])
        LOG.info("Advancing-front SAR simulation for %s", name)
        sar.extend(val.aliasing(mine, fits[name, bm.FULL]))
    write_csv(out / "insar_aliasing_envelope.csv", sar)
    vectors = {}
    for name in MINES[:2]:
        block = with_fold_depth(load(work, name, True), splines[name])
        vectors[name] = val.exterior_vectors(block, make_scene(block))
    datum = val.horizontal_datum(np.concatenate(list(vectors.values())))
    write_json(
        out / "horizontal_ncc_validation_summary.json",
        dict(
            **datum, by_block={k: val.horizontal_datum(v) for k, v in vectors.items()}
        ),
    )
    for name in MINES[:2]:
        theta = fits[name, bm.FULL]
        block = with_fold_depth(load(work, name, True), splines[name])
        scene = make_scene(block)
        horizontal.extend(
            val.horizontal_validation(block, scene, scene.forward(theta), datum)
        )
        LOG.info("Searching paired summer Sentinel observations for %s", name)
        mine = with_fold_depth(load(work, name), splines[name])
        s, prov = val.satellite(mine, theta, cache)
        eco.extend(s)
        items.extend(prov)
    write_csv(out / "horizontal_ncc_validation.csv", horizontal)
    write_csv(
        out / "sentinel2_ecohydro_strain.csv",
        eco or [dict(status="no_eligible_cohort")],
    )
    write_json(out / "satellite_observations.json", items)
    counts = {
        name: sum(r["status"] == "observed" and r["mine"] == name for r in horizontal)
        for name in MINES[:2]
    }
    sensors = {
        name: {
            sensor: sum(
                r.get("sensor") == sensor
                and r["mine"] == name
                and r["status"] == "observed"
                for r in eco
            )
            for sensor in ("sentinel-2-l2a", "sentinel-1-rtc")
        }
        for name in MINES[:2]
    }
    gaps = (
        any(p["failed"] for p in items)
        or not all(counts.values())
        or any(not all(s.values()) for s in sensors.values())
    )
    return dict(
        status="complete_with_observation_gaps" if gaps else "complete",
        horizontal_tie_counts=counts,
        observed_satellite_strata=sensors,
        failed_item_reads=sum(
            not failure.startswith("catalog:") for p in items for failure in p["failed"]
        ),
        catalog_failures=sum(
            failure.startswith("catalog:") for p in items for failure in p["failed"]
        ),
        rtc_status_by_mine={
            name: sorted(
                {
                    r["status"]
                    for r in eco
                    if r["mine"] == name and r["sensor"] == "sentinel-1-rtc"
                }
            )
            for name in MINES[:2]
        },
        primary_sar_product="insar_aliasing_envelope.csv",
        synthetic_cases=len(rows),
        simulated_los_cases=len(sar),
    )


def export(work, out):
    fits = fit_file(out)
    arrays = {}
    for name in MINES[:2]:
        spline, _ = fold_seam(contact_archive(work), MINES.index(name))
        m = with_fold_depth(load(work, name, True), spline)
        scene = make_scene(m)
        fields = {
            method: bm.predict(scene, method, fits[name, method])
            for method in (bm.FULL, bm.FLAT, bm.VD)
        }
        f = fields[bm.FULL]
        ux, uy = f.ux, f.uy
        core = m.core
        plane = core_grid(m)
        panel_rows = []
        for i, p in enumerate(m.panels):
            if p["owner"] != name or not 2008 <= p["year"] <= 2018:
                continue
            geom = shape(p["geometry"]).boundary.intersection(box(*plane.bounds))
            for j, line in enumerate(line_parts(geom)):
                # Coordinates local to block origin for float32 millimetre-scale precision.
                for x, y in line.coords:
                    panel_rows.append((i, j, x - plane.left, y - plane.top))
        prefix = name.lower().replace(" ", "_") + "_"
        for k, v in dict(
            z1=m.z1,
            dZ_obs=m.obs,
            H=m.H,
            dZ_flat_pim=fields[bm.FLAT].dz,
            dZ_vdpim=fields[bm.VD].dz,
            dZ_eltgim=f.dz,
            w_true_eltgim=f.w,
            u_x=ux,
            u_y=uy,
            eps_1=strain(ux, uy, m.grid.dx)[3] * 1000,
            advection_term=f.dz + f.w,
            panel_labels=m.labels,
            eval_mask=m.evaluation,
        ).items():
            arrays[prefix + k] = v[core].astype("float32")
        arrays[prefix + "panel_polys"] = np.asarray(
            panel_rows, dtype="float32"
        ).reshape(-1, 4)
        # E-W and N-S profiles through the maximum absolute advection correction.
        target = np.where(m.evaluation[core], abs((f.dz + f.w)[core]), -np.inf)
        r, c = np.unravel_index(target.argmax(), target.shape)
        x, y = (c + 0.5) * plane.dx, -(r + 0.5) * plane.dx
        width, height = plane.shape[1] * plane.dx, plane.shape[0] * plane.dx
        arrays[prefix + "profile_transects"] = np.array(
            [[[0, y], [width, y]], [[x, 0], [x, -height]]], "float32"
        )
        arrays[prefix + "geotransform"] = np.array(
            plane.transform.to_gdal(), dtype="float64"
        )
    with atomic(out / "viz_rasters_enlow_bailey.npz") as tmp:
        np.savez_compressed(tmp, **arrays)
    write_json(
        out / "viz_metadata.json",
        dict(
            crs="EPSG:26917",
            strain_unit="mm/m",
            w_true_eltgim="modelled downward subsidence in metres",
            polygon_columns=[
                "panel_index",
                "line_index",
                "east_from_left_m",
                "north_from_top_m",
            ],
            transect_coordinates="metres east and north from upper left corner",
            fits="leave-one-mine-out",
            grid_spacing_m=2,
        ),
    )


def core_grid(m):
    h = m.halo
    return Grid(
        m.grid.left + h * m.grid.dx,
        m.grid.top - h * m.grid.dx,
        m.grid.dx,
        tuple(n - 2 * h for n in m.grid.shape),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path.cwd())
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--stage",
        choices=("all", "acquire", "lomo", "ablation", "validate", "export"),
        default="all",
    )
    args = parser.parse_args(argv)
    work = args.work_dir.resolve()
    cache = args.cache_dir.resolve() if args.cache_dir else work / "cache"
    out = work / "results"
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    completed = []
    stages = (
        ("acquire", "lomo", "ablation", "validate", "export")
        if args.stage == "all"
        else (args.stage,)
    )
    for stage in stages:
        LOG.info("Starting %s", stage)
        stop = threading.Event()
        started = time.monotonic()

        def heartbeat():
            while not stop.wait(45):
                LOG.info(
                    "%s running, %.1f minutes elapsed",
                    stage,
                    (time.monotonic() - started) / 60,
                )

        pulse = threading.Thread(target=heartbeat, daemon=True)
        pulse.start()
        status = dict(stage=stage, seed=2026, status="running")
        write_json(out / (stage + "_summary.json"), status)
        try:
            if stage == "acquire":
                acquire(work, cache)
                dataset_summary(work, out)
            elif stage in ("lomo", "ablation"):
                lomo(work, out, stage == "ablation")
            elif stage == "validate":
                status.update(validate(work, out, cache))
            else:
                export(work, out)
        except BaseException as exc:
            status.update(status="failed", error_type=type(exc).__name__)
            raise
        else:
            if status["status"] == "running":
                status.update(status="complete")
            completed.append(stage)
        finally:
            stop.set()
            pulse.join()
            status["elapsed_seconds"] = round(time.monotonic() - started, 2)
            write_json(out / (stage + "_summary.json"), status)
        LOG.info("Completed %s", stage)
    write_json(
        out / "run_summary.json",
        dict(
            stages=completed,
            seed=2026,
            mines=MINES,
            dipole_definition="mean observed-minus-predicted on positive normal dot upslope minus negative, within 100 m of ribs",
            ncc_evaluation="paired-epoch reconstruction; coverage reported separately",
            fisher_blocks_m=1500,
            okada_calibration_pixels_per_mine=1024,
            high_resolution_core_m=3200,
        ),
    )


if __name__ == "__main__":
    main()
