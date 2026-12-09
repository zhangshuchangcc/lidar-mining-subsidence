"""Offline regression tests for acquisition, fold isolation and diagnostic estimands."""

import csv
import json
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import box, mapping

from src import extended_diagnostics as rd

bm, da, run, val = rd.bm, rd.da, rd.run, rd.val


def mine_fixture(ix, high=False):
    name = rd.MINES[ix]
    dx = 2 if high else 5
    g = da.Grid(1490 + 6000 * ix, 1510, dx, (26, 36))
    r, c = np.indices(g.shape)
    z = 200 + 0.4 * dx * c + 2 * np.sin(r / 2) + np.cos(c / 3)
    labels = np.zeros(g.shape, np.int32)
    labels[4:21, 8:17] = 1
    labels[6:22, 21:29] = 2
    obs = 0.02 * r - 0.04 * c + 0.1 * ix
    ev = (r >= 2) & (c >= 4)
    panels = []
    for i in (1, 2):
        rr, cc = np.nonzero(labels == i)
        geom = box(
            g.left + cc.min() * dx,
            g.top - (rr.max() + 1) * dx,
            g.left + (cc.max() + 1) * dx,
            g.top - rr.min() * dx,
        )
        panels.append(
            {
                "owner": name,
                "year": 2010,
                "panel_id": f"PA-{ix}-{i}",
                "geometry": mapping(geom),
            }
        )
    panels.append({"owner": name, "year": 2005, "panel_id": "inactive"})
    return da.Mine(
        name,
        g,
        z,
        z + obs,
        np.full(g.shape, 400.0),
        labels,
        obs,
        ~ev,
        ev,
        ~ev,
        ~ev,
        (0, 0, 0, 0, 0),
        panels,
        3 if high else 0,
    )


def write_fixture(work):
    data, archive = work / "data", work / "archive"
    samples, estimates = [], []
    for ix, name in enumerate(rd.MINES):
        for high in (False, True):
            m = mine_fixture(ix, high)
            m.save(data / (name + ("_2m" if high else "") + ".npz"))
        for r, c in np.ndindex(3, 3):
            x, y = m.grid.left + 320 * c, m.grid.top + 300 * r
            samples.append((x, y, 50 + 0.0002 * x + 0.0004 * y, r == 2, ix))
        for method in rd.ARCHIVED:
            t = (
                [0.9 + ix * 0.08, 0.10]
                if method == bm.OKADA
                else bm.INITIAL + ix * 0.001
            )
            estimates.append(
                dict(**run.parameter_row(name, method, t), dataset_id="synthetic")
            )
    estimates.append(
        dict(
            **run.parameter_row("All mines", bm.FULL, np.full(5, 999)),
            dataset_id="synthetic",
        )
    )
    run.write_csv(archive / "lomo_parameter_estimates.csv", estimates)
    np.save(data / "seam_samples.npy", samples)
    run.write_json(
        data / "active_dataset.json", {"status": "ready", "dataset_id": "synthetic"}
    )
    run.write_json(
        data / "detail_blocks.json",
        {"dataset_id": "synthetic", "blocks": {name: "ready" for name in rd.MINES[2:]}},
    )
    return archive


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Grids(unittest.TestCase):
    def test_strict_and_relaxed_selection_uses_same_scores_snap_and_halo(self):
        g = da.Grid(5, 4005, 5, (640, 660))
        labels = np.ones(g.shape, np.int32)
        slope = np.full(g.shape, 19.0)
        labels[:, :20] = 0  # second candidate wins
        for bad, threshold in ((0, 0.95), (60, 0.90), (90, 0.85), (128, 0.80)):
            valid = np.ones(g.shape, bool)
            valid[:bad] = False
            block, cutoff, coverage = rd.detail_grid(g, labels, slope, valid)
            self.assertEqual(cutoff, threshold)
            self.assertAlmostEqual(coverage, (640 - bad) / 640)
            self.assertEqual(block, da.Grid(-900, 5000, 2, (2600, 2600)))
            if bad == 0:
                self.assertEqual(block, da.select_block(g, labels, slope, valid))
        valid[:129] = False
        with self.assertRaisesRegex(ValueError, "80%"):
            rd.detail_grid(g, labels, slope, valid)
        with self.assertRaisesRegex(ValueError, "too small"):
            rd.detail_grid(
                da.Grid(0, 0, 5, (10, 10)),
                labels[:10, :10],
                slope[:10, :10],
                valid[:10, :10],
            )

    def test_acquire_reuses_cache_plane_and_full_label_order_and_resumes(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            work = Path(temp)
            shared = work / "shared-cache"
            cache = stack.enter_context(patch.object(da, "Cache"))

            # Force acquisition of the extras after the base acquisition mock.
            def base(work, _):
                write_fixture(work)
                (work / "data/detail_blocks.json").unlink()

            acquire = stack.enter_context(patch.object(da, "acquire", side_effect=base))
            panels = [
                {
                    "geom": box(0, 0, 26000, 2000),
                    "properties": {
                        "MINE_NAME": name,
                        "YEAR_COMPL": 2010,
                        "PANEL_ID": name,
                    },
                }
                for name in rd.MINES
            ]
            cache.return_value.query.side_effect = lambda _, layer, **kw: (
                panels if layer == 0 else []
            )
            grid = da.Grid(0, 2800, 2, (1002, 1002))
            z = np.full(grid.shape, 185.0, np.float32)
            mask = np.ones(grid.shape, bool)
            stack.enter_context(
                patch.object(
                    rd,
                    "detail_grid",
                    side_effect=lambda g, *_: (
                        da.Grid(g.left - 1000, g.top + 1000, 2, grid.shape),
                        0.85,
                        0.89,
                    ),
                )
            )
            pair = stack.enter_context(
                patch.object(da, "dem_pair", return_value=(z, z))
            )
            geom = stack.enter_context(
                patch.object(da, "mask_geometry", return_value=(~mask, mask, ~mask))
            )
            datum = stack.enter_context(
                patch.object(da, "datum_masks", wraps=da.datum_masks)
            )
            rd.acquire_extra(work, shared)
            rd.acquire_extra(work, shared)
            acquire.assert_called_once_with(work, shared)
            cache.assert_called_once_with(shared)
            self.assertEqual(pair.call_count, 3)
            self.assertEqual(geom.call_count, 3)
            np.testing.assert_array_equal(
                datum.call_args.args[-1], mine_fixture(4).plane
            )
            self.assertEqual(rd.available_details(work), list(rd.MINES))
            block = run.load(work, "Emerald", True)
            self.assertEqual(block.halo, 500)
            self.assertTrue(block.evaluation[block.core].all())
            self.assertEqual(block.labels.max(), 2)
            self.assertEqual(block.labels[525, 525], 1)
            self.assertEqual(block.labels[525, 555], 2)
            self.assertFalse(block.exterior.any())
            ledger = work / "data/detail_blocks.json"
            state = json.loads(ledger.read_text())
            self.assertEqual(state["selection"]["Emerald"]["valid_coverage"], 0.89)
            state["dataset_id"] = "stale"
            run.write_json(ledger, state)
            self.assertEqual(rd.available_details(work), list(rd.MINES[:2]))

    def test_nearest_active_label_radius_support_and_detail_core(self):
        labels = np.zeros((2, 44), int)
        labels[0, 0], labels[0, 43] = 7, 12
        nearest, distance = rd.nearest_panel_id(labels, 5)
        self.assertEqual((nearest[0, 20], distance[0, 20]), (7, 100))
        self.assertEqual((nearest[0, 22], distance[0, 22]), (12, 105))
        self.assertAlmostEqual(distance[1, 42], np.sqrt(50))
        with self.assertRaises(ValueError):
            rd.nearest_panel_id(labels * 0, 5)
        mine = mine_fixture(0, True)
        scene = run.make_scene(mine)
        d = rd.Domain.from_mine(mine, scene)
        mask = np.zeros_like(mine.evaluation)
        mask[mine.core] = mine.evaluation[mine.core]
        np.testing.assert_array_equal(d.ids, np.flatnonzero(mask))
        np.testing.assert_array_equal(d.obs, mine.obs[mask])
        for bad in (np.zeros(1), d.obs * np.nan):
            with self.assertRaises(ValueError):
                d.prediction(bad)
        with self.assertRaises(ValueError):
            rd.Domain.from_mine(replace(mine, evaluation=mask & False), scene)


class Statistics(unittest.TestCase):
    def test_joint_bins_boundaries_and_aggregate_errors(self):
        slope = np.array([0, 10, 15, 20, 25, 30])
        dist = np.array([0, -50, 100, 200, -300, 120])
        dot = np.array([1, 0, -1, 1, -1, 1])
        err = np.array([1, 2, -3, 4, -5, 6])
        ds = rd.Domain(np.arange(6), err, dist, slope, dot, np.ones(6), abs(dist))
        bins = rd.attribution_bins(ds)
        np.testing.assert_array_equal(bins, [0, 5, 10, 15, 19, 18])
        sums = rd.grouped_sums(bins, 20, err, dist, slope, dot, bin_aspect=True)
        rows = list(rd.attribution_rows("mine", bm.FULL, sums, 5))
        self.assertEqual(sum(r["n"] for r in rows), 6)
        self.assertEqual(rows[19]["bias_inward_m"], -5)
        self.assertTrue(np.isnan(rows[19]["B_dipole_m"]))
        self.assertEqual(rows[19]["area_km2"], 25 / 1e6)
        common = rd.grouped_sums(bins, 20, err, dist, slope, dot).sum(axis=0)
        metrics = rd.error_metrics(common)
        self.assertEqual(metrics["B_dipole_m"], 4)
        self.assertEqual(metrics["steep_rib_rmse_m"], 3)
        self.assertAlmostEqual(metrics["all_rmse_m"], np.sqrt(np.mean(err**2)))
        self.assertTrue(np.isnan(rd.interval(np.array([np.nan]))).all())

    def test_bootstrap_reassembles_split_panels_and_preserves_pairing(self):
        # Panel 0 spans both blocks. Panel 1 lacks an inward pixel.
        block = np.array([0, 1, 0])
        panel = np.array([0, 0, 1])

        def sums(err):
            return rd.grouped_sums(
                np.arange(3),
                3,
                np.array(err),
                np.zeros(3),
                np.full(3, 20),
                np.array([1, -1, 1]),
            )

        intersections = np.stack(
            [
                sums(err)
                for err in ([2, 2, 4], [3, 2, 3], [4, 1, 8], [2, 2, 4], [4, 6, 7])
            ]
        )
        parts = np.stack([np.stack([p[0] + p[2], p[1]]) for p in intersections])
        # Give both blocks both signs while leaving the per-panel assignments intact:
        # these extra unassigned cells are present in the full block support only.
        extra = rd.grouped_sums(
            np.arange(2),
            2,
            np.array([1.0, 1.0]),
            np.zeros(2),
            np.full(2, 20),
            np.array([-1, 1]),
        )
        parts += extra
        B = 150
        draws = rd.block_bootstrap(
            block, panel, 2, parts, intersections, B, np.random.default_rng(2026)
        )
        w = rd.draw_weights(2, B, np.random.default_rng(2026))
        both = np.all(w > 0, axis=1)
        np.testing.assert_array_equal(draws.wins[2, :, 3], both)
        np.testing.assert_array_equal(draws.wins[2, :, 2], both)
        np.testing.assert_array_equal(draws.wins[3, :, 2], 0)  # strict ties
        rows = rd.ci_rows("m", draws)
        self.assertEqual(rows[2]["panel_win_rate_eltgim_vs_method"], 1)
        self.assertEqual(rows[2]["n_paired_panels"], 1)
        expected = []
        for weights in w:
            a, b = (np.sum(p * weights[:, None], axis=0) for p in (parts[0], parts[2]))

            def independent(s):
                return abs(s[rd.OUT_SUM] / s[rd.OUT] - s[rd.IN_SUM] / s[rd.IN])

            expected.append(independent(a) - independent(b))
        self.assertAlmostEqual(rows[0]["delta_abs_dipole_vs_vdpim"], expected[0])
        np.testing.assert_allclose(
            [
                rows[0]["delta_abs_dipole_vs_vdpim_ci95_" + side]
                for side in ("lo", "hi")
            ],
            np.percentile(expected[1:], [2.5, 97.5]),
        )
        block_abs = abs(rd.dipole(parts))
        self.assertEqual(
            rows[2]["block_win_rate_eltgim_vs_method"],
            np.mean(block_abs[0] < block_abs[2]),
        )

    def test_picard_difference_thresholds_subsets_and_pooled_area(self):
        exact = np.zeros(6)
        lin = np.array([0.004, 0.005, 0.01, 0.02, 0.05, 0.07])
        d = rd.Domain(
            np.arange(6),
            np.arange(6.0),
            np.array([0, 50, 100, -100, 110, 50]),
            np.array([5, 20, 25, 24, 25, 25]),
            np.array([1, 1, -1, 1, 1, -1]),
            np.array([1, 1, 2, 2, 3, 2]),
            np.array([0, 0, 0, 0, 110, 40]),
        )
        parts = dict(rd.compare_picard(d, exact, lin))
        for mm, count in zip((5, 10, 20, 50), (5, 4, 3, 2)):
            self.assertEqual(parts[(f"abs_diff_ge_{mm}mm", mm)].sums[0, rd.N], count)
        key = ("slope_ge_25_rib_le_100m", None)
        part = parts[key]
        row = rd.comparison_row("Pooled", 2, key, part.merge(part), 99)
        self.assertEqual(row["n_cells"], 4)
        self.assertEqual(row["n_panels_affected"], 2)
        self.assertAlmostEqual(row["pct_eval"], 100 / 3)
        self.assertEqual(row["area_km2"], 16 / 1e6)
        self.assertAlmostEqual(row["linearized_mae_m"], ((2 - 0.01) + (5 - 0.07)) / 2)
        self.assertEqual(row["max_abs_diff_m"], 0.07)
        self.assertTrue(np.isnan(row["picard_B_dipole_m"]))


class Horizontal(unittest.TestCase):
    def test_scarp_tracking_recovers_motion_relative_to_exterior_datum(self):
        r, c = np.indices((200, 600))
        noise = ndi.gaussian_filter(np.random.default_rng(62).normal(size=r.shape), 1.1)
        z = 310 + 0.65 * c + 0.25 * r + 7 * noise + 3 * np.sin(r / 14)
        labels = np.zeros_like(r)
        labels[70:130, 420:470] = 1
        dist = 2 * ndi.distance_transform_edt(labels == 0)
        exterior, ev = dist > 600, dist <= 350
        base = ndi.shift(z, (-1.3, 1.8), order=3, mode="nearest")
        shifted = np.where(ev, ndi.shift(z, (-2.0, 3.0), order=3, mode="nearest"), base)
        mine = da.Mine(
            "Bailey",
            da.Grid(500000, 4420000, 2.0, r.shape),
            z,
            shifted,
            np.full(r.shape, 160.0),
            labels,
            shifted - z,
            exterior,
            ev,
            np.zeros_like(ev),
            exterior,
            (0.0,) * 5,
            [],
            8,
        )
        scene = run.make_scene(mine)
        clean = val.exterior_vectors(replace(mine, z2=base, obs=base - z), scene)
        measured = val.exterior_vectors(mine, scene)
        np.testing.assert_allclose(clean, measured, atol=1e-10)
        datum = val.horizontal_datum(measured)
        rows = rd.horizontal_ties(mine, scene, bm.INITIAL, datum, datum)
        self.assertGreaterEqual(len(rows), 3)
        np.testing.assert_allclose(
            np.median([[r["ux_ncc_m"], r["uy_ncc_m"]] for r in rows], axis=0),
            [2.4, 1.4],
            atol=0.3,
        )
        self.assertTrue(
            all(abs(r["rib_dist_m"]) <= 100 and r["snr"] >= 5 for r in rows)
        )

    def test_pooled_and_local_datum_vectors_angle_sign_and_undefined_direction(self):
        mine = mine_fixture(1, True)
        scene = run.make_scene(mine)
        cells = [(11, 8), (11, 16), (11, 22)]
        observed = []
        for (r, c), (mx, my), (ux, uy) in zip(
            cells, [(0, 0.31), (0.3, 0), (0, 0)], [(0, 0.62), (-0.5, 0), (0, 0)]
        ):
            x, y = mine.grid.xy(r, c)
            observed.append(
                {
                    "mine": mine.name,
                    "status": "observed",
                    "east_m": x,
                    "north_m": y,
                    "ux_model_m": mx,
                    "uy_model_m": my,
                    "ux_ncc_m": ux,
                    "uy_ncc_m": uy,
                    "ux_ncc_raw_m": ux + 0.2,
                    "uy_ncc_raw_m": uy - 0.1,
                    "slope_deg": 25.0,
                    "curvature_abs_m_inv": 0.01,
                    "snr": 5.1,
                }
            )
        pooled = val.horizontal_datum(np.array([[0.2, -0.1]]))
        local = val.horizontal_datum(np.array([[0.1, -0.3]]))
        with patch.object(
            val, "horizontal_validation", return_value=observed
        ) as validate:
            rows = rd.horizontal_ties(mine, scene, bm.INITIAL, pooled, local)
            self.assertIs(validate.call_args.args[-1], pooled)
            undefined = rd.horizontal_ties(
                mine, scene, bm.INITIAL, pooled, val.horizontal_datum([])
            )
        self.assertEqual(set(rows[0]), set(rd.TIE_COLUMNS))
        self.assertEqual([r["aspect_class"] for r in rows[:2]], ["outward", "inward"])
        self.assertAlmostEqual(rows[0]["uy_ncc_localdatum_m"], 0.82)
        self.assertAlmostEqual(rows[0]["ux_ncc_localdatum_m"], 0.1)
        self.assertTrue(np.isnan(undefined[0]["ux_ncc_localdatum_m"]))
        self.assertEqual([r["angular_err_deg"] for r in rows[:2]], [0, 180])
        self.assertTrue(np.isnan(rows[2]["angular_err_deg"]))
        self.assertEqual(rows[1]["along_proj_m"], -0.5)
        self.assertEqual(rows[1]["vector_err_eltgim_m"], 0.8)
        summary = rd.tie_summary(rows, 200, np.random.default_rng(2))
        self.assertEqual(summary["acute_frac_pct"], 50)
        self.assertEqual(summary["acute_p_binom"], 0.75)
        self.assertAlmostEqual(summary["mean_along_proj_m"], 0.06)
        self.assertEqual(summary["n_mines"], 1)
        with patch.object(
            val, "horizontal_validation", return_value=[{"status": "no_exterior_datum"}]
        ):
            self.assertEqual(rd.horizontal_ties(mine, scene, bm.INITIAL, {}, {}), [])

    def test_paired_bootstrap_and_model_amplitude_boundary_membership(self):
        rows = []
        for i, amp in enumerate([0.14, 0.15, 0.25, 0.31, 0.40]):
            name = rd.MINES[i]
            rows.append(
                {
                    "mine": name,
                    "u_mod_mag_m": amp,
                    "u_ncc_mag_m": 1,
                    "ux_ncc_m": 1.0,
                    "uy_ncc_m": 0.0,
                    "ux_model_m": amp,
                    "uy_model_m": 0.0,
                    "vector_err_eltgim_m": 1 - amp,
                    "vector_err_zero_m": 1.0,
                    "angular_err_deg": 0.0,
                    "along_proj_m": 1.0,
                    "aspect_class": "outward" if i % 2 == 0 else "inward",
                }
            )
        summaries = {
            (r["mine"], r["aspect"], r["amplitude"]): r
            for r in rd.horizontal_strata(rows, 200)
        }
        for label, n in (
            ("<0.15", 1),
            ("[0.15,0.25)", 1),
            ("[0.25,0.31)", 1),
            (">=0.31", 2),
            (">=0.25", 3),
        ):
            self.assertEqual(summaries["All 5 mines", "all", label]["n_ties"], n)
        self.assertEqual(summaries["All 5 mines", "outward", ">=0.31"]["n_ties"], 1)
        r = summaries["Steep mines Bailey+Cumberland+Monongalia", "all", "all"]
        self.assertEqual(r["n_mines"], 3)
        self.assertEqual(
            json.loads(r["mine_breakdown_json"]),
            {"Bailey": 1, "Cumberland": 1, "Monongalia": 1},
        )
        # One tie per mine: stratified resamples cannot change the effects.
        self.assertAlmostEqual(r["delta_rmse_ci95_lo"], r["delta_rmse_m"])
        self.assertAlmostEqual(r["delta_rmse_ci95_hi"], r["delta_rmse_m"])
        self.assertEqual(r["along_proj_p_boot"], 1 / 201)
        self.assertEqual(r["acute_p_binom"], 0.125)
        self.assertTrue(np.isnan(summaries["Emerald", "all", "<0.15"]["delta_rmse_m"]))
        # For a single mine compare identical draws against a direct tie-level calculation.
        model, zero = np.array([1.0, 3.0, 2.0]), np.array([4.0, 1.0, 2.0])
        lo, hi, p = rd.tie_bootstrap(
            np.array(["a"] * 3),
            model,
            zero,
            np.full(3, np.nan),
            300,
            np.random.default_rng(9),
        )
        w = np.random.default_rng(9).multinomial(3, [1 / 3] * 3, 300)
        np.testing.assert_allclose(
            [lo, hi],
            np.quantile(
                np.sqrt(w @ model**2 / 3) - np.sqrt(w @ zero**2 / 3), [0.025, 0.975]
            ),
        )
        self.assertTrue(np.isnan(p))


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.archive = write_fixture(self.work)
        self.out = self.work / "results"

    def test_panel_radius_and_unassigned_cells_preserve_original_block_metrics(self):
        fold = next(rd.folds(self.work))
        labels = np.zeros_like(fold.mine.labels)
        labels[:, 0] = 1  # second source record has no eligible cells
        mine = replace(fold.mine, labels=labels)
        fold = replace(fold, mine=mine, scene=run.make_scene(mine))
        terrain = bm.geomorphology(fold.scene)
        pred = fold.scene.forward(bm.INITIAL).dz
        original = run.metrics([run.metric_parts(mine, fold.scene, pred, terrain)])
        with patch.object(
            rd, "predict", side_effect=lambda f, d, *args: pred.flat[d.ids]
        ):
            part = rd.panel_fold(fold, {}, None)
        first, empty = json.loads(part["panel_rows"])[:2]
        c = np.indices(labels.shape)[1]
        self.assertEqual(
            first["n_eval"], np.count_nonzero(mine.evaluation & (5 * c <= 100))
        )
        self.assertEqual(empty["n_eval"], 0)
        self.assertTrue(np.isnan(empty["B_dipole_m"]))
        sums = part["parts"][0].sum(axis=0)
        self.assertLess(first["n_eval"], sums[rd.N])
        measured = rd.error_metrics(sums)
        for new, old in (
            ("all_rmse_m", "rmse_m"),
            ("steep_rib_rmse_m", "steep_rib_rmse_m"),
            ("B_dipole_m", "B_dipole_m"),
        ):
            np.testing.assert_allclose(measured[new], original[old], equal_nan=True)

    def test_replaced_detail_invalidates_its_exterior_and_changed_pooled_datum_for_all(
        self,
    ):
        def exterior(mine, _scene):
            return np.array([[np.mean(mine.z2), 0.0]])

        with (
            patch.object(val, "exterior_vectors", side_effect=exterior) as measure,
            patch.object(
                val,
                "horizontal_validation",
                return_value=[{"status": "no_qualifying_vectors"}],
            ) as validate,
        ):
            rd.horizontal5(self.work, self.out, self.archive, B=5)
            rd.horizontal5(self.work, self.out, self.archive, B=5)
            self.assertEqual((measure.call_count, validate.call_count), (5, 5))
            # Replace the middle exterior sample: this moves the pooled median.
            mine = run.load(self.work, "Cumberland", True)
            replace(mine, z2=mine.z2 + 10).save(self.work / "data/Cumberland_2m.npz")
            rd.horizontal5(self.work, self.out, self.archive, B=5)
            self.assertEqual((measure.call_count, validate.call_count), (6, 10))

    def test_archived_estimates_require_every_requested_matching_fold(self):
        fits = rd.archived_fits(self.work, self.archive, rd.ARCHIVED)
        self.assertEqual(len(fits), 20)
        np.testing.assert_allclose(fits["Monongalia", bm.OKADA], [1.22, 0.1])
        path = self.archive / "lomo_parameter_estimates.csv"
        rows = read_rows(path)
        for bad in (
            [*rows, rows[0]],
            rows[1:],
            [dict(rows[0], dataset_id="different"), *rows[1:]],
            [dict(rows[0], w_max="nan"), *rows[1:]],
        ):
            run.write_csv(path, bad)
            with self.assertRaises(ValueError):
                rd.archived_fits(self.work, self.archive, rd.ARCHIVED)
        (self.work / "data/active_dataset.json").unlink()
        with self.assertRaisesRegex(ValueError, "versioned"):
            rd.archived_fits(self.work, self.archive, rd.ARCHIVED)

    def test_poisoned_held_out_seam_and_outcomes_leave_fold_predictors_invariant(self):
        held = "Cumberland"
        first = next(rd.folds(self.work, [held]))
        samples = run.contact_archive(self.work)
        samples[samples[:, 4] == 2, 2] += 5000
        np.save(self.work / "data/seam_samples.npy", samples)
        m = run.load(self.work, held)
        replace(m, H=m.H * 20, obs=m.obs + 300, z2=m.z2 + 300).save(
            self.work / "data" / (held + ".npz")
        )
        second = next(rd.folds(self.work, [held]))
        for left, right in zip(
            [first.mine, *first.train], [second.mine, *second.train]
        ):
            np.testing.assert_allclose(left.H, right.H)
            self.assertLess(left.H.max(), 400)
        self.assertEqual(
            [m.name for m in first.train], [n for n in rd.MINES if n != held]
        )
        a, b = (rd.Domain.from_mine(f.mine, f.scene) for f in (first, second))
        np.testing.assert_allclose(a.obs + 300, b.obs)
        for method in (bm.FULL, bm.GBR):
            np.testing.assert_allclose(
                rd.predict(first, a, method, bm.INITIAL),
                rd.predict(second, b, method, bm.INITIAL),
            )
        detail = rd.detail_mine(self.work, held, second.spline)
        np.testing.assert_allclose(
            detail.H,
            run.with_fold_depth(run.load(self.work, held, True), first.spline).H,
        )
        replace(detail, name="wrong").save(self.work / "data" / (held + "_2m.npz"))
        with self.assertRaisesRegex(ValueError, "Invalid detail"):
            rd.detail_mine(self.work, held, second.spline)

    def test_all_stages_fold_inputs_outputs_resumption_and_determinism(self):
        tracked_fits, tracked_gbr, exteriors, validations = [], [], [], []

        def train_names(train, scenes):
            self.assertEqual(len(train), 4)
            names = {m.name for m in train}
            for m, s in zip(train, scenes, strict=True):
                np.testing.assert_array_equal(m.H, s.h)
                self.assertLess(m.H.max(), 400)
            (held,) = set(rd.MINES) - names
            return held

        def fit(train, scenes, method):
            held = train_names(train, scenes)
            tracked_fits.append((held, method))
            return bm.INITIAL.copy(), None

        def gbr(train, scenes, mine, scene):
            self.assertEqual(train_names(train, scenes), mine.name)
            tracked_gbr.append(mine.name)
            return np.where(mine.evaluation, scene.gx, np.nan)

        def exterior(mine, scene):
            np.testing.assert_array_equal(scene.h, mine.H)
            self.assertLess(scene.h.max(), 400)
            exteriors.append(mine.name)
            return np.array([[rd.MINES.index(mine.name) * 0.1, -0.2]])

        def validate(mine, scene, field, datum):
            ix = rd.MINES.index(mine.name)
            expected = scene.forward(bm.INITIAL + ix * 0.001)
            np.testing.assert_allclose(field.ux, expected.ux)
            validations.append(mine.name)
            self.assertEqual(datum["n_exterior"], 5)
            self.assertAlmostEqual(datum["du_x_datum"], 0.2)
            x, y = mine.grid.xy(12, 9)
            return [
                {
                    "mine": mine.name,
                    "status": "observed",
                    "east_m": x,
                    "north_m": y,
                    "slope_deg": 25.0,
                    "curvature_abs_m_inv": 0.02,
                    "snr": 6.0,
                    "ux_ncc_raw_m": 0.7,
                    "uy_ncc_raw_m": 0.1,
                    "ux_ncc_m": 0.5,
                    "uy_ncc_m": 0.3,
                    "ux_model_m": field.ux[12, 9],
                    "uy_model_m": field.uy[12, 9],
                }
            ]

        argv = [
            "--work-dir",
            str(self.work),
            "--out-dir",
            str(self.out),
            "--archived-results",
            str(self.archive),
            "--stage",
            "all",
        ]
        with (
            patch.object(bm, "fit_physics", side_effect=fit),
            patch.object(bm, "spatial_gbr", side_effect=gbr),
            patch.object(val, "exterior_vectors", side_effect=exterior),
            patch.object(val, "horizontal_validation", side_effect=validate),
            patch.object(da, "Cache", side_effect=AssertionError("unexpected network")),
        ):
            with self.assertLogs(rd.LOG, level="INFO"):
                rd.main(argv)
                files = {p.name: p.read_bytes() for p in self.out.iterdir()}
                rd.main(argv)
            self.assertEqual(
                files, {p.name: p.read_bytes() for p in self.out.iterdir()}
            )
        self.assertEqual(len(files), 8)
        self.assertEqual(
            set(tracked_fits), {(n, m) for n in rd.MINES for m in bm.ABLATIONS[2:]}
        )
        self.assertEqual(len(tracked_fits), 20)
        self.assertEqual(tracked_gbr, list(rd.MINES))
        self.assertEqual(set(exteriors), set(rd.MINES))
        self.assertEqual(set(validations), set(rd.MINES))

        def output(suffix):
            return read_rows(self.out / (suffix + ".csv"))

        panels = output("per_panel_metrics")
        self.assertEqual(len(panels), 5 * 2 * 5)
        self.assertEqual(
            list(panels[0]),
            [
                "mine",
                "panel_id",
                "method",
                "n_eval",
                "n_rib",
                "n_steep_rib",
                "all_rmse_m",
                "steep_rib_rmse_m",
                "B_dipole_m",
                "abs_B_dipole_m",
            ],
        )
        self.assertEqual(
            {r["panel_id"] for r in panels},
            {f"PA-{i}-{j}" for i in range(5) for j in (1, 2)},
        )
        ci = output("per_mine_ci")
        self.assertEqual(len(ci), 30)
        total = sum(run.load(self.work, n).evaluation.sum() for n in rd.MINES)
        self.assertEqual(int(ci[-1]["n_eval"]), total)
        estimates = output("ablation_parameters")
        self.assertEqual(len(estimates), 35)
        self.assertEqual(sum(r["source"] == "archived" for r in estimates), 15)
        bins = output("slope_distance_attribution")
        self.assertEqual(len(bins), 6 * 8 * 20)
        for method in (*bm.ABLATIONS, bm.FLAT, bm.GBR):
            self.assertEqual(
                sum(
                    int(r["n"])
                    for r in bins
                    if r["method"] == method and r["mine"] == "Pooled"
                ),
                total,
            )
        comparisons = output("picard_vs_linearized")
        self.assertEqual(len(comparisons), 2 * 6 * 6)
        large = next(
            r
            for r in comparisons
            if r["mine"] == "Pooled" and float(r["grid_spacing_m"]) == 5
        )
        self.assertEqual(int(large["n_panels_total"]), 10)
        self.assertEqual(int(large["n_eval"]), total)
        ties = output("horizontal_5mines_ties")
        self.assertEqual(len(ties), 5)
        self.assertEqual(list(ties[0]), rd.TIE_COLUMNS)
        self.assertAlmostEqual(float(ties[-1]["ux_ncc_localdatum_m"]), 0.3)
        self.assertEqual(len(output("horizontal_stratified_summary")), 70)

    def test_interrupted_fit_cannot_publish_partial_theta_or_reuse_other_generation(
        self,
    ):
        fold = next(rd.folds(self.work))
        cache = rd.cache_root(self.work)
        with (
            patch.object(bm, "fit_physics", return_value=(bm.INITIAL, None)),
            patch.object(np, "save", side_effect=OSError("disk full")),
            self.assertRaises(OSError),
        ):
            rd.ablation_theta(fold, rd.LINEAR, cache)
        self.assertFalse(list(cache.rglob("*.npy")))
        with (
            patch.object(bm, "fit_physics", return_value=(np.full(5, np.nan), None)),
            self.assertRaisesRegex(ValueError, "Invalid theta"),
        ):
            rd.ablation_theta(fold, rd.LINEAR, cache)
        run.write_json(
            self.work / "data/active_dataset.json",
            {"status": "ready", "dataset_id": "next"},
        )
        self.assertNotEqual(cache, rd.cache_root(self.work))

    def test_empty_datum_keeps_tie_schema_and_empty_summary_for_available_blocks(self):
        for n in rd.MINES[1:]:
            (self.work / "data" / (n + "_2m.npz")).unlink()
        with patch.object(val, "exterior_vectors", return_value=np.empty((0, 2))):
            rd.horizontal5(self.work, self.out, self.archive, B=20)
        datum = json.loads(
            (self.out / "horizontal_5mines_datum.json").read_text()
        )
        self.assertEqual(datum["available_mines"], ["Enlow Fork"])
        self.assertEqual(datum["status"], "no_exterior_ties")
        ties = self.out / "horizontal_5mines_ties.csv"
        self.assertEqual(ties.read_text().strip().split(","), rd.TIE_COLUMNS)
        rows = read_rows(self.out / "horizontal_stratified_summary.csv")
        self.assertTrue(
            all(r["n_ties"] == "0" and r["delta_rmse_m"] == "" for r in rows)
        )


if __name__ == "__main__":
    unittest.main()
