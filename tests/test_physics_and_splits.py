"""Offline analytic, spatial-isolation and file-format regression tests."""

import json
import tempfile
import time
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio as rio
from scipy import ndimage as ndi
from scipy.interpolate import LinearNDInterpolator
from shapely import distance, dwithin, points
from shapely.geometry import Point, box, mapping

from src import baselines_and_ml as bm
from src import data_acquisition as da
from src import physics_models as pm
from src import run_all_experiments as cli
from src import validation_and_sar as val


def terrain():
    r, c = np.indices((48, 56))
    x, y = 10 * c, -10 * r
    z = 12 * np.sin(x / 53) + 9 * np.cos(y / 41) + 0.08 * x + 0.04 * y
    depth = 100 + 20 * np.sin(x / 95) * np.cos(y / 67)
    labels = np.zeros_like(r)
    labels[8:41, 8:23] = 1
    labels[10:35, 26:46] = 2
    return z, depth, labels


def fixture(name="Bailey"):
    z, h, labels = terrain()
    g = da.Grid(500000, 4420000, 10.0, z.shape)
    scene = pm.Scene(z, h, labels, 10)
    obs = scene.forward(pm.TRUTH).dz
    mask = np.ones(z.shape, bool)
    return da.Mine(
        name,
        g,
        z,
        z + obs,
        h,
        labels,
        obs,
        ~mask,
        mask,
        ~mask,
        ~mask,
        (0.0, 0.0, 0.0, 0.0, 0.0),
        [],
        0,
    )


def contact_fixture():
    r, c = np.indices((8, 8))
    return np.column_stack(
        (
            500000 + 700 * c.ravel(),
            4420000 + 700 * r.ravel(),
            100 + 0.2 * r.ravel() + c.ravel(),
            (r.ravel() % 3 == 1),
            np.arange(r.size) % 5,
        )
    )


class TestGeophysics(unittest.TestCase):
    def test_north_up_gradient_and_dipole(self):
        r, c = np.indices((35, 39))
        dx = 2.0
        z = 0.12 * c * dx - 0.22 * r * dx
        gx, gy = pm.gradient(z, dx)
        np.testing.assert_allclose(gx, 0.12)
        np.testing.assert_allclose(gy, 0.22)
        for sign in (-1, 1):
            ux, uy = sign * gx * 2, sign * gy * 2
            expected = -(ux * gx + uy * gy)
            dz = pm.pullback(z, 0.0, ux, uy, dx)
            np.testing.assert_allclose(dz[2:-2, 2:-2], expected[2:-2, 2:-2], atol=1e-12)
            self.assertEqual(np.sign(dz[17, 20]), -sign)

    def test_picard_matches_forward_scattered_particles(self):
        r, c = np.indices((58, 63))
        z = 0.14 * c - 0.18 * r + 0.5 * np.sin(c / 17) * np.cos(r / 13)
        w = 0.4 + 0.3 * np.sin(c / 15) * np.cos(r / 19)
        ux = 0.32 + 0.13 * np.sin(r / 10)
        uy = -0.47 + 0.17 * np.cos(c / 12)
        scattered = (
            LinearNDInterpolator(
                np.column_stack(((r - uy).ravel(), (c + ux).ravel())), (z - w).ravel()
            )(r, c)
            - z
        )
        calc = pm.pullback(z, w, ux, uy, 1.0)
        self.assertLess(abs(calc[2:-2, 2:-2] - scattered[2:-2, 2:-2]).max(), 2e-3)

    def test_survey_foot(self):
        self.assertEqual(da.US_SURVEY_FT, 1200.0 / 3937.0)
        self.assertAlmostEqual(3937 * da.US_SURVEY_FT, 1200.0, places=12)
        self.assertNotEqual(da.US_SURVEY_FT, 0.3048)

    def test_okada_symmetry_and_independent_quadrature(self):
        a = np.arange(-100, 101, 5.0)
        x, y = np.meshgrid(a, a)
        ux, uy, uz = pm.okada_rectangle(x, y, 92.0, -1.3)
        self.assertTrue(np.isfinite([ux, uy, uz]).all())
        self.assertLess(uz[20, 20], 0)
        self.assertLess(ux[20, 25], 0)
        self.assertGreater(uy[15, 20], 0)
        np.testing.assert_allclose(ux, -ux[:, ::-1], atol=2e-15)
        np.testing.assert_allclose(uy, -uy[::-1, :], atol=2e-15)
        np.testing.assert_allclose(uz, uz.T, atol=2e-15)
        # Independently integrate the horizontal tensile point-source limit over the patch.
        nodes, weights = np.polynomial.legendre.leggauss(10)
        a, b = np.meshgrid(12.5 * nodes, 12.5 * nodes)
        for x, y in ((0, 0), (23, 67), (-110, -5), (2, 0)):
            h = 92
            X, Y = x - a, y - b
            common = (
                -1.3
                * 3
                * h
                * h
                / (2 * np.pi)
                * (X * X + Y * Y + h * h) ** -2.5
                * np.outer(weights, weights)
                * 12.5**2
            )
            expected = [(v * common).sum() for v in (X, Y, h)]
            np.testing.assert_allclose(
                pm.okada_rectangle(x, y, h, -1.3), expected, atol=1e-14
            )

    def test_patch_sum_and_calibration_basis(self):
        m = fixture()
        s = cli.make_scene(m)
        ids = np.arange(10, m.z1.size, 77)
        matrix, uv = bm.okada_design(s, ids)
        weights = ndi.map_coordinates(s.source(0.11), uv, order=1, mode="nearest")
        fields = pm.okada_closing_grid(s, 1.42, 0.11, ids)
        direct = pm.okada_closing_direct_patches(s, 1.42, 0.11, ids)
        np.testing.assert_allclose(1.42 * (matrix @ weights), direct[2], atol=1e-12)
        np.testing.assert_allclose(fields, direct, atol=2e-3, rtol=0)
        self.assertTrue(np.isfinite(fields).all())

    def test_okada_fft_direct_accuracy_and_runtime(self):
        r, c = np.indices((112, 120))
        labels = ((r > 15) & (r < 96) & (c > 17) & (c < 101)).astype(int)
        h = 235 + 135 * np.sin(c / 24) * np.cos(r / 25)
        scene = pm.Scene(0.05 * c, h, labels, 5)
        t = time.perf_counter()
        actual = pm.okada_closing_grid(scene, 1.7, 0.08)
        fft_elapsed = time.perf_counter() - t
        t = time.perf_counter()
        direct = pm.okada_closing_direct_patches(scene, 1.7, 0.08)
        direct_elapsed = time.perf_counter() - t
        error = np.max(np.abs(np.array(actual) - direct))
        print(
            f"Okada 112x120, maximum ENU error {error:.7f} m, direct {direct_elapsed:.3f}s, "
            f"FFT {fft_elapsed:.3f}s, speedup {direct_elapsed / fft_elapsed:.1f}x",
            flush=True,
        )
        self.assertLess(error, 2e-3)
        self.assertGreater(direct_elapsed / fft_elapsed, 100)

    def test_half_cell_rib_and_cropped_domain(self):
        for dx in (2, 5, 10, 20, 30):
            labels = np.zeros((96, 96), int)
            labels[40:55, 42:56] = 1
            scene = pm.Scene(labels * 0.0, np.full(labels.shape, 160), labels, dx)
            dist = bm.geomorphology(scene)[0]
            np.testing.assert_allclose(dist[48, 41:44], np.array([-0.5, 0.5, 1.5]) * dx)
        self.assertLess(scene._z.size, labels.size)
        ids = np.array([0, 48 * 96 + 50, labels.size - 1])
        f = scene.forward(pm.TRUTH)
        np.testing.assert_allclose(scene.predict_at(pm.TRUTH, ids), f.dz.flat[ids])
        np.testing.assert_equal(f.dz.flat[ids[[0, 2]]], 0)

    def test_fisher_flat_and_dissected(self):
        z, h, labels = terrain()
        flat = pm.Scene(z * 0, h, labels, 10)
        for mode, rank in (("exact", 4), ("linearized", 3)):
            fn = lambda t: flat.forward(t, mode).dz.ravel()
            info = pm.fisher_information(fn, pm.TRUTH)
            self.assertEqual(info["rank"], rank)
            self.assertEqual(info["information"][4, 4], 0.0)
            self.assertTrue(np.isnan(info["se"][4]))
            self.assertTrue(np.isinf(info["condition"]))
            self.assertEqual(info["information"][2, 2] > 0, mode == "exact")
        s = pm.Scene(z, h, labels, 10)
        info = pm.fisher_information(lambda t: s.forward(t).dz.ravel(), pm.TRUTH)
        self.assertEqual(info["rank"], 5)
        self.assertLess(info["condition"], 1e4)
        self.assertGreater(np.degrees(np.arctan(np.hypot(s.gx, s.gy))).max(), 15)

    def test_exact_parameter_recovery(self):
        z, h, labels = terrain()
        scene = pm.Scene(z, h, labels, 10)
        target = scene.forward(pm.TRUTH).dz

        def residual(t):
            return (scene.forward(t).dz - target).ravel()

        estimated = pm.fit_huber(residual, bm.INITIAL, starts=2)
        np.testing.assert_allclose(estimated, pm.TRUTH, rtol=2e-3, atol=2e-4)
        self.assertLess(np.sqrt(np.mean(residual(estimated) ** 2)), 1e-4)

    def test_sparse_receivers_and_fft_against_direct_kernel(self):
        from scipy.signal import convolve2d

        z, h, labels = terrain()
        scene = pm.Scene(z, h, labels, 10)
        ids = np.random.default_rng(2026).choice(z.size, 212, replace=False)
        for mode in ("exact", "linearized", "no_advection"):
            for flat in (True, False):
                reference = scene.forward(pm.TRUTH, mode, flat).dz.ravel()[ids]
                np.testing.assert_allclose(
                    scene.predict_at(pm.TRUTH, ids, mode, flat), reference, atol=1e-12
                )
        r = h.mean() / pm.TRUTH[1]
        a = np.arange(-np.ceil(3.6 * r / 10), np.ceil(3.6 * r / 10) + 1) * 10
        g = np.exp(-np.pi * (a / r) ** 2)
        expected = convolve2d(
            scene.source(pm.TRUTH[3], h.mean()),
            np.outer(g, g) / g.sum() ** 2,
            mode="same",
        )
        np.testing.assert_allclose(
            scene.forward(pm.TRUTH, flat_depth=True).w,
            pm.TRUTH[0] * expected,
            atol=2e-6,
        )

    def test_strain_and_spatial_effective_size(self):
        r, c = np.indices((20, 30))
        xx, yy, xy, e = pm.strain(0.01 * c - 0.025 * r, -0.005 * c + 0.02 * r, 1)
        for got, ref in zip(
            (xx, yy, xy, e), (0.01, -0.02, 0.01, -0.005 + np.hypot(0.015, 0.01))
        ):
            np.testing.assert_allclose(got, ref)
        block = (c // 5 + r // 5 * 6).ravel()
        err = (block % 2) * 0.1 - 0.05
        info = pm.fisher_information(lambda t: t[0] + err, [0.0], block, [(-1, 1)])
        self.assertAlmostEqual(info["n_clusters"], len(np.unique(block)))
        self.assertAlmostEqual(
            info["cluster_se"][0], 0.05 / np.sqrt(len(np.unique(block)) - 1)
        )
        # Opposite within-cluster scores cancel even with large marginal residuals.
        scores = np.tile([0.4, -0.4], 12)
        info = pm.fisher_information(
            lambda t: t[0] + scores, [0.0], np.arange(24) // 2, [(-1, 1)]
        )
        self.assertAlmostEqual(info["cluster_se"][0], 0)


class TestData(unittest.TestCase):
    def test_seam_fold_invariance_to_held_out_contacts_and_portals(self):
        samples = contact_fixture()
        grid = fixture().grid
        for ix in range(5):
            original, report = cli.fold_seam(samples, ix)
            perturbed = samples.copy()
            perturbed[perturbed[:, 4] == ix, 2] += 900
            changed, audit = cli.fold_seam(perturbed, ix)
            np.testing.assert_array_equal(
                da.seam_grid(original, grid), da.seam_grid(changed, grid)
            )
            self.assertGreater(
                audit["held_out_rmse_m"] - report["held_out_rmse_m"], 890
            )

    def test_high_resolution_block_selection_and_extent(self):
        g = da.Grid(523000, 4420000, 5.0, (860, 860))
        labels = np.zeros(g.shape, np.int32)
        labels[165:800, 140:810] = 1
        slopes = np.zeros(g.shape)
        slopes[200:820, 190:825] = 22.0
        block = da.select_block(g, labels, slopes, np.ones(g.shape, bool))
        self.assertEqual(block.dx, 2.0)
        x, y = block.left + 1000, block.top - 1000
        self.assertEqual((x % 10, y % 10), (0.0, 0.0))
        self.assertEqual(tuple(n - 1000 for n in block.shape), (1600, 1600))
        r, c = int((g.top - y) / 5), int((x - g.left) / 5)
        self.assertGreater(
            (
                (labels[r : r + 640, c : c + 640] > 0)
                & (slopes[r : r + 640, c : c + 640] >= 18)
            ).mean(),
            0.85,
        )

    def test_exact_distances_other_mines_future_and_negative_controls(self):
        g = da.Grid(-1502.5, 2002.5, 5.0, (601, 801))

        def p(name, yr, x, y, X, Y):
            return dict(
                geom=box(x, y, X, Y), properties=dict(MINE_NAME=name, YEAR_COMPL=yr)
            )

        panels = [
            p("Bailey", 2013, 0, 0, 400, 700),
            p("Enlow Fork", 2010, 800, 0, 1100, 700),
            p("Bailey", 2003, -1200, -400, -900, 200),
            p("Bailey", 2006, -450, 800, -100, 1000),
            p("Bailey", 2025, 0, -600, 300, -400),
            p("Unknown", 0, 900, 1200, 1200, 1500),
        ]
        mined = [dict(geom=box(-900, 1150, -600, 1450))]
        ext, ev, ctrl = da.mask_geometry(g, panels, mined, "Bailey")
        self.assertTrue(all(a.any() for a in (ext, ev, ctrl)))
        self.assertFalse((ext & ev | ext & ctrl | ev & ctrl).any())
        r, c = np.nonzero(ev)
        x, y = g.xy(r, c)
        for p in panels:
            dist = distance(p["geom"], points(x, y))
            if da.owner(p) != "Bailey":
                self.assertTrue((dist > 750).all())
            if da.year(p) in (2006, 2025):
                self.assertTrue((dist > 450).all())
        for name, threshold in (("Bailey", 750), ("Enlow Fork", 750)):
            other = da.union(p for p in panels if da.owner(p) != name)
            ev2 = da.mask_geometry(g, panels, mined, name)[1]
            r, c = np.nonzero(ev2)
            self.assertFalse(dwithin(other, points(*g.xy(r, c)), threshold).any())

        enlow = da.mask_geometry(g, panels, mined, "Enlow Fork")[1]
        self.assertGreaterEqual(
            ndi.distance_transform_edt(~ev)[enlow].min() * g.dx, 50.0
        )

        # Boundary at x=50 is exactly 750 m west of the neighbour.
        def at(a, x, y):
            return a[round((g.top - y) / g.dx - 0.5), round((x - g.left) / g.dx - 0.5)]

        self.assertFalse(at(ev, 50, 350))
        self.assertTrue(at(ev, 45, 350))
        self.assertFalse(at(ext, -750, 1300))
        self.assertTrue(at(ctrl, -1050, 0))
        self.assertFalse(at(ev, 50, 0))

    def test_datum_fit_exclusivity_and_outlier_filters(self):
        g = da.Grid(400000, 4430000, 5.0, (80, 100))
        r, c = np.indices(g.shape)
        z = 327.0 + 0.03 * c + 0.04 * r
        plane = 0.21 + 0.0005 * c * g.dx - 0.0003 * r * g.dx
        ext, ev, ctrl = c < 30, (c > 40) & (c < 80), c > 85
        elevation = z + plane
        elevation[ev] -= 1.4
        elevation[ctrl] += 0.3
        elevation[20, 50] += 9
        elevation[20, 10] += 5
        obs, ex, e, k, coef = da.datum_masks(g, z, elevation, (ext, ev, ctrl))
        self.assertTrue(e[20, 50])
        self.assertGreater(abs(obs[20, 50]), 3.5)
        self.assertFalse(ex[20, 10])
        self.assertAlmostEqual(np.median(obs[k]), 0.3, places=4)
        self.assertAlmostEqual(np.median(obs[e]), -1.4, places=4)
        np.testing.assert_allclose(coef[1:3], [0.0005, 0.0003], atol=1e-6)

    def test_seam_holdout_and_affine_trend(self):
        xx, yy = np.meshgrid(
            np.arange(8) * 700.0 + 500000, np.arange(8) * 700.0 + 4420000
        )
        obs = 190 + 0.002 * (xx - 500000) - 0.004 * (yy - 4420000)
        pts = np.column_stack(
            (xx.ravel(), yy.ravel(), obs.ravel(), (xx.ravel() % 3 == 1))
        )
        spline, stats = da.fit_seam(pts)
        self.assertLess(stats["contact_holdout_rmse_m"], 1e-8)
        g = da.Grid(500500.0, 4421000.0, 5.0, (31, 55))
        r, c = np.indices(g.shape)
        x, y = g.xy(r, c)
        np.testing.assert_allclose(
            da.seam_grid(spline, g),
            190 + 0.002 * (x - 500000) - 0.004 * (y - 4420000),
            atol=2e-5,
        )

    def test_all_contact_offsets_portal_units_and_missing_unit(self):
        units = [
            dict(geom=box(200 * i, 0, 200 * (i + 1), 900), properties={"MAP_SYMBOL": s})
            for i, s in enumerate(("Pcc", "Pm", "PPw", "Pw", "Pg"))
        ]
        portals = [
            dict(
                geom=Point(201, 220),
                properties={"ELEVATION": 720, "COAL_SEAM": "Pittsburgh"},
            )
        ]
        grid = da.Grid(0, 900, 5.0, (180, 200))

        class Cache:
            def query(self, service, *args):
                return units if service == "DCNR2" else portals

        exterior = np.ones(grid.shape, bool)
        exterior[:20] = False
        args = (
            Cache(),
            grid.bounds,
            [(1, grid, np.full(grid.shape, 310.0), exterior, box(*grid.bounds))],
        )
        sample = da.seam_samples(*args)
        np.testing.assert_array_equal(
            np.unique(sample[sample[:, 3] == 0, 2]), [85, 158, 205, 310]
        )
        self.assertTrue((sample[:, 4] == 1).all())
        self.assertTrue((sample[sample[:, 3] == 0, 1] <= 800).all())
        self.assertAlmostEqual(sample[-1, 2], 720 * da.US_SURVEY_FT)
        units.pop()
        self.assertNotIn(85.0, da.seam_samples(*args)[:, 2])

    def test_arcgis_paginated_object_ids(self):
        class Cache(da.Cache):
            def fetch(self, url, p):
                if "returnIdsOnly" in p:
                    obj = dict(objectIdFieldName="OID", objectIds=list(range(137)))
                else:
                    group = list(map(int, p["objectIds"].split(",")))
                    obj = dict(
                        crs={"properties": {"name": da.CRS}},
                        features=[
                            dict(
                                id=i,
                                properties={"OID": i},
                                geometry=mapping(Point(i, 2)),
                            )
                            for i in group[:43]
                        ],
                    )
                path = self.root / "page.json"
                path.write_text(json.dumps(obj))
                return path

        with tempfile.TemporaryDirectory() as folder:
            records = Cache(folder).query("DEP2", 0)
            self.assertEqual([f["id"] for f in records], list(range(137)))

    def test_area_mean_across_native_tile_seam_and_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for i in range(2):
                p = Path(folder) / f"tile{i}.tif"
                with rio.open(
                    p,
                    "w",
                    driver="GTiff",
                    width=3,
                    height=4,
                    count=1,
                    dtype="float32",
                    crs=da.CRS,
                    transform=da.Affine(1, 0, 500000 + i * 3, 0, -1, 4420000),
                    nodata=-9999,
                ) as ds:
                    ds.write(np.full((4, 3), 2 + 2 * i, dtype="float32"), 1)
                paths.append(p)
            g = da.Grid(500000, 4420000, 2.0, (2, 3))
            m = da.mosaic(paths, g, da.CRS, da.US_SURVEY_FT)
            np.testing.assert_allclose(
                m, np.tile([2, 3, 4], (2, 1)) * da.US_SURVEY_FT, rtol=1e-7
            )
            mine = fixture()
            p = Path(folder) / "mine.npz"
            mine.save(p)
            old = da.Mine.load(p)
            np.testing.assert_array_equal(old.obs, mine.obs)
            self.assertEqual(old.grid.bounds, mine.grid.bounds)


class TestBenchmark(unittest.TestCase):
    def test_single_fold_cpu_calibration(self):
        dx = 5.0
        r, c = np.ogrid[:1500, :1500]
        scenes, mines = [], []
        for k, name in enumerate(da.MINES):
            z = (
                200
                + 7 * np.sin((c * dx + 15 * k) / 72)
                + 9 * np.cos(r * dx / 95)
                + 0.04 * r * dx
            ).astype("float32")
            h = (
                190 + 30 * np.cos((r * dx + 67 * k) / 270) * np.sin(c * dx / 351)
            ).astype("float32")
            labels = np.zeros(z.shape, "int32")
            labels[730:810, 715:747] = 1
            labels[735:819, 751:787] = 2
            scene = pm.Scene(z, h, labels, dx)
            mask = ndi.distance_transform_edt(labels == 0) * dx <= 350
            obs = scene.forward(pm.TRUTH).dz
            obs[mask] += np.random.default_rng(340 + k).normal(0, 0.03, mask.sum())
            grid = da.Grid(400000 + 16000 * k, 4400000, dx, z.shape)
            mines.append(
                SimpleNamespace(name=name, grid=grid, evaluation=mask, obs=obs)
            )
            scenes.append(scene)
        t = time.perf_counter()
        theta, _ = bm.fit_physics(mines[:4], scenes[:4], bm.FULL)
        after_el = time.perf_counter()
        closing = bm.fit_okada(mines[:4], scenes[:4])
        end = time.perf_counter()
        print(
            f"1500x1500 CPU fold, 5 m, {mines[0].evaluation.sum()} receivers/mine, "
            f"EL-TGIM {after_el - t:.3f}s + Okada {end - after_el:.3f}s = {end - t:.3f}s",
            flush=True,
        )
        self.assertLess(end - t, 15)
        test = mines[-1]
        ids = np.flatnonzero(test.evaluation)
        pred = scenes[-1].predict_at(theta, ids)
        reference = scenes[-1].forward(theta).dz.ravel()[ids]
        np.testing.assert_allclose(pred, reference, atol=1e-10)
        self.assertLess(np.mean((pred - test.obs.ravel()[ids]) ** 2) ** 0.5, 0.035)
        self.assertTrue(
            np.isfinite(pm.okada_closing_grid(scenes[-1], *closing, indices=ids)).all()
        )

    def test_cog_reader_uses_only_validated_ranges(self):
        import contextlib
        from types import SimpleNamespace

        ref = np.arange(256, dtype="float32").reshape(16, 16)
        with rio.MemoryFile() as mem:
            with mem.open(
                driver="GTiff",
                width=16,
                height=16,
                count=1,
                dtype="float32",
                crs=da.CRS,
                transform=da.Affine(20, 0, 520000, 0, -20, 4412000),
            ) as dst:
                dst.write(ref, 1)
            content = mem.read()
        calls = []

        def request(url, headers, **kwargs):
            start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
            end = min(end, len(content) - 1)
            calls.append((start, end))
            return contextlib.nullcontext(
                SimpleNamespace(
                    status_code=206,
                    raise_for_status=lambda: None,
                    headers={"Content-Range": f"bytes {start}-{end}/{len(content)}"},
                    content=content[start : end + 1],
                )
            )

        with patch.object(
            val.requests,
            "Session",
            return_value=contextlib.nullcontext(SimpleNamespace(get=request)),
        ):
            with val.range_dataset("https://example.invalid/fixture.tif") as ds:
                np.testing.assert_array_equal(
                    ds.read(1, window=((5, 8), (11, 14))), ref[5:8, 11:14]
                )
        self.assertEqual(calls[0], (0, len(content) - 1))
        self.assertTrue(all(end - start + 1 <= 512 * 1024 for start, end in calls))

    def test_registration_subpixel_sign_and_measurement(self):
        m = fixture()
        rng = np.random.default_rng(63)
        m.grid = da.Grid(m.grid.left, m.grid.top, 2.0, m.grid.shape)
        m.z1 = ndi.gaussian_filter(rng.normal(size=m.grid.shape), 1.1) * 4
        dr, dc = -0.76, 1.27
        m.z2 = ndi.shift(m.z1, (dr, dc), order=3, mode="nearest") - 0.6
        m.obs = m.z2 - m.z1
        ties = bm.terrain_ncc(m, stride_m=8, search_m=10, windows_m=(18, 30))
        self.assertGreater(len(ties.row), 10)
        self.assertAlmostEqual(np.median(ties.ux), dc * 2, delta=0.23)
        self.assertAlmostEqual(np.median(ties.uy), -dr * 2, delta=0.23)
        self.assertAlmostEqual(np.median(ties.uz_window), -0.6, delta=0.12)

    def test_features_ablation_and_lomo_guard(self):
        mine = fixture()
        scene = cli.make_scene(mine)
        ids = np.arange(0, mine.z1.size, 4)
        self.assertEqual(bm.features(mine, scene, ids).shape, (len(ids), 14))
        for method in bm.ABLATIONS + (bm.FLAT, bm.VD):
            _, _, fixed = bm.configuration(method)
            t = pm.TRUTH.copy()
            for i, v in fixed.items():
                t[i] = v
            f = bm.predict(scene, method, t)
            self.assertTrue(np.isfinite(f.dz).all())
            if method in (bm.ABLATIONS[1], bm.FLAT, bm.VD):
                np.testing.assert_array_equal(f.dz, -f.w)
        with self.assertRaises(ValueError):
            bm.spatial_gbr([mine] * 4, [scene] * 4, mine, scene)

    def test_gbr_training_consumes_only_four_mines(self):
        mines = [fixture(name) for name in da.MINES]
        scenes = [cli.make_scene(m) for m in mines]
        for i, m in enumerate(mines):
            m.obs[:] = i
            m.evaluation[:4, :] = False
            m.obs[:4, :] = 99

        class SpyRegressor:
            def __init__(self, **kwargs):
                pass

            def fit(self, x, y):
                self.labels = np.unique(y)

            def predict(self, x):
                return np.full(len(x), self.labels.mean())

        with patch.object(bm, "HistGradientBoostingRegressor", SpyRegressor):
            for i, m in enumerate(mines):
                pred = bm.spatial_gbr(
                    mines[:i] + mines[i + 1 :],
                    scenes[:i] + scenes[i + 1 :],
                    m,
                    scenes[i],
                )
                np.testing.assert_allclose(pred[m.evaluation], (10 - i) / 4)
                self.assertTrue(np.isnan(pred[~m.evaluation]).all())

    def test_stac_offsets_scene_mask_and_failure_fallback(self):
        from types import SimpleNamespace

        m = fixture()
        scene = cli.make_scene(m)
        bands = {
            b: np.full(m.grid.shape, dtype=float, fill_value=value)
            for b, value in (("SCL", 4), ("B04", 2000), ("B08", 4000), ("B11", 3000))
        }
        bands["SCL"][0] = 9
        item = SimpleNamespace(
            properties={"s2:processing_baseline": "04.00"},
            assets=dict.fromkeys(bands, SimpleNamespace()),
        )
        with patch.object(
            val,
            "native_window",
            side_effect=lambda i, b, g: (bands[b], g.transform, da.CRS),
        ):
            ndmi, ndvi = val.scene_values(item, m.grid, scene, True)
        self.assertTrue(np.isnan(ndmi[0]).all())
        np.testing.assert_allclose(ndmi[1:], 0.2)
        np.testing.assert_allclose(ndvi[1:], 0.5, atol=np.finfo(np.float32).eps)
        with tempfile.TemporaryDirectory() as folder, patch.object(val.time, "sleep"):
            catalog = SimpleNamespace(
                search=lambda **kw: (_ for _ in ()).throw(OSError())
            )
            with self.assertLogs(val.LOG, level="WARNING"):
                values, failed = val.seasonal(
                    catalog, m.grid, scene, m.name, 2020, True, folder
                )
            self.assertFalse(values)
            self.assertTrue(failed)

    def test_native_cloud_fraction_and_composite_cache(self):
        # Target cell 0 has exactly 85% valid native area; cell 1 only 80%.
        grid = da.Grid(500000, 4420000, 20.0, (1, 2))
        src = da.Grid(grid.left, grid.top, 1.0, (20, 40))
        scl = np.full(src.shape, 4.0, dtype="float32")
        scl[:3, :20] = 9
        scl[:4, 20:] = 6
        dn = np.where(scl == 4, 3000, 10000).astype("float32")
        item = SimpleNamespace(
            id="S2", assets={"nir": SimpleNamespace()}, properties={}
        )
        with patch.object(
            val, "native_window", return_value=(dn, src.transform, da.CRS)
        ):
            refl = val.optical_reflectance(
                item, "nir", grid, (scl, src.transform, da.CRS)
            )
        self.assertAlmostEqual(refl[0, 0], 0.3, places=6)
        self.assertTrue(np.isnan(refl[0, 1]))
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(val, "catalog_items", return_value=[item]) as catalog,
            patch.object(val, "scene_values", return_value=(refl, refl)) as reader,
        ):
            for _ in range(2):
                result, errors = val.seasonal(
                    None, grid, None, "Bailey", 2020, True, folder
                )
                np.testing.assert_equal(result["optical"][0][0], refl)
                self.assertFalse(errors)
            self.assertEqual(catalog.call_args.args[0], val.EARTH_SEARCH)
            self.assertEqual(reader.call_count, 1)

    def test_fold_depth_at_predictor_entry_points_and_ablation_reuse(self):
        import csv

        samples = contact_fixture()
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            data, out = work / "data", work / "results"
            data.mkdir()
            out.mkdir()
            expected = {}
            grid = fixture().grid
            for ix, name in enumerate(da.MINES):
                mine = fixture(name)
                mine.z1 += 330
                mine.z2 += 330
                mine.H.fill(
                    415
                )  # Descriptive-only surface, deliberately distinguishable.
                mine.save(data / (name + ".npz"))
                spline, _ = cli.fold_seam(samples, ix)
                expected[name] = da.seam_grid(spline, grid)
            np.save(data / "seam_samples.npy", samples)
            cli.write_json(data / "seam_cv.json", {"contact_holdout_rmse_m": 0.1})
            cli.write_json(
                data / "active_dataset.json", {"status": "ready", "dataset_id": "test"}
            )

            def check_depth(mine, scene, held):
                expected_h = np.clip(mine.z1 - expected[held], 90, 420)
                np.testing.assert_allclose(scene.h, expected_h)
                self.assertFalse(np.all(scene.h == 415))

            def calibrate(train, scenes, method):
                others = set(da.MINES) - {m.name for m in train}
                for mine, scene in zip(train, scenes):
                    check_depth(
                        mine, scene, next(iter(others)) if others else mine.name
                    )
                return pm.TRUTH.copy(), None

            def check_gbr(train, scenes, mine, scene):
                for member, member_scene in zip(train, scenes):
                    check_depth(member, member_scene, mine.name)
                check_depth(mine, scene, mine.name)
                ids = np.flatnonzero(mine.evaluation)
                np.testing.assert_allclose(
                    bm.features(mine, scene, ids)[:, 6], scene.h.ravel()[ids], rtol=1e-6
                )
                return np.zeros(grid.shape)

            with (
                patch.object(bm, "fit_physics", side_effect=calibrate) as calibrations,
                patch.object(bm, "spatial_gbr", side_effect=check_gbr) as gbr,
            ):
                cli.lomo(work, out)
                self.assertEqual(gbr.call_count, 5)
                calibrations.reset_mock()
                cli.lomo(work, out, ablation=True)
                self.assertFalse(
                    any(
                        call.args[2] in (bm.VD, bm.ABLATIONS[1])
                        for call in calibrations.call_args_list
                    )
                )
            with (out / "lomo_main_benchmark.csv").open() as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                if row["method"] != bm.NCC:
                    self.assertEqual(row["n"], row["eligible"])
            with (out / "ablation_study.csv").open() as f:
                ablation = list(csv.DictReader(f))
            self.assertEqual(
                [r["rmse_m"] for r in rows if r["method"] == bm.VD],
                [r["rmse_m"] for r in ablation if r["method"] == bm.ABLATIONS[1]],
            )
            cv = json.loads((out / "seam_cross_validation.json").read_text())
            self.assertEqual(len(cv["lomo"]), 5)
            self.assertEqual(cv["contact_holdout_rmse_m"], 0.1)

    def test_common_support_and_trimmed_sensitivity(self):
        mine = fixture()
        scene = cli.make_scene(mine)
        mine.obs.fill(0)
        mine.obs[10, 10] = 9
        geom = bm.geomorphology(scene)
        pred = np.zeros_like(mine.obs)
        result = cli.metrics([cli.metric_parts(mine, scene, pred, geom)])
        self.assertEqual(result["n"], mine.evaluation.sum())
        self.assertEqual(result["trimmed_n"], result["n"] - 1)
        self.assertEqual(result["trimmed_rmse_m"], 0)
        self.assertGreater(result["rmse_m"], 0)
        pred[10, 10] = np.nan
        with self.assertRaises(ValueError):
            cli.metric_parts(mine, scene, pred, geom)
        paired = cli.metrics([cli.metric_parts(mine, scene, pred, geom, paired=True)])
        self.assertLess(paired["coverage"], 1.0)

    def test_exterior_ncc_recovers_injected_survey_shift(self):
        r, c = np.indices((200, 600))
        texture = ndi.gaussian_filter(
            np.random.default_rng(62).normal(size=r.shape), 1.1
        )
        z = 310 + 0.65 * c + 0.25 * r + 7 * texture + 3 * np.sin(r / 14)
        grid = da.Grid(500000, 4420000, 2.0, r.shape)
        labels = np.zeros(r.shape, int)
        labels[70:130, 420:470] = 1
        dist = ndi.distance_transform_edt(labels == 0) * grid.dx
        dr, dc = -1.3, 1.8
        after = ndi.shift(z, (dr, dc), order=3, mode="nearest")
        mine = da.Mine(
            "Bailey",
            grid,
            z,
            after,
            np.full(r.shape, 160.0),
            labels,
            after - z,
            dist > 600,
            dist <= 350,
            np.zeros(r.shape, bool),
            dist > 600,
            (0.0,) * 5,
            [],
            0,
        )
        scene = cli.make_scene(mine)
        datum = val.horizontal_datum(val.exterior_vectors(mine, scene))
        self.assertGreaterEqual(datum["n_exterior"], 3)
        np.testing.assert_allclose(
            [datum["du_x_datum"], datum["du_y_datum"]], [2 * dc, -2 * dr], atol=0.25
        )

    def test_horizontal_exterior_datum_and_comparison(self):
        mine = fixture()
        scene = cli.make_scene(mine)
        field = scene.forward(pm.TRUTH)
        datum = val.horizontal_datum(np.array([[1.0, -2.0], [1.0, -2.0], [9.0, 3.0]]))
        self.assertEqual(datum["exterior_ncc_mad_m"], 0.0)
        r, c = 10, 15
        ties = bm.Ties(
            *[
                np.array([v])
                for v in (r, c, 1.0 + field.ux[r, c], -2.0 + field.uy[r, c], 7, 0, 0)
            ]
        )
        with patch.object(val, "terrain_ncc", return_value=ties):
            row = val.horizontal_validation(mine, scene, field, datum)[0]
        self.assertAlmostEqual(row["vector_error_m"], 0.0)
        empty = val.horizontal_datum([])
        self.assertEqual(
            val.horizontal_validation(mine, scene, field, empty)[0]["status"],
            "no_exterior_datum",
        )

    def test_validation_bins_los_and_matching(self):
        m = fixture()
        scene = cli.make_scene(m)
        a, s = val.stratified(m, scene, np.zeros_like(m.obs), "baseline")
        self.assertEqual((len(a), len(s)), (12, 6))
        self.assertEqual(sum(r["n"] for r in s), m.z1.size)
        for orbit in val.ORBITS:
            self.assertAlmostEqual(np.linalg.norm(val.los_vector(orbit)), 1.0)
        self.assertLess(val.los_vector("ascending")[0], 0)
        self.assertGreater(val.los_vector("descending")[0], 0)
        sar = val.aliasing(m, pm.TRUTH)
        self.assertEqual(len(sar), 28)
        for c, l in zip(sar[::2], sar[1::2]):
            self.assertGreaterEqual(c["alias_fraction"], l["alias_fraction"])
        r, c = np.indices(m.z1.shape)
        pre = np.stack((m.z1 * 0 + 0.4, m.z1 * 0 + 0.5))
        post = pre + np.where(c % 2 == 0, 0.01, 0.04)
        bins = list(
            val.matched_bins(
                np.ones_like(c) * 4, c % 2 == 1, c % 2 == 0, m.z1, scene, pre, post
            )
        )
        self.assertGreater(bins[-1][2], 0)
        np.testing.assert_allclose(bins[-1][-2] - bins[-1][-1], 0.03)

    def test_export_and_data_artifact_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            out = work / "results"
            data = work / "data"
            data.mkdir()
            out.mkdir()
            params = []
            for name in da.MINES:
                m = fixture(name)
                m.panels = [
                    dict(
                        owner=name,
                        year=2010,
                        panel_id="test",
                        geometry=mapping(box(*m.grid.bounds)),
                    )
                ]
                m.save(data / (name + ".npz"))
                if name in da.MINES[:2]:
                    m.halo = 2
                    m.save(data / (name + "_2m.npz"))
                    for method in (bm.FULL, bm.FLAT, bm.VD):
                        params.append(cli.parameter_row(name, method, pm.TRUTH))
            np.save(data / "seam_samples.npy", contact_fixture())
            cli.write_json(data / "seam_cv.json", {"folds": 5})
            cli.dataset_summary(work, out)
            cli.write_csv(out / "lomo_parameter_estimates.csv", params)
            cli.main(["--work-dir", str(work), "--stage", "export"])
            self.assertEqual(
                json.loads((out / "export_summary.json").read_text())["status"],
                "complete",
            )
            with np.load(out / "viz_rasters_enlow_bailey.npz") as archive:
                for prefix in ("enlow_fork_", "bailey_"):
                    self.assertEqual(archive[prefix + "eps_1"].shape, (44, 52))
                    self.assertEqual(
                        archive[prefix + "profile_transects"].shape, (2, 2, 2)
                    )
                    self.assertEqual(archive[prefix + "panel_polys"].shape[1], 4)


if __name__ == "__main__":
    unittest.main()
