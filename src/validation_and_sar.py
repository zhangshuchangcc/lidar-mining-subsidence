"""Identifiability, independent feature tracking, residuals, and satellite observations."""

import io
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
from zipfile import BadZipFile

import numpy as np
import rasterio as rio
import requests
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling, reproject, transform_bounds
from scipy import ndimage as ndi
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.ops import unary_union

from .baselines_and_ml import INITIAL, geomorphology, terrain_ncc
from .data_acquisition import CRS, Grid, atomic, near_grid
from .physics_models import (
    NAMES,
    TRUTH,
    Scene,
    fisher_information,
    fit_huber,
    gradient,
    nearest_fill,
    strain,
)

LOG = logging.getLogger(__name__)
ORBITS = {"ascending": (38.8, -10.2), "descending": (39.1, -169.8)}


def resample(a, src, dst, categorical=False):
    out = np.empty(dst.shape, dtype=np.int32 if categorical else "float32")
    reproject(
        np.asarray(a, dtype=out.dtype),
        out,
        src_transform=src.transform,
        src_crs=CRS,
        dst_transform=dst.transform,
        dst_crs=CRS,
        src_nodata=0 if categorical else np.nan,
        dst_nodata=0 if categorical else np.nan,
        resampling=Resampling.nearest if categorical else Resampling.average,
    )
    return out


def synthetic_stress(mine):
    # One common 1200 m footprint centred on a steep, covered rib for all grid spacings.
    g = mine.grid
    margin = round(600 / g.dx)
    rib = (mine.labels > 0) & (ndi.minimum_filter(mine.labels, 3) != mine.labels)
    gx, gy = gradient(nearest_fill(mine.z1), g.dx)
    score = ndi.gaussian_filter(np.hypot(gx, gy), max(1, round(30 / g.dx)))
    interior = np.zeros_like(rib)
    interior[margin:-margin, margin:-margin] = True
    eligible = rib & mine.evaluation & interior
    if not eligible.any():
        raise ValueError("No interior rib for Enlow Fork stress tests")
    r, c = np.unravel_index(np.where(eligible, score, -np.inf).argmax(), g.shape)
    x, y = g.xy(r, c)
    xmin, ytop = round((x - 600) / 10) * 10, round((y + 600) / 10) * 10
    # One-factor curves keep the physical footprint fixed. Include noiseless recovery.
    cases = sorted(
        {
            (1.0, 0.0, 5.0),
            *((scale, 0.15, 5.0) for scale in (0, 0.25, 0.5, 1.0, 1.5)),
            *((1.0, noise, 5.0) for noise in (0.05, 0.10, 0.15, 0.25, 0.40)),
            *((1.0, 0.15, dx) for dx in (2.0, 5.0, 10.0, 20.0, 30.0)),
        }
    )
    rows = []
    # Use the same continuous noise realization across resolutions and amplitudes.
    fine = Grid(xmin, ytop, 2.0, (600, 600))
    fine_z, fine_h = (resample(a, g, fine) for a in (mine.z1, mine.H))
    fine_labels = resample(mine.labels, g, fine, True)
    fine_row, fine_col = np.indices(fine.shape)
    reference = {}
    rng = np.random.default_rng(2026)
    corr = ndi.gaussian_filter(rng.normal(size=fine.shape), 5)
    corr = (corr - corr.mean()) / corr.std()
    for scale, sigma, dx in cases:
        LOG.info("V1 slope %.2f noise %.2f m grid %.1f m", scale, sigma, dx)
        grid = Grid(xmin, ytop, dx, (round(1200 / dx),) * 2)
        z, h = (resample(a, g, grid) for a in (mine.z1, mine.H))
        labels = resample(mine.labels, g, grid, True)
        scene = Scene((z - np.nanmean(z)) * scale, h, labels, dx)
        if sigma == 0:
            expected = scene.forward(TRUTH).dz
            operator = "matched noiseless inverse"
        else:
            if scale not in reference:
                truth = Scene(
                    (fine_z - np.nanmean(fine_z)) * scale, fine_h, fine_labels, 2.0
                )
                field = truth.forward(TRUTH)
                vertices = np.column_stack(
                    (
                        (fine_row - field.uy / 2).ravel(),
                        (fine_col + field.ux / 2).ravel(),
                    )
                )
                warped = LinearNDInterpolator(vertices, (truth.z - field.w).ravel())
                reference[scale] = warped(fine_row, fine_col) - truth.z
            expected = resample(reference[scale], fine, grid)
            operator = "forward 2 m particles then pixel-area aggregation"
        yobs = expected + sigma * resample(corr, fine, grid)
        roi = (
            resample(mine.evaluation, g, grid, True).astype(bool)
            & np.isfinite(z)
            & np.isfinite(yobs)
        )
        roi[[0, -1], :] = False
        roi[:, [0, -1]] = False
        ids = np.flatnonzero(roi)
        if len(ids) < 20:
            raise ValueError("Too few synthetic stress-test receivers")
        ids = rng.choice(ids, min(len(ids), 8000), replace=False)

        def residual(t):
            return scene.predict_at(t, ids) - yobs.ravel()[ids]

        fit = fit_huber(residual, INITIAL)
        r, c = np.unravel_index(ids, grid.shape)
        x, y = grid.xy(r, c)
        blocks = (x // 1500) * 10000 + y // 1500
        info = fisher_information(residual, fit, blocks)
        rows.append(
            dict(
                slope_scale=scale,
                noise_sigma_m=sigma,
                dx_m=dx,
                observation_operator=operator,
                rank=info["rank"],
                fisher_condition=info["condition"],
                n_clusters=info["n_clusters"],
                rmse_m=np.mean(residual(fit) ** 2) ** 0.5,
                **dict(zip(NAMES, fit)),
                **{"true_" + k: v for k, v in zip(NAMES, TRUTH)},
                **{"cluster_se_" + k: v for k, v in zip(NAMES, info["cluster_se"])},
            )
        )
    return rows


def scarp_centres(scene, mask):
    slope = np.degrees(np.arctan(np.hypot(scene.gx, scene.gy)))
    curv = abs(ndi.laplace(scene.z)) / scene.dx**2
    region = mask & (slope >= 12)
    if region.any():
        region &= curv >= np.quantile(curv[region], 0.75)
    return region, slope, curv


def exterior_vectors(mine, scene):
    # Require the whole template and search window to be in the stable exterior.
    radius = round(27 / scene.dx) + max(3, round(18 / scene.dx)) + 1
    interior = mine.exterior & ndi.minimum_filter(
        mine.unmined, size=2 * radius + 1, mode="constant"
    )
    region, _, _ = scarp_centres(scene, interior)
    ties = terrain_ncc(mine, region=region)
    return np.column_stack((ties.ux, ties.uy))[ties.snr >= 5]


def horizontal_datum(vectors):
    if not len(vectors):
        return dict(
            status="no_exterior_ties",
            n_exterior=0,
            du_x_datum=None,
            du_y_datum=None,
            exterior_ncc_mad_m=None,
        )
    shift = np.median(vectors, axis=0)
    return dict(
        status="observed",
        n_exterior=len(vectors),
        du_x_datum=float(shift[0]),
        du_y_datum=float(shift[1]),
        exterior_ncc_mad_m=float(np.median(np.linalg.norm(vectors - shift, axis=1))),
    )


def horizontal_validation(mine, scene, field, datum):
    if not datum["n_exterior"]:
        return [dict(mine=mine.name, status="no_exterior_datum")]
    region = np.zeros(scene.z.shape, bool)
    region[mine.core] = True
    distance = geomorphology(scene)[0]
    region, slope, curv = scarp_centres(
        scene, region & mine.evaluation & (abs(distance) <= 100)
    )
    ties = terrain_ncc(mine, region=region)
    rows = []
    for i, (r, c) in enumerate(zip(ties.row, ties.col)):
        if ties.snr[i] < 5:
            continue
        ux = ties.ux[i] - datum["du_x_datum"]
        uy = ties.uy[i] - datum["du_y_datum"]
        x, y = mine.grid.xy(r, c)
        rows.append(
            dict(
                mine=mine.name,
                status="observed",
                east_m=x,
                north_m=y,
                slope_deg=slope[r, c],
                curvature_abs_m_inv=curv[r, c],
                snr=ties.snr[i],
                ux_ncc_raw_m=ties.ux[i],
                ux_ncc_m=ux,
                uy_ncc_raw_m=ties.uy[i],
                uy_ncc_m=uy,
                uz_ncc_raw_m=ties.uz_ncc[i],
                ux_model_m=field.ux[r, c],
                uy_model_m=field.uy[r, c],
                vector_error_m=np.hypot(field.ux[r, c] - ux, field.uy[r, c] - uy),
            )
        )
    return rows or [dict(mine=mine.name, status="no_qualifying_vectors")]


def stratified(mine, scene, pred, method, geom=None):
    _, slope, _, psi = geomorphology(scene) if geom is None else geom
    err = mine.obs - pred
    valid = mine.evaluation & np.isfinite(err)

    def bins(x, edges, key):
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = valid & (x >= lo) & (x < hi)
            e = err[mask]
            rows.append(
                dict(
                    mine=mine.name,
                    method=method,
                    **{key + "_min_deg": lo, key + "_max_deg": hi},
                    n=len(e),
                    bias_m=e.mean() if len(e) else np.nan,
                    rmse_m=np.mean(e**2) ** 0.5 if len(e) else np.nan,
                    mae_m=abs(e).mean() if len(e) else np.nan,
                )
            )
        return rows

    return bins(psi, np.arange(0, 361, 30), "psi"), bins(
        slope, [0, 5, 10, 15, 20, 25, np.inf], "slope"
    )


def los_vector(orbit):
    inc, head = np.deg2rad(ORBITS[orbit])
    return np.array(
        [-np.sin(inc) * np.cos(head), np.sin(inc) * np.sin(head), np.cos(inc)]
    )


def aliasing(mine, theta, c_t=0.08):
    grid = Grid.cover(mine.grid.bounds, 20)
    labels = resample(mine.labels, mine.grid, grid, True)
    count = np.bincount(labels.ravel())
    if len(count) < 2:
        raise ValueError("No active panel on 20 m grid")
    panel = labels == (np.argmax(count[1:]) + 1)
    roi = ndi.find_objects(ndi.binary_dilation(panel, iterations=40).astype(int))[0]
    panel = panel[roi]
    z, h = [resample(a, mine.grid, grid)[roi] for a in (mine.z1, mine.H)]
    rr, cc = np.indices(panel.shape)
    coords = np.column_stack((cc[panel], -rr[panel])) * 20
    axis = np.linalg.eigh(np.cov(coords.T))[1][:, -1]
    if axis[0] < 0:
        axis = -axis
    distance = (cc * axis[0] - rr * axis[1]) * 20
    distance -= distance[panel].min()
    length = distance[panel].max()
    support = (ndi.distance_transform_edt(~panel) * 20 <= 350) & np.isfinite(z)
    rows = []
    for speed in (4, 6, 8, 10, 12, 15, 18):
        fields = []
        for t in (length / (2 * speed), length / (2 * speed) + 12):
            age = np.maximum(t - distance / speed, 0.0)
            weight = -np.expm1(-c_t * age)
            f = Scene(z, h, panel, 20, source_weight=weight).forward(theta)
            fields.append(np.array([f.ux, f.uy, -f.w]))
        diff = fields[1] - fields[0]
        for orbit in ORBITS:
            look = los_vector(orbit)
            los = np.einsum("i,ijk->jk", look, diff)
            vertical_error = los / look[2] - diff[2]
            for band, wave in (("C", 0.0555), ("L", 0.236)):
                phase = los * (4 * np.pi / wave)
                # A supported pixel aliases if either supported east/south neighbour jumps by pi.
                ew = support[:, :-1] & support[:, 1:]
                ns = support[:-1, :] & support[1:, :]
                flag = np.zeros(panel.shape, bool)
                domain = flag.copy()
                domain[:, :-1] |= ew
                domain[:-1, :] |= ns
                flag[:, :-1] |= ew & (abs(np.diff(phase, axis=1)) > np.pi)
                flag[:-1, :] |= ns & (abs(np.diff(phase, axis=0)) > np.pi)
                rows.append(
                    dict(
                        mine=mine.name,
                        v_adv_m_day=speed,
                        orbit=orbit,
                        band=band,
                        wavelength_m=wave,
                        revisit_days=12,
                        knothe_per_day=c_t,
                        dx_m=20,
                        n=int(domain.sum()),
                        alias_fraction=flag[domain].mean(),
                        vertical_bias_m=vertical_error[domain].mean(),
                        vertical_rmse_m=np.mean(vertical_error[domain] ** 2) ** 0.5,
                    )
                )
    return rows


EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
_public_tokens = {}


def signed_asset(url):
    if not (urlsplit(url).hostname or "").endswith(".blob.core.windows.net"):
        return url
    url = url.split("?", 1)[0]
    try:
        from planetary_computer import sign
    except ImportError:
        # Same public Azure SAS endpoint as the SDK. Credentials stay in memory.
        uri = urlsplit(url)
        account = uri.hostname.split(".")[0]
        container = uri.path.split("/")[1]
        key = (account, container)
        expires, token = _public_tokens.get(key, (0, ""))
        if expires - time.time() < 120:
            response = requests.get(
                f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{account}/{container}",
                timeout=(10, 30),
            )
            response.raise_for_status()
            data = response.json()
            expires = datetime.fromisoformat(
                data["msft:expiry"].replace("Z", "+00:00")
            ).timestamp()
            token = data["token"]
            _public_tokens[key] = expires, token
        return url + "?" + token.lstrip("?")
    return sign(url)


def catalog_items(catalog, collection, bbox, year, query):
    spec = dict(
        collections=[collection],
        bbox=list(bbox),
        datetime=f"{year}-07-01T00:00:00Z/{year}-08-31T23:59:59Z",
    )
    if query:
        spec["query"] = query
    if catalog is not None and not isinstance(catalog, str):
        yield from catalog.search(**spec).items()
        return
    # Public GET search supports pagination without the optional Python SDKs.
    url = (catalog or STAC_URL) + "/search"
    params = dict(
        collections=collection,
        bbox=",".join(map(str, bbox)),
        datetime=spec["datetime"],
        limit=100,
    )
    if query:
        params["query"] = json.dumps(query)
    seen = set()
    while url:
        with requests.get(url, params=params, timeout=(10, 45)) as response:
            response.raise_for_status()
            page = response.json()
        for f in page["features"]:
            if f["id"] not in seen:
                seen.add(f["id"])
                yield SimpleNamespace(
                    id=f["id"],
                    properties=f["properties"],
                    assets={
                        key: SimpleNamespace(href=v["href"], metadata=v)
                        for key, v in f["assets"].items()
                    },
                )
        next_url = next(
            (link["href"] for link in page["links"] if link["rel"] == "next"), None
        )
        if next_url == url:
            raise ValueError("Non-advancing STAC GET cursor")
        url, params = next_url, None


@contextmanager
def range_dataset(href):
    """Expose a seekable HTTPS COG to GDAL using bounded HTTP range requests."""
    chunk_size = 512 * 1024
    with requests.Session() as session:
        with session.get(
            href,
            headers={"Range": f"bytes=0-{chunk_size - 1}"},
            stream=True,
            timeout=(10, 45),
        ) as resp:
            resp.raise_for_status()
            if resp.status_code != 206:
                raise OSError("Asset server did not support byte ranges")
            size = int(resp.headers["Content-Range"].rsplit("/", 1)[1])
            first = resp.content
            count = min(size, chunk_size)
            if (
                resp.headers["Content-Range"] != f"bytes 0-{count - 1}/{size}"
                or len(first) != count
            ):
                raise OSError("Invalid initial COG byte range")

        @lru_cache(maxsize=32)
        def block(i):
            if i == 0:
                return first
            start = i * chunk_size
            end = min(size, start + chunk_size) - 1
            with session.get(
                href,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(10, 45),
            ) as res:
                res.raise_for_status()
                if res.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise OSError("Invalid asset byte range")
                data = res.content
                if len(data) != end - start + 1:
                    raise OSError("Incomplete asset byte range")
                return data

        class Reader(io.RawIOBase):
            pos = 0

            def readable(self):
                return True

            def seekable(self):
                return True

            def tell(self):
                return self.pos

            def seek(self, offset, whence=0):
                self.pos = (0, self.pos, size)[whence] + offset
                if self.pos < 0:
                    raise OSError("Negative COG offset")
                return self.pos

            def readinto(self, buf):
                count = max(0, min(len(buf), size - self.pos))
                done = 0
                while done < count:
                    index, offset = divmod(self.pos, chunk_size)
                    n = min(count - done, chunk_size - offset)
                    buf[done : done + n] = block(index)[offset : offset + n]
                    self.pos += n
                    done += n
                return count

        def opener(path, mode="rb"):
            if Path(path).name != "asset.tif":
                raise FileNotFoundError(path)
            return io.BufferedReader(Reader())

        with rio.open("asset.tif", opener=opener) as ds:
            yield ds


def error_kind(exc):
    cause = exc.__cause__ or exc
    status = getattr(getattr(cause, "response", None), "status_code", None)
    return f"{type(cause).__name__}:HTTP_{status}" if status else type(cause).__name__


def read_asset(item, band, grid):

    for attempt in range(3):
        try:
            href = signed_asset(item.assets[band].href)
            with (
                rio.Env(
                    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                    GDAL_HTTP_TIMEOUT="45",
                    GDAL_HTTP_MAX_RETRY="2",
                ),
                (
                    range_dataset(href)
                    if os.name == "nt" or attempt == 2
                    else rio.open(href)
                ) as ds,
            ):
                with WarpedVRT(
                    ds,
                    crs=CRS,
                    transform=grid.transform,
                    height=grid.shape[0],
                    width=grid.shape[1],
                    dtype="float32",
                    nodata=np.nan,
                    resampling=Resampling.nearest
                    if band == "SCL"
                    else Resampling.average,
                ) as vrt:
                    return vrt.read(1, masked=True).filled(np.nan)
        except (OSError, requests.RequestException, rio.errors.RasterioError) as exc:
            if attempt == 2:
                raise RuntimeError(f"{item.id}/{band}: {error_kind(exc)}") from exc
            time.sleep(2**attempt)


@contextmanager
def native_asset(item, key):
    href = signed_asset(item.assets[key].href)
    if href.startswith("s3://"):
        bucket, path = href[5:].split("/", 1)
        href = f"https://{bucket}.s3.amazonaws.com/{path}"
    with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="20"):
        opener = (
            range_dataset
            if os.name == "nt" and href.startswith("https://")
            else rio.open
        )
        with opener(href) as ds:
            yield ds


def native_window(item, key, grid):
    from rasterio.windows import Window, from_bounds

    with native_asset(item, key) as ds:
        bounds = transform_bounds(CRS, ds.crs, *grid.bounds)
        window = from_bounds(*bounds, transform=ds.transform)
        col, row = np.floor((window.col_off, window.row_off)).astype(int) - 2
        end_col, end_row = (
            np.ceil(
                (window.col_off + window.width, window.row_off + window.height)
            ).astype(int)
            + 2
        )
        window = Window(col, row, end_col - col, end_row - row)
        # Include uncovered tile-edge area in the target fraction denominator.
        a = np.full((end_row - row, end_col - col), np.nan, dtype="float32")
        x0, x1 = max(0, col), min(end_col, ds.width)
        y0, y1 = max(0, row), min(end_row, ds.height)
        if x0 < x1 and y0 < y1:
            a[y0 - row : y1 - row, x0 - col : x1 - col] = ds.read(
                1, window=((y0, y1), (x0, x1)), masked=True, out_dtype="float32"
            ).filled(np.nan)
        return a, ds.window_transform(window), ds.crs


def optical_reflectance(item, key, grid, scl):
    dn, transform, crs = native_window(item, key, grid)
    classes = np.zeros(dn.shape, dtype="uint8")
    reproject(
        scl[0],
        classes,
        src_transform=scl[1],
        src_crs=scl[2],
        src_nodata=np.nan,
        dst_transform=transform,
        dst_crs=crs,
        dst_nodata=0,
        resampling=Resampling.nearest,
    )
    valid = np.isin(classes, (4, 5)) & np.isfinite(dn) & (dn > 0)
    asset = item.assets[key]
    meta = getattr(asset, "metadata", getattr(asset, "extra_fields", {}))
    band = (meta.get("raster:bands") or [{}])[0]
    baseline = float(item.properties.get("s2:processing_baseline", 0))
    offset = band.get("offset", -0.1 if baseline >= 4 else 0)
    if item.properties.get("earthsearch:boa_offset_applied", False):
        offset = 0
    reflectance = dn * band.get("scale", 0.0001) + offset

    def average(a):
        out = np.zeros(grid.shape, "float32")
        reproject(
            a,
            out,
            src_transform=transform,
            src_crs=crs,
            dst_transform=grid.transform,
            dst_crs=CRS,
            resampling=Resampling.average,
        )
        return out

    fraction = average(valid.astype("float32"))
    numerator = average(np.where(valid, reflectance, 0))
    return np.divide(
        numerator, fraction, out=np.full_like(fraction, np.nan), where=fraction >= 0.85
    )


def scene_values(item, grid, scene, optical):
    if optical:
        aws = "scl" in item.assets
        scl = native_window(item, "scl" if aws else "SCL", grid)
        if not np.isin(scl[0], (4, 5)).any():
            return [np.full(grid.shape, np.nan, dtype="float32") for _ in range(2)]
        nir = optical_reflectance(item, "nir" if aws else "B08", grid, scl)
        result = []
        for band in ("swir16", "red") if aws else ("B11", "B04"):
            other = optical_reflectance(item, band, grid, scl)
            denom = nir + other
            result.append(
                np.divide(
                    nir - other,
                    denom,
                    out=np.full_like(nir, np.nan),
                    where=(denom > 0) & (nir >= 0) & (other >= 0),
                )
            )
        return result
    orbit = item.properties["sat:orbit_state"]
    look = los_vector(orbit)
    inc = np.deg2rad(ORBITS[orbit][0])
    toward_sensor = (scene.gx * look[0] + scene.gy * look[1]) / np.sin(inc)
    visible = (toward_sensor > -np.tan(inc)) & (toward_sensor < 1 / np.tan(inc))
    values = []
    for band in ("vv", "vh"):
        power = read_asset(item, band, grid)
        values.append(10 * np.log10(np.where(visible & (power > 0), power, np.nan)))
    return values


def seasonal(catalog, grid, scene, name, year, optical, cache, track=None):
    collection = "sentinel-2-l2a" if optical else "sentinel-1-rtc"
    bbox = transform_bounds(CRS, "EPSG:4326", *grid.bounds)
    query = {"eo:cloud_cover": {"lt": 15}} if optical else {}
    if track is not None:
        query.update(
            {
                "sat:relative_orbit": {"eq": track[0]},
                "sat:orbit_state": {"eq": track[1]},
            }
        )
    signature = sha256(
        repr(("native_scl_085_v1", grid.bounds, grid.shape, grid.dx, query)).encode()
    )
    if not optical:
        signature.update(np.ascontiguousarray(scene.z).view(np.uint8))
    root = (
        Path(cache)
        / ("s2_composites" if optical else "rtc_composites")
        / name
        / signature.hexdigest()
    )
    composite = root / f"{year}.npz"
    if composite.is_file():
        try:
            with np.load(composite, allow_pickle=False) as archive:
                groups = {}
                for i, (key, ids) in enumerate(json.loads(archive["manifest"].item())):
                    groups[tuple(key) if isinstance(key, list) else key] = (
                        archive[f"group{i}"],
                        ids,
                    )
                return groups, json.loads(archive["failures"].item())
        except (OSError, ValueError, KeyError, BadZipFile, EOFError):
            LOG.warning(
                "Rebuilding damaged %s seasonal composite for %s", collection, year
            )

    catalogs = (
        [catalog]
        if catalog is not None
        else ([EARTH_SEARCH, STAC_URL] if optical else [STAC_URL])
    )
    errors = []
    for endpoint in catalogs:
        try:
            items = sorted(
                catalog_items(endpoint, collection, bbox, year, query),
                key=lambda item: item.id,
            )
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            OSError,
            RuntimeError,
        ) as exc:
            errors.append(
                f"catalog:{endpoint if isinstance(endpoint, str) else 'custom'}:{type(exc).__name__}"
            )
            LOG.warning("%s %s %s", collection, year, errors[-1])
            continue

        def read(item):
            try:
                key = (
                    "optical"
                    if optical
                    else (
                        item.properties["sat:relative_orbit"],
                        item.properties["sat:orbit_state"],
                    )
                )
                path = root / "items" / (item.id + ".npz")
                try:
                    with np.load(path, allow_pickle=False) as data:
                        values = data["values"]
                        if values.shape != (2, *grid.shape):
                            raise ValueError("Wrong footprint")
                except (OSError, ValueError, KeyError, BadZipFile, EOFError):
                    values = np.stack(scene_values(item, grid, scene, optical))
                    with atomic(path) as tmp:
                        np.savez_compressed(tmp, values=values)
                return key, item.id, values, None
            except (
                requests.RequestException,
                OSError,
                ValueError,
                RuntimeError,
                KeyError,
            ) as exc:
                reason = f"{item.id}:{error_kind(exc)}"
                LOG.warning("Failed %s %s item read %s", collection, year, reason)
                return None, item.id, None, reason

        groups = {}
        item_errors = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            for key, item_id, values, error in pool.map(read, items):
                if error:
                    item_errors.append(error)
                else:
                    groups.setdefault(key, []).append((item_id, values))
        errors.extend(item_errors)
        result = {}
        for key, pairs in groups.items():
            med = np.ma.median(
                np.ma.masked_invalid(np.stack([v for _, v in pairs])), axis=0
            )
            result[key] = (med.filled(np.nan), [i for i, _ in pairs])
        if result:
            # Incomplete seasons remain retryable, with successful item reads cached.
            if not item_errors:
                manifest = [(key, pair[1]) for key, pair in result.items()]
                with atomic(composite) as tmp:
                    np.savez_compressed(
                        tmp,
                        manifest=json.dumps(manifest),
                        failures=json.dumps(errors),
                        **{
                            f"group{i}": pair[0]
                            for i, pair in enumerate(result.values())
                        },
                    )
            return result, errors
    return {}, errors


def matched_bins(eps, exposed, controls, z, scene, pre, post):
    slope = np.degrees(np.arctan(np.hypot(scene.gx, scene.gy)))
    aspect = np.arctan2(scene.gx, scene.gy)
    ridgeness = z - ndi.gaussian_filter(nearest_fill(z), 5)
    # Deterministic nearest covariate matching with replacement and a caliper.
    # Physical scales: 30 m elevation, 5 degrees slope, 5 m local relief.
    cov = np.stack(
        (z / 30, slope / 5, np.sin(aspect), np.cos(aspect), ridgeness / 5), axis=-1
    )
    valid = np.isfinite(pre).all(0) & np.isfinite(post).all(0) & np.isfinite(cov).all(2)
    ref = np.flatnonzero(controls & valid & (ridgeness > 0))
    tree = cKDTree(cov.reshape(-1, 5)[ref]) if len(ref) else None
    delta = (post - pre).reshape(2, -1)
    for name, mask in (
        ("compressional", eps < -1),
        ("neutral", (eps >= -1) & (eps < 1)),
        ("moderate", (eps >= 1) & (eps <= 3)),
        ("severe", eps > 3),
    ):
        ids = np.flatnonzero(exposed & mask & valid)
        n = len(ids)
        if n and tree is not None:
            dist, idx = tree.query(cov.reshape(-1, 5)[ids], distance_upper_bound=2.0)
            keep = np.isfinite(dist)
            ids, matched = ids[keep], ref[idx[keep]]
        else:
            ids = matched = np.array([], dtype=int)
        a, b = [
            (delta[:, i].mean(1) if len(i) else np.full(2, np.nan))
            for i in (ids, matched)
        ]
        yield name, n, len(ids), len(np.unique(matched)), a, b


def satellite(mine, theta, cache):
    catalog = None
    grid = Grid.cover(mine.grid.bounds, 20)
    z, h = (resample(a, mine.grid, grid) for a in (mine.z1, mine.H))
    controls = resample(mine.unmined, mine.grid, grid, True).astype(bool)
    other = unary_union(
        [shape(p["geometry"]) for p in mine.panels if p["owner"] != mine.name]
    )
    isolated = ~near_grid(grid, other, 750)
    rows, provenance = [], []
    for yr in range(2017, 2025):
        cohort = [
            shape(p["geometry"])
            for p in mine.panels
            if p["owner"] == mine.name and p["year"] == yr
        ]
        if not cohort:
            continue
        labels = grid.burn([(geom, i + 1) for i, geom in enumerate(cohort)], "int32")
        scene = Scene(z, h, labels, 20)
        field = scene.forward(theta)
        eps = strain(field.ux, field.uy, 20)[-1] * 1000
        for optical in (True, False):
            sensor = "sentinel-2-l2a" if optical else "sentinel-1-rtc"
            seasons = []
            failures = []
            for when in (yr - 1, yr + 1):
                composites, failed = seasonal(
                    catalog, grid, scene, mine.name, when, optical, cache
                )
                seasons.append(composites)
                failures.extend(failed)
                provenance.append(
                    dict(
                        mine=mine.name,
                        cohort=yr,
                        year=when,
                        sensor=sensor,
                        items=[i for _, ids in composites.values() for i in ids],
                        failed=failed,
                    )
                )
            pre, post = seasons
            tracks = sorted(set(pre) & set(post))
            meta = dict(
                mine=mine.name,
                year_completed=yr,
                pre_year=yr - 1,
                post_year=yr + 1,
                sensor=sensor,
            )
            if not tracks:
                rows.append(
                    dict(
                        **meta,
                        status="read_or_catalog_error"
                        if failures
                        else "no_paired_observations",
                    )
                )
            for track in tracks:
                for group, n, k, unique, a, b in matched_bins(
                    eps,
                    (labels > 0) & isolated,
                    controls,
                    z,
                    scene,
                    pre[track][0],
                    post[track][0],
                ):
                    row = dict(
                        **meta,
                        track=str(track),
                        strain_bin=group,
                        n_eligible=n,
                        n_matched=k,
                        n_unique_controls=unique,
                        status="observed" if k else "no_matches",
                    )
                    for i, key in enumerate(
                        ("NDMI", "NDVI") if optical else ("VV_dB", "VH_dB")
                    ):
                        row["delta_" + key] = a[i]
                        row["control_delta_" + key] = b[i]
                        row["paired_difference_" + key] = a[i] - b[i]
                    rows.append(row)
    return rows, provenance
