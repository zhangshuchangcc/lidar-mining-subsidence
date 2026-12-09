"""PASDA and 3DEP acquisition, survey alignment and mine-isolated analysis grids."""

import json
import logging
import os
import re
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import rasterio as rio
import requests
from affine import Affine
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator
from shapely import dwithin, make_valid, points
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import GroupKFold

from .physics_models import gradient

LOG = logging.getLogger(__name__)
US_SURVEY_FT = 1200.0 / 3937.0
MINES = ("Enlow Fork", "Bailey", "Cumberland", "Emerald", "Monongalia")
CRS = "EPSG:26917"
PASDA = "https://mapservices.pasda.psu.edu/server/rest/services/pasda/"
TILES = (
    "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/"
    "PA_WesternPA_2019_D20/0_file_download_links.txt"
)
CONTACTS = (("Pcc", "Pm", 0), ("Pm", "PPw", 105), ("PPw", "Pw", 152), ("Pw", "Pg", 225))


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    try:
        yield Path(tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


class Cache:
    def __init__(self, root):
        self.root = Path(root)
        self.requests = {}

    def fetch(self, url, params=None):
        key = sha256(json.dumps([url, params], sort_keys=True).encode()).hexdigest()
        suffix = ".json" if params else Path(urlsplit(url).path).suffix.lower()
        path = self.root / "http" / key[:2] / (key + suffix)
        self.requests[key] = dict(
            url=url, params=params, path=str(path.relative_to(self.root))
        )
        if path.exists():
            return path
        for attempt in range(5):
            try:
                with (
                    atomic(path) as tmp,
                    requests.get(
                        url, params=params, stream=True, timeout=(15, 120)
                    ) as res,
                ):
                    res.raise_for_status()
                    with tmp.open("wb") as f:
                        for chunk in res.iter_content(1024 * 1024):
                            f.write(chunk)
                    length = res.headers.get("Content-Length")
                    if (
                        length
                        and not res.headers.get("Content-Encoding")
                        and tmp.stat().st_size != int(length)
                    ):
                        raise ValueError("Incomplete HTTP response")
                    if not tmp.stat().st_size:
                        raise ValueError("Empty response")
                    if suffix == ".json":
                        data = json.loads(tmp.read_bytes())
                        if "error" in data:
                            raise ValueError(str(data["error"]))
                    elif suffix == ".zip":
                        with zipfile.ZipFile(tmp) as archive:
                            if not archive.namelist() or archive.testzip() is not None:
                                raise ValueError("Empty or damaged DEM archive")
                    elif suffix == ".tif":
                        with rio.open(tmp) as ds:
                            ds.read(
                                1,
                                window=(
                                    (ds.height - 1, ds.height),
                                    (ds.width - 1, ds.width),
                                ),
                            )
                return path
            except (
                requests.RequestException,
                ValueError,
                OSError,
                zipfile.BadZipFile,
            ) as exc:
                if attempt == 4:
                    raise
                LOG.warning("Retry %s %s: %s", attempt + 1, url, exc)
                time.sleep(2**attempt)

    def query(self, service, layer, where="1=1", bounds=None, fields="*"):
        url = f"{PASDA}{service}/MapServer/{layer}/query"
        p = {"where": where}
        if bounds is not None:
            p.update(
                geometry=",".join(map(str, bounds)),
                geometryType="esriGeometryEnvelope",
                inSR=26917,
                spatialRel="esriSpatialRelIntersects",
            )
        ids = json.loads(
            self.fetch(url, dict(p, f="json", returnIdsOnly="true")).read_bytes()
        )
        oid = ids["objectIdFieldName"]
        records = []

        def batch(group):
            spec = dict(
                f="geojson",
                objectIds=",".join(map(str, group)),
                outSR=26917,
                outFields=fields
                if fields == "*"
                else ",".join(dict.fromkeys([*fields.split(","), oid])),
                returnGeometry="true",
            )
            data = json.loads(self.fetch(url, spec).read_bytes())
            features = data["features"]
            crs = data.get("crs", {}).get("properties", {}).get("name", "")
            if features and not crs.endswith("26917"):
                raise ValueError(f"Unexpected ArcGIS output CRS: {crs}")
            if {f["properties"][oid] for f in features} != set(group):
                if len(group) == 1:
                    raise ValueError(f"Missing ArcGIS feature {group} from {url}")
                k = len(group) // 2
                return batch(group[:k]) + batch(group[k:])
            for f in features:
                if f["geometry"] is None:
                    raise ValueError(f"Missing geometry in {url} id {f['id']}")
                f["geom"] = make_valid(shape(f.pop("geometry")))
            return features

        all_ids = sorted(ids.get("objectIds") or [])
        for i in range(0, len(all_ids), 100):
            records.extend(batch(all_ids[i : i + 100]))
        return records

    def tiles(self, urls):
        with ThreadPoolExecutor(max_workers=6) as pool:
            return list(pool.map(self.fetch, sorted(set(urls))))


@dataclass(frozen=True)
class Grid:
    left: float
    top: float
    dx: float
    shape: tuple

    @classmethod
    def cover(cls, bounds, dx, pad=0):
        x, y, X, Y = bounds
        left, bottom = np.floor((np.array([x, y]) - pad) / dx) * dx
        right, top = np.ceil((np.array([X, Y]) + pad) / dx) * dx
        return cls(
            left, top, dx, (round((top - bottom) / dx), round((right - left) / dx))
        )

    @property
    def bounds(self):
        return (
            self.left,
            self.top - self.dx * self.shape[0],
            self.left + self.dx * self.shape[1],
            self.top,
        )

    @property
    def transform(self):
        return Affine(self.dx, 0, self.left, 0, -self.dx, self.top)

    def xy(self, r, c):
        return self.left + (c + 0.5) * self.dx, self.top - (r + 0.5) * self.dx

    def burn(self, pairs, dtype="uint8", touched=False):
        pairs = list(pairs)
        if not pairs:
            return np.zeros(self.shape, dtype)
        return rasterize(
            pairs,
            out_shape=self.shape,
            transform=self.transform,
            all_touched=touched,
            dtype=dtype,
        )


def near_grid(grid, geom, distance):
    """Exact centre-point distances, including boundaries. Refine only the buffer rim."""
    if geom.is_empty:
        return np.zeros(grid.shape, bool)
    poly = geom.buffer(distance, quad_segs=24) if distance else geom
    inside = grid.burn([(poly, 1)]).astype(bool)
    # Maximum chord sagitta for 24 segments/quadrant is < 0.001*distance.
    rim = poly.boundary.buffer(grid.dx * 1.5 + 0.001 * distance)
    r, c = np.nonzero(grid.burn([(rim, 1)], touched=True))
    inside[r, c] = dwithin(geom, points(*grid.xy(r, c)), distance)
    return inside


def owner(f):
    name = str(f["properties"].get("MINE_NAME") or "").strip().casefold()
    if name == "monongalia county mine":
        return "Monongalia"
    return next((m for m in MINES if m.casefold() == name), name)


def year(f):
    return int(f["properties"].get("YEAR_COMPL") or 0)


def active(f, mine):
    return owner(f) == mine and 2008 <= year(f) <= 2018


def union(features):
    return unary_union([f["geom"] for f in features])


def mask_geometry(grid, panels, mined, mine):
    relevant = box(*grid.bounds).buffer(755)
    panels = [p for p in panels if relevant.intersects(p["geom"])]

    def near(condition, radius):
        return near_grid(grid, union(p for p in panels if condition(p)), radius)

    exterior = ~near(lambda p: True, 600) & ~near_grid(grid, union(mined), 0)
    evaluation = (
        near(lambda p: active(p, mine), 350)
        & ~near(lambda p: owner(p) != mine, 750)
        & ~near(lambda p: 2005 <= year(p) <= 2007 or year(p) >= 2019, 450)
    )
    control = near(lambda p: owner(p) == mine and 0 < year(p) <= 2004, 0)
    control &= ~near(lambda p: year(p) >= 2005, 500)
    return exterior, evaluation, control


def datum_masks(grid, z1, z2, masks, plane=None):
    exterior, evaluation, control = masks
    raw = z2 - z1
    gx, gy = gradient(z1, grid.dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    valid = np.isfinite(raw) & np.isfinite(slope)
    exterior = exterior & valid & (slope < 32) & (abs(raw) < 2.5)
    if plane is None:
        ids = np.flatnonzero(exterior)
        if len(ids) < 6:
            raise ValueError("Insufficient unmined exterior datum pixels")
        rng = np.random.default_rng(2026)
        ids = np.sort(rng.choice(ids, min(len(ids), 200000), replace=False))
        r, c = np.unravel_index(ids, grid.shape)
        x, y = grid.xy(r, c)
        xc, yc = x.mean(), y.mean()
        coord = np.column_stack((x - xc, y - yc)) / 1000
        if np.linalg.matrix_rank(coord) < 2:
            raise ValueError("Collinear datum samples")
        model = HuberRegressor(alpha=0, max_iter=500).fit(coord, raw.flat[ids])
        plane = (model.intercept_, *(model.coef_ / 1000), xc, yc)
    c0, cx, cy, xc, yc = plane
    yrow, xcol = np.ogrid[: grid.shape[0], : grid.shape[1]]
    x, y = grid.xy(yrow, xcol)
    obs = (raw - (c0 + cx * (x - xc) + cy * (y - yc))).astype("float32")
    return obs, exterior, evaluation & valid & (slope < 38), control & valid, plane


def tile_paths(paths):
    for path in paths:
        if path.suffix != ".zip":
            yield str(path.resolve())
            continue
        with zipfile.ZipFile(path) as z:
            rasters = [
                s
                for s in z.namelist()
                if s.lower().endswith((".tif", ".img", ".dem", ".asc", "/hdr.adf"))
            ]
            if len(rasters) != 1:
                raise ValueError(f"Ambiguous PAMAP DEM members: {rasters}")
            # PAMAP TIFFs can store the IFD at EOF. Unpack once to avoid repeated
            # full-stream inflation during random GDAL block reads. Keep sidecars.
            root = path.with_suffix(".native").resolve()
            for member in z.infolist():
                target = (root / member.filename).resolve()
                if not target.is_relative_to(root):
                    raise ValueError("Invalid member path in DEM archive")
                if member.is_dir() or (
                    target.is_file() and target.stat().st_size == member.file_size
                ):
                    continue
                with (
                    atomic(target) as tmp,
                    z.open(member) as src,
                    tmp.open("wb") as dst,
                ):
                    shutil.copyfileobj(src, dst, 1024 * 1024)
        yield str(root / rasters[0])


def mosaic(paths, grid, native_crs, factor):
    """Build a native virtual mosaic before area averaging; preserve nodata across tile edges."""
    entries = []
    for path in tile_paths(paths):
        with rio.open(path) as ds:
            crs = ds.crs
            # Compound NAVD88 WKT may include a vertical unit; use horizontal CRS explicitly.
            if crs and crs.to_epsg() != int(native_crs.split(":")[1]):
                from pyproj import CRS as Projection

                projection = Projection(crs)
                horizontal = (
                    projection.sub_crs_list[0] if projection.is_compound else projection
                )
                if not horizontal.equals(
                    Projection(native_crs), ignore_axis_order=True
                ):
                    raise ValueError(f"Unexpected source CRS {crs} for {path}")
            entries.append((path, ds.transform, ds.width, ds.height, ds.nodata))
    if not entries:
        raise ValueError(f"No DEM tiles for {grid.bounds}")
    res = entries[0][1].a
    left = min(t.c for _, t, _, _, _ in entries)
    top = max(t.f for _, t, _, _, _ in entries)
    dims = [
        (p, (t.c - left) / res, (top - t.f) / res, w, h, nd)
        for p, t, w, h, nd in entries
    ]
    width = int(np.ceil(max(c + w for _, c, _, w, _, _ in dims)))
    height = int(np.ceil(max(r + h for _, _, r, _, h, _ in dims)))
    root = ET.Element("VRTDataset", rasterXSize=str(width), rasterYSize=str(height))
    ET.SubElement(root, "SRS").text = native_crs
    ET.SubElement(root, "GeoTransform").text = f"{left},{res},0,{top},0,{-res}"
    band = ET.SubElement(root, "VRTRasterBand", dataType="Float32", band="1")
    ET.SubElement(band, "NoDataValue").text = "nan"
    for (path, c, r, w, h, nd), (_, t, _, _, _) in zip(dims, entries):
        if not np.allclose((t.a, t.b, t.d, t.e), (res, 0, 0, -res), rtol=1e-5):
            raise ValueError("DEM tiles have inconsistent resolutions or rotated axes")
        node = ET.SubElement(band, "ComplexSource")
        ET.SubElement(node, "SourceFilename", relativeToVRT="0").text = path
        ET.SubElement(node, "SourceBand").text = "1"
        ET.SubElement(node, "SrcRect", xOff="0", yOff="0", xSize=str(w), ySize=str(h))
        ET.SubElement(
            node, "DstRect", xOff=str(c), yOff=str(r), xSize=str(w), ySize=str(h)
        )
        if nd is not None:
            ET.SubElement(node, "NODATA").text = str(nd)
    out = np.full(grid.shape, np.nan, dtype="float32")
    with rio.MemoryFile(ET.tostring(root), ext=".vrt") as mem, mem.open() as ds:
        reproject(
            rio.band(ds, 1),
            out,
            dst_transform=grid.transform,
            dst_crs=CRS,
            dst_nodata=np.nan,
            resampling=Resampling.average,
        )
    out *= factor
    return out


def dem_pair(cache, grid, manifest):
    frame = box(*grid.bounds)
    urls = []
    for url in manifest:
        m = re.search(r"_17_x(\d+)y(\d+)_", url)
        if m:
            x, y = [int(v) * 10000 for v in m.groups()]
            if frame.intersects(box(x - 6, y - 10006, x + 10006, y + 6)):
                urls.append(url)
    old = cache.query("PAMAP_TileIndexSouth", 0, bounds=grid.bounds, fields="FTPDEM")
    pamap = [p["properties"]["FTPDEM"] for p in old]
    pamap = [u for u in pamap if u and "/2006/" in u]
    return (
        mosaic(cache.tiles(pamap), grid, "EPSG:2272", US_SURVEY_FT),
        mosaic(cache.tiles(urls), grid, CRS, 1.0),
    )


def line_parts(geom):
    if geom.geom_type in ("LineString", "LinearRing"):
        yield geom
    elif hasattr(geom, "geoms"):
        for part in geom.geoms:
            yield from line_parts(part)


def seam_samples(cache, bounds, surfaces):
    records = cache.query(
        "DCNR2", 11, "MAP_SYMBOL IN ('Pcc','Pm','PPw','Pw','Pg')", bounds, "MAP_SYMBOL"
    )
    region = box(*bounds)
    units = {
        symbol: union(f for f in records if f["properties"]["MAP_SYMBOL"] == symbol)
        for symbol in ("Pcc", "Pm", "PPw", "Pw", "Pg")
    }

    def site(pt):
        candidates = []
        for idx, grid, z1, exterior, footprint in surfaces:
            c = int(np.floor((pt.x - grid.left) / grid.dx))
            r = int(np.floor((grid.top - pt.y) / grid.dx))
            if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]:
                candidates.append((footprint.distance(pt), idx, z1, exterior, r, c))
        if candidates:
            _, idx, z1, exterior, r, c = min(candidates, key=lambda site: site[:2])
            return idx, z1[r, c], exterior[r, c]

    samples = []
    for lower, upper, height in CONTACTS:
        if units[lower].is_empty or units[upper].is_empty:
            continue
        shared = (
            units[lower]
            .boundary.intersection(units[upper].boundary)
            .intersection(region)
        )
        for line in line_parts(shared):
            for pos in np.arange(min(line.length / 2, 75), line.length, 150):
                pt = line.interpolate(pos)
                sample = site(pt)
                if sample is not None:
                    idx, elevation, exterior = sample
                    if exterior and np.isfinite(elevation):
                        samples.append((pt.x, pt.y, float(elevation) - height, 0, idx))
    portals = cache.query(
        "DEP2",
        14,
        "ELEVATION > 100 AND ELEVATION < 1400",
        bounds,
        "ELEVATION,COAL_SEAM",
    )
    for p in portals:
        seam = str(p["properties"].get("COAL_SEAM") or "").strip().lower()
        if seam and "pitt" not in seam:
            continue
        pt = p["geom"]
        sample = site(pt)
        if sample is not None:
            samples.append(
                (pt.x, pt.y, p["properties"]["ELEVATION"] * US_SURVEY_FT, 1, sample[0])
            )
    return np.asarray(samples, dtype=float)


def fit_seam(samples):
    """Thin-plate spline with an affine trend; independently hold out 2 km blocks."""
    if samples.ndim != 2 or len(samples) < 8 or not np.any(samples[:, 3] == 0):
        raise ValueError("Insufficient stratigraphic contact observations")
    # Spatial median aggregation prevents densely digitized contacts dominating the fit.
    _, inv = np.unique(
        np.column_stack((np.floor(samples[:, :2] / 200), samples[:, 3])),
        axis=0,
        return_inverse=True,
    )
    order = np.argsort(inv, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(inv[order])) + 1)
    obs = np.stack([np.median(samples[g], axis=0) for g in groups])
    xy, z = obs[:, :2] / 1000, obs[:, 2]
    _, blocks = np.unique(np.floor(xy / 2), axis=0, return_inverse=True)
    k = min(5, len(np.unique(blocks)))
    if k < 2:
        raise ValueError("Need multiple spatial blocks for seam cross-validation")

    def fit(i):
        return RBFInterpolator(
            xy[i],
            z[i],
            kernel="thin_plate_spline",
            degree=1,
            smoothing=0.15,
            neighbors=min(len(i), 100),
        )

    pred = np.empty_like(z)
    for train, test in GroupKFold(k).split(xy, groups=blocks):
        pred[test] = fit(train)(xy[test])
    contact = obs[:, 3] == 0
    report = dict(
        n_contact=int(contact.sum()),
        n_portal=int((~contact).sum()),
        folds=k,
        support="contacts_and_portals" if (~contact).any() else "contacts_only",
        raw_contacts=int((samples[:, 3] == 0).sum()),
        raw_portals=int((samples[:, 3] == 1).sum()),
        contact_holdout_rmse_m=float(np.mean((pred[contact] - z[contact]) ** 2) ** 0.5),
        holdout_rmse_m=float(np.mean((pred - z) ** 2) ** 0.5),
    )
    LOG.info("Regional seam spatial cross-validation %s", report)
    return fit(np.arange(len(obs))), report


def seam_grid(model, grid):
    # The regional surface has contact support at hectometre scales.
    stride = max(1, round(100 / grid.dx))
    axes = [np.unique(np.r_[np.arange(0, n, stride), n - 1]) for n in grid.shape]
    r, c = np.meshgrid(*axes, indexing="ij")
    x, y = grid.xy(r, c)
    z = model(np.column_stack((x.ravel(), y.ravel())) / 1000).reshape(r.shape)
    interp = RegularGridInterpolator(axes, z)
    out = np.empty(grid.shape, "float32")
    for i in range(0, len(out), 128):
        out[i : i + 128] = interp(
            tuple(np.ogrid[i : min(i + 128, len(out)), : grid.shape[1]])
        )
    return out


def select_block(grid, labels, slope, valid):
    size = round(3200 / grid.dx)
    if min(grid.shape) < size:
        raise ValueError("Mine too small for a 3.2 km block")
    # Integral images on candidate starts every 100 m, separately rewarding both criteria.
    rows = np.arange(0, grid.shape[0] - size + 1, max(1, round(100 / grid.dx)))
    cols = np.arange(0, grid.shape[1] - size + 1, max(1, round(100 / grid.dx)))
    r, c = np.ix_(rows, cols)

    def counts(a):
        s = np.pad(
            a.astype(np.int32).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32),
            ((1, 0), (1, 0)),
        )
        return s[r + size, c + size] - s[r, c + size] - s[r + size, c] + s[r, c]

    score = counts((labels > 0) & valid).astype(float) * counts((slope >= 18) & valid)
    score[counts(valid) < 0.95 * size**2] = 0
    if score.max() <= 0:
        raise ValueError(
            "No covered high-resolution block with active panels and steep relief"
        )
    i, j = np.unravel_index(score.argmax(), score.shape)
    # Snap to the common 2 m and 5 m lattice, include a source/warping halo.
    x = round((grid.left + cols[j] * grid.dx) / 10) * 10
    y = round((grid.top - rows[i] * grid.dx) / 10) * 10
    return Grid(x - 1000, y + 1000, 2.0, (2600, 2600))


@dataclass
class Mine:
    name: str
    grid: Grid
    z1: np.ndarray
    z2: np.ndarray
    H: np.ndarray
    labels: np.ndarray
    obs: np.ndarray
    exterior: np.ndarray
    evaluation: np.ndarray
    control: np.ndarray
    unmined: np.ndarray
    plane: tuple
    panels: list
    halo: int = 0

    @property
    def core(self):
        h = self.halo
        return (slice(h, -h), slice(h, -h)) if h else (slice(None), slice(None))

    def save(self, path):
        items = {
            key: getattr(self, key)
            for key in (
                "z1",
                "z2",
                "H",
                "labels",
                "obs",
                "exterior",
                "evaluation",
                "control",
                "unmined",
            )
        }
        meta = dict(
            name=self.name,
            grid=vars(self.grid),
            plane=self.plane,
            panels=self.panels,
            halo=self.halo,
        )
        with atomic(path) as tmp:
            np.savez_compressed(tmp, meta=json.dumps(meta), **items)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["meta"].item())
            meta["grid"] = Grid(**meta["grid"])
            return cls(**meta, **{k: data[k] for k in data if k != "meta"})


def acquire(work, cache_dir):
    """Publish a data generation only after every required grid is durable."""
    path = Path(work) / "data" / "active_dataset.json"

    def state(value):
        with atomic(path) as tmp:
            tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")

    state({"status": "building"})
    try:
        _acquire(work, cache_dir)
        hashes = {}
        for name in (*MINES, *(m + "_2m" for m in MINES[:2])):
            h = sha256()
            with (path.parent / (name + ".npz")).open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            hashes[name] = h.hexdigest()
        hashes["seam_samples"] = sha256(
            (path.parent / "seam_samples.npy").read_bytes()
        ).hexdigest()
        state(
            dict(
                status="ready",
                grids_sha256=hashes,
                dataset_id=sha256(
                    json.dumps(hashes, sort_keys=True).encode()
                ).hexdigest(),
            )
        )
    except BaseException:
        state({"status": "incomplete"})
        raise


def _acquire(work, cache_dir):
    cache = Cache(cache_dir)
    panels = cache.query("DEP2", 0, fields="MINE_NAME,YEAR_COMPL,PANEL_ID,PANEL_STAT")
    manifest = cache.fetch(TILES).read_text().splitlines()
    grids, surfaces = {}, []
    staging = Path(work) / "data"
    staging.mkdir(parents=True, exist_ok=True)
    for name in MINES:
        LOG.info("Aligning 2006 and 2019/20 terrain for %s", name)
        scope = [f for f in panels if owner(f) == name and 0 < year(f) <= 2024]
        grid = Grid.cover(union(scope).bounds, 5.0, pad=1200)
        grids[name] = grid
        z1, z2 = dem_pair(cache, grid, manifest)
        for epoch, arr in enumerate((z1, z2), 1):
            with atomic(staging / f"{name}_z{epoch}.npy") as tmp:
                np.save(tmp, arr)
        mined = cache.query("DEP2", 1, bounds=grid.bounds, fields="OBJECTID")
        exterior = mask_geometry(grid, panels, mined, name)[0]
        surfaces.append(
            (
                MINES.index(name),
                grid,
                np.load(staging / f"{name}_z1.npy", mmap_mode="r"),
                exterior,
                union(scope),
            )
        )
    bounds = unary_union([box(*g.bounds) for g in grids.values()]).bounds
    samples = seam_samples(cache, bounds, surfaces)
    with atomic(staging / "seam_samples.npy") as tmp:
        np.save(tmp, samples)
    spline, cv = fit_seam(samples)
    cv.update(
        sample_columns=["x", "y", "z_seam_obs", "source_type", "mine_idx"],
        source_types=["2006_exterior_contact", "portal"],
        mine_index=list(MINES),
        overlap_assignment="nearest mine panel footprint; ties use mine index",
    )
    del surfaces
    with atomic(staging / "seam_cv.json") as tmp:
        tmp.write_text(json.dumps(cv, indent=2))
    for name, grid in grids.items():
        mined = cache.query("DEP2", 1, bounds=grid.bounds, fields="OBJECTID")
        local = [
            f for f in panels if box(*grid.bounds).buffer(755).intersects(f["geom"])
        ]
        active_panels = [f for f in local if active(f, name)]

        def build(g, z1, z2, plane=None, halo=0):
            labels = g.burn(
                [(f["geom"], i + 1) for i, f in enumerate(active_panels)], "int32"
            )
            geom = mask_geometry(g, local, mined, name)
            obs, ext, ev, ctrl, plane = datum_masks(g, z1, z2, geom, plane)
            if not ev.any():
                raise ValueError(f"Empty evaluation mask: {name}")
            depth = np.clip(z1 - seam_grid(spline, g), 90.0, 420.0)
            records = [
                dict(
                    year=year(f),
                    owner=owner(f),
                    geometry=mapping(f["geom"]),
                    panel_id=f["properties"].get("PANEL_ID"),
                )
                for f in local
            ]
            return Mine(
                name,
                g,
                z1,
                z2,
                depth,
                labels,
                obs,
                ext,
                ev,
                ctrl,
                geom[0],
                plane,
                records,
                halo,
            )

        mine = build(
            grid,
            *(np.load(staging / f"{name}_z{i}.npy", mmap_mode="r") for i in (1, 2)),
        )
        mine.save(staging / f"{name}.npz")
        if name in MINES[:2]:
            gx, gy = gradient(mine.z1, grid.dx)
            block = select_block(
                grid,
                mine.labels,
                np.degrees(np.arctan(np.hypot(gx, gy))),
                np.isfinite(mine.obs),
            )
            # Halo can extend beyond the whole-mine ROI; query safeguards for its full bounds.
            local = [
                f
                for f in panels
                if box(*block.bounds).buffer(755).intersects(f["geom"])
            ]
            mined = cache.query("DEP2", 1, bounds=block.bounds, fields="OBJECTID")
            build(block, *dem_pair(cache, block, manifest), mine.plane, 500).save(
                staging / f"{name}_2m.npz"
            )
    with atomic(staging / "source_inventory.json") as tmp:
        tmp.write_text(
            json.dumps(dict(sorted(cache.requests.items())), indent=2), encoding="utf-8"
        )
