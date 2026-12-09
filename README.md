# Repeat airborne LiDAR and longwall subsidence

Reproduction materials for “Decoupling longwall mining subsidence and slope-aspect topographic advection in repeat airborne LiDAR across dissected plateaus”, by Shuchang Zhang and Shaoqi Kong. The five Appalachian mine complexes are Bailey, Cumberland, Emerald, Enlow Fork and Monongalia.

## Recalculate the published numbers

Run commands from the repository root containing this README. The example uses Python's standard library and the archived result tables. It runs offline.

```sh
python examples/check_results.py
```

| Quantity | Reference output |
|---|---:|
| Study panels / panels with steep-rib and bilateral-aspect support | 99 / 96 |
| Pooled vertical RMSE, EL-TGIM / Flat-PIM | 0.3995 / 0.3997 m |
| Five-mine mean absolute rib dipole, advection omitted / linear / two-step | 59.023 / 10.177 / 9.978 mm |
| Fraction of the two-step reduction captured by the linear term | 99.59% |
| Pooled horizontal RMSE at 460 LiDAR scarp ties, EL-TGIM / zero displacement | 0.6940 / 0.6905 m |
| Matched Sentinel-2 / Sentinel-1 pixels from two mines | 39,443 / 155,695 |

The dipole is calculated separately in each mine before taking absolute values and averaging. The row named `Pooled` uses a different aggregation. The two horizontal fields are estimates from predictions and paired-epoch feature tracking. The 460 ties do not establish a five-mine horizontal RMSE gain. Satellite observations cover Bailey and Enlow Fork, with eight optical mine-year cohorts and 32 radar mine/track/year cohorts. The InSAR aliasing envelope is a forward simulation.

## Install and run the offline tests

Use a virtual environment with Python 3.10 or newer. This release was checked with CPython 3.14. The numerical pipeline runs on CPUs. The 3D figure requires a VTK-capable offscreen OpenGL backend. For Figure 2's PDF and PNG export install Chromium, Chrome or Edge. Set `ELTGIM_CHROMIUM` to the executable if automatic discovery fails.

```sh
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell, then run:

```sh
python -m pip install -r requirements.txt
python -m pytest -q
```

The 48 tests cover numerical identities, held-out-fold isolation, regional grid handling, datum correction, registration diagnostics and pipeline resumption. Fixtures use generated grids and mock remote reads. On Windows, choose a short writable working and temporary path or enable long paths for deeply nested analysis caches.

## Rebuild from public observations

The first command downloads and preprocesses both LiDAR epochs and ancillary data, fits the held-out models, runs ablations and multi-sensor validation, and exports the two 2 m visualization blocks. The second builds the five-mine diagnostics from the newly generated folds. These computations use network access, local raster storage and considerably more CPU time than the offline tests.

```sh
python -m src.run_all_experiments --work-dir reproduction --stage all
python -m src.extended_diagnostics --work-dir reproduction --out-dir reproduction/results --archived-results reproduction/results --stage all
python examples/check_results.py --results reproduction/results
```

For staged execution, use `acquire`, `lomo`, `ablation`, `validate`, then `export` in the first command. In the second command the stages are `acquire_extra`, `panel_ci`, `attribution` and `horizontal5`. The optional `--cache-dir` in both commands points to a shared download cache. Acquisition records requested files in `reproduction/data/source_inventory.json`. Fit and grid generation identifiers prevent silently applying parameters to a different dataset. The archived study can also be compared with a later run using `examples/check_results.py --results`. Live catalogs can return revised assets or scene inventories.

| Source | Use |
|---|---|
| [Pennsylvania DEP mining layers via PASDA](https://mapservices.pasda.psu.edu/server/rest/services/pasda/DEP2/MapServer) | Longwall boundaries and mining history, underlying workings and portal query |
| [Pennsylvania DCNR bedrock geology via PASDA](https://mapservices.pasda.psu.edu/server/rest/services/pasda/DCNR2/MapServer/11) | Stratigraphic contacts for the seam surface. The archived fit used 2,962 contacts and zero portals |
| [PAMAP southern tile index](https://mapservices.pasda.psu.edu/server/rest/services/pasda/PAMAP_TileIndexSouth/MapServer/0) | 2006 bare-earth elevations, converted from US survey feet |
| [USGS 3DEP Western Pennsylvania tile index](https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/PA_WesternPA_2019_D20/0_file_download_links.txt) | 2019–2020 bare-earth elevations |
| [Element 84 Earth Search](https://earth-search.aws.element84.com/v1) and [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/api/stac/v1) | Sentinel-2 L2A reflectance and Sentinel-1 RTC backscatter. Scene identifiers and acquisition status are in `results/satellite_observations.json` |

Refer to each provider's product metadata for attribution and use conditions. The elastic half-space baseline implements the horizontal tensile-source solution of [Okada (1985), Eq. 27](https://doi.org/10.1785/BSSA0750041135).

## Draw the manuscript figures

Figure 2 is a schematic and can be drawn immediately. Figures 1 and 3–6 require `viz_rasters_enlow_bailey.npz` (199,056,878 bytes in the original export). To generate the raster file without running all analyses, run stages `acquire`, `lomo` and `export` in that order in the same working directory. For a check of the archived raster file, its SHA-256 is `3f2a689c4b0f87018bf69a69e534e850d913a00c36e4931c93bc84efaf3620f9`. Newly generated files can differ across data or software versions.

Use the packaged tables and set the raster path to your export. In PowerShell run `$env:ELTGIM_VIZ_RASTERS = (Resolve-Path reproduction/results/viz_rasters_enlow_bailey.npz).Path`. On Linux/macOS use `export ELTGIM_VIZ_RASTERS="$PWD/reproduction/results/viz_rasters_enlow_bailey.npz"`. To plot the tables from your complete rerun, also set `ELTGIM_RESULTS` to the directory containing those results. Plots are written under `figures/`; `ELTGIM_FIGURES` overrides this destination.

```sh
python make_fig1.py
python make_fig2_schematic.py
python make_fig3.py
python make_fig4.py
python make_fig5.py
python make_fig6.py
```

`results/regional_5mines_overview.npz` is the archived Figure 1 regional cartographic input. It includes derived surface/depth grids, mining boundaries and control-zone samples from the Pennsylvania sources above. The plotting script reproduces the regional panel from that archive. A separate script for constructing that cartographic archive from raw sources is unavailable. Figure 4's 3D drawing is rendered from the numerical grid. Its antialiasing and shading can vary slightly with the graphics backend.

## File guide

- `src/physics_models.py` and `src/baselines_and_ml.py` implement subsidence, terrain pullback, elastic and statistical baselines.
- `src/data_acquisition.py` and `src/run_all_experiments.py` implement acquisition, cross-validation, fitting and grid export.
- `src/validation_and_sar.py` and `src/extended_diagnostics.py` implement external scarp registration, satellite matching, synthetic SAR scenarios, stratified summaries and bootstrap diagnostics.
- `results/lomo_main_benchmark.csv`, `ablation_study.csv` and `lomo_parameter_estimates.csv` contain the original fitted benchmark. The five-mine diagnostic tables (`per_panel_metrics.csv`, `per_mine_ci.csv`, `horizontal_5mines_ties.csv`, etc.) provide the extended summaries. `horizontal_5mines_ties.csv` covers all five mines. The older `horizontal_ncc_validation.csv` covers the original two detailed sites.
- `results/sentinel2_ecohydro_strain.csv` contains both optical and RTC observations by sensor, cohort and strain bin. `insar_aliasing_envelope.csv` contains simulations. Public source rasters are retrieved by the acquisition stages. The compact archive contains the derived tables and the regional plotting input.
