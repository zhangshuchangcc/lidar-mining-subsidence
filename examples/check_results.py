"""Recalculate selected manuscript results from the published tables (standard library)."""
from collections import defaultdict
from csv import DictReader
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean
import argparse

ROOT = Path(__file__).resolve().parents[1]


def rows(directory, name):
    with (directory / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(DictReader(stream))


def single(rows, **selection):
    matches = [row for row in rows if all(row[key] == val for key, val in selection.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {selection}, got {len(matches)}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    directory = parser.parse_args().results
    mines = rows(directory, "dataset_summary_by_mine.csv")
    names = {r["mine"] for r in mines}
    print(f"{len(names)} mines, {sum(int(r['n_panels']) for r in mines)} panels")
    benchmark = rows(directory, "lomo_main_benchmark.csv")
    for method in ("EL-TGIM", "Flat-PIM"):
        record = single(benchmark, mine="Pooled", method=method)
        print(f"Pooled vertical RMSE, {method}: {float(record['rmse_m']):.4f} m")

    ablations = rows(directory, "ablation_study.csv")

    def dipole(method):
        return mean(abs(float(single(ablations, mine=mine, method=method)["B_dipole_m"])) for mine in sorted(names))

    baseline, linear, full = map(dipole, ("w/o Topographic Advection", "Linearized Advection", "EL-TGIM"))
    print(f"Mean absolute mine dipole, no / linear / two-step advection: "
          f"{baseline*1000:.3f} / {linear*1000:.3f} / {full*1000:.3f} mm")
    print(f"Baseline-relative reduction, linear / two-step: "
          f"{100*(1-linear/baseline):.2f}% / {100*(1-full/baseline):.2f}%")
    print(f"Linear share of total reduction: {100*(baseline-linear)/(baseline-full):.2f}%")
    print(f"Additional two-step reduction: {1000*(linear-full):.3f} mm")

    panel_rows = rows(directory, "per_panel_metrics.csv")
    supported = {(r["mine"], r["panel_id"]) for r in panel_rows
                 if r["method"] == "EL-TGIM" and int(r["n_steep_rib"]) > 0
                 and r["B_dipole_m"] and isfinite(float(r["B_dipole_m"]))}
    print(f"Panels with steep-rib and bilateral-aspect support: {len(supported)}")

    ties = rows(directory, "horizontal_5mines_ties.csv")
    for field in ("vector_err_eltgim_m", "vector_err_zero_m"):
        rmse = sqrt(mean(float(r[field])**2 for r in ties))
        print(f"{len(ties)} five-mine horizontal ties, {field}: {rmse:.4f} m")

    cohorts = defaultdict(set)
    matched = defaultdict(int)
    for row in rows(directory, "sentinel2_ecohydro_strain.csv"):
        if row["status"] == "observed":
            sensor = row["sensor"]
            cohorts[sensor].add((row["mine"], row["year_completed"], row["track"]))
            matched[sensor] += int(row["n_matched"])
    for sensor in sorted(cohorts):
        print(f"{sensor}: {matched[sensor]:,} matched pixels across {len(cohorts[sensor])} cohorts")


if __name__ == "__main__":
    main()
