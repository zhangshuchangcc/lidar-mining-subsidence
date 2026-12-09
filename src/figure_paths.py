"""Resolve archived figure inputs and generated outputs from any directory."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def figure_directory():
    return Path(os.environ.get("ELTGIM_FIGURES", ROOT / "figures")).resolve()


def published_input(name):
    if name == "viz_rasters_enlow_bailey.npz" and "ELTGIM_VIZ_RASTERS" in os.environ:
        path = Path(os.environ["ELTGIM_VIZ_RASTERS"]).resolve()
    elif name == "regional_5mines_overview.npz":
        path = ROOT / "results" / name
    else:
        path = Path(os.environ.get("ELTGIM_RESULTS", ROOT / "results")) / name
    if not path.is_file():
        raise FileNotFoundError(f"Figure input missing: {path}. See the figure instructions in README.md.")
    return path
