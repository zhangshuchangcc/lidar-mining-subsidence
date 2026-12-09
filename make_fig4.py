#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Figure 4: 360-deg Azimuthal Dipole Falsification, Slope Envelope & Full-Width PyVista 3D Cutaway."""
from __future__ import annotations

import sys
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
import pyvista as pv
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
from src.plotting_utils import (
    set_plot_style,
    capture_unclipped_screenshot,
    figure_size_mm,
    set_isometric_camera,
)

from src.figure_paths import figure_directory, published_input

OUT_DIR = figure_directory()
ASSETS_DIR = OUT_DIR / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def render_pyvista_block(viz: np.lib.npyio.NpzFile, out_png: Path) -> Path:
    if out_png.exists():
        return out_png
    pv.OFF_SCREEN = True

    z1 = viz["bailey_z1"].astype(float)
    H = viz["bailey_H"].astype(float)
    w = viz["bailey_w_true_eltgim"].astype(float)
    eps1 = viz["bailey_eps_1"].astype(float)
    labels = viz["bailey_panel_labels"]

    r0, r1 = 300, 1300
    c0, c1 = 300, 1300
    step = 20
    z_top = z1[r0:r1:step, c0:c1:step] - w[r0:r1:step, c0:c1:step]
    h_sub = H[r0:r1:step, c0:c1:step]
    z_seam = z1[r0:r1:step, c0:c1:step] - h_sub
    eps_sub = np.clip(eps1[r0:r1:step, c0:c1:step], -3.0, 3.0)
    mined_sub = labels[r0:r1:step, c0:c1:step] > 0

    ny, nx = z_top.shape
    dx_m = 2.0 * step
    xs = np.arange(nx) * dx_m
    ys = np.arange(ny)[::-1] * dx_m
    XX, YY = np.meshgrid(xs, ys)

    ve = 1.55
    z_ref = float(np.min(z_seam)) - 35.0

    zh_list = [
        z_seam - 28.0,
        z_seam,
        z_seam + 6.5,
        z_seam + 0.38 * h_sub,
        z_seam + 0.68 * h_sub,
        z_top,
    ]

    pl = pv.Plotter(off_screen=True, window_size=(2600, 1350))
    pl.set_background("white")

    layer_specs = [
        (0, 1, "#CBD5E1"),
        (1, 2, "#1E293B"),
        (2, 3, "#94A3B8"),
        (3, 4, "#DCE4EE"),
    ]

    ix_cut = int(nx * 0.52)
    iy_cut = int(ny * 0.48)
    cx = 0.5 * (XX[:-1, :-1] + XX[1:, 1:])
    cy = 0.5 * (YY[:-1, :-1] + YY[1:, 1:])
    cut_mask = (cx > xs[ix_cut]) & (cy > ys[iy_cut])

    for k_lo, k_hi, col_hex in layer_specs:
        X3 = np.repeat(XX[:, :, None], 2, axis=2)
        Y3 = np.repeat(YY[:, :, None], 2, axis=2)
        Z3 = np.stack([(zh_list[k_lo] - z_ref) * ve, (zh_list[k_hi] - z_ref) * ve], axis=2)
        sg = pv.StructuredGrid(X3, Y3, Z3)

        if k_lo == 1:
            goaf_cell = mined_sub[:-1, :-1]
            ghost = cut_mask & (~goaf_cell)
            ug = sg.extract_cells((~ghost).ravel(order="F"))
            goaf_kept = goaf_cell.ravel(order="F")[~ghost.ravel(order="F")]
            ug.cell_data["seam_state"] = goaf_kept.astype(float)
            pl.add_mesh(
                ug, scalars="seam_state", cmap=["#1E293B", "#14B8A6"], clim=[0, 1],
                opacity=1.0, show_edges=True, edge_color="#334155", line_width=0.45,
                show_scalar_bar=False, lighting=True,
            )
        else:
            ug = sg.extract_cells((~cut_mask).ravel(order="F"))
            pl.add_mesh(
                ug, color=col_hex, opacity=1.0,
                show_edges=True, edge_color="#64748B", line_width=0.4,
                lighting=True,
            )

    X_top = np.repeat(XX[:, :, None], 2, axis=2)
    Y_top = np.repeat(YY[:, :, None], 2, axis=2)
    Z_top = np.stack([(zh_list[4] - z_ref) * ve, (zh_list[5] - z_ref) * ve], axis=2)
    sg_top = pv.StructuredGrid(X_top, Y_top, Z_top)
    ug_top = sg_top.extract_cells((~cut_mask).ravel(order="F"))
    pl.add_mesh(
        ug_top, color="#E2E8F0", opacity=1.0,
        show_edges=True, edge_color="#64748B", line_width=0.38, lighting=True,
    )

    Z_s = (zh_list[5] - z_ref) * ve + 0.8
    surf_grid = pv.StructuredGrid(XX[:, :, None], YY[:, :, None], Z_s[:, :, None])
    surf_grid.point_data["eps1"] = eps_sub.ravel(order="F")
    ug_surf = surf_grid.extract_cells((~cut_mask).ravel(order="F"))
    pl.add_mesh(
        ug_surf, scalars="eps1", cmap="RdBu_r", clim=[-3.0, 3.0],
        opacity=1.0, show_edges=True, edge_color="#475569", line_width=0.35,
        show_scalar_bar=False, smooth_shading=False, lighting=True,
    )

    bounds_box = pv.Box(bounds=(0.0, float(xs[-1]), 0.0, float(ys[0]), 0.0, float(np.max(Z_s))))
    pl.add_mesh(bounds_box.extract_feature_edges(boundary_edges=True, feature_edges=True), color="#334155", line_width=1.1)

    center = (0.5 * float(xs[-1]), 0.5 * float(ys[0]), 0.45 * float(np.max(Z_s)))
    set_isometric_camera(pl, center=center, az_deg=38.0, el_deg=25.0)
    pl.add_axes(line_width=2.2, color="#0F172A", xlabel="East (X)", ylabel="North (Y)", zlabel="Elev. (Z)")

    img = capture_unclipped_screenshot(pl, initial_zoom=0.90, pad_px=38)
    pl.close()

    Image.fromarray(img).save(out_png)
    return out_png


def main():
    set_plot_style()
    mpl.rcParams["mathtext.fontset"] = "stix"

    df_az = pd.read_csv(published_input("azimuthal_dipole_bins.csv"))
    df_sl = pd.read_csv(published_input("slope_stratified_metrics.csv"))
    viz = np.load(published_input("viz_rasters_enlow_bailey.npz"))

    png_3d = ASSETS_DIR / "bailey_3d_cutaway_render.png"
    render_pyvista_block(viz, png_3d)
    img_3d = np.asarray(Image.open(png_3d))

    fig = plt.figure(figsize=figure_size_mm(178.0, 152.0))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[0.86, 1.24],
        width_ratios=[1.0, 1.0],
        left=0.095, right=0.895, bottom=0.035, top=0.900,
        wspace=0.32, hspace=0.38,
    )

    # Panel a: 360-deg Azimuthal Dipole Falsification Curve (Pooled 5 Mines)
    ax_a = fig.add_subplot(gs[0, 0])
    sub_az = df_az[df_az["mine"] == "Pooled"].copy()
    sub_az["psi_mid"] = 0.5 * (sub_az["psi_min_deg"] + sub_az["psi_max_deg"])

    ax_a.axhline(0.0, color="#64748B", ls="--", lw=0.8, zorder=1)
    ax_a.axvspan(0, 90, color="#FEF2F2", alpha=0.50, zorder=0)
    ax_a.axvspan(270, 360, color="#FEF2F2", alpha=0.50, zorder=0)
    ax_a.axvspan(90, 270, color="#F0FDFA", alpha=0.50, zorder=0)

    styles_az = [
        ("Flat-PIM", "#94A3B8", "--", "s", 3.3, 1.15),
        ("VD-PIM", "#475569", "-.", "^", 3.5, 1.25),
        ("Okada-1985", "#D97706", ":", "d", 3.3, 1.15),
        ("EL-TGIM", "#0F766E", "-", "o", 4.0, 1.75),
    ]
    for m_name, col, ls_s, mk, ms_v, lw_v in styles_az:
        d = sub_az[sub_az["method"] == m_name].sort_values("psi_mid")
        if len(d):
            ax_a.plot(
                d["psi_mid"], d["bias_m"], linestyle=ls_s, marker=mk,
                color=col, ms=ms_v, lw=lw_v, label=m_name,
            )

    # Place regime annotations cleanly in unoccupied y-zone (-0.039 m and +0.123 m)
    ax_a.set_ylim(-0.048, 0.132)
    ax_a.text(180, 0.125, "Inward valley wall", ha="center", va="top", fontsize=6.0, color="#0F766E")
    ax_a.text(45, 0.125, "Outward", ha="center", va="top", fontsize=6.0, color="#B91C1C")
    ax_a.set_xlim(0, 360)
    ax_a.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax_a.set_xlabel(r"Relative rib–upslope azimuth $\psi$ ($^\circ$)")
    ax_a.set_ylabel("Mean residual (m)")
    ax_a.set_title("Azimuthal cosine-dipole falsification", pad=29, fontweight="bold", fontsize=7.6)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False, fontsize=5.9, handlelength=1.2, columnspacing=0.55, handletextpad=0.3)

    # Panel b: 6-Bin Hillslope Gradient Error Profile
    ax_b = fig.add_subplot(gs[0, 1])
    sub_sl = df_sl[df_sl["mine"] == "Pooled"].copy()
    bin_order = [0, 5, 10, 15, 20, 25]
    bin_labels = ["0–5", "5–10", "10–15", "15–20", "20–25", r"$\geq$25"]
    x_idx = np.arange(len(bin_order))

    styles_sl = [
        ("Flat-PIM", "#94A3B8", "--", "s", 3.4, 1.15),
        ("Okada-1985", "#D97706", ":", "d", 3.4, 1.15),
        ("Spatial-GBR", "#0284C7", "-.", "v", 3.4, 1.15),
        ("VD-PIM", "#475569", "--", "^", 3.5, 1.25),
        ("EL-TGIM", "#0F766E", "-", "o", 4.1, 1.80),
    ]
    for m_name, col, ls_s, mk, ms_v, lw_v in styles_sl:
        d = sub_sl[sub_sl["method"] == m_name].set_index("slope_min_deg").reindex(bin_order)
        ax_b.plot(x_idx, d["mae_m"].to_numpy(), linestyle=ls_s, marker=mk, color=col, ms=ms_v, lw=lw_v, label=m_name)

    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels(bin_labels)
    ax_b.set_xlabel(r"Pre-mining hillslope gradient bin ($^\circ$)")
    ax_b.set_ylabel("Pooled held-out MAE (m)")
    ax_b.set_title("Slope-stratified error profile", pad=29, fontweight="bold", fontsize=7.6)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=5.9, handlelength=1.25, columnspacing=0.6)

    # Panel c: Full-Width (>=150 mm) 3D PyVista Strata-Goaf L-Cutaway + Strain Field
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs[1, :],
        width_ratios=[1.0, 0.026], wspace=0.03,
    )
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_c.imshow(img_3d)
    ax_c.axis("off")
    ax_c.set_title(
        "Three-dimensional Dunkard–Monongahela overburden L-cutaway and surface principal strain (Bailey)",
        fontsize=7.3, fontweight="bold", pad=6,
    )

    legend_handles = [
        mpl.patches.Patch(facecolor="#14B8A6", edgecolor="#0F172A", lw=0.5, label="Excavated longwall goaf"),
        mpl.patches.Patch(facecolor="#1E293B", edgecolor="#0F172A", lw=0.5, label="Unmined coal / chain pillar"),
        mpl.patches.Patch(facecolor="#94A3B8", edgecolor="#475569", lw=0.5, label="Lower Monongahela strata"),
        mpl.patches.Patch(facecolor="#DCE4EE", edgecolor="#475569", lw=0.5, label="Waynesburg–Dunkard cover"),
    ]
    # Place legend cleanly to the right of the PyVista XYZ triad (which sits near x=0.14..0.22)!
    ax_c.legend(
        handles=legend_handles, loc="lower left", bbox_to_anchor=(0.30, 0.00),
        ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95,
        fontsize=6.1,
    )

    cax_c = fig.add_subplot(gs_bot[0, 1])
    norm_eps = mpl.colors.Normalize(vmin=-3.0, vmax=3.0)
    sm = mpl.cm.ScalarMappable(norm=norm_eps, cmap="RdBu_r")
    cb = fig.colorbar(sm, cax=cax_c, ticks=[-3, -2, -1, 0, 1, 2, 3])
    cb.set_label(r"Principal strain $\varepsilon_1$ ($\mathrm{mm\,m^{-1}}$)", fontsize=6.7)
    cb.ax.tick_params(labelsize=6.1)

    fig.canvas.draw()
    pa, pb, pc = ax_a.get_position(), ax_b.get_position(), ax_c.get_position()
    x_left_col = max(0.012, min(pa.x0, pc.x0) - 0.068)
    x_right_col = pb.x0 - 0.068
    y_top_row = max(pa.y1, pb.y1) + 0.065
    y_bot_row = pc.y1 + 0.018
    fig.text(x_left_col, y_top_row, "a", fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    fig.text(x_right_col, y_top_row, "b", fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    fig.text(x_left_col, y_bot_row, "c", fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    pdf_out = OUT_DIR / "fig4_azimuthal_dipole_and_3d_fields.pdf"
    png_out = OUT_DIR / "fig4_azimuthal_dipole_and_3d_fields.png"
    fig.savefig(pdf_out, dpi=600)
    fig.savefig(png_out, dpi=600)
    plt.close(fig)
    print("Saved:", pdf_out, "and", png_out)


if __name__ == "__main__":
    main()
