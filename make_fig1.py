#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Figure 1: Regional 5-Mine Overburden Architecture, 2-m DoD Subsidence & Topographic Advection Paradox."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import gaussian_kde
from shapely.geometry import LineString, Polygon, box
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, TwoSlopeNorm
import matplotlib.gridspec as gridspec

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
from src.plotting_utils import set_plot_style, figure_size_mm

from src.figure_paths import figure_directory, published_input

OUT_DIR = figure_directory()
OUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_clipped_polys(ax, arr: np.ndarray, clip_box, color: str, lw: float, fill: str | None = None, alpha_fill: float = 0.25):
    keys = arr[:, 0] * 100000 + arr[:, 1]
    _, idx_start = np.unique(keys, return_index=True)
    idx_start = np.sort(idx_start)
    idx_end = np.append(idx_start[1:], len(arr))
    for s, e in zip(idx_start, idx_end):
        pts = arr[s:e, 2:4] * 0.001
        if len(pts) < 4:
            continue
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        clipped = poly.intersection(clip_box)
        if clipped.is_empty:
            continue
        geoms = [clipped] if clipped.geom_type == "Polygon" else [g for g in getattr(clipped, "geoms", []) if g.geom_type == "Polygon"]
        for g in geoms:
            xk, yk = g.exterior.xy
            if fill is not None:
                ax.fill(xk, yk, facecolor=fill, edgecolor=color, lw=lw, alpha=alpha_fill, clip_on=True)
            else:
                ax.plot(xk, yk, color=color, lw=lw, clip_on=True)


def plot_clipped_lines(ax, polys_arr: np.ndarray, H_km: float, clip_box, color: str = "#0F172A", lw: float = 0.65):
    for pid in np.unique(polys_arr[:, 0]):
        sub_p = polys_arr[polys_arr[:, 0] == pid]
        for lid in np.unique(sub_p[:, 1]):
            seg = sub_p[sub_p[:, 1] == lid]
            pts = np.column_stack([seg[:, 2] * 0.001, H_km + seg[:, 3] * 0.001])
            if len(pts) < 2:
                continue
            clipped = LineString(pts).intersection(clip_box)
            if clipped.is_empty:
                continue
            lines = [clipped] if clipped.geom_type == "LineString" else [g for g in getattr(clipped, "geoms", []) if g.geom_type == "LineString"]
            for ln in lines:
                xk, yk = ln.xy
                ax.plot(xk, yk, color=color, lw=lw, clip_on=True)


def main():
    set_plot_style()
    mpl.rcParams["mathtext.fontset"] = "stix"

    reg = np.load(published_input("regional_5mines_overview.npz"))
    viz = np.load(published_input("viz_rasters_enlow_bailey.npz"))

    fig = plt.figure(figsize=figure_size_mm(178.0, 146.0))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.02, 1.0],
        width_ratios=[1.02, 1.0],
        left=0.095, right=0.885, bottom=0.080, top=0.905,
        wspace=0.34, hspace=0.46,
    )

    # Panel a: 5-Mine Regional Overburden H(x,y) & Panel Inventory (UTM 17N km)
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], width_ratios=[1.0, 0.048], wspace=0.06)
    ax_a = fig.add_subplot(gs_a[0, 0])
    cax_a = fig.add_subplot(gs_a[0, 1])

    z_reg = reg["z_reg"]
    h_reg = reg["h_reg"]
    left_m, bot_m, right_m, top_m = reg["bounds"]
    ext_reg = [left_m * 0.001, right_m * 0.001, bot_m * 0.001, top_m * 0.001]
    xl0, xl1 = ext_reg[0] + 1.5, ext_reg[1] - 1.5
    yl0, yl1 = ext_reg[2] + 1.5, ext_reg[3] - 1.5
    cbox_a = box(xl0 + 0.15, yl0 + 0.15, xl1 - 0.15, yl1 - 0.15)

    ls = LightSource(azdeg=315, altdeg=42)
    z_fill = np.where(np.isfinite(z_reg), z_reg, np.nanmedian(z_reg))
    hs_reg = ls.hillshade(z_fill, vert_exag=2.2, dx=60.0, dy=60.0)
    hs_reg = np.where(np.isfinite(z_reg), hs_reg, np.nan)

    ax_a.imshow(hs_reg, cmap="Greys_r", extent=ext_reg, origin="upper", vmin=0.15, vmax=0.95)
    im_h = ax_a.imshow(h_reg, cmap="cividis", vmin=110.0, vmax=390.0, alpha=0.72, extent=ext_reg, origin="upper")

    plot_clipped_polys(ax_a, reg["ctrl_polys"], cbox_a, color="#64748B", lw=0.28, fill="#CBD5E1", alpha_fill=0.28)
    plot_clipped_polys(ax_a, reg["active_polys"], cbox_a, color="#0F172A", lw=0.42, fill="#14B8A6", alpha_fill=0.45)

    # Mark Bailey 2-m block box cleanly in interior
    gt_bl = viz["bailey_geotransform"]
    bl_x0, bl_dx, _, bl_y1, _, _ = gt_bl
    bl_w = viz["bailey_z1"].shape[1] * bl_dx * 0.001
    bl_h = viz["bailey_z1"].shape[0] * bl_dx * 0.001
    rect_bl = mpl.patches.Rectangle(
        (bl_x0 * 0.001, bl_y1 * 0.001 - bl_h), bl_w, bl_h,
        linewidth=1.05, edgecolor="#B91C1C", facecolor="none", zorder=6,
    )
    ax_a.add_patch(rect_bl)

    # Place mine labels in verified zero-collision pockets adjacent to each complex!
    fixed_labels = {
        "Enlow Fork": (566.5, 4437.5),
        "Bailey": (547.2, 4408.6),
        "Emerald": (570.0, 4421.5),
        "Cumberland": (562.5, 4417.2),
        "Monongalia": (548.0, 4402.5),
    }
    for m_name, (lx, ly) in fixed_labels.items():
        ax_a.text(
            lx, ly, m_name,
            fontsize=6.0, fontweight="bold", color="#0F172A", ha="center", va="center",
            bbox=dict(boxstyle="square,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
            zorder=7,
        )

    ax_a.set_xlim(xl0, xl1)
    ax_a.set_ylim(yl0, yl1)
    for sp in ("top", "right", "left", "bottom"):
        ax_a.spines[sp].set_visible(True)
        ax_a.spines[sp].set_linewidth(0.65)
    ax_a.set_xlabel("UTM Zone 17N Easting (km)")
    ax_a.set_ylabel("UTM Zone 17N Northing (km)")
    ax_a.set_title("Appalachian 5-mine benchmark ($n=99$)", pad=10, fontweight="bold", fontsize=7.6)

    cb_h = fig.colorbar(im_h, cax=cax_a)
    cb_h.set_label("Overburden $H$ (m)", fontsize=6.7)
    cb_h.ax.tick_params(labelsize=6.1)

    # Panel b: 2-m High-Resolution Eulerian DoD (Bailey Steep Relief) & Transect A-A'
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], width_ratios=[1.0, 0.048], wspace=0.06)
    ax_b = fig.add_subplot(gs_b[0, 0])
    cax_b = fig.add_subplot(gs_b[0, 1])

    z1_b = viz["bailey_z1"]
    dz_b = viz["bailey_dZ_obs"]
    polys_b = viz["bailey_panel_polys"]
    mask_b = viz["bailey_eval_mask"].astype(bool)
    adv_b = np.where(mask_b, np.abs(viz["bailey_advection_term"]), -1.0)
    r_pk, c_pk = np.unravel_index(np.argmax(adv_b), adv_b.shape)

    H_km = z1_b.shape[0] * 0.002
    W_km = z1_b.shape[1] * 0.002
    ext_b = [0.0, W_km, 0.0, H_km]
    cbox_b = box(0.02, 0.02, W_km - 0.02, H_km - 0.02)
    hs_b = ls.hillshade(z1_b, vert_exag=1.35, dx=2.0, dy=2.0)

    ax_b.imshow(hs_b, cmap="Greys_r", extent=ext_b, origin="upper", vmin=0.12, vmax=0.95)
    norm_dz = TwoSlopeNorm(vmin=-1.75, vcenter=0.0, vmax=0.45)
    im_dz = ax_b.imshow(np.clip(dz_b, -1.75, 0.45), cmap="RdBu_r", norm=norm_dz, alpha=0.80, extent=ext_b, origin="upper")

    plot_clipped_lines(ax_b, polys_b, H_km, cbox_b, color="#0F172A", lw=0.65)

    r_lo = int(round(z1_b.shape[0] - 2.48 / 0.002))
    r_hi = int(round(z1_b.shape[0] - 1.35 / 0.002))  # 1130 m N-S transect terminating cleanly inside wide troughs
    x_tr_km = (c_pk + 0.5) * 0.002
    y_hi_km = (z1_b.shape[0] - r_lo) * 0.002
    y_lo_km = (z1_b.shape[0] - r_hi) * 0.002
    ax_b.plot([x_tr_km, x_tr_km], [y_hi_km, y_lo_km], color="#B91C1C", lw=1.45, ls="--", zorder=7)
    ax_b.text(x_tr_km, 2.575, "A", color="#B91C1C", fontweight="bold", fontsize=7.2,
              ha="center", va="center", bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.92))
    ax_b.text(x_tr_km, 1.245, "A'", color="#B91C1C", fontweight="bold", fontsize=7.2,
              ha="center", va="center", bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.92))

    ax_b.set_xlim(0.0, W_km)
    ax_b.set_ylim(0.0, H_km)
    for sp in ("top", "right", "left", "bottom"):
        ax_b.spines[sp].set_visible(True)
        ax_b.spines[sp].set_linewidth(0.65)
    ax_b.set_xlabel("Local east (Bailey 2 m block, km)")
    ax_b.set_ylabel("Local north (km)")
    ax_b.set_title(r"Observed 2 m LiDAR $\Delta Z_{\mathrm{obs}}$ (Bailey)", pad=10, fontweight="bold", fontsize=7.6)

    cb_dz = fig.colorbar(im_dz, cax=cax_b, ticks=[-1.5, -1.0, -0.5, 0.0, 0.4])
    cb_dz.set_label(r"$\Delta Z_{\mathrm{obs}}$ (m)", fontsize=6.7)
    cb_dz.ax.tick_params(labelsize=6.1)

    # Panel c: Synchronized Cross-Valley Profile A-A' (Frameless Legend Above!)
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], height_ratios=[0.42, 1.0], hspace=0.14)
    ax_c_top = fig.add_subplot(gs_c[0, 0])
    ax_c_bot = fig.add_subplot(gs_c[1, 0], sharex=ax_c_top)

    s_dist = np.arange(r_hi - r_lo) * 2.0
    z_prof = z1_b[r_lo:r_hi, c_pk]
    obs_prof = dz_b[r_lo:r_hi, c_pk]
    vd_prof = viz["bailey_dZ_vdpim"][r_lo:r_hi, c_pk]
    el_prof = viz["bailey_dZ_eltgim"][r_lo:r_hi, c_pk]
    lbl_prof = viz["bailey_panel_labels"][r_lo:r_hi, c_pk] > 0

    z_base = float(np.min(z_prof)) - 12.0
    ax_c_top.fill_between(s_dist, z_base, z_prof, color="#E2E8F0", edgecolor="#334155", lw=0.95)
    ax_c_top.fill_between(s_dist, z_base, z_base + 5.0, where=lbl_prof, color="#0F766E", alpha=0.88)
    ax_c_top.set_ylim(z_base - 1.0, float(np.max(z_prof)) + 12.0)
    ax_c_top.set_ylabel("$z_1$ (m)", fontsize=6.7)
    ax_c_top.tick_params(labelbottom=False, labelsize=6.1)
    ax_c_top.set_title("Cross-valley transect A–A' dipole", pad=22, fontweight="bold", fontsize=7.6)

    ax_c_bot.axhline(0.0, color="#94A3B8", ls=":", lw=0.8)
    h1 = ax_c_bot.scatter(s_dist[::3], np.clip(obs_prof[::3], -1.8, 0.45), s=4.0, color="#94A3B8", alpha=0.52, label=r"2 m $\Delta Z_{\mathrm{obs}}$")
    h2, = ax_c_bot.plot(s_dist, vd_prof, "--", color="#B91C1C", lw=1.25, label="VD-PIM (no pullback)")
    h3, = ax_c_bot.plot(s_dist, el_prof, "-", color="#0F766E", lw=1.65, label="EL-TGIM")

    ax_c_bot.fill_between(s_dist, vd_prof, el_prof, where=(el_prof > vd_prof), color="#0F766E", alpha=0.22, interpolate=True)
    ax_c_bot.fill_between(s_dist, vd_prof, el_prof, where=(el_prof < vd_prof), color="#B91C1C", alpha=0.22, interpolate=True)
    ax_c_bot.set_xlim(0, float(s_dist[-1]))
    ax_c_bot.set_ylim(-1.82, 0.48)
    ax_c_bot.set_xlabel("Distance along transect A–A' (m)")
    ax_c_bot.set_ylabel(r"$\Delta Z$ (m)")
    ax_c_top.legend(handles=[h1, h2, h3], loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=False, fontsize=5.9, handlelength=1.2, columnspacing=0.6, handletextpad=0.3)

    # Panel d: Empirical 4-Zone Elevation Change KDEs Across All 5 Mines
    ax_d = fig.add_subplot(gs[1, 1])
    xg = np.linspace(-1.85, 0.55, 320)
    zones = [
        ("Exterior (>600 m)", reg["zone_exterior"], "#64748B", "--", 1.2),
        ("Pre-2004 control", reg["zone_control"], "#0284C7", "-.", 1.35),
        ("Rib & chain pillar", reg["zone_rib"], "#D97706", "-", 1.35),
        ("2008–18 trough core", reg["zone_core"], "#0F766E", "-", 1.75),
    ]
    ax_d.axvline(0.0, color="#CBD5E1", lw=0.8, zorder=0)

    for z_lbl, z_vals, col_z, ls_z, lw_z in zones:
        sub_v = z_vals[(z_vals >= -2.2) & (z_vals <= 0.8)]
        if len(sub_v) > 25000:
            sub_v = np.random.default_rng(11).choice(sub_v, 25000, replace=False)
        kde = gaussian_kde(sub_v, bw_method=0.08)
        yk = kde(xg)
        yk /= np.max(yk)
        ax_d.plot(xg, yk, linestyle=ls_z, color=col_z, lw=lw_z, label=f"{z_lbl} ({np.median(z_vals):.2f} m)")
        if "core" in z_lbl or "control" in z_lbl:
            ax_d.fill_between(xg, 0, yk, color=col_z, alpha=0.10)

    ax_d.set_xlim(-1.85, 0.55)
    ax_d.set_ylim(0.0, 1.08)
    ax_d.set_xlabel(r"Observed elevation difference $\Delta Z_{\mathrm{obs}}$ (m)")
    ax_d.set_ylabel("Peak-normalized density")
    ax_d.set_title("Multi-zone datum & trough separation", pad=27, fontweight="bold", fontsize=7.6)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=5.8, handlelength=1.3, columnspacing=0.6, labelspacing=0.25)

    # Consistent aligned panel labels clear of titles
    ax_a.text(-0.20, 1.06, "a", transform=ax_a.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    ax_b.text(-0.20, 1.06, "b", transform=ax_b.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    ax_c_top.text(-0.185, 1.38, "c", transform=ax_c_top.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    ax_d.text(-0.18, 1.18, "d", transform=ax_d.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    pdf_out = OUT_DIR / "fig1_study_area_and_paradox.pdf"
    png_out = OUT_DIR / "fig1_study_area_and_paradox.png"
    fig.savefig(pdf_out, dpi=600)
    fig.savefig(png_out, dpi=600)
    plt.close(fig)
    print("Saved:", pdf_out, "and", png_out)


if __name__ == "__main__":
    main()
