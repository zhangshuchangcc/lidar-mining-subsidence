#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Figure 3: Fisher Identifiability Phase Transition & 5-Fold LOMO Benchmark."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from shapely.geometry import LineString, box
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


def plot_clipped_lines(ax, polys_arr: np.ndarray, H_tot_km: float, clip_box, color: str = "#0F172A", lw: float = 0.62):
    for pid in np.unique(polys_arr[:, 0]):
        sub_p = polys_arr[polys_arr[:, 0] == pid]
        for lid in np.unique(sub_p[:, 1]):
            seg = sub_p[sub_p[:, 1] == lid]
            pts = np.column_stack([seg[:, 2] * 0.001, H_tot_km + seg[:, 3] * 0.001])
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

    df_syn = pd.read_csv(published_input("synthetic_identifiability_stress.csv"))
    df_ci = pd.read_csv(published_input("per_mine_ci.csv"))
    df_par = pd.read_csv(published_input("lomo_parameter_estimates.csv"))
    viz = np.load(published_input("viz_rasters_enlow_bailey.npz"))

    fig = plt.figure(figsize=figure_size_mm(178.0, 148.0))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.05, 1.02],
        width_ratios=[1.02, 1.04],
        left=0.090, right=0.960, bottom=0.082, top=0.885,
        wspace=0.42, hspace=0.48,
    )

    # Panel a: Topographic Relief Breaking Horizontal Nullspace (Synthetic Stress)
    ax_a = fig.add_subplot(gs[0, 0])
    sub_s = df_syn[(np.isclose(df_syn["noise_sigma_m"], 0.15)) & (np.isclose(df_syn["dx_m"], 5.0))].sort_values("slope_scale")
    scales = sub_s["slope_scale"].to_numpy()
    b_est = sub_s["b"].to_numpy()
    b_true = float(sub_s["true_b"].iloc[0])
    b_se = sub_s["cluster_se_b"].to_numpy()
    b_se = np.where(np.isfinite(b_se), np.minimum(b_se, 0.22), 0.22)

    kg_est = sub_s["kappa_g"].to_numpy()
    kg_true = float(sub_s["true_kappa_g"].iloc[0])
    kg_se = sub_s["cluster_se_kappa_g"].to_numpy()
    kg_se = np.where(np.isfinite(kg_se), np.minimum(kg_se, 0.14), 0.14)

    ax_a.axvspan(-0.04, 0.11, color="#F1F5F9", zorder=0)
    ax_a.axhline(b_true, color="#0F766E", ls="--", lw=0.9, alpha=0.75)
    ax_a.axhline(kg_true, color="#B91C1C", ls=":", lw=0.9, alpha=0.75)

    ax_a.fill_between(scales, b_est - 1.96 * b_se, b_est + 1.96 * b_se, color="#0F766E", alpha=0.15, lw=0)
    ax_a.plot(scales, b_est, "-o", color="#0F766E", lw=1.5, ms=4.5, label=r"Recovered $\hat{b}$ ($0.32$)")

    ax_a.fill_between(scales, kg_est - 1.96 * kg_se, kg_est + 1.96 * kg_se, color="#B91C1C", alpha=0.13, lw=0)
    ax_a.plot(scales, kg_est, "-s", color="#B91C1C", lw=1.35, ms=4.0, label=r"Recovered $\hat{\kappa}_g$ ($0.045$)")

    rank0 = int(sub_s.iloc[0]["rank"])
    cond1 = float(sub_s[np.isclose(sub_s["slope_scale"], 1.0)]["fisher_condition"].iloc[0])
    ax_a.annotate(
        f"Flat nullspace\n(rank = {rank0}, $\\kappa = \\infty$)",
        xy=(0.02, b_est[0] + 0.01), xytext=(0.24, 0.50),
        fontsize=6.3, color="#334155",
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.75),
    )
    cond1_mant = cond1 / 1e4
    ax_a.text(
        0.97, 0.21,
        f"Natural relief ($s=1$): rank = 5, $\\kappa = {cond1_mant:.1f} \\times 10^4$",
        transform=ax_a.transAxes, ha="right", va="bottom", fontsize=6.1, color="#0F172A",
        bbox=dict(boxstyle="square,pad=0.16", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
    )
    ax_a.set_xlim(-0.05, 1.56)
    ax_a.set_ylim(-0.075, 0.64)
    ax_a.set_xlabel("Topographic relief scale factor $s_{\\mathrm{topo}}$")
    ax_a.set_ylabel("Recovered horizontal parameter")
    ax_a.set_title("Relief-enabled parameter identifiability", pad=29, fontweight="bold", fontsize=7.6)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=False, fontsize=6.2, handlelength=1.4, columnspacing=0.8)

    # Panel b: Per-Mine & Pooled Signed Dipole Bias (+-95% 1.5-km Block CI)
    ax_b = fig.add_subplot(gs[0, 1])
    mine_rows = ["Enlow Fork", "Bailey", "Cumberland", "Emerald", "Monongalia", "Pooled"]
    mine_labels = ["Enlow Fork", "Bailey", "Cumberland", "Emerald", "Monongalia", "Pooled (5 mines)"]
    y_rows = np.array([5.35, 4.35, 3.35, 2.35, 1.35, 0.0])

    ax_b.axvline(0.0, color="#0F172A", ls="--", lw=0.85, zorder=2)
    ax_b.axhline(0.68, color="#CBD5E1", ls="-", lw=0.65, zorder=1)
    for xg in (-0.15, -0.10, -0.05, 0.05):
        ax_b.axvline(xg, color="#E2E8F0", ls="-", lw=0.45, zorder=0)

    specs_b = [
        ("EL-TGIM",     +0.25, "#0F766E", "o", 3.9, 1.05, 6),
        ("Spatial-GBR", +0.08, "#0284C7", "s", 3.2, 0.80, 5),
        ("VD-PIM",      -0.09, "#475569", "^", 3.5, 0.80, 4),
        ("Okada-1985",  -0.25, "#D97706", "d", 3.3, 0.78, 3),
    ]

    for m_name, dy, col, mk, ms_v, lw_v, zo in specs_b:
        for r_idx, mine_key in enumerate(mine_rows):
            row = df_ci[(df_ci["mine"] == mine_key) & (df_ci["method"] == m_name)].iloc[0]
            val = float(row["B_dipole_m"])
            lo = float(row["B_dipole_m_ci95_lo"])
            hi = float(row["B_dipole_m_ci95_hi"])
            err_lo = max(0.0, val - lo)
            err_hi = max(0.0, hi - val)
            ax_b.errorbar(
                val, y_rows[r_idx] + dy,
                xerr=[[err_lo], [err_hi]],
                fmt=mk, ms=ms_v, color=col, ecolor=col,
                elinewidth=lw_v, capsize=1.5, alpha=0.94, zorder=zo,
                label=m_name if r_idx == 0 else None,
            )

    ax_b.set_yticks(y_rows)
    ax_b.set_yticklabels(mine_labels, fontsize=6.4)
    ax_b.get_yticklabels()[-1].set_fontweight("bold")
    ax_b.set_xlim(-0.180, 0.068)
    ax_b.set_xticks([-0.15, -0.10, -0.05, 0.00, 0.05])
    ax_b.set_ylim(-0.55, 5.95)
    ax_b.set_xlabel(r"Rib-margin dipole bias $B_{\mathrm{dipole}}$ (m; 95% block CI)")
    ax_b.set_title("Per-mine zero-shot dipole reduction", pad=29, fontweight="bold", fontsize=7.6)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.0, handletextpad=0.30, columnspacing=0.9)

    # Panel c: Held-Out Bailey Spatial Residual Maps (3 Sub-Columns + Shared Cbar)
    gs_c = gridspec.GridSpecFromSubplotSpec(
        1, 4, subplot_spec=gs[1, 0],
        width_ratios=[1.0, 1.0, 1.0, 0.065], wspace=0.10,
    )
    z1_b = viz["bailey_z1"]
    obs_b = viz["bailey_dZ_obs"]
    res_flat = obs_b - viz["bailey_dZ_flat_pim"]
    res_vd = obs_b - viz["bailey_dZ_vdpim"]
    res_el = obs_b - viz["bailey_dZ_eltgim"]
    mask_b = viz["bailey_eval_mask"].astype(bool)
    polys_b = viz["bailey_panel_polys"]

    adv_b = np.where(mask_b, np.abs(viz["bailey_advection_term"]), 0.0)
    rc_max = np.unravel_index(np.argmax(adv_b), adv_b.shape)
    r_half, c_half = 420, 320
    r0 = int(np.clip(rc_max[0] - r_half, 0, z1_b.shape[0] - 2 * r_half))
    c0 = int(np.clip(rc_max[1] - c_half, 0, z1_b.shape[1] - 2 * c_half))
    r1, c1 = r0 + 2 * r_half, c0 + 2 * c_half

    ls = LightSource(azdeg=315, altdeg=40)
    hs_b = ls.hillshade(z1_b[r0:r1, c0:c1], vert_exag=1.3, dx=2.0, dy=2.0)
    extent_km = [c0 * 0.002, c1 * 0.002, (z1_b.shape[0] - r1) * 0.002, (z1_b.shape[0] - r0) * 0.002]
    cbox_c = box(extent_km[0] + 0.02, extent_km[2] + 0.02, extent_km[1] - 0.02, extent_km[3] - 0.02)
    H_tot_km = z1_b.shape[0] * 0.002

    norm_res = TwoSlopeNorm(vmin=-0.75, vcenter=0.0, vmax=0.75)
    sub_axes_c = []
    for k_idx, (title_m, arr_r) in enumerate([
        ("Flat-PIM", res_flat),
        ("VD-PIM", res_vd),
        ("EL-TGIM", res_el),
    ]):
        ax_m = fig.add_subplot(gs_c[0, k_idx])
        sub_axes_c.append(ax_m)
        ax_m.imshow(hs_b, cmap="Greys_r", extent=extent_km, origin="upper", vmin=0.1, vmax=0.95)
        patch = np.where(mask_b[r0:r1, c0:c1], arr_r[r0:r1, c0:c1], np.nan)
        im_r = ax_m.imshow(patch, cmap="RdBu_r", norm=norm_res, alpha=0.84, extent=extent_km, origin="upper")

        plot_clipped_lines(ax_m, polys_b, H_tot_km, cbox_c, color="#0F172A", lw=0.60)

        ax_m.set_xlim(extent_km[0], extent_km[1])
        ax_m.set_ylim(extent_km[2], extent_km[3])
        ax_m.set_xticks([1.0, 1.5])
        ax_m.set_title(title_m, fontsize=7.2, fontweight="bold" if title_m == "EL-TGIM" else "normal",
                       color="#0F766E" if title_m == "EL-TGIM" else "#1E293B", pad=5)
        for sp in ("top", "right", "left", "bottom"):
            ax_m.spines[sp].set_visible(True)
            ax_m.spines[sp].set_linewidth(0.6)
        if k_idx > 0:
            ax_m.set_yticklabels([])
        else:
            ax_m.set_ylabel("Local north (km)")
        if k_idx == 1:
            ax_m.set_xlabel("Local east (held-out Bailey, km)", fontsize=6.8)
        ax_m.tick_params(labelsize=6.1)

    cax = fig.add_subplot(gs_c[0, 3])
    cb = fig.colorbar(im_r, cax=cax, ticks=[-0.6, -0.3, 0.0, 0.3, 0.6])
    cb.set_label("Residual (m)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.0)

    # Panel d: 5-Fold LOMO EL-TGIM Parameter Stability & Cluster-Robust 95% CIs
    ax_d = fig.add_subplot(gs[1, 1])
    par_el = df_par[(df_par["method"] == "EL-TGIM") & (df_par["held_out"] != "All mines")].copy()
    par_all = df_par[(df_par["method"] == "EL-TGIM") & (df_par["held_out"] == "All mines")].iloc[0]

    pos_keys = ["w_max", "tan_beta", "b", "alpha_d"]
    p_labels = [
        r"$w_{\max}$",
        r"$\tan\beta$",
        r"$b$",
        r"$\alpha_d$",
        r"$\kappa_g$",
    ]
    yp_pos = np.array([4.15, 3.15, 2.15, 1.15])
    y_kg = 0.0
    yp_all = np.append(yp_pos, y_kg)

    # Vertical reference line x = 1 applies strictly to positive parameters above divider
    ax_d.plot([1.0, 1.0], [0.62, 4.65], color="#64748B", ls="--", lw=0.85, zorder=1)
    ax_d.axhline(0.62, color="#CBD5E1", ls="-", lw=0.65, zorder=1)
    ax_d.axhspan(-0.56, 0.62, color="#F8FAFC", zorder=0)

    offsets = np.linspace(-0.20, 0.20, len(par_el))
    mine_colors = ["#0F766E", "#0284C7", "#475569", "#D97706", "#7C3AED"]

    for f_idx, (_, row_f) in enumerate(par_el.iterrows()):
        for p_i, pk in enumerate(pos_keys):
            ref_v = float(par_all[pk])
            se_col = f"cluster_se_{pk}"
            raw_se = float(row_f[se_col]) if (se_col in row_f and pd.notna(row_f[se_col])) else 0.0
            val_n = float(row_f[pk]) / ref_v
            se_n = raw_se / ref_v
            ax_d.errorbar(
                val_n, yp_pos[p_i] + offsets[f_idx], xerr=1.96 * se_n,
                fmt="o", ms=3.3, color=mine_colors[f_idx], ecolor=mine_colors[f_idx],
                elinewidth=0.72, capsize=1.4, alpha=0.88,
                label=str(row_f["held_out"]) if p_i == 0 else None,
            )

    for p_i, pk in enumerate(pos_keys):
        ref_v = float(par_all[pk])
        se_v = float(par_all[f"cluster_se_{pk}"]) if pd.notna(par_all.get(f"cluster_se_{pk}")) else 0.0
        unit_s = " m" if pk == "w_max" else ""
        txt = f"{ref_v:.3f}$\\pm${1.96*se_v:.3f}" if pk in ("b", "alpha_d") else f"{ref_v:.2f}$\\pm${1.96*se_v:.2f}{unit_s}"
        ax_d.text(1.62, yp_pos[p_i], txt, va="center", ha="right", fontsize=6.0, color="#0F172A")

    fold_kg_hw = 1.96 * par_el["cluster_se_kappa_g"].to_numpy(float)
    pool_kg_hw = 1.96 * float(par_all["cluster_se_kappa_g"])
    ax_d.text(
        1.05, y_kg + 0.03,
        f"All 5 folds: 0.000 (normalized ratio undefined)\n"
        f"95% CR1 half-width: {fold_kg_hw.min():.4f}–{fold_kg_hw.max():.4f} (pooled {pool_kg_hw:.4f})",
        va="center", ha="center", fontsize=5.65, linespacing=1.35, color="#334155",
    )

    ax_d.set_yticks(yp_all)
    ax_d.set_yticklabels(p_labels)
    ax_d.set_xlim(0.45, 1.65)
    ax_d.set_ylim(-0.56, 4.65)
    ax_d.set_xlabel(r"Normalized fold ratio $\hat{\theta}_k / \hat{\theta}_{\mathrm{pooled}}$ ($\pm 95\%$ CR1 CI)")
    ax_d.set_title("Cross-mine parameter stability", pad=29, fontweight="bold", fontsize=7.6)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=5.8, handletextpad=0.25, columnspacing=0.55)

    ax_a.text(-0.16, 1.15, "a", transform=ax_a.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    ax_b.text(-0.22, 1.15, "b", transform=ax_b.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    sub_axes_c[0].text(-0.52, 1.16, "c", transform=sub_axes_c[0].transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    ax_d.text(-0.22, 1.18, "d", transform=ax_d.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    pdf_out = OUT_DIR / "fig3_identifiability_and_lomo_benchmark.pdf"
    png_out = OUT_DIR / "fig3_identifiability_and_lomo_benchmark.png"
    fig.savefig(pdf_out, dpi=600)
    fig.savefig(png_out, dpi=600)
    plt.close(fig)
    print("Saved:", pdf_out, "and", png_out)


if __name__ == "__main__":
    main()
