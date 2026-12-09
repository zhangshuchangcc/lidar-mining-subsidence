#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Figure 5: Independent 2-m Horizontal Vector Validation, Mechanism Ablation & Resolution Scaling."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from shapely.geometry import LineString, box
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
import matplotlib.gridspec as gridspec

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
from src.plotting_utils import set_plot_style, figure_size_mm

from src.figure_paths import figure_directory, published_input

OUT_DIR = figure_directory()
OUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_clipped_lines(ax, polys_arr: np.ndarray, H_tot_km: float, clip_box, color: str = "#0F172A", lw: float = 0.72):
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

    df_ncc = pd.read_csv(published_input("horizontal_5mines_ties.csv"))
    df_h5 = pd.read_csv(published_input("horizontal_stratified_summary.csv"))
    df_abl = pd.read_csv(published_input("ablation_study.csv"))
    df_syn = pd.read_csv(published_input("synthetic_identifiability_stress.csv"))
    viz = np.load(published_input("viz_rasters_enlow_bailey.npz"))

    fig = plt.figure(figsize=figure_size_mm(178.0, 148.0))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.05, 1.0],
        width_ratios=[0.90, 1.12],
        left=0.140, right=0.975, bottom=0.082, top=0.892,
        wspace=0.68, hspace=0.48,
    )

    # Panel a: 2-m High-Curvature Scarp Vector Field (Bailey)
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], width_ratios=[1.0, 0.048], wspace=0.06)
    ax_a = fig.add_subplot(gs_a[0, 0])
    cax_a = fig.add_subplot(gs_a[0, 1])

    obs_ties = df_ncc.copy()
    target_mine = "Bailey"
    pref = "bailey_"

    z1 = viz[pref + "z1"]
    ux_m = viz[pref + "u_x"]
    uy_m = viz[pref + "u_y"]
    umag = np.hypot(ux_m, uy_m)
    polys = viz[pref + "panel_polys"]
    gt = viz[pref + "geotransform"]
    x_left, dx, _, y_top, _, _ = gt

    ties_m = obs_ties[obs_ties["mine"] == target_mine].copy()
    ties_m["loc_e_km"] = (ties_m["east_m"] - x_left) * 0.001
    ties_m["loc_n_km"] = (z1.shape[0] * dx - (y_top - ties_m["north_m"])) * 0.001

    H_tot_km = z1.shape[0] * dx * 0.001
    W_tot_km = z1.shape[1] * dx * 0.001
    ce = float(np.clip(ties_m["loc_e_km"].median(), 0.78, W_tot_km - 0.78))
    cn = float(np.clip(ties_m["loc_n_km"].median(), 0.78, H_tot_km - 0.78))
    win_half = 0.72
    xl0, xl1 = ce - win_half, ce + win_half
    yl0, yl1 = cn - win_half, cn + win_half
    cbox_a = box(xl0 + 0.02, yl0 + 0.02, xl1 - 0.02, yl1 - 0.02)

    ls = LightSource(azdeg=315, altdeg=42)
    hs = ls.hillshade(z1, vert_exag=1.25, dx=2.0, dy=2.0)
    ext_full = [0.0, W_tot_km, 0.0, H_tot_km]
    ax_a.imshow(hs, cmap="Greys_r", extent=ext_full, origin="upper", vmin=0.12, vmax=0.95)
    im_u = ax_a.imshow(
        np.where(umag > 0.02, umag, np.nan),
        cmap="YlGnBu", vmin=0.0, vmax=0.65, alpha=0.72, extent=ext_full, origin="upper",
    )

    plot_clipped_lines(ax_a, polys, H_tot_km, cbox_a, color="#0F172A", lw=0.72)

    q_scale = 2.8
    # Keep ONLY arrows whose BOTH tail AND tip stay strictly inside plot margins and clear of the scale-bar box
    sb_x0, sb_y0, sb_w, sb_h = xl0 + 0.035, yl0 + 0.035, 0.445, 0.145
    in_win = ties_m.sort_values("snr", ascending=False).copy()
    kept_idx, pts_kept = [], []
    for idx_r, r_tie in in_win.iterrows():
        x0_p, y0_p = float(r_tie["loc_e_km"]), float(r_tie["loc_n_km"])
        x1_m, y1_m = x0_p + float(r_tie["ux_model_m"]) / q_scale, y0_p + float(r_tie["uy_model_m"]) / q_scale
        x1_t, y1_t = x0_p + float(r_tie["ux_ncc_m"]) / q_scale, y0_p + float(r_tie["uy_ncc_m"]) / q_scale
        xs_all = (x0_p, x1_m, x1_t)
        ys_all = (y0_p, y1_m, y1_t)
        if min(xs_all) < xl0 + 0.06 or max(xs_all) > xl1 - 0.06 or min(ys_all) < yl0 + 0.06 or max(ys_all) > yl1 - 0.06:
            continue
        if any((sb_x0 - 0.03 <= px <= sb_x0 + sb_w + 0.03) and (sb_y0 - 0.03 <= py <= sb_y0 + sb_h + 0.03)
               for px, py in ((x0_p, y0_p), (x1_m, y1_m), (x1_t, y1_t))):
            continue
        p_cur = np.array([x0_p, y0_p])
        if all(np.linalg.norm(p_cur - p_old) >= 0.11 for p_old in pts_kept):
            kept_idx.append(idx_r)
            pts_kept.append(p_cur)
        if len(kept_idx) >= 22:
            break
    sub_q = in_win.loc[kept_idx]

    if len(sub_q):
        ax_a.quiver(
            sub_q["loc_e_km"], sub_q["loc_n_km"],
            sub_q["ux_model_m"], sub_q["uy_model_m"],
            color="#0F766E", angles="xy", scale_units="xy", scale=q_scale,
            width=0.0068, headwidth=3.5, label="EL-TGIM", zorder=5,
        )
        ax_a.quiver(
            sub_q["loc_e_km"], sub_q["loc_n_km"],
            sub_q["ux_ncc_m"], sub_q["uy_ncc_m"],
            color="#B91C1C", angles="xy", scale_units="xy", scale=q_scale,
            width=0.0055, headwidth=3.3, alpha=0.88, label="Terrain-NCC", zorder=6,
        )

    # Exact matching displacement-vector scale bar (0.5 m plotted with identical quiver scale)
    ax_a.add_patch(
        mpl.patches.Rectangle(
            (sb_x0, sb_y0), sb_w, sb_h,
            facecolor="#FFFFFF", edgecolor="#64748B", lw=0.55, alpha=0.94, zorder=9,
        )
    )
    sb_y_mid = sb_y0 + 0.50 * sb_h
    ax_a.quiver(
        [sb_x0 + 0.025], [sb_y_mid], [0.5], [0.0],
        color="#0F172A", angles="xy", scale_units="xy", scale=q_scale,
        width=0.0068, headwidth=3.5, zorder=10,
    )
    ax_a.text(
        sb_x0 + 0.025 + 0.5 / q_scale + 0.022, sb_y_mid, "0.5 m",
        va="center", ha="left", fontsize=5.9, fontweight="bold", color="#0F172A", zorder=10,
    )

    ax_a.set_xlim(xl0, xl1)
    ax_a.set_ylim(yl0, yl1)
    for sp in ("top", "right", "left", "bottom"):
        ax_a.spines[sp].set_visible(True)
        ax_a.spines[sp].set_linewidth(0.65)
    ax_a.set_xlabel("Local east (Bailey, km)")
    ax_a.set_ylabel("Local north (km)")
    ax_a.set_title("2 m scarp horizontal vectors", pad=22, fontweight="bold", fontsize=7.5)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=6.1, handletextpad=0.35, columnspacing=0.7)

    cb_a = fig.colorbar(im_u, cax=cax_a, ticks=[0.0, 0.2, 0.4, 0.6])
    cb_a.set_label(r"$|\mathbf{u}_h|$ (m)", fontsize=6.5)
    cb_a.ax.tick_params(labelsize=6.0)

    # Panel b: 5-Mine 2-m Horizontal Scarp Validation vs. Zero-Displacement Null
    ax_b = fig.add_subplot(gs[0, 1])

    def calc_strat_delta(sub_df: pd.DataFrame, B: int = 5000, seed: int = 2026) -> tuple[float, float, float, float, float, float]:
        ex = sub_df["vector_err_eltgim_m"].to_numpy(float)
        ez = sub_df["vector_err_zero_m"].to_numpy(float)
        ang = sub_df["angular_err_deg"].to_numpy(float)
        ux_o, uy_o = sub_df["ux_ncc_m"].to_numpy(float), sub_df["uy_ncc_m"].to_numpy(float)
        ux_m, uy_m = sub_df["ux_model_m"].to_numpy(float), sub_df["uy_model_m"].to_numpy(float)
        r_p = float(np.corrcoef(np.concatenate([ux_o, uy_o]), np.concatenate([ux_m, uy_m]))[0, 1])
        d_mm = (float(np.sqrt(np.mean(ex**2))) - float(np.sqrt(np.mean(ez**2)))) * 1000.0
        rng_b = np.random.default_rng(seed)
        mines = sub_df["mine"].to_numpy()
        s1 = np.zeros(B)
        s2 = np.zeros(B)
        for m in np.unique(mines):
            ix = np.flatnonzero(mines == m)
            w = rng_b.multinomial(len(ix), np.full(len(ix), 1.0 / len(ix)), size=B)
            s1 += w @ (ex[ix] ** 2)
            s2 += w @ (ez[ix] ** 2)
        bd = (np.sqrt(s1 / len(sub_df)) - np.sqrt(s2 / len(sub_df))) * 1000.0
        return d_mm, float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5)), r_p, float(np.mean(ang < 90.0) * 100.0), float(np.median(ang))

    steep_mines = ["Bailey", "Cumberland", "Monongalia"]
    cm_mines = ["Cumberland", "Monongalia"]
    row_defs = [
        ("All 5 mines (460)",             df_ncc,                                                                                    6.35, "#475569", "o", 4.0, False),
        ("Bailey: inward (72)",           df_ncc[(df_ncc["mine"] == "Bailey") & (df_ncc["aspect_class"] == "inward")],               5.05, "#0F766E", "s", 4.2, True),
        (r"Bailey inw. $\geq$0.31 (30)",  df_ncc[(df_ncc["mine"] == "Bailey") & (df_ncc["aspect_class"] == "inward") & (df_ncc["u_mod_mag_m"] >= 0.31)], 4.05, "#0F766E", "D", 4.4, True),
        ("Other 4: inward (192)",         df_ncc[(df_ncc["mine"] != "Bailey") & (df_ncc["aspect_class"] == "inward")],               3.05, "#64748B", "o", 3.9, False),
        (r"Cumb.+Mono. $\geq$0.31 (51)",  df_ncc[(df_ncc["mine"].isin(cm_mines)) & (df_ncc["aspect_class"] == "inward") & (df_ncc["u_mod_mag_m"] >= 0.31)], 2.05, "#64748B", "D", 3.9, False),
        ("All 5: outward (196)",          df_ncc[df_ncc["aspect_class"] == "outward"],                                               0.75, "#B91C1C", "o", 4.0, False),
        (r"3 steep outw. $\geq$0.31 (57)", df_ncc[(df_ncc["mine"].isin(steep_mines)) & (df_ncc["aspect_class"] == "outward") & (df_ncc["u_mod_mag_m"] >= 0.31)], -0.25, "#B91C1C", "D", 4.3, False),
    ]

    ax_b.axvspan(-184.0, 0.0, color="#F0FDFA", alpha=0.65, zorder=0)
    ax_b.axvspan(0.0, 152.0, color="#FEF2F2", alpha=0.52, zorder=0)
    ax_b.axvline(0.0, color="#0F172A", ls="--", lw=0.85, zorder=2)
    ax_b.axhline(5.70, color="#CBD5E1", ls="-", lw=0.60, zorder=1)
    ax_b.axhline(1.40, color="#CBD5E1", ls="-", lw=0.60, zorder=1)

    ys_b, lbls_b = [], []
    calc_cache = {}
    for lbl, sub_df, yv, col, mk, ms_v, is_bold in row_defs:
        d_mm, lo_mm, hi_mm, r_p, acute_pct, med_ang = calc_strat_delta(sub_df)
        ax_b.errorbar(
            d_mm, yv,
            xerr=[[max(0.0, d_mm - lo_mm)], [max(0.0, hi_mm - d_mm)]],
            fmt=mk, ms=ms_v, color=col, ecolor=col,
            elinewidth=1.05 if is_bold else 0.90, capsize=1.8, zorder=5,
        )
        ys_b.append(yv)
        lbls_b.append(lbl)
        calc_cache[lbl] = (d_mm, lo_mm, hi_mm, r_p, acute_pct, med_ang)

    b_all = calc_cache["Bailey: inward (72)"]
    b_hi = calc_cache[r"Bailey inw. $\geq$0.31 (30)"]
    o4_in = calc_cache["Other 4: inward (192)"]
    ax_b.text(
        10.0, 4.55,
        f"Bailey inw. (72 / 30):\nr = {b_all[3]:.2f} / {b_hi[3]:.2f}\n{b_all[4]:.0f}% / {b_hi[4]:.0f}% acute",
        ha="left", va="center", fontsize=5.15, linespacing=1.45, color="#0F766E",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#FFFFFF", edgecolor="#99F6E4", lw=0.45, alpha=0.95),
        zorder=6,
    )
    ax_b.text(
        -177.0, 0.25,
        f"50% ext. ties > 0.31 m\nOther 4 inw. (192):\nΔRMSE {o4_in[0]:+.1f} mm (n.s.)",
        ha="left", va="center", fontsize=5.15, linespacing=1.45, color="#475569",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.45, alpha=0.95),
        zorder=6,
    )

    ax_b.text(-92.0, 7.15, "EL-TGIM beats zero null", ha="center", va="center", fontsize=5.55, fontweight="bold", color="#0F766E")
    ax_b.text(76.0, 7.15, "Zero null better", ha="center", va="center", fontsize=5.55, fontweight="bold", color="#B91C1C")

    ax_b.set_yticks(ys_b)
    ax_b.set_yticklabels(lbls_b, fontsize=5.65)
    for idx_y in (1, 2):
        ax_b.get_yticklabels()[idx_y].set_fontweight("bold")
        ax_b.get_yticklabels()[idx_y].set_color("#0F766E")
    ax_b.get_yticklabels()[6].set_color("#B91C1C")
    ax_b.set_xlim(-184.0, 152.0)
    ax_b.set_xticks([-150, -100, -50, 0, 50, 100])
    ax_b.set_ylim(-0.95, 7.60)
    ax_b.set_xlabel(r"$\Delta$Vector RMSE vs. zero null (mm; 95% CI)")
    ax_b.set_title("5-mine horizontal validation by site & aspect", pad=22, fontweight="bold", fontsize=7.4)

    # Panel c: 6-Variant Physical Mechanism Ablation (Steep-Rib RMSE & |B_dipole|)
    ax_c = fig.add_subplot(gs[1, 0])
    abl_order = [
        "EL-TGIM",
        "Linearized Advection",
        "w/o Downslope Shear Drift",
        "w/o Cantilever Rib Offset",
        "w/o Variable Overburden",
        "w/o Topographic Advection",
    ]
    abl_short = [
        "Full EL-TGIM",
        "Linearized pull.",
        "w/o Slope shear",
        "w/o Rib offset",
        "w/o Var. depth",
        "w/o Advection",
    ]
    sub_ab = df_abl[df_abl["mine"] != "Pooled"].copy()
    ya = np.arange(len(abl_order))[::-1]
    rng = np.random.default_rng(7)

    for idx_a, m_key in enumerate(abl_order):
        yi = ya[idx_a]
        rows_a = sub_ab[sub_ab["method"] == m_key]
        sr_vals = rows_a["steep_rib_rmse_m"].to_numpy()
        dip_vals = np.abs(rows_a["B_dipole_m"].to_numpy())

        col_main = "#0F766E" if idx_a == 0 else "#64748B"
        ax_c.barh(yi + 0.17, np.mean(sr_vals), height=0.30, color=col_main, alpha=0.88,
                  label="Steep-rib RMSE" if idx_a == 0 else None)
        ax_c.errorbar(np.mean(sr_vals), yi + 0.17, xerr=np.std(sr_vals, ddof=1),
                      fmt="none", ecolor="#0F172A", elinewidth=0.75, capsize=1.6)
        ax_c.scatter(sr_vals, np.full_like(sr_vals, yi + 0.17) + rng.uniform(-0.03, 0.03, len(sr_vals)),
                     s=7, color="#FFFFFF", edgecolor="#0F172A", lw=0.45, zorder=5)

        col_dip = "#B91C1C"
        ax_c.barh(yi - 0.17, np.mean(dip_vals), height=0.30, color=col_dip, alpha=0.82,
                  label=r"Dipole $|B_{\mathrm{dipole}}|$" if idx_a == 0 else None)
        ax_c.errorbar(np.mean(dip_vals), yi - 0.17, xerr=np.std(dip_vals, ddof=1),
                      fmt="none", ecolor="#0F172A", elinewidth=0.75, capsize=1.6)

    ax_c.set_yticks(ya)
    ax_c.set_yticklabels(abl_short, fontsize=6.4)
    ax_c.get_yticklabels()[0].set_fontweight("bold")
    ax_c.get_yticklabels()[0].set_color("#0F766E")
    ax_c.set_xlim(0.0, 0.56)
    ax_c.set_xlabel("Error / dipole (m; mean $\\pm$ SD)")
    ax_c.set_title("Physical mechanism ablation", pad=22, fontweight="bold", fontsize=7.5)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=6.0, columnspacing=0.6)

    # Panel d: DEM Resolution Coarsening Sensitivity (2 m -> 30 m)
    ax_d = fig.add_subplot(gs[1, 1])
    sub_dx = df_syn[(np.isclose(df_syn["slope_scale"], 1.0)) & (np.isclose(df_syn["noise_sigma_m"], 0.15))].sort_values("dx_m")
    dxs = sub_dx["dx_m"].to_numpy()
    b_dx = sub_dx["b"].to_numpy()
    b_se = np.where(np.isfinite(sub_dx["cluster_se_b"]), sub_dx["cluster_se_b"], 0.05)
    b_true = float(sub_dx["true_b"].iloc[0])
    rmse_dx = sub_dx["rmse_m"].to_numpy()

    ax_d.axhline(b_true, color="#0F766E", ls="--", lw=0.9, label=r"True $b=0.32$")
    ax_d.fill_between(dxs, b_dx - 1.96 * b_se, b_dx + 1.96 * b_se, color="#0F766E", alpha=0.16, lw=0)
    ax_d.plot(dxs, b_dx, "-o", color="#0F766E", lw=1.55, ms=4.3, label=r"$\hat{b} \pm 95\%$ CI")
    ax_d.plot(dxs, rmse_dx, "--s", color="#475569", lw=1.25, ms=3.8, label="RMSE (m)")

    ax_d.axvspan(1.5, 6.2, color="#F0FDFA", zorder=0)
    ax_d.text(3.8, 0.03, "LiDAR", fontsize=6.0, color="#0F766E", ha="center", va="bottom")
    ax_d.text(26.5, 0.03, "Global DEM", fontsize=6.0, color="#64748B", ha="center", va="bottom")

    ax_d.set_xticks([2, 5, 10, 20, 30])
    ax_d.set_xlim(1.0, 31.5)
    ax_d.set_ylim(0.0, 0.72)
    ax_d.set_xlabel("DEM grid spacing $\\Delta x$ (m)")
    ax_d.set_ylabel("Parameter / RMSE (m)")
    ax_d.set_title("Spatial resolution coarsening limit", pad=22, fontweight="bold", fontsize=7.5)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=5.8, handlelength=1.2, columnspacing=0.5)

    fig.canvas.draw()
    pa, pb, pc, pd_p = ax_a.get_position(), ax_b.get_position(), ax_c.get_position(), ax_d.get_position()
    x_c1 = max(0.012, min(pa.x0, pc.x0) - 0.135)
    x_c2 = min(pb.x0, pd_p.x0) - 0.072
    y_r1 = max(pa.y1, pb.y1) + 0.055
    y_r2 = max(pc.y1, pd_p.y1) + 0.055
    fig.text(x_c1, y_r1, "a", fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    fig.text(x_c2, y_r1, "b", fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    fig.text(x_c1, y_r2, "c", fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    fig.text(x_c2, y_r2, "d", fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    pdf_out = OUT_DIR / "fig5_horizontal_validation_and_ablation.pdf"
    png_out = OUT_DIR / "fig5_horizontal_validation_and_ablation.png"
    fig.savefig(pdf_out, dpi=600)
    fig.savefig(png_out, dpi=600)
    plt.close(fig)
    print("Saved:", pdf_out, "and", png_out)


if __name__ == "__main__":
    main()
