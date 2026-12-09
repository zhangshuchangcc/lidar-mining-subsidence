#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Figure 6: C-Band vs L-Band InSAR Phase-Aliasing Envelope & Sentinel-2 Canopy Moisture Buffering."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from shapely.geometry import LineString, box
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
import matplotlib.gridspec as gridspec

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
from src.plotting_utils import set_plot_style, figure_size_mm
from src.physics_models import Scene
from src.validation_and_sar import los_vector

from src.figure_paths import figure_directory, published_input

OUT_DIR = figure_directory()
OUT_DIR.mkdir(parents=True, exist_ok=True)


def simulate_advancing_panel_fringes(viz: np.lib.npyio.NpzFile, df_par: pd.DataFrame, v_adv: float = 12.0):
    z1_2m = viz["bailey_z1"]
    H_2m = viz["bailey_H"]
    lbl_2m = viz["bailey_panel_labels"]

    z20 = z1_2m.reshape(160, 10, 160, 10).mean(axis=(1, 3))
    h20 = H_2m.reshape(160, 10, 160, 10).mean(axis=(1, 3))
    lbl20 = lbl_2m[5::10, 5::10].astype(np.int32)

    counts = np.bincount(lbl20.ravel())
    counts[0] = 0
    pid = int(np.argmax(counts))
    panel = lbl20 == pid

    rr, cc = np.indices(panel.shape)
    coords = np.column_stack((cc[panel], -rr[panel])) * 20.0
    axis = np.linalg.eigh(np.cov(coords.T))[1][:, -1]
    if axis[0] < 0:
        axis = -axis
    dist = (cc * axis[0] - rr * axis[1]) * 20.0
    dist -= dist[panel].min()
    length = float(dist[panel].max())

    par_row = df_par[(df_par["method"] == "EL-TGIM") & (df_par["held_out"] == "Bailey")].iloc[0]
    theta = np.array([float(par_row[k]) for k in ("w_max", "tan_beta", "b", "alpha_d", "kappa_g")])

    c_t = 0.08
    t0 = 0.52 * length / v_adv
    fields = []
    for t_cur in (t0, t0 + 12.0):
        age = np.maximum(t_cur - dist / v_adv, 0.0)
        wt = -np.expm1(-c_t * age)
        f = Scene(z20, h20, panel.astype(np.int32), 20.0, source_weight=wt).forward(theta)
        fields.append(np.array([f.ux, f.uy, -f.w]))
    diff_3d = fields[1] - fields[0]

    look = los_vector("ascending")
    d_los = np.einsum("i,ijk->jk", look, diff_3d)
    support = ndi.distance_transform_edt(~panel) * 20.0 <= 350.0

    out = {"z20": z20, "panel": panel, "support": support}
    for tag, lam in (("C", 0.0555), ("L", 0.236)):
        phi = d_los * (4.0 * np.pi / lam)
        wrapped = (phi + np.pi) % (2.0 * np.pi) - np.pi
        alias = np.zeros(panel.shape, dtype=bool)
        alias[:, :-1] |= support[:, :-1] & support[:, 1:] & (np.abs(np.diff(phi, axis=1)) > np.pi)
        alias[:-1, :] |= support[:-1, :] & support[1:, :] & (np.abs(np.diff(phi, axis=0)) > np.pi)
        out[f"wrap_{tag}"] = wrapped
        out[f"alias_{tag}"] = alias
        out[f"frac_{tag}"] = float(alias[support].mean())
    return out


def main():
    set_plot_style()
    mpl.rcParams["mathtext.fontset"] = "stix"

    df_sar = pd.read_csv(published_input("insar_aliasing_envelope.csv"))
    df_eco = pd.read_csv(published_input("sentinel2_ecohydro_strain.csv"))
    df_par = pd.read_csv(published_input("lomo_parameter_estimates.csv"))
    viz = np.load(published_input("viz_rasters_enlow_bailey.npz"))

    sim = simulate_advancing_panel_fringes(viz, df_par, v_adv=12.0)

    fig = plt.figure(figsize=figure_size_mm(178.0, 142.0))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[0.98, 1.04],
        width_ratios=[1.0, 1.0],
        left=0.095, right=0.895, bottom=0.085, top=0.910,
        wspace=0.30, hspace=0.48,
    )

    ls = LightSource(azdeg=315, altdeg=42)
    hs20 = ls.hillshade(sim["z20"], vert_exag=1.3, dx=20.0, dy=20.0)
    ext_km = [0.0, 3.2, 0.0, 3.2]

    pr, pc = np.nonzero(sim["support"])
    x0 = max(0.08, pc.min() * 0.02 - 0.08)
    x1 = min(3.12, pc.max() * 0.02 + 0.08)
    y0 = max(0.08, (160 - pr.max()) * 0.02 - 0.08)
    y1 = min(1.88, (160 - pr.min()) * 0.02 + 0.08)

    # Mask panel contour strictly inside [x0+0.03, x1-0.03] x [y0+0.03, y1-0.03] so contour strokes never touch outer spines/ticks!
    yy = np.linspace(3.19, 0.01, 160)
    xx = np.linspace(0.01, 3.19, 160)
    XX_g, YY_g = np.meshgrid(xx, yy)
    inside_win = (XX_g >= x0 + 0.03) & (XX_g <= x1 - 0.03) & (YY_g >= y0 + 0.03) & (YY_g <= y1 - 0.03)
    panel_masked = np.where(inside_win, sim["panel"].astype(float), np.nan)

    # Panel a & b: C-Band Sentinel-1 vs L-Band NISAR/ALOS-2 12-Day Interferograms
    gs_ab = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0, :], width_ratios=[1.0, 1.0, 0.038], wspace=0.14)
    ax_a = fig.add_subplot(gs_ab[0, 0])
    ax_b = fig.add_subplot(gs_ab[0, 1])
    cax_p = fig.add_subplot(gs_ab[0, 2])

    cbox_sar = box(x0 + 0.04, y0 + 0.04, x1 - 0.04, y1 - 0.04)
    for k_i, (ax_cur, band_tag, title_str) in enumerate([
        (ax_a, "C", f"C-band Sentinel-1 (5.6 cm; {sim['frac_C']*100:.1f}% aliased)"),
        (ax_b, "L", f"L-band ALOS-2 / NISAR (23.6 cm; {sim['frac_L']*100:.1f}% aliased)"),
    ]):
        ax_cur.imshow(hs20, cmap="Greys_r", extent=ext_km, origin="upper", vmin=0.12, vmax=0.95)
        w_map = np.where(sim["support"], sim[f"wrap_{band_tag}"], np.nan)
        im_p = ax_cur.imshow(w_map, cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi, alpha=0.82, extent=ext_km, origin="upper")

        # Render aliased pixel mask as crisp semi-transparent crimson raster + shapely-clipped boundary strokes (zero PDF hatch bleed!)
        al_rgba = np.zeros((*sim["panel"].shape, 4), dtype=float)
        al_mask = sim[f"alias_{band_tag}"] & inside_win
        al_rgba[al_mask] = [0.725, 0.110, 0.110, 0.34]
        ax_cur.imshow(al_rgba, extent=ext_km, origin="upper")

        for mask_arr, col_ln, lw_ln in [(panel_masked, "#0F172A", 0.90), (al_mask.astype(float), "#B91C1C", 0.85)]:
            if np.nanmax(mask_arr) > 0.5:
                fig_tmp, ax_tmp = plt.subplots()
                cs_tmp = ax_tmp.contour(xx, yy, np.nan_to_num(mask_arr, nan=0.0), levels=[0.5])
                segs = cs_tmp.allsegs[0] if hasattr(cs_tmp, "allsegs") and len(cs_tmp.allsegs) else []
                plt.close(fig_tmp)
                for seg in segs:
                    if len(seg) >= 2:
                        clipped = LineString(seg).intersection(cbox_sar)
                        lines = [clipped] if clipped.geom_type == "LineString" else [g for g in getattr(clipped, "geoms", []) if g.geom_type == "LineString"]
                        for ln in lines:
                            xk, yk = ln.xy
                            ax_cur.plot(xk, yk, color=col_ln, lw=lw_ln, clip_on=True)

        ax_cur.set_xlim(x0, x1)
        ax_cur.set_ylim(y0, y1)
        for sp in ("top", "right", "left", "bottom"):
            ax_cur.spines[sp].set_visible(True)
            ax_cur.spines[sp].set_linewidth(0.65)
        ax_cur.set_xlabel("Local east (Bailey 20 m SAR grid, km)")
        ax_cur.set_title(title_str, fontsize=7.3, fontweight="bold", pad=7)
        if k_i == 1:
            ax_cur.set_yticklabels([])
    ax_a.set_ylabel("Local north (km)")

    cb_p = fig.colorbar(im_p, cax=cax_p, ticks=[-np.pi, 0, np.pi])
    cb_p.ax.set_yticklabels([r"$-\pi$", "0", r"$+\pi$"])
    cb_p.set_label("Wrapped phase (rad)", fontsize=6.6)
    cb_p.ax.tick_params(labelsize=6.1)

    # Panel c: Observability Envelope vs Longwall Face Advance Rate (4-18 m/d)
    ax_c = fig.add_subplot(gs[1, 0])
    df_sar["aliased_ha"] = df_sar["alias_fraction"] * df_sar["n"] * 400.0 / 10000.0
    speeds = sorted(df_sar["v_adv_m_day"].unique())

    curve_specs = [
        ("C", "ascending", "#B91C1C", "-", "s", "C-band asc."),
        ("C", "descending", "#64748B", "--", "d", "C-band desc."),
        ("L", "ascending", "#0F766E", "-", "o", "L-band asc."),
        ("L", "descending", "#0D9488", "--", "^", "L-band desc."),
    ]
    for b_code, orb, col, ls_s, mk, lbl in curve_specs:
        sub = df_sar[(df_sar["band"] == b_code) & (df_sar["orbit"] == orb)]
        grp = sub.groupby("v_adv_m_day")["aliased_ha"]
        mu = grp.mean().reindex(speeds).to_numpy()
        sd = grp.std(ddof=1).reindex(speeds).to_numpy()
        ax_c.fill_between(speeds, np.maximum(0, mu - sd), mu + sd, color=col, alpha=0.13, lw=0)
        ax_c.plot(speeds, mu, linestyle=ls_s, marker=mk, color=col, lw=1.5, ms=3.9, label=lbl)

    v12_err = df_sar[df_sar["v_adv_m_day"] == 12]["vertical_rmse_m"].mean() * 1000.0
    ax_c.axvspan(8.0, 15.0, color="#F8FAFC", zorder=0)
    ax_c.text(9.8, 33.2, f"8–15 m/d advance\n1-LOS error: {v12_err:.1f} mm",
              fontsize=5.9, color="#334155", ha="center", va="top",
              bbox=dict(boxstyle="square,pad=0.20", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.45))

    ax_c.set_xlim(3.5, 18.5)
    ax_c.set_ylim(0.0, 35.5)
    ax_c.set_xlabel(r"Longwall face advance rate $v_{\mathrm{adv}}$ ($\mathrm{m\,d^{-1}}$; 12-day revisit)")
    ax_c.set_ylabel("Aliased dynamic area (ha / panel)")
    ax_c.set_title("C-band vs. L-band phase aliasing area", pad=28, fontweight="bold", fontsize=7.5)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=6.0, handlelength=1.3, columnspacing=0.7)

    # Panel d: Sentinel-2 Summer Canopy Moisture (Delta NDMI) vs Principal Strain
    ax_d = fig.add_subplot(gs[1, 1])
    s2 = df_eco[(df_eco.get("sensor") == "sentinel-2-l2a") & (df_eco.get("status") == "observed")].copy()
    strain_order = ["compressional", "neutral", "moderate", "severe"]
    strain_lbls = [
        "Compress.\n($<-1$)",
        "Neutral\n($-1$ to $1$)",
        "Mod. tensile\n($1$ to $3$)",
        "Severe\n($>3\\,\\mathrm{mm/m}$)",
    ]
    x_s = np.arange(len(strain_order))
    ax_d.axhspan(-0.01, 0.01, color="#F1F5F9", zorder=0, label="Neutral $\\pm 0.01$ band")
    ax_d.axhline(0.0, color="#64748B", ls="--", lw=0.85, zorder=1)

    if len(s2):
        rng = np.random.default_rng(19)
        bar_cols = ["#64748B", "#94A3B8", "#D97706", "#B91C1C"]
        for i_b, sb in enumerate(strain_order):
            sub_b = s2[s2["strain_bin"] == sb]
            vals = sub_b["paired_difference_NDMI"].dropna().to_numpy()
            if len(vals):
                w_n = sub_b.loc[sub_b["paired_difference_NDMI"].notna(), "n_matched"].to_numpy(dtype=float)
                mu_w = float(np.average(vals, weights=w_n)) if w_n.sum() > 0 else float(np.mean(vals))
                ax_d.bar(
                    i_b, mu_w, width=0.50, color=bar_cols[i_b], alpha=0.85, zorder=2,
                    label="Pixel-weighted mean" if i_b == 0 else None,
                )
                ax_d.scatter(
                    np.full(len(vals), i_b) + rng.uniform(-0.11, 0.11, len(vals)),
                    vals, s=12, color="#FFFFFF", edgecolor="#0F172A", lw=0.60, zorder=5,
                    label="Mine-year cohort (n=8)" if i_b == 0 else None,
                )

    ax_d.set_ylim(-0.060, 0.070)
    ax_d.set_xticks(x_s)
    ax_d.set_xticklabels(strain_lbls, fontsize=6.2)
    ax_d.set_ylabel(r"Matched $\Delta\mathrm{NDMI}$ (mined $-$ control)")
    ax_d.set_title("Two-mine canopy moisture response", pad=28, fontweight="bold", fontsize=7.5)
    if len(s2):
        ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=5.7, columnspacing=0.55, handletextpad=0.35)

    fig.canvas.draw()
    pa, pb, pc, pd_p = ax_a.get_position(), ax_b.get_position(), ax_c.get_position(), ax_d.get_position()
    x_c1 = max(0.012, min(pa.x0, pc.x0) - 0.072)
    x_c2 = min(pb.x0, pd_p.x0) - 0.052
    y_r1 = max(pa.y1, pb.y1) + 0.046
    y_r2 = max(pc.y1, pd_p.y1) + 0.055
    fig.text(x_c1, y_r1, "a", fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    fig.text(x_c2, y_r1, "b", fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    fig.text(x_c1, y_r2, "c", fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    fig.text(x_c2, y_r2, "d", fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    pdf_out = OUT_DIR / "fig6_insar_aliasing_and_ecohydrology.pdf"
    png_out = OUT_DIR / "fig6_insar_aliasing_and_ecohydrology.png"
    fig.savefig(pdf_out, dpi=600)
    fig.savefig(png_out, dpi=600)
    plt.close(fig)
    print("Saved:", pdf_out, "and", png_out)


if __name__ == "__main__":
    main()
