#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Figure 2: Pure vector 2.5D geophysical & semi-Lagrangian mechanism schematic."""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
from src.plotting_utils import SvgSchematicCanvas, export_svg_to_pdf_and_png

from src.figure_paths import figure_directory

OUT_DIR = figure_directory()
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_vector_field_tile(cv: SvgSchematicCanvas, x: float, y: float, w: float, h: float, kind: str) -> None:
    """Draw pure vector SVG mini physical-field glyphs."""
    cv.add_raw(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2.5" fill="#F8FAFC" stroke="#64748B" stroke-width="0.85"/>')
    cx1, cy1 = x + w * 0.50, y + h * 0.33
    cx2, cy2 = x + w * 0.50, y + h * 0.69

    if kind == "obs":
        # Two longwall troughs + opposing hillslope dipole fringes (cool teal trough + warm rim)
        for cy in (cy1, cy2):
            cv.add_raw(f'<rect x="{x+9:.1f}" y="{cy-8.5:.1f}" width="{w-18:.1f}" height="17" rx="5.5" fill="#CCFBF1" stroke="none"/>')
            cv.add_raw(f'<rect x="{x+14:.1f}" y="{cy-5.0:.1f}" width="{w-28:.1f}" height="10" rx="3.5" fill="#0F766E" fill-opacity="0.55" stroke="none"/>')
            # Dipole warm rim along upper-right upslope edge
            cv.add_raw(f'<path d="M {x+12:.1f},{cy-9.2:.1f} L {x+w-12:.1f},{cy-9.2:.1f}" stroke="#B91C1C" stroke-width="1.6" stroke-linecap="round" stroke-opacity="0.75"/>')
        # Subtle topographic contour curves
        cv.add_raw(f'<path d="M {x+4:.1f},{y+14:.1f} Q {x+w*0.5:.1f},{y+26:.1f} {x+w-4:.1f},{y+10:.1f}" fill="none" stroke="#94A3B8" stroke-width="0.65" stroke-dasharray="2,2"/>')
        cv.add_raw(f'<path d="M {x+4:.1f},{y+h-12:.1f} Q {x+w*0.5:.1f},{y+h-24:.1f} {x+w-4:.1f},{y+h-10:.1f}" fill="none" stroke="#94A3B8" stroke-width="0.65" stroke-dasharray="2,2"/>')

    elif kind == "vec3d":
        # Clean decoupled vertical subsidence troughs + inward horizontal displacement vectors
        for cy in (cy1, cy2):
            cv.add_raw(f'<rect x="{x+9:.1f}" y="{cy-8.0:.1f}" width="{w-18:.1f}" height="16" rx="5.0" fill="#CCFBF1" stroke="#0F766E" stroke-width="0.55" stroke-opacity="0.5"/>')
            cv.add_raw(f'<rect x="{x+15:.1f}" y="{cy-4.5:.1f}" width="{w-30:.1f}" height="9" rx="3.0" fill="#0F766E" fill-opacity="0.68" stroke="none"/>')
        # Crisp inward arrows from ribs toward trough center
        for ax_x in (x + 18, x + 32, x + 46):
            cv.add_raw(f'<line x1="{ax_x:.1f}" y1="{y+6:.1f}" x2="{ax_x:.1f}" y2="{cy1-5:.1f}" stroke="#0F172A" stroke-width="0.9" marker-end="url(#arrow-main)"/>')
            cv.add_raw(f'<line x1="{ax_x:.1f}" y1="{y+h-6:.1f}" x2="{ax_x:.1f}" y2="{cy2+5:.1f}" stroke="#0F172A" stroke-width="0.9" marker-end="url(#arrow-main)"/>')

    elif kind == "strain":
        # Ridge-shoulder & chain-pillar tensile strain rings
        cv.add_raw(f'<rect x="{x+7:.1f}" y="{cy1-10:.1f}" width="{w-14:.1f}" height="20" rx="6.0" fill="none" stroke="#B91C1C" stroke-width="1.8" stroke-opacity="0.80"/>')
        cv.add_raw(f'<rect x="{x+7:.1f}" y="{cy2-10:.1f}" width="{w-14:.1f}" height="20" rx="6.0" fill="none" stroke="#B91C1C" stroke-width="1.8" stroke-opacity="0.80"/>')
        # Central chain-pillar tensile concentration band
        mid_y = 0.5 * (cy1 + cy2)
        cv.add_raw(f'<line x1="{x+10:.1f}" y1="{mid_y:.1f}" x2="{x+w-10:.1f}" y2="{mid_y:.1f}" stroke="#B91C1C" stroke-width="2.2" stroke-linecap="round"/>')
        # Compressional cores in cool slate
        for cy in (cy1, cy2):
            cv.add_raw(f'<rect x="{x+15:.1f}" y="{cy-4.0:.1f}" width="{w-30:.1f}" height="8" rx="2.5" fill="#CBD5E1" stroke="none"/>')


def build_svg() -> Path:
    # 180 mm x 98 mm -> vw = 680.3, vh = 370.4
    cv = SvgSchematicCanvas(width_mm=180.0, height_mm=98.0)

    # Panel headers (strictly non-overlapping, bold lowercase a, b, c)
    cv.rich_text(14, 16, "a", size_px=11.5, bold=True, anchor="start")
    cv.rich_text(27, 16, "Dissected-plateau observation geometry", size_px=9.6, bold=True, anchor="start")

    cv.section_divider(282, 12, 358)
    cv.rich_text(294, 16, "b", size_px=11.5, bold=True, anchor="start")
    cv.rich_text(307, 16, "Semi-Lagrangian forward–inverse solver", size_px=9.6, bold=True, anchor="start")

    cv.section_divider(516, 12, 358)
    cv.rich_text(528, 16, "c", size_px=11.5, bold=True, anchor="start")
    cv.rich_text(541, 16, "Decoupled 3D fields", size_px=9.6, bold=True, anchor="start")

    # PANEL A: 2.5D Geological & Kinematic Cross-Section (x = 20..270)
    xs = np.linspace(24, 266, 121)

    def z_pre_y(x_arr: np.ndarray) -> np.ndarray:
        u = (x_arr - 24.0) / 242.0
        hill = (
            -34.0 * np.exp(-((u - 0.16) / 0.16) ** 2)
            + 33.0 * np.exp(-((u - 0.50) / 0.17) ** 2)
            - 46.0 * np.exp(-((u - 0.86) / 0.18) ** 2)
        )
        return 122.0 + hill

    y_surf1 = z_pre_y(xs)
    u_x = (xs - 24.0) / 242.0
    w_prof = 21.0 * 0.5 * (np.tanh((xs - 92.0) / 16.0) - np.tanh((xs - 198.0) / 16.0))
    dw_dx = np.gradient(w_prof, xs)
    dx_h = 11.0 * dw_dx / (np.max(np.abs(dw_dx)) + 1e-9)

    x_def = xs + dx_h
    y_def = y_surf1 + w_prof

    y_seam_top = 234.0 + 6.5 * u_x
    y_seam_bot = y_seam_top + 8.0

    # Overburden fill
    poly_ovb = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(x_def, y_def)) + " " + " ".join(
        f"{x:.1f},{y:.1f}" for x, y in zip(xs[::-1], y_seam_top[::-1])
    )
    cv.add_raw(f'<polygon points="{poly_ovb}" fill="#F1F5F9" stroke="none"/>')

    # Bedding lines (placed carefully away from text labels!)
    yb1 = y_def * 0.68 + y_seam_top * 0.32
    pts_b1 = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs[:95], yb1[:95]))
    cv.add_raw(f'<polyline points="{pts_b1}" fill="none" stroke="#CBD5E1" stroke-width="0.75" stroke-dasharray="3,3"/>')

    # Caving & fractured zone arch above longwall goaf [84..206]
    xg = np.linspace(84, 206, 60)
    ug = (xg - 145.0) / 61.0
    y_arch = (234.0 + 6.5 * (xg - 24.0) / 242.0) - 52.0 * np.maximum(0.0, 1.0 - ug**2)
    poly_arch = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xg, y_arch)) + " " + " ".join(
        f"{x:.1f},{234.0 + 6.5*(x-24.0)/242.0:.1f}" for x in xg[::-1]
    )
    cv.add_raw(f'<polygon points="{poly_arch}" fill="#E2E8F0" stroke="#64748B" stroke-width="0.85" stroke-dasharray="3,2"/>')

    # Underlay floor rock (tall enough for clean unobstructed labels!)
    poly_flr = f"24,{y_seam_bot[0]:.1f} 266,{y_seam_bot[-1]:.1f} 266,264 24,264"
    cv.add_raw(f'<polygon points="{poly_flr}" fill="#E2E8F0" stroke="#475569" stroke-width="0.8"/>')

    # Coal seam: chain pillars [24..78] & [212..266], mined goaf [78..212]
    cv.add_raw(f'<polygon points="24,{y_seam_top[0]:.1f} 78,235.5 78,243.5 24,{y_seam_bot[0]:.1f}" fill="#334155" stroke="#0F172A" stroke-width="0.8"/>')
    cv.add_raw(f'<polygon points="212,239.1 266,{y_seam_top[-1]:.1f} 266,{y_seam_bot[-1]:.1f} 212,247.1" fill="#334155" stroke="#0F172A" stroke-width="0.8"/>')
    cv.add_raw('<polygon points="78,235.5 212,239.1 212,247.1 78,243.5" fill="#CCFBF1" stroke="#0F766E" stroke-width="1.0"/>')

    # Cantilever hang-up offset bracket d(H) at left rib [78..94], label well above bracket!
    cv.add_raw('<line x1="78" y1="227" x2="94" y2="227" stroke="#0F172A" stroke-width="1.0"/>')
    cv.add_raw('<line x1="78" y1="224" x2="78" y2="230" stroke="#0F172A" stroke-width="1.0"/>')
    cv.add_raw('<line x1="94" y1="224" x2="94" y2="230" stroke="#0F172A" stroke-width="1.0"/>')
    cv.rich_text(68, 214, "$d(H)$", size_px=8.6, anchor="middle")

    # Pre-mining surface z1(x) and Post-mining surface z2(x)
    pts_z1 = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, y_surf1))
    pts_z2 = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(x_def, y_def))
    cv.add_raw(f'<polyline points="{pts_z1}" fill="none" stroke="#64748B" stroke-width="1.25" stroke-dasharray="4,2.5"/>')
    cv.add_raw(f'<polyline points="{pts_z2}" fill="none" stroke="#0F766E" stroke-width="1.75"/>')

    # Interior arch & floor labels (ZERO crossing lines!)
    cv.rich_text(145, 222, "Caved & fractured arch", size_px=8.0, color="#334155")
    cv.rich_text(145, 254, "Longwall goaf ($M$)", size_px=8.4, bold=True, color="#0F766E")
    cv.rich_text(51, 254, "Chain pillar", size_px=8.2, color="#334155")

    # Ridge depth dimension H(x,y) at x = 254
    cv.add_raw('<line x1="254" y1="78" x2="254" y2="237" stroke="#334155" stroke-width="0.95"/>')
    cv.add_raw('<line x1="251" y1="78" x2="257" y2="78" stroke="#334155" stroke-width="0.95"/>')
    cv.add_raw('<line x1="251" y1="237" x2="257" y2="237" stroke="#334155" stroke-width="0.95"/>')
    cv.rich_text(246, 160, "$H(x,y)$", size_px=9.0, anchor="end", color="#0F172A")

    # Legend in clean upper-left whitespace
    cv.add_raw('<line x1="28" y1="40" x2="48" y2="40" stroke="#64748B" stroke-width="1.3" stroke-dasharray="4,2.5"/>')
    cv.rich_text(54, 40, "Pre-mining LiDAR $z_1$", size_px=8.6, anchor="start", color="#334155")
    cv.add_raw('<line x1="28" y1="54" x2="48" y2="54" stroke="#0F766E" stroke-width="1.8"/>')
    cv.rich_text(54, 54, "Post-mining LiDAR $z_2$", size_px=8.6, anchor="start", color="#0F766E")

    # Tensile fissure markers on right convex ridge shoulder
    cv.add_raw('<path d="M 212,90 L 210,100 L 213,107" fill="none" stroke="#B91C1C" stroke-width="1.25"/>')
    cv.add_raw('<path d="M 221,83 L 219,92 L 221,99" fill="none" stroke="#B91C1C" stroke-width="1.25"/>')
    cv.rich_text(208, 63, "Ridge tensile zone ($\\varepsilon_1 > 0$)", size_px=8.4, color="#B91C1C")

    # Bottom Dipole Callout Box in Panel A (x=20..270, y=274..358  -  wide & tall so zero text touches box border or slope lines!)
    cv.add_raw('<rect x="20" y="274" width="252" height="84" rx="3.5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.9"/>')
    cv.rich_text(146, 287, "Eulerian $\\Delta Z = -w - u_h \\cdot \\nabla z_1 + \\mathrm{O}(u_h^2)$", size_px=8.6, bold=True)

    # Left slope: downslope draw (-u_h . grad z1 > 0 -> apparent uplift bias)
    cv.rich_text(78, 303, "$-u_h \\cdot \\nabla z_1 > 0$", size_px=8.3, color="#0F766E")
    cv.add_raw('<line x1="34" y1="313" x2="108" y2="334" stroke="#64748B" stroke-width="1.1" stroke-dasharray="3,2"/>')
    cv.add_raw('<line x1="44" y1="318" x2="118" y2="339" stroke="#0F766E" stroke-width="1.45"/>')
    cv.orth_arrow([(58, 320), (76, 325)], accent=True)
    cv.rich_text(78, 349, "Apparent uplift bias", size_px=8.0, color="#334155")

    # Right slope: upslope draw (-u_h . grad z1 < 0 -> excess apparent subsidence)
    cv.rich_text(204, 303, "$-u_h \\cdot \\nabla z_1 < 0$", size_px=8.3, color="#B91C1C")
    cv.add_raw('<line x1="164" y1="334" x2="238" y2="313" stroke="#64748B" stroke-width="1.1" stroke-dasharray="3,2"/>')
    cv.add_raw('<line x1="154" y1="339" x2="228" y2="318" stroke="#B91C1C" stroke-width="1.45"/>')
    cv.orth_arrow([(214, 320), (196, 325)], accent=False)
    cv.rich_text(204, 349, "Excess subsidence bias", size_px=8.0, color="#334155")

    # PANEL B: Compact EL-TGIM Forward-Inverse Architecture (x = 292..506)
    draw_vector_field_tile(cv, 296, 38, 56, 54, "obs")
    cv.rich_text(324, 102, "Observed $\\Delta Z_{\\mathrm{obs}}$", size_px=8.3)

    cv.module_box(366, 38, 136, 34, "Panel ribs & depth $H(x,y)$", math_sub="$r(x,y) = H(x,y) / \\mathrm{tan}\\beta$")
    cv.orth_arrow([(392, 72), (392, 95)])

    # 2.5D Tensor Slab with wide right clearance before text!
    cv.tensor_slab_3d(364, 112, w=18, h=40, slices=4, dx=5.5, dy=-3.8, accent=True)
    cv.rich_text(460, 120, "Depth-sliced", size_px=8.6, bold=True, color="#0F766E")
    cv.rich_text(460, 133, "2D FFT kernels", size_px=8.6, bold=True, color="#0F766E")
    cv.rich_text(460, 146, "($K = 9$ depth slices)", size_px=8.1, color="#334155")

    cv.orth_arrow([(392, 156), (392, 184)])
    cv.rich_text(436, 170, "Vertical $w(x,y)$", size_px=8.3, color="#0F766E")

    cv.module_box(
        306, 186, 196, 40,
        "Flexural draw & slope shear drift",
        math_sub="$u_h = b r \\nabla w - \\kappa_g H (w/w_{\\mathrm{max}}) \\nabla \\tilde{z}_1$",
        accent=False,
    )

    cv.orth_arrow([(404, 226), (404, 250)], accent=True)

    cv.module_box(
        306, 252, 196, 40,
        "2-step Picard terrain pullback",
        math_sub="$\\Delta Z_{\\mathrm{pred}}(x) = \\tilde{z}_1(x_0) - w(x_0) - \\tilde{z}_1(x)$",
        accent=True,
    )

    # Dashed observation comparison link into Huber Variational Inversion
    cv.orth_arrow([(324, 112), (324, 168), (294, 168), (294, 330), (314, 330)], dashed=True)
    cv.orth_arrow([(404, 292), (404, 310)], accent=True)

    cv.module_box(
        316, 312, 186, 38,
        "Huber variational inversion",
        math_sub="$\\theta = (w_{\\mathrm{max}}, \\mathrm{tan}\\beta, b, \\alpha_d, \\kappa_g)$",
        accent=False,
    )

    # PANEL C: Decoupled Outputs & Downstream Observability (x = 526..670)
    cv.orth_arrow([(502, 206), (528, 206), (528, 72), (540, 72)], accent=True)
    cv.orth_arrow([(502, 272), (534, 272), (534, 176), (540, 176)], accent=True)

    draw_vector_field_tile(cv, 542, 42, 62, 58, "vec3d")
    cv.rich_text(612, 58, "Lagrangian", size_px=8.6, bold=True, anchor="start")
    cv.rich_text(612, 71, "$-w$ & $u_h$", size_px=8.8, anchor="start", color="#0F766E")
    cv.rich_text(612, 84, "(3D vectors)", size_px=8.1, anchor="start", color="#334155")

    draw_vector_field_tile(cv, 542, 146, 62, 58, "strain")
    cv.rich_text(612, 162, "Principal", size_px=8.6, bold=True, anchor="start")
    cv.rich_text(612, 175, "strain $\\varepsilon_1$", size_px=8.8, anchor="start", color="#B91C1C")
    cv.rich_text(612, 188, "(mm/m)", size_px=8.1, anchor="start", color="#334155")

    cv.orth_arrow([(573, 206), (573, 246)])
    cv.module_box(
        530, 248, 140, 44,
        "SAR aliasing & fissure zone",
        math_sub="$|\\Delta \\phi_{\\mathrm{LOS}}| > \\pi$, $\\Delta\\mathrm{NDMI}$",
        accent=False,
    )
    cv.rich_text(600, 316, "Zero-shot cross-mine", size_px=8.4, color="#334155")
    cv.rich_text(600, 330, "transfer (5-fold LOMO)", size_px=8.4, bold=True, color="#0F766E")

    svg_path = OUT_DIR / "fig2_eltgim_mechanism_schematic.svg"
    cv.save(svg_path)
    return svg_path


if __name__ == "__main__":
    svg_p = build_svg()
    print("Saved SVG:", svg_p)
    pdf_p, png_p = export_svg_to_pdf_and_png(svg_p, out_dir=OUT_DIR, dpi=600)
    print("Saved:", pdf_p, "and", png_p)
