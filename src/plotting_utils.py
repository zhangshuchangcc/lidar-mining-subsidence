#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-contained Matplotlib, PyVista, and SVG vector plotting utilities for EL-TGIM figures."""
from __future__ import annotations

import html
import math
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence

import matplotlib as mpl
import numpy as np


def figure_size_mm(width_mm: float = 178.0, height_mm: float = 110.0) -> tuple[float, float]:
    """Convert figure dimensions from millimetres to inches."""
    return (width_mm / 25.4, height_mm / 25.4)


def set_plot_style(mode: str = "default") -> dict:
    """Apply clean publication Matplotlib defaults."""
    common = {
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.5,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.6,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "axes.edgecolor": "#1E293B",
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
        "axes.labelcolor": "#0F172A",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    if mode not in ("default", "paper"):
        raise ValueError(f"Unsupported style mode: {mode!r}")
    merged = {
        **common,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.70,
        "ytick.major.width": 0.70,
    }
    mpl.rcParams.update(merged)
    return merged


# Offscreen PyVista helpers
def _border_clip_ratios(img: np.ndarray, bg_thresh: int = 250, strip: int = 4) -> tuple[float, float, float, float]:
    rgb = img[:, :, :3]
    non_bg = np.any(rgb < bg_thresh, axis=2)
    return (
        float(non_bg[:strip, :].mean()),
        float(non_bg[-strip:, :].mean()),
        float(non_bg[:, :strip].mean()),
        float(non_bg[:, -strip:].mean()),
    )


def _auto_crop_white(img: np.ndarray, pad_px: int = 32, bg_thresh: int = 252) -> np.ndarray:
    mask = np.any(img[:, :, :3] < bg_thresh, axis=2)
    if not np.any(mask):
        return img
    ys, xs = np.where(mask)
    h, w = img.shape[:2]
    y0 = max(0, int(ys.min()) - pad_px)
    y1 = min(h, int(ys.max()) + pad_px + 1)
    x0 = max(0, int(xs.min()) - pad_px)
    x1 = min(w, int(xs.max()) + pad_px + 1)
    cropped = img[y0:y1, x0:x1]
    top_pad = max(0, pad_px - int(ys.min()))
    bot_pad = max(0, int(ys.max()) + pad_px + 1 - h)
    left_pad = max(0, pad_px - int(xs.min()))
    right_pad = max(0, int(xs.max()) + pad_px + 1 - w)
    if any(p > 0 for p in (top_pad, bot_pad, left_pad, right_pad)):
        cropped = np.pad(
            cropped,
            ((top_pad, bot_pad), (left_pad, right_pad), (0, 0)),
            mode="constant",
            constant_values=255,
        )
        if cropped.shape[2] == 4:
            cropped[:, :, 3] = 255
    return cropped


def set_isometric_camera(pl, center: tuple[float, float, float], az_deg: float = 38.0, el_deg: float = 24.0) -> None:
    """Position a PyVista camera at explicit spherical azimuth/elevation around `center`."""
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    dist = 200.0
    pos = (
        center[0] + dist * math.cos(el) * math.cos(az),
        center[1] + dist * math.cos(el) * math.sin(az),
        center[2] + dist * math.sin(el),
    )
    pl.camera_position = [pos, center, (0.0, 0.0, 1.0)]


def capture_unclipped_screenshot(pl, *, initial_zoom: float = 0.94, pad_px: int = 32) -> np.ndarray:
    """Fit full 3D mesh cleanly within white margins and auto-zoom out if borders clip."""
    pl.reset_camera()
    pl.camera.zoom(initial_zoom)
    img = pl.screenshot(return_img=True)
    for _ in range(6):
        if max(_border_clip_ratios(img, bg_thresh=250, strip=4)) <= 0.004:
            break
        pl.camera.zoom(0.86)
        img = pl.screenshot(return_img=True)
    return _auto_crop_white(img, pad_px=pad_px)


# Pure vector SVG schematic builder & PDF/PNG exporter
_LATEX_SYMBOLS = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\epsilon": "ε",
    r"\varepsilon": "ε", r"\zeta": "ζ", r"\eta": "η", r"\theta": "θ", r"\kappa": "κ",
    r"\lambda": "λ", r"\mu": "μ", r"\nu": "ν", r"\xi": "ξ", r"\pi": "π", r"\rho": "ρ",
    r"\sigma": "σ", r"\tau": "τ", r"\phi": "φ", r"\varphi": "φ", r"\chi": "χ",
    r"\psi": "ψ", r"\omega": "ω",
    r"\Gamma": "Γ", r"\Delta": "Δ", r"\Theta": "Θ", r"\Lambda": "Λ", r"\Xi": "Ξ",
    r"\Pi": "Π", r"\Sigma": "Σ", r"\Phi": "Φ", r"\Psi": "Ψ", r"\Omega": "Ω",
    r"\in": " ∈ ", r"\le": " ≤ ", r"\leq": " ≤ ", r"\ge": " ≥ ", r"\geq": " ≥ ",
    r"\times": "×", r"\cdot": "·", r"\pm": "±", r"\approx": "≈", r"\neq": "≠",
    r"\to": "→", r"\rightarrow": "→", r"\leftarrow": "←", r"\infty": "∞",
    r"\partial": "∂", r"\nabla": "∇", r"\sum": "∑", r"\prod": "∏",
    r"\mathbb{R}": "ℝ", r"\mathcal{L}": "ℒ", r"\mathcal{G}": "𝒢", r"\mathcal{N}": "𝒩",
}
_COMBINING_ACCENTS = {"hat": "\u0302", "tilde": "\u0303", "bar": "\u0304", "dot": "\u0307", "vec": "\u20d7"}


def _replace_latex_macros(expr: str) -> str:
    def _acc(m: re.Match) -> str:
        cmd, body = m.group(1), m.group(2).strip()
        comb = _COMBINING_ACCENTS.get(cmd, "")
        return (body[0] + comb + body[1:]) if body else ""

    s = re.sub(r"\\(hat|tilde|bar|dot|vec)\s*\{([^{}]+)\}", _acc, expr)
    s = re.sub(r"\\(hat|tilde|bar|dot|vec)\s+([A-Za-z])", _acc, s)
    s = re.sub(r"\\(?:mathrm|text|operatorname)\s*\{([^{}]+)\}", lambda m: f"\x01{m.group(1)}\x02", s)
    for k in sorted(_LATEX_SYMBOLS, key=len, reverse=True):
        s = s.replace(k, _LATEX_SYMBOLS[k])
    return s


def _style_math_segment(seg: str, first_dy_attr: str = "", size_attr: str = "") -> str:
    out: list[str] = []
    token_re = re.compile(r"\x01([^\x02]*)\x02|([A-Za-zα-ωΑ-Ω][\u0300-\u036f\u20d0-\u20ff]*)|([^\x01\x02A-Za-zα-ωΑ-Ω]+)")
    first = True
    for m in token_re.finditer(seg):
        at = (first_dy_attr if first else "") + size_attr
        first = False
        if m.group(1) is not None:
            out.append(f'<tspan class="m-rm"{at}>{html.escape(m.group(1))}</tspan>')
        elif m.group(2) is not None:
            tok = m.group(2)
            cls = "m-rm" if ("Α" <= tok[0] <= "Ω") else "m-it"
            out.append(f'<tspan class="{cls}"{at}>{html.escape(tok)}</tspan>')
        elif m.group(3) is not None:
            out.append(f'<tspan class="m-rm"{at}>{html.escape(m.group(3))}</tspan>')
    return "".join(out)


def _math_to_svg_tspans(expr: str, base_pt: float = 8.0) -> str:
    s = _replace_latex_macros(expr.strip())
    parts: list[str] = []
    i, n = 0, len(s)
    sub_sz = max(6.85, round(base_pt * 0.76, 2))
    dy_sub = round(base_pt * 0.28, 2)
    dy_sup = round(-base_pt * 0.36, 2)
    pending_reset_dy = 0.0
    buf: list[str] = []

    def flush_buf() -> None:
        nonlocal pending_reset_dy
        if buf:
            dy_at = f' dy="{pending_reset_dy:+.2f}"' if abs(pending_reset_dy) > 1e-3 else ""
            parts.append(_style_math_segment("".join(buf), first_dy_attr=dy_at))
            pending_reset_dy = 0.0
            buf.clear()

    while i < n:
        if s[i] in ("_", "^") and i + 1 < n:
            flush_buf()
            is_sub = s[i] == "_"
            if s[i + 1] == "{":
                end_b = s.find("}", i + 2)
                script_body = s[i + 2 : end_b] if end_b != -1 else s[i + 2 :]
                i = (end_b + 1) if end_b != -1 else n
            else:
                j = i + 2
                while j < n and "\u0300" <= s[j] <= "\u036f":
                    j += 1
                script_body = s[i + 1 : j]
                i = j
            shift = dy_sub if is_sub else dy_sup
            total_dy = pending_reset_dy + shift
            parts.append(_style_math_segment(script_body, first_dy_attr=f' dy="{total_dy:+.2f}"', size_attr=f' font-size="{sub_sz}px"'))
            pending_reset_dy = -shift
        else:
            buf.append(s[i])
            i += 1

    flush_buf()
    if abs(pending_reset_dy) > 1e-3:
        parts.append(f'<tspan dy="{pending_reset_dy:+.2f}">&#8203;</tspan>')
    return "".join(parts)


def format_mixed_label(text: str, font_px: float = 10.5) -> str:
    out: list[str] = []
    pos = 0
    for m in re.finditer(r"\$([^$]+)\$", text):
        if m.start() > pos:
            out.append(html.escape(text[pos : m.start()]))
        out.append(_math_to_svg_tspans(m.group(1), base_pt=font_px))
        pos = m.end()
    if pos < len(text):
        out.append(html.escape(text[pos:]))
    return "".join(out)


class SvgSchematicCanvas:
    """Minimal vector SVG builder with serif inline mathematics and clean orthogonal connectors."""

    PALETTE = {
        "ink": "#0F172A",
        "ink_sub": "#334155",
        "stroke": "#475569",
        "box_white": "#FFFFFF",
        "box_slate": "#F8FAFC",
        "divider": "#CBD5E1",
        "accent": "#0F766E",
        "accent_fill": "#F0FDFA",
    }

    def __init__(self, width_mm: float = 180.0, height_mm: float = 84.0, px_per_mm: float = 3.7795) -> None:
        self.width_mm = width_mm
        self.height_mm = height_mm
        self.vw = round(width_mm * px_per_mm, 1)
        self.vh = round(height_mm * px_per_mm, 1)
        self.elements: list[str] = []

    def add_raw(self, svg_fragment: str) -> None:
        self.elements.append(svg_fragment)

    def rich_text(
        self,
        x: float,
        y: float,
        label: str,
        *,
        size_px: float = 10.2,
        bold: bool = False,
        color: str = "#0F172A",
        anchor: str = "middle",
        dominant_baseline: str = "central",
    ) -> None:
        fw = "600" if bold else "400"
        inner = format_mixed_label(label, font_px=size_px)
        self.elements.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size_px:.1f}px" font-weight="{fw}" '
            f'fill="{color}" text-anchor="{anchor}" dominant-baseline="{dominant_baseline}">{inner}</text>'
        )

    def section_divider(self, x: float, y1: float, y2: float) -> None:
        self.elements.append(
            f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" '
            f'stroke="#CBD5E1" stroke-width="1.0" stroke-dasharray="4,3"/>'
        )

    def module_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        *,
        math_sub: str | None = None,
        accent: bool = False,
        rx: float = 3.5,
    ) -> None:
        fill = self.PALETTE["accent_fill"] if accent else self.PALETTE["box_slate"]
        stroke = self.PALETTE["accent"] if accent else self.PALETTE["stroke"]
        sw = 1.35 if accent else 1.05
        self.elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        cx = x + w / 2.0
        if math_sub:
            self.rich_text(cx, y + h * 0.37, title, size_px=10.2, bold=accent)
            self.rich_text(cx, y + h * 0.72, math_sub, size_px=9.2, bold=False, color=self.PALETTE["ink_sub"])
        else:
            self.rich_text(cx, y + h * 0.50, title, size_px=10.2, bold=accent)

    def op_gate_circle(self, cx: float, cy: float, symbol: str = "⊕", *, r: float = 10.5, accent: bool = False) -> None:
        fill = self.PALETTE["accent_fill"] if accent else "#FFFFFF"
        stroke = self.PALETTE["accent"] if accent else self.PALETTE["stroke"]
        self.elements.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1.15"/>'
        )
        self.rich_text(cx, cy, symbol, size_px=11.0, bold=True, color=stroke if accent else "#0F172A")

    def tensor_slab_3d(
        self,
        x: float,
        y: float,
        w: float = 16.0,
        h: float = 48.0,
        *,
        slices: int = 3,
        dx: float = 5.5,
        dy: float = -4.5,
        accent: bool = False,
        label_below: str | None = None,
    ) -> None:
        front_fill = "#CCFBF1" if accent else "#E2E8F0"
        top_fill = "#99F6E4" if accent else "#F1F5F9"
        side_fill = "#5EEAD4" if accent else "#CBD5E1"
        stroke = self.PALETTE["accent"] if accent else self.PALETTE["stroke"]
        for s in range(slices - 1, -1, -1):
            ox = x + s * (dx + 2.5)
            oy = y + s * dy
            self.elements.append(
                f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{w:.1f}" height="{h:.1f}" '
                f'fill="{front_fill}" stroke="{stroke}" stroke-width="0.9"/>'
            )
            self.elements.append(
                f'<polygon points="{ox:.1f},{oy:.1f} {ox+dx:.1f},{oy+dy:.1f} {ox+w+dx:.1f},{oy+dy:.1f} {ox+w:.1f},{oy:.1f}" '
                f'fill="{top_fill}" stroke="{stroke}" stroke-width="0.85"/>'
            )
            self.elements.append(
                f'<polygon points="{ox+w:.1f},{oy:.1f} {ox+w+dx:.1f},{oy+dy:.1f} {ox+w+dx:.1f},{oy+h+dy:.1f} {ox+w:.1f},{oy+h:.1f}" '
                f'fill="{side_fill}" stroke="{stroke}" stroke-width="0.85"/>'
            )
        if label_below:
            mid_x = x + (w + (slices - 1) * (dx + 2.5) + dx) / 2.0
            self.rich_text(mid_x, y + h + 11.5, label_below, size_px=9.6)

    def orth_arrow(
        self,
        points: Sequence[tuple[float, float]],
        *,
        label: str | None = None,
        label_pos: tuple[float, float] | None = None,
        dashed: bool = False,
        accent: bool = False,
        corner_r: float = 4.0,
    ) -> None:
        if len(points) < 2:
            return
        d_parts = [f"M {points[0][0]:.1f} {points[0][1]:.1f}"]
        for i in range(1, len(points) - 1):
            p0, p1, p2 = points[i - 1], points[i], points[i + 1]
            v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
            v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
            l1 = (v1x**2 + v1y**2) ** 0.5
            l2 = (v2x**2 + v2y**2) ** 0.5
            r = min(corner_r, l1 * 0.45, l2 * 0.45)
            if r > 0.5:
                in_x, in_y = p1[0] - (v1x / l1) * r, p1[1] - (v1y / l1) * r
                out_x, out_y = p1[0] + (v2x / l2) * r, p1[1] + (v2y / l2) * r
                d_parts.append(f"L {in_x:.1f} {in_y:.1f} Q {p1[0]:.1f} {p1[1]:.1f} {out_x:.1f} {out_y:.1f}")
            else:
                d_parts.append(f"L {p1[0]:.1f} {p1[1]:.1f}")
        d_parts.append(f"L {points[-1][0]:.1f} {points[-1][1]:.1f}")

        stroke = self.PALETTE["accent"] if accent else "#334155"
        marker = "url(#arrow-accent)" if accent else "url(#arrow-main)"
        dash_attr = ' stroke-dasharray="4,3"' if dashed else ""
        self.elements.append(
            f'<path d="{" ".join(d_parts)}" fill="none" stroke="{stroke}" stroke-width="1.20" '
            f'marker-end="{marker}"{dash_attr}/>'
        )
        if label:
            mx, my = label_pos if label_pos is not None else ((points[0][0] + points[-1][0]) / 2.0, (points[0][1] + points[-1][1]) / 2.0 - 7.5)
            inner = format_mixed_label(label, font_px=9.4)
            self.elements.append(
                f'<text x="{mx:.1f}" y="{my:.1f}" font-size="9.4px" fill="{stroke}" '
                f'text-anchor="middle" dominant-baseline="central" '
                f'style="paint-order: stroke; stroke: #FFFFFF; stroke-width: 3.2px; stroke-linejoin: round;">{inner}</text>'
            )

    def to_svg(self) -> str:
        body = "\n  ".join(self.elements)
        return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{self.width_mm}mm" height="{self.height_mm}mm" viewBox="0 0 {self.vw:.1f} {self.vh:.1f}">
  <defs>
    <style>
      text {{ font-family: 'Arial', 'Helvetica', sans-serif; }}
      .m-it {{ font-family: 'Times New Roman', 'STIX Two Math', 'Cambria Math', serif; font-style: italic; }}
      .m-rm {{ font-family: 'Times New Roman', 'STIX Two Math', 'Cambria Math', serif; font-style: normal; }}
    </style>
    <marker id="arrow-main" viewBox="0 0 8 6" refX="7.2" refY="3" markerWidth="5.6" markerHeight="4.4" orient="auto">
      <path d="M0,0.4 L7.4,3 L0,5.6 Z" fill="#334155"/>
    </marker>
    <marker id="arrow-accent" viewBox="0 0 8 6" refX="7.2" refY="3" markerWidth="5.6" markerHeight="4.4" orient="auto">
      <path d="M0,0.4 L7.4,3 L0,5.6 Z" fill="#0F766E"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="{self.vw:.1f}" height="{self.vh:.1f}" fill="#FFFFFF"/>
  {body}
</svg>
"""

    def save(self, out_svg: str | Path) -> Path:
        p = Path(out_svg)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_svg(), encoding="utf-8")
        return p


def _find_chromium_binary() -> str:
    candidates = [
        os.environ.get("ELTGIM_CHROMIUM", ""),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge") or "",
        shutil.which("chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("google-chrome") or "",
        shutil.which("chromium-browser") or "",
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError("Headless Edge/Chrome executable not found for SVG PDF export.")


def _infer_svg_size_mm(svg_path: Path) -> tuple[float, float]:
    unit_mm = {"mm": 1.0, "cm": 10.0, "in": 25.4, "pt": 25.4 / 72.0, "px": 25.4 / 96.0, "": 25.4 / 96.0}

    def _parse(val: str | None) -> float | None:
        if not val:
            return None
        m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(mm|cm|in|pt|px)?\s*$", val.strip())
        return float(m.group(1)) * unit_mm[m.group(2) or ""] if m else None

    root = ET.parse(svg_path).getroot()
    w_mm = _parse(root.get("width"))
    h_mm = _parse(root.get("height"))
    return (w_mm or 180.0, h_mm or 95.0)


def export_svg_to_pdf_and_png(svg_path: Path, out_dir: Path | None = None, dpi: int = 600) -> tuple[Path, Path]:
    """Render an SVG schematic to vector PDF (clean metadata) and high-DPI PNG."""
    import pymupdf as fitz

    src = svg_path.resolve()
    target_dir = (out_dir or src.parent).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    pdf_out = target_dir / f"{src.stem}.pdf"
    png_out = target_dir / f"{src.stem}.png"

    w_mm, h_mm = _infer_svg_size_mm(src)
    svg_clean = re.sub(r"^\s*<\?xml[^>]*\?>\s*", "", src.read_text(encoding="utf-8"), count=1)
    html_str = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
        f"@page {{ size: {w_mm:.3f}mm {h_mm:.3f}mm; margin: 0; }}"
        f"* {{ box-sizing: border-box; margin: 0; padding: 0; }}"
        f"html, body {{ width: {w_mm:.3f}mm; height: {h_mm:.3f}mm; background: #fff; overflow: hidden; "
        f"-webkit-print-color-adjust: exact; print-color-adjust: exact; font-family: Arial, Helvetica, sans-serif; }}"
        f".m-it {{ font-family: 'Times New Roman', 'STIX Two Math', serif !important; font-style: italic !important; }}"
        f".m-rm {{ font-family: 'Times New Roman', 'STIX Two Math', serif !important; font-style: normal !important; }}"
        f"svg {{ display: block; width: {w_mm:.3f}mm !important; height: {h_mm:.3f}mm !important; }}"
        f"</style></head><body>{svg_clean}</body></html>"
    )
    browser = _find_chromium_binary()
    fd, tmp_name = tempfile.mkstemp(suffix=".html", prefix="fig_vec_")
    os.close(fd)
    tmp_html = Path(tmp_name)
    try:
        tmp_html.write_text(html_str, encoding="utf-8")
        file_url = tmp_html.resolve().as_uri()
        cmd = [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_out}", file_url]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
        if res.returncode != 0 or not pdf_out.exists():
            raise RuntimeError(f"SVG PDF export failed: {res.stderr}")
        doc = fitz.open(pdf_out)
        if len(doc) > 1:
            doc.select([0])
        doc.set_metadata({})
        try:
            doc.del_xml_metadata()
        except Exception:
            pass
        tmp_clean = pdf_out.with_suffix(".clean.pdf")
        doc.save(tmp_clean, garbage=3, deflate=True)
        doc.close()
        os.replace(tmp_clean, pdf_out)

        doc = fitz.open(pdf_out)
        doc[0].get_pixmap(dpi=dpi, alpha=False).save(png_out)
        doc.close()
        return pdf_out, png_out
    finally:
        if tmp_html.exists():
            try:
                tmp_html.unlink()
            except OSError:
                pass
