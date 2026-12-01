"""Quantitative evaluation metrics and visual inspection sheet generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw

from vexel.config import VexelConfig
from vexel.pipeline import VectorizeResult, _load_rgb_image, vectorize_image


@dataclass(slots=True)
class EvalMetrics:
    """Quantitative quality and complexity metrics for a vectorization run."""

    psnr: float
    ssim: float
    edge_iou: float
    macro_paths: int
    detail_paths: int
    total_anchors: int
    total_segments: int
    circle_count: int
    ellipse_count: int
    sliver_count: int
    svg_kib: float
    elapsed_s: float


GOLDEN_CROPS: dict[str, tuple[int, int, int, int]] = {
    "scurve": (480, 240, 620, 360),
    "mid_wave": (520, 380, 660, 500),
    "br_wave": (840, 440, 980, 560),
    "bl_flower": (20, 435, 160, 565),
    "tr_flower": (885, 0, 1024, 165),
}


def rasterize_svg(
    svg_source: str | Path,
    width: int,
    height: int,
    scale: float = 1.0,
) -> np.ndarray:
    """Rasterize an SVG string or file to HxWx3 uint8 RGB via PyMuPDF."""
    if isinstance(svg_source, Path) or (
        isinstance(svg_source, str) and not svg_source.lstrip().startswith("<")
    ):
        svg_bytes = Path(svg_source).read_bytes()
    else:
        svg_bytes = svg_source.encode("utf-8")

    tw = max(1, int(round(width * scale)))
    th = max(1, int(round(height * scale)))
    doc = pymupdf.open(stream=svg_bytes, filetype="svg")
    try:
        page = doc[0]
        rw = max(float(page.rect.width), 1e-6)
        rh = max(float(page.rect.height), 1e-6)
        mat = pymupdf.Matrix(tw / rw, th / rh)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            arr = arr[:, :, :3]
        if (pix.width, pix.height) != (tw, th):
            arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
        return arr.copy()
    finally:
        doc.close()


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (dB) between two uint8 RGB images."""
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def compute_ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural Similarity Index (SSIM) on luminance [0..255]."""
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(ga, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gb, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sig1_sq = cv2.GaussianBlur(ga * ga, (11, 11), 1.5) - mu1_sq
    sig2_sq = cv2.GaussianBlur(gb * gb, (11, 11), 1.5) - mu2_sq
    sig12 = cv2.GaussianBlur(ga * gb, (11, 11), 1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sig12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.mean(ssim_map))


def compute_edge_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Canny edge IoU with 1px tolerance dilation."""
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    ea = cv2.Canny(ga, 45, 135) > 0
    eb = cv2.Canny(gb, 45, 135) > 0
    if not np.any(ea) and not np.any(eb):
        return 1.0
    k3 = np.ones((3, 3), dtype=np.uint8)
    da = cv2.dilate(ea.astype(np.uint8), k3) > 0
    db = cv2.dilate(eb.astype(np.uint8), k3) > 0
    inter = int(np.sum((ea & db) | (eb & da)))
    union = int(np.sum(ea | eb))
    return float(inter / max(union, 1))


def evaluate_vectorization(
    ref_rgb: np.ndarray,
    result: VectorizeResult,
) -> tuple[EvalMetrics, np.ndarray]:
    """Rasterize result SVG at native resolution and compute all metrics."""
    h, w = ref_rgb.shape[:2]
    rendered = rasterize_svg(result.svg, w, h, scale=1.0)
    st = result.stats
    metrics = EvalMetrics(
        psnr=compute_psnr(ref_rgb, rendered),
        ssim=compute_ssim(ref_rgb, rendered),
        edge_iou=compute_edge_iou(ref_rgb, rendered),
        macro_paths=st.macro_paths,
        detail_paths=st.detail_paths,
        total_anchors=st.total_anchors,
        total_segments=st.total_segments,
        circle_count=st.circle_count,
        ellipse_count=st.ellipse_count,
        sliver_count=st.sliver_count,
        svg_kib=st.svg_bytes / 1024.0,
        elapsed_s=result.timings["total"],
    )
    return metrics, rendered


def _draw_label(img_pil: Image.Image, text: str, xy: tuple[int, int] = (8, 6)) -> Image.Image:
    draw = ImageDraw.Draw(img_pil)
    x, y = xy
    tw = max(len(text) * 6 + 12, 40)
    draw.rectangle([x - 4, y - 3, x + tw, y + 14], fill=(20, 20, 24))
    draw.text((x, y), text, fill=(248, 248, 248))
    return img_pil


def _render_anchor_overlay_crop(
    svg_render_4x: np.ndarray,
    result: VectorizeResult,
    box: tuple[int, int, int, int],
    scale: int = 4,
) -> Image.Image:
    """Render 4x crop with cyan Bezier handles and red anchor points overlaid."""
    x0, y0, x1, y1 = box
    crop = svg_render_4x[y0 * scale : y1 * scale, x0 * scale : x1 * scale].copy()
    pil = Image.fromarray(crop)
    draw = ImageDraw.Draw(pil)

    def _in_box(pt: np.ndarray) -> bool:
        return (x0 - 8 <= pt[0] <= x1 + 8) and (y0 - 8 <= pt[1] <= y1 + 8)

    def _to_local(pt: np.ndarray) -> tuple[float, float]:
        return (float(pt[0] - x0) * scale, float(pt[1] - y0) * scale)

    for fc in result.graph.fitted_chains:
        if fc.is_canvas_border:
            continue
        for seg in fc.segments:
            if not (_in_box(seg.p0) or _in_box(seg.p3)):
                continue
            lp0 = _to_local(seg.p0)
            lp3 = _to_local(seg.p3)
            if seg.kind == "C":
                lp1 = _to_local(seg.p1)
                lp2 = _to_local(seg.p2)
                draw.line([lp0, lp1], fill=(0, 220, 255), width=2)
                draw.line([lp3, lp2], fill=(0, 220, 255), width=2)
                for hpt in (lp1, lp2):
                    draw.ellipse(
                        [hpt[0] - 2.5, hpt[1] - 2.5, hpt[0] + 2.5, hpt[1] + 2.5],
                        fill=(0, 235, 255),
                    )
            for apt in (lp0, lp3):
                draw.ellipse(
                    [apt[0] - 4, apt[1] - 4, apt[0] + 4, apt[1] + 4],
                    fill=(255, 45, 45),
                    outline=(255, 255, 255),
                    width=1,
                )

    return pil


def build_inspection_sheet(
    orig_rgb: np.ndarray,
    result: VectorizeResult,
    out_png: Path,
    crops: dict[str, tuple[int, int, int, int]] | None = None,
) -> dict[str, float]:
    """Generate a high-clarity multi-row visual inspection PNG and return per-crop PSNRs."""
    h, w = orig_rgb.shape[:2]
    render_1x = rasterize_svg(result.svg, w, h, scale=1.0)
    zoom = 4
    render_4x = rasterize_svg(result.svg, w, h, scale=float(zoom))

    crop_map = crops or GOLDEN_CROPS
    crop_psnrs: dict[str, float] = {}

    # Row 1: Original | Vectorized | 5x Amplified Diff Heatmap (scaled to 480x270 each)
    tw, th = 480, max(120, int(round(480 * h / w)))
    p_orig = Image.fromarray(cv2.resize(orig_rgb, (tw, th), interpolation=cv2.INTER_AREA))
    p_rend = Image.fromarray(cv2.resize(render_1x, (tw, th), interpolation=cv2.INTER_AREA))

    diff_abs = np.abs(orig_rgb.astype(np.int16) - render_1x.astype(np.int16)).mean(axis=2)
    diff_amp = np.clip(diff_abs * 5.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(diff_amp, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    p_heat = Image.fromarray(cv2.resize(heat_rgb, (tw, th), interpolation=cv2.INTER_AREA))

    _draw_label(p_orig, "Original")
    _draw_label(p_rend, "Vexel Vectorized")
    _draw_label(p_heat, "5x Error Heatmap")

    # Row 2: 5 zoomed comparison pairs (Orig 4x NN vs Vector 4x)
    pair_panels: list[Image.Image] = []
    panel_h = 260
    for name, (x0, y0, x1, y1) in crop_map.items():
        c_orig = orig_rgb[y0:y1, x0:x1]
        c_rend_1x = render_1x[y0:y1, x0:x1]
        crop_psnrs[name] = compute_psnr(c_orig, c_rend_1x)

        z_orig = cv2.resize(c_orig, ((x1 - x0) * zoom, (y1 - y0) * zoom), interpolation=cv2.INTER_NEAREST)
        z_rend = render_4x[y0 * zoom : y1 * zoom, x0 * zoom : x1 * zoom]

        # Fit side-by-side cleanly to consistent height
        cw, ch = z_orig.shape[1], z_orig.shape[0]
        target_w = max(80, int(round(cw * (panel_h / ch))))
        im_o = Image.fromarray(cv2.resize(z_orig, (target_w, panel_h), interpolation=cv2.INTER_AREA))
        im_r = Image.fromarray(cv2.resize(z_rend, (target_w, panel_h), interpolation=cv2.INTER_AREA))
        _draw_label(im_o, f"{name} Orig 4x")
        _draw_label(im_r, f"{name} Vec ({crop_psnrs[name]:.1f}dB)")
        pair = Image.new("RGB", (target_w * 2 + 4, panel_h), (40, 40, 46))
        pair.paste(im_o, (0, 0))
        pair.paste(im_r, (target_w + 4, 0))
        pair_panels.append(pair)

    # Row 3: Anchor & Bezier Handle Overlay on S-curve & Bottom-Left Flower
    anchor_panels: list[Image.Image] = []
    overlay_specs = [
        ("scurve anchors/handles", (440, 220, 660, 380)),
        ("bl_flower anchors/handles", (20, 435, 160, 565)),
    ]
    for label, box in overlay_specs:
        if box[2] <= w and box[3] <= h:
            ov = _render_anchor_overlay_crop(render_4x, result, box, scale=zoom)
            ov = ov.resize((max(100, int(round(ov.width * 320 / ov.height))), 320), Image.Resampling.BILINEAR)
            _draw_label(ov, label)
            anchor_panels.append(ov)

    # Assemble sheet canvas
    pad = 12
    row1_w = tw * 3 + pad * 2
    row2a_w = sum(p.width for p in pair_panels[:3]) + pad * 2
    row2b_w = sum(p.width for p in pair_panels[3:]) + pad * max(0, len(pair_panels[3:]) - 1)
    row3_w = sum(p.width for p in anchor_panels) + pad * max(0, len(anchor_panels) - 1)
    canvas_w = max(row1_w, row2a_w, row2b_w, row3_w) + pad * 2

    canvas_h = pad + th + pad + panel_h + pad + (panel_h + pad if len(pair_panels) > 3 else 0) + (320 + pad if anchor_panels else 0)
    sheet = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))

    # Paste Row 1
    y_cur = pad
    sheet.paste(p_orig, (pad, y_cur))
    sheet.paste(p_rend, (pad + tw + pad, y_cur))
    sheet.paste(p_heat, (pad + (tw + pad) * 2, y_cur))
    y_cur += th + pad

    # Paste Row 2a (first 3 zoom pairs)
    x_cur = pad
    for p in pair_panels[:3]:
        sheet.paste(p, (x_cur, y_cur))
        x_cur += p.width + pad
    y_cur += panel_h + pad

    # Paste Row 2b (remaining zoom pairs)
    if len(pair_panels) > 3:
        x_cur = pad
        for p in pair_panels[3:]:
            sheet.paste(p, (x_cur, y_cur))
            x_cur += p.width + pad
        y_cur += panel_h + pad

    # Paste Row 3 (anchor overlays)
    if anchor_panels:
        x_cur = pad
        for p in anchor_panels:
            sheet.paste(p, (x_cur, y_cur))
            x_cur += p.width + pad

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return crop_psnrs


def main() -> int:
    asset = Path("benchmarks/assets/plum_seigaiha.jpg")
    out_svg = Path("benchmarks/outputs/plum_seigaiha.svg")
    out_png = Path("benchmarks/outputs/plum_seigaiha_inspect.png")

    rgb = _load_rgb_image(asset)
    cfg = VexelConfig()
    res = vectorize_image(rgb, cfg)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(res.svg, encoding="utf-8")

    metrics, _ = evaluate_vectorization(rgb, res)
    crop_psnrs = build_inspection_sheet(rgb, res, out_png)

    print("=== Vexel Golden Benchmark: plum_seigaiha.jpg ===")
    print(
        f"PSNR={metrics.psnr:.2f} dB | SSIM={metrics.ssim:.4f} | EdgeIoU={metrics.edge_iou:.4f} | "
        f"Time={metrics.elapsed_s:.2f}s"
    )
    print(
        f"MacroPaths={metrics.macro_paths} | DetailPaths={metrics.detail_paths} | "
        f"Anchors={metrics.total_anchors} | Segments={metrics.total_segments} | "
        f"Circles={metrics.circle_count} | Ellipses={metrics.ellipse_count} | "
        f"Slivers={metrics.sliver_count} | Size={metrics.svg_kib:.1f} KiB"
    )
    print("Per-crop PSNRs:", ", ".join(f"{k}={v:.2f} dB" for k, v in crop_psnrs.items()))
    print(f"Inspection sheet written to {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
