"""Synthetic ground-truth SVG suite with controlled degradations for quantitative benchmarking."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from benchmarks.evaluate import evaluate_vectorization, rasterize_svg
from vexel.config import VexelConfig
from vexel.pipeline import vectorize_image


def _svg_scurve_bicolor() -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="512" height="288" viewBox="0 0 512 288">\n'
        '  <rect width="512" height="288" fill="#fdf4eb"/>\n'
        '  <path d="M0 250 C140 190 220 200 310 130 C370 80 410 30 430 0 L512 0 L512 288 L0 288 Z" fill="#d3302f"/>\n'
        "</svg>\n"
    )


def _svg_star_circle_logo() -> str:
    # 5-point star + exact circle + rounded rect badge
    pts = []
    cx, cy, r_out, r_in = 150.0, 144.0, 82.0, 34.0
    for k in range(10):
        ang = -np.pi / 2 + k * np.pi / 5.0
        r = r_out if k % 2 == 0 else r_in
        pts.append(f"{cx + r * np.cos(ang):.2f},{cy + r * np.sin(ang):.2f}")
    star_pts = " ".join(pts)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="288" viewBox="0 0 400 288">\n'
        '  <rect width="400" height="288" fill="#f7f5f0"/>\n'
        '  <rect x="28" y="34" width="344" height="220" rx="28" ry="28" fill="#1e293b"/>\n'
        f'  <polygon points="{star_pts}" fill="#f59e0b"/>\n'
        '  <circle cx="290" cy="144" r="56" fill="#ef4444"/>\n'
        '  <circle cx="290" cy="144" r="24" fill="#f7f5f0"/>\n'
        "</svg>\n"
    )


def _svg_wave_panel() -> str:
    arcs = []
    for row in range(6):
        y = 50 + row * 48
        x_off = (row % 2) * 32
        for col in range(-1, 10):
            cx = col * 64 + x_off
            for rad in (12, 20, 28):
                arcs.append(
                    f'<path d="M{cx - rad} {y} A{rad} {rad} 0 1 0 {cx + rad} {y} '
                    f'A{rad} {rad} 0 1 0 {cx - rad} {y} Z" '
                    f'fill="none" stroke="#e23e3c" stroke-width="1.6"/>'
                )
    arcs_str = "\n  ".join(arcs)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="512" height="288" viewBox="0 0 512 288">\n'
        '  <rect width="512" height="288" fill="#d2302e"/>\n'
        f"  {arcs_str}\n"
        '  <path d="M0 0 L432 0 C415 28 375 75 315 125 C225 195 140 190 0 245 Z" fill="#fdf4eb"/>\n'
        "</svg>\n"
    )


def _svg_mini_flower() -> str:
    petals = []
    cx, cy = 80.0, 80.0
    for k in range(5):
        ang = -90.0 + k * 72.0
        petals.append(
            f'<ellipse cx="{cx}" cy="{cy - 18:.1f}" rx="12" ry="15" '
            f'transform="rotate({ang:.1f} {cx} {cy})" fill="#fbf4ea"/>'
        )
    stamens = []
    for k in range(7):
        ang = np.deg2rad(k * 360.0 / 7.0)
        x2 = cx + 11.0 * np.cos(ang)
        y2 = cy + 11.0 * np.sin(ang)
        stamens.append(f'<line x1="{cx}" y1="{cy}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#d99a5b" stroke-width="1.4"/>')
        stamens.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="2.0" fill="#d99a5b"/>')
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="160" viewBox="0 0 160 160">\n'
        '  <rect width="160" height="160" fill="#d2302e"/>\n'
        '  <line x1="20" y1="145" x2="80" y2="80" stroke="#c88b5a" stroke-width="3.2" stroke-linecap="round"/>\n'
        + "\n  ".join(petals)
        + "\n  "
        + "\n  ".join(stamens)
        + f'\n  <circle cx="{cx}" cy="{cy}" r="3.2" fill="#b46e3c"/>\n'
        "</svg>\n"
    )


def build_synthetic_cases() -> list[tuple[str, str, int, int, str]]:
    """Return list of (name, svg_text, width, height, degradation)."""
    return [
        ("scurve_jpeg75", _svg_scurve_bicolor(), 512, 288, "jpeg75"),
        ("star_circle_aa", _svg_star_circle_logo(), 400, 288, "aa"),
        ("star_circle_aliased", _svg_star_circle_logo(), 400, 288, "aliased"),
        ("wave_panel_jpeg75", _svg_wave_panel(), 512, 288, "jpeg75"),
        ("mini_flower_jpeg80", _svg_mini_flower(), 160, 160, "jpeg80"),
    ]


def degrade_image(gt_rgb: np.ndarray, mode: str) -> np.ndarray:
    """Apply controlled raster degradation (aa, aliased, jpeg75, jpeg80)."""
    h, w = gt_rgb.shape[:2]
    if mode == "aa":
        return gt_rgb.copy()
    if mode == "aliased":
        small = cv2.resize(gt_rgb, (max(32, w // 2), max(32, h // 2)), interpolation=cv2.INTER_NEAREST)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    if mode.startswith("jpeg"):
        quality = int(mode.replace("jpeg", ""))
        buf = io.BytesIO()
        Image.fromarray(gt_rgb).save(buf, format="JPEG", quality=quality, subsampling=2)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    raise ValueError(f"Unknown degradation mode: {mode}")


def run_synthetic_suite(out_dir: Path = Path("benchmarks/outputs/synthetic")) -> list[tuple[str, object]]:
    """Generate synthetic ground truths, trace degraded inputs, and evaluate vs GT."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name, svg_gt, w, h, mode in build_synthetic_cases():
        gt_rgb = rasterize_svg(svg_gt, w, h, scale=1.0)
        inp_rgb = degrade_image(gt_rgb, mode)
        (out_dir / f"{name}_gt.svg").write_text(svg_gt, encoding="utf-8")
        Image.fromarray(inp_rgb).save(out_dir / f"{name}_in.png")

        cfg = VexelConfig.from_preset("logo" if "star" in name else "default")
        res = vectorize_image(inp_rgb, cfg)
        (out_dir / f"{name}_out.svg").write_text(res.svg, encoding="utf-8")
        metrics, _ = evaluate_vectorization(gt_rgb, res)
        results.append((name, metrics))
    return results


def main() -> int:
    rows = run_synthetic_suite()
    print("=== Vexel Synthetic Benchmark Suite (vs Clean GT) ===")
    print(
        f"{'Case':22s} {'PSNR':>7s} {'SSIM':>7s} {'EdgeIoU':>8s} "
        f"{'Paths':>6s} {'Detail':>6s} {'Anchors':>8s} {'Circ':>5s} {'Sliver':>6s} {'Time':>6s}"
    )
    for name, m in rows:
        print(
            f"{name:22s} {m.psnr:7.2f} {m.ssim:7.4f} {m.edge_iou:8.4f} "
            f"{m.macro_paths:6d} {m.detail_paths:6d} {m.total_anchors:8d} "
            f"{m.circle_count:5d} {m.sliver_count:6d} {m.elapsed_s:5.2f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
