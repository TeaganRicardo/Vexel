"""Command-line interface for Vexel."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

from vexel.config import VexelConfig
from vexel.pipeline import vectorize_file

_MODEL_SPECS = (
    (
        "restorer.onnx",
        "https://huggingface.co/Logolabs/inkvec-denoiser-001/resolve/main/restorer.onnx",
        "bdc2762157632f6f74dd91474f0598e591d49ded47e0a87642c89416b0809d6d",
    ),
    (
        "RealESRGAN_x4plus_anime_6B.onnx",
        "https://huggingface.co/deepghs/imgutils-models/resolve/main/real_esrgan/RealESRGAN_x4plus_anime_6B.onnx",
        "2648cab4c4343541c1aa291c6754e9e8edbe7a813fffc2a677423dd12cb6b7f7",
    ),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _download_models(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for fname, url, expected_sha in _MODEL_SPECS:
        dest = target_dir / fname
        if dest.is_file() and _sha256_file(dest) == expected_sha:
            print(f"[ok] {dest} already exists and matches SHA-256")
            continue
        print(f"Downloading {fname} -> {dest} ...")
        tmp = dest.with_suffix(".onnx.part")
        req = urllib.request.Request(url, headers={"User-Agent": "vexel-cli"})
        with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as out_f:
            while buf := r.read(1024 * 1024):
                out_f.write(buf)
        got = _sha256_file(tmp)
        if got != expected_sha:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Checksum mismatch for {fname}: expected {expected_sha}, got {got}")
        tmp.replace(dest)
        print(f"[ok] Saved {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MiB)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vexel",
        description="Vexel: Local high-fidelity raster-to-SVG vectorizer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("trace", help="Vectorize a raster image to SVG.")
    tr.add_argument("input", type=Path, help="Input raster image (PNG, JPG, WebP, ...).")
    tr.add_argument("-o", "--output", type=Path, default=None, help="Output SVG path.")
    tr.add_argument(
        "--preset",
        choices=["default", "logo", "illustration", "bw"],
        default="default",
        help="Preset configuration profile.",
    )
    tr.add_argument(
        "--mode",
        choices=["layered", "planar"],
        default=None,
        help="SVG topology mode (layered or strict planar cutout).",
    )
    tr.add_argument(
        "--upscale",
        type=float,
        default=None,
        help="Internal macro segmentation upsampling factor (default: 2.0).",
    )
    tr.add_argument(
        "--enhance",
        choices=["classical", "onnx_denoise", "onnx_sr", "onnx"],
        default=None,
        help="Preprocessing enhancement mode (classical or local GPU ONNX denoiser/SR).",
    )
    tr.add_argument(
        "--no-detail",
        action="store_true",
        help="Disable low-contrast subtle pattern extraction.",
    )
    tr.add_argument(
        "--no-shadow",
        action="store_true",
        help="Disable automatic translucent drop-shadow layering.",
    )
    tr.add_argument(
        "--seam-stroke",
        type=float,
        default=None,
        help="Optional anti-conflation stroke width in layered mode (default: 0.25).",
    )

    st = sub.add_parser("studio", help="Launch Vexel Studio local GUI in browser.")
    st.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    st.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    st.add_argument(
        "--no-browser",
        action="store_true",
        help="Start server without automatically opening a browser tab.",
    )

    dm = sub.add_parser(
        "download-models",
        help="Download local Apache-2.0/BSD ONNX weights for M3 AI enhancement.",
    )
    dm.add_argument(
        "--dir",
        type=Path,
        default=Path("models"),
        help="Target directory for .onnx weights (default: ./models).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "trace":
        out_path = args.output or args.input.with_suffix(".svg")
        overrides: dict[str, object] = {}
        if args.mode is not None:
            overrides["output_mode"] = args.mode
        if args.upscale is not None:
            overrides["upscale"] = args.upscale
        if args.enhance is not None:
            overrides["denoise_mode"] = args.enhance
        if args.no_detail:
            overrides["enable_detail_layer"] = False
        if args.no_shadow:
            overrides["enable_shadow_layer"] = False
        if args.seam_stroke is not None:
            overrides["seam_stroke_width"] = args.seam_stroke

        cfg = VexelConfig.from_preset(args.preset, **overrides)
        res = vectorize_file(args.input, out_path, cfg)
        st = res.stats
        tm = res.timings
        print(
            f"Vexel traced {args.input} -> {out_path} in {tm['total']:.2f}s "
            f"(seg={tm['segment']:.2f}s, planar={tm['planar']:.2f}s, "
            f"curves={tm['curves']:.2f}s, detail={tm['detail']:.2f}s)"
        )
        print(
            f"  macro_paths={st.macro_paths}, detail_paths={st.detail_paths}, "
            f"shadow_paths={st.shadow_paths}, anchors={st.total_anchors}, "
            f"segments={st.total_segments}, circles={st.circle_count}, "
            f"ellipses={st.ellipse_count}, slivers={st.sliver_count}, size={st.svg_bytes / 1024:.1f} KiB"
        )
        return 0

    if args.command == "studio":
        from vexel.studio import run_studio

        run_studio(host=args.host, port=args.port, open_browser=not args.no_browser)
        return 0

    if args.command == "download-models":
        _download_models(args.dir)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
