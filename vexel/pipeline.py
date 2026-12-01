"""High-level Vexel vectorization pipeline API."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from vexel.config import VexelConfig
from vexel.curves import VectorGraph, fit_planar_curves
from vexel.detail import DetailLayer, extract_detail_layers
from vexel.planar import extract_planar_graph
from vexel.preprocess import Preprocessor
from vexel.segment import segment_macro
from vexel.shadow import ShadowLayer, decompose_shadow_layers
from vexel.svg_writer import SvgStats, write_svg


@dataclass(slots=True)
class VectorizeResult:
    """Result returned by the Vexel vectorization pipeline."""

    svg: str
    stats: SvgStats
    timings: dict[str, float]
    graph: VectorGraph
    detail_layers: list[DetailLayer]
    shadow_layers: list[ShadowLayer] = field(default_factory=list)


def _decode_pil_to_rgb(im: Image.Image) -> np.ndarray:
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        rgb = im.convert("RGB")
    return np.asarray(rgb, dtype=np.uint8)


def _load_rgb_image(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return _decode_pil_to_rgb(im)


def vectorize_image(
    rgb: np.ndarray,
    config: VexelConfig | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> VectorizeResult:
    """Vectorize an HxWx3 uint8 RGB numpy array into SVG + diagnostics."""
    cfg = config or VexelConfig()
    cfg.validate()

    def _notify(stage: str, pct: float) -> None:
        if progress_cb is not None:
            progress_cb(stage, pct)

    t0 = time.perf_counter()
    _notify("preprocess", 0.05)
    prep = Preprocessor().process(rgb, cfg)
    t1 = time.perf_counter()

    _notify("segment", 0.20)
    seg = segment_macro(prep.raw_rgb, prep.macro_rgb, cfg, denoised_rgb=prep.denoised_rgb)
    seg, shadow_layers = decompose_shadow_layers(seg, prep.raw_rgb, cfg)
    t2 = time.perf_counter()

    _notify("planar", 0.55)
    pgraph = extract_planar_graph(seg, prep.raw_rgb, cfg)
    t3 = time.perf_counter()

    _notify("curves", 0.68)
    vgraph = fit_planar_curves(pgraph, cfg)
    t4 = time.perf_counter()

    _notify("detail", 0.80)
    detail_layers = extract_detail_layers(prep.raw_rgb, seg, cfg, shadow_layers=shadow_layers)
    t5 = time.perf_counter()

    _notify("svg", 0.95)
    svg_text, stats = write_svg(vgraph, detail_layers, cfg, shadow_layers=shadow_layers)
    t6 = time.perf_counter()
    _notify("done", 1.0)

    timings = {
        "preprocess": t1 - t0,
        "segment": t2 - t1,
        "planar": t3 - t2,
        "curves": t4 - t3,
        "detail": t5 - t4,
        "svg": t6 - t5,
        "total": t6 - t0,
    }
    return VectorizeResult(
        svg=svg_text,
        stats=stats,
        timings=timings,
        graph=vgraph,
        detail_layers=detail_layers,
        shadow_layers=shadow_layers,
    )


def vectorize_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    config: VexelConfig | None = None,
) -> VectorizeResult:
    """Vectorize an image file on disk and optionally write the output SVG."""
    in_p = Path(input_path)
    rgb = _load_rgb_image(in_p)
    result = vectorize_image(rgb, config=config)
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(result.svg, encoding="utf-8")
    return result
