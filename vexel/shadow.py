"""Universal translucent drop/cast shadow decomposition via multiplicative physics."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy import ndimage

from vexel.color import srgb_to_oklab
from vexel.config import VexelConfig
from vexel.curves import Segment, fit_planar_curves
from vexel.planar import (
    PlanarGraph,
    _build_crack_adjacency,
    _extract_edge_chains,
    _trace_region_rings,
)
from vexel.segment import MacroSegmentation, _compute_adjacency


@dataclass(slots=True)
class ShadowCandidate:
    """Detected shadow component projected from a contrasting caster onto a background region."""

    shadow_region: int
    bg_region: int
    alpha: float


@dataclass(slots=True)
class ShadowShape:
    """Single fitted vector shadow shape with outer and hole Segment loops."""

    outer_rings: list[list[Segment]]
    hole_rings: list[list[Segment]]
    alpha: float
    area_1x: float


@dataclass(slots=True)
class ShadowLayer:
    """Collection of translucent cast shadows overlaid on one background region."""

    bg_region_id: int
    shapes: list[ShadowShape]
    alpha_map_1x: np.ndarray  # H x W float32 in [0, 0.55] at 1x resolution


def detect_shadow_candidates(seg: MacroSegmentation, config: VexelConfig) -> list[ShadowCandidate]:
    """Detect universal cast/drop shadow components using color-ray darkening + topology.

    A region S qualifies as a cast shadow on receiving background B iff:
      1. Geometry: S has area >= 20 px (1x) and core radius >= 1.1 px (rejects 1px AA fringes).
      2. Dominance: S shares >= 25% of its perimeter with B, and area(B) >= max(500, 5 * area(S)).
      3. Multiplicative darkening: S lies close to the dark ray (1 - alpha) * RGB(B),
         with alpha in [0.06, 0.55], ray residual <= 12.0 RGB units, and dL >= 0.030.
      4. Caster contact: S borders >= 12% perimeter against contrasting non-B regions (OKLab dE >= 0.12).
    """
    n = len(seg.region_colors)
    if (
        not config.enable_shadow_layer
        or config.output_mode != "layered"
        or config.monochrome
        or n < 3
    ):
        return []

    tot_border, adj = _compute_adjacency(seg.labels, n)
    nbrs: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for (u, v), w in adj.items():
        nbrs[u].append((v, w))
        nbrs[v].append((u, w))

    # Macro thickness filter prevents 1px stair-step AA slivers from matching as shadows
    is_edge = np.zeros(seg.labels.shape, dtype=np.uint8)
    is_edge[:-1, :] |= (seg.labels[:-1, :] != seg.labels[1:, :]).astype(np.uint8)
    is_edge[1:, :] |= (seg.labels[:-1, :] != seg.labels[1:, :]).astype(np.uint8)
    is_edge[:, :-1] |= (seg.labels[:, :-1] != seg.labels[:, 1:]).astype(np.uint8)
    is_edge[:, 1:] |= (seg.labels[:, :-1] != seg.labels[:, 1:]).astype(np.uint8)
    dt = cv2.distanceTransform(1 - is_edge, cv2.DIST_L2, 3)
    max_dt_1x = ndimage.maximum(dt, labels=seg.labels, index=np.arange(n)) / float(seg.upscale)

    ok = srgb_to_oklab(seg.region_colors.astype(np.float32) / 255.0)
    scale2 = float(seg.upscale * seg.upscale)
    raw_cands: list[ShadowCandidate] = []

    for r in range(n):
        area_s = float(seg.region_areas[r]) / scale2
        if area_s < 20.0 or max_dt_1x[r] < 1.1 or tot_border[r] == 0:
            continue

        best_b: int | None = None
        best_bw = 0
        for nb, w in nbrs[r]:
            area_b = float(seg.region_areas[nb]) / scale2
            if area_b >= max(500.0, 5.0 * area_s) and (w / tot_border[r]) >= 0.25:
                if w > best_bw:
                    best_bw = w
                    best_b = nb
        if best_b is None:
            continue

        c_s = seg.region_colors[r].astype(np.float64)
        c_b = seg.region_colors[best_b].astype(np.float64)
        cb2 = float(np.dot(c_b, c_b))
        if cb2 < 900.0:
            continue

        k = float(np.dot(c_s, c_b) / cb2)
        alpha = 1.0 - k
        resid = float(np.linalg.norm(c_s - k * c_b))
        dL = float(ok[best_b, 0] - ok[r, 0])
        if not (0.06 <= alpha <= 0.55) or resid > 12.0 or dL < 0.030:
            continue

        caster_w = 0
        for nb, w in nbrs[r]:
            if nb == best_b:
                continue
            de_fb = float(np.linalg.norm(ok[nb] - ok[best_b]))
            if de_fb >= 0.12:
                caster_w += w
        if (caster_w / tot_border[r]) < 0.12:
            continue

        raw_cands.append(
            ShadowCandidate(
                shadow_region=r,
                bg_region=best_b,
                alpha=float(np.clip(alpha, 0.06, 0.55)),
            )
        )

    if not raw_cands:
        return []

    shadow_ids = {c.shadow_region for c in raw_cands}
    return [c for c in raw_cands if c.bg_region not in shadow_ids]


def _smooth_shadow_chains(
    chains: list,
    width: int,
    height: int,
) -> None:
    """Apply smooth shrinkage-free Taubin fairing to local shadow contour chains."""
    lam, mu = 0.50, -0.52
    iters = 12
    max_shift = 0.85

    for ch in chains:
        if ch.is_canvas_border or len(ch.points) < 4:
            continue
        pts = ch.orig_points.copy()
        if ch.is_closed:
            ring = pts[:-1].copy()
            orig_ring = ch.orig_points[:-1]
            for _ in range(iters):
                avg = 0.5 * (np.roll(ring, -1, axis=0) + np.roll(ring, 1, axis=0))
                ring = ring + lam * (avg - ring)
                avg = 0.5 * (np.roll(ring, -1, axis=0) + np.roll(ring, 1, axis=0))
                ring = ring + mu * (avg - ring)
                disp = ring - orig_ring
                d_norm = np.linalg.norm(disp, axis=1, keepdims=True)
                scale = np.minimum(1.0, max_shift / np.maximum(d_norm, 1e-8))
                ring = orig_ring + disp * scale
            pts[:-1] = ring
            pts[-1] = ring[0]
        else:
            orig_mid = ch.orig_points[1:-1]
            for _ in range(iters):
                avg = 0.5 * (pts[:-2] + pts[2:])
                pts[1:-1] = pts[1:-1] + lam * (avg - pts[1:-1])
                avg = 0.5 * (pts[:-2] + pts[2:])
                pts[1:-1] = pts[1:-1] + mu * (avg - pts[1:-1])
                disp = pts[1:-1] - orig_mid
                d_norm = np.linalg.norm(disp, axis=1, keepdims=True)
                scale = np.minimum(1.0, max_shift / np.maximum(d_norm, 1e-8))
                pts[1:-1] = orig_mid + disp * scale

        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(width))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(height))
        ch.points = pts


def _fit_shadow_shape(
    seg_labels: np.ndarray,
    sl: tuple[slice, slice] | None,
    cand: ShadowCandidate,
    is_shadow_lut: np.ndarray,
    full_w: int,
    full_h: int,
    upscale: float,
    config: VexelConfig,
) -> ShadowShape | None:
    """Fit smooth cubic Bezier outer/hole rings for one shadow component."""
    if sl is None:
        return None
    hs, ws = seg_labels.shape
    pad = 6
    y0 = max(0, sl[0].start - pad)
    y1 = min(hs, sl[0].stop + pad)
    x0 = max(0, sl[1].start - pad)
    x1 = min(ws, sl[1].stop + pad)

    crop = seg_labels[y0:y1, x0:x1]
    s_mask = crop == cand.shadow_region
    area_1x = float(s_mask.sum()) / float(upscale * upscale)
    if area_1x < 1.0:
        return None

    # Tuck only under opaque non-shadow foreground objects to avoid AA gaps without double-darkening
    fg_mask = (crop != cand.bg_region) & (~is_shadow_lut[crop])
    rad_tuck = max(1, int(round(0.75 * upscale)))
    k_tuck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_tuck + 1, 2 * rad_tuck + 1))
    s_tucked = s_mask | ((cv2.dilate(s_mask.astype(np.uint8), k_tuck) > 0) & fg_mask)

    labels_2 = s_tucked.astype(np.int32)
    adj_undir, half_info = _build_crack_adjacency(labels_2)
    chains, edge_to_chain = _extract_edge_chains(adj_undir, upscale)
    dummy_colors = np.array([[0, 0, 0], [0, 0, 0]], dtype=np.uint8)
    cnt1 = int(labels_2.sum())
    dummy_areas = np.array([labels_2.size - cnt1, cnt1], dtype=np.int64)
    regions = _trace_region_rings(
        labels_2,
        2,
        dummy_colors,
        dummy_areas,
        upscale,
        chains,
        edge_to_chain,
        half_info,
    )
    reg = regions[1]
    if not reg.outer_rings:
        return None

    ox = float(x0) / float(upscale)
    oy = float(y0) / float(upscale)
    offset = np.array([ox, oy], dtype=np.float64)
    for ch in chains:
        ch.points = ch.points + offset[None, :]
        ch.orig_points = ch.orig_points + offset[None, :]

    _smooth_shadow_chains(chains, full_w, full_h)
    fit_cfg = replace(
        config,
        curve_tol=max(config.curve_tol, 0.95),
        small_curve_tol=max(config.small_curve_tol, 0.65),
    )
    pgraph = PlanarGraph(width=full_w, height=full_h, chains=chains, regions=regions, draw_order=[0, 1])
    vgraph = fit_planar_curves(pgraph, fit_cfg)

    def _to_segs(ring_refs: list[tuple[int, bool]]) -> list[Segment]:
        out: list[Segment] = []
        for cid, fwd in ring_refs:
            fc = vgraph.fitted_chains[cid]
            if fwd:
                out.extend(fc.segments)
            else:
                out.extend(s.reversed() for s in reversed(fc.segments))
        return out

    outer_segs = [segs for r in reg.outer_rings if (segs := _to_segs(r))]
    if not outer_segs:
        return None
    hole_segs = [segs for r in reg.hole_rings if (segs := _to_segs(r))]
    return ShadowShape(
        outer_rings=outer_segs,
        hole_rings=hole_segs,
        alpha=cand.alpha,
        area_1x=area_1x,
    )


def decompose_shadow_layers(
    seg: MacroSegmentation,
    raw_rgb: np.ndarray,
    config: VexelConfig,
) -> tuple[MacroSegmentation, list[ShadowLayer]]:
    """Separate translucent cast shadows from receiving backgrounds cleanly.

    Returns (updated_seg, shadow_layers) where updated_seg has shadow pixels merged
    back into their receiving background region IDs so background solid fills and
    subpixel detail lines trace unbroken underneath each translucent shadow.
    """
    candidates = detect_shadow_candidates(seg, config)
    if not candidates:
        return seg, []

    h, w = raw_rgb.shape[:2]
    n_orig = len(seg.region_colors)
    is_shadow_lut = np.zeros(n_orig, dtype=bool)
    for c in candidates:
        is_shadow_lut[c.shadow_region] = True

    slices = ndimage.find_objects(seg.labels + 1)
    by_bg: dict[int, list[ShadowCandidate]] = {}
    for c in candidates:
        by_bg.setdefault(c.bg_region, []).append(c)

    raw_shapes_by_bg: dict[int, list[ShadowShape]] = {}
    raw_alpha_by_bg: dict[int, np.ndarray] = {}

    for b_id, cands in by_bg.items():
        shapes: list[ShadowShape] = []
        alpha_map = np.zeros((h, w), dtype=np.float32)
        for c in cands:
            sh = _fit_shadow_shape(
                seg.labels,
                slices[c.shadow_region],
                c,
                is_shadow_lut,
                w,
                h,
                seg.upscale,
                config,
            )
            if sh is None:
                continue
            shapes.append(sh)
            sm_macro = (seg.labels == c.shadow_region).astype(np.float32)
            sm_1x = cv2.resize(sm_macro, (w, h), interpolation=cv2.INTER_AREA)
            alpha_map = np.maximum(alpha_map, np.float32(c.alpha) * sm_1x)
        if shapes:
            shapes.sort(key=lambda s: -s.area_1x)
            raw_shapes_by_bg[b_id] = shapes
            raw_alpha_by_bg[b_id] = alpha_map

    if not raw_shapes_by_bg:
        return seg, []

    # Merge only the successfully fitted shadows back into their receiving background
    accepted_shadow_to_bg: dict[int, int] = {}
    for b_id, cands in by_bg.items():
        if b_id in raw_shapes_by_bg:
            for c in cands:
                accepted_shadow_to_bg[c.shadow_region] = b_id

    merged_labels = seg.labels.copy()
    for s_id, b_id in accepted_shadow_to_bg.items():
        merged_labels[seg.labels == s_id] = b_id

    keep_ids = [r for r in range(n_orig) if r not in accepted_shadow_to_bg]
    old_to_new = np.full(n_orig, -1, dtype=np.int32)
    for new_i, old_i in enumerate(keep_ids):
        old_to_new[old_i] = new_i

    compacted_labels = old_to_new[merged_labels]
    new_colors = seg.region_colors[keep_ids]
    new_pal_idx = seg.region_palette_idx[keep_ids]
    new_areas = np.bincount(compacted_labels.ravel(), minlength=len(keep_ids)).astype(np.int64)

    new_seg = MacroSegmentation(
        labels=compacted_labels,
        region_colors=new_colors,
        region_areas=new_areas,
        palette_rgb=seg.palette_rgb,
        region_palette_idx=new_pal_idx,
        upscale=seg.upscale,
    )

    shadow_layers = [
        ShadowLayer(
            bg_region_id=int(old_to_new[b_id]),
            shapes=raw_shapes_by_bg[b_id],
            alpha_map_1x=raw_alpha_by_bg[b_id],
        )
        for b_id in sorted(raw_shapes_by_bg.keys())
    ]
    return new_seg, shadow_layers
