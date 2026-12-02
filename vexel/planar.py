"""Planar shared-boundary graph extraction and subpixel contour relaxation."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from vexel.config import VexelConfig
from vexel.segment import MacroSegmentation


@dataclass(slots=True)
class EdgeChain:
    """Single undirected boundary polyline shared between two regions."""

    id: int
    start_v: tuple[int, int]
    end_v: tuple[int, int]
    points: np.ndarray        # N x 2 float64 in 1x image coordinates
    orig_points: np.ndarray   # N x 2 float64 in 1x image coordinates (before relaxation)
    right_region: int
    left_region: int
    is_closed: bool
    is_canvas_border: bool


@dataclass(slots=True)
class RegionRings:
    """Topological boundary loops for one segmented region."""

    region_id: int
    color: np.ndarray                               # uint8 (3,)
    area_1x: float
    outer_rings: list[list[tuple[int, bool]]]       # list of rings; each ring is [(chain_id, forward), ...]
    hole_rings: list[list[tuple[int, bool]]]
    parent_region: int | None = None
    depth: int = 0
    is_border_region: bool = False


@dataclass(slots=True)
class PlanarGraph:
    """Complete planar map of shared EdgeChains and region boundary rings."""

    width: int
    height: int
    chains: list[EdgeChain]
    regions: list[RegionRings]
    draw_order: list[int] = field(default_factory=list)


def _edge_pixels(labels: np.ndarray, vx: int, vy: int, d: int) -> tuple[int, int]:
    """Return (left_region, right_region) for unit step in direction d from grid vertex (vx, vy).

    Directions: 0=(+1,0), 1=(0,+1), 2=(-1,0), 3=(0,-1).
    """
    hs, ws = labels.shape

    def _px(r: int, c: int) -> int:
        if 0 <= r < hs and 0 <= c < ws:
            return int(labels[r, c])
        return -1

    if d == 0:  # +x: Left = TR (vy-1, vx), Right = BR (vy, vx)
        return _px(vy - 1, vx), _px(vy, vx)
    if d == 1:  # +y: Left = BR (vy, vx), Right = BL (vy, vx-1)
        return _px(vy, vx), _px(vy, vx - 1)
    if d == 2:  # -x: Left = BL (vy, vx-1), Right = TL (vy-1, vx-1)
        return _px(vy, vx - 1), _px(vy - 1, vx - 1)
    # d == 3: -y: Left = TL (vy-1, vx-1), Right = TR (vy-1, vx)
    return _px(vy - 1, vx - 1), _px(vy - 1, vx)


_DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def _build_crack_adjacency(
    labels: np.ndarray,
) -> tuple[
    dict[tuple[int, int], list[tuple[tuple[int, int], int, int, int]]],
    dict[tuple[tuple[int, int], tuple[int, int]], tuple[int, int]],
]:
    """Build undirected crack graph and directed boundary half-edge attributes.

    Returns:
      - adj_undir: vertex -> list of (nbr_v, dir_from_v, left_r, right_r)
      - half_info: (u, v) -> (left_r, right_r) where u->v has right_r on right, left_r on left
    """
    hs, ws = labels.shape
    pad = np.pad(labels, 1, mode="constant", constant_values=-1)

    adj_undir: dict[tuple[int, int], list[tuple[tuple[int, int], int, int, int]]] = {}
    half_info: dict[tuple[tuple[int, int], tuple[int, int]], tuple[int, int]] = {}

    def _add_crack(u: tuple[int, int], v: tuple[int, int], d_uv: int, left_r: int, right_r: int) -> None:
        adj_undir.setdefault(u, []).append((v, d_uv, left_r, right_r))
        adj_undir.setdefault(v, []).append((u, (d_uv + 2) & 3, right_r, left_r))
        half_info[(u, v)] = (left_r, right_r)
        half_info[(v, u)] = (right_r, left_r)

    # Horizontal cracks at y = 0..hs, x = 0..ws-1
    top = pad[:-1, 1:-1]
    bot = pad[1:, 1:-1]
    hy, hx = np.where(top != bot)
    for y_i, x_i in zip(hy.tolist(), hx.tolist()):
        lr = int(top[y_i, x_i])
        rr = int(bot[y_i, x_i])
        _add_crack((x_i, y_i), (x_i + 1, y_i), 0, lr, rr)

    # Vertical cracks at x = 0..ws, y = 0..hs-1
    left = pad[1:-1, :-1]
    right = pad[1:-1, 1:]
    vy, vx = np.where(left != right)
    for y_i, x_i in zip(vy.tolist(), vx.tolist()):
        lr = int(right[y_i, x_i])
        rr = int(left[y_i, x_i])
        # Walking +y from (x_i, y_i) to (x_i, y_i+1): right pixel is left_pad (x-1), left pixel is right_pad (x)
        _add_crack((x_i, y_i), (x_i, y_i + 1), 1, lr, rr)

    return adj_undir, half_info


def _extract_edge_chains(
    adj_undir: dict[tuple[int, int], list[tuple[tuple[int, int], int, int, int]]],
    upscale: float,
) -> tuple[list[EdgeChain], dict[tuple[tuple[int, int], tuple[int, int]], tuple[int, bool]]]:
    """Decompose all pixel cracks into maximal EdgeChains between junctions (deg != 2)."""
    junctions = {v for v, nbrs in adj_undir.items() if len(nbrs) != 2}
    visited_undir: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    chains: list[EdgeChain] = []
    edge_to_chain: dict[tuple[tuple[int, int], tuple[int, int]], tuple[int, bool]] = {}

    def _undir_key(u: tuple[int, int], v: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (u, v) if u < v else (v, u)

    def _trace_chain(
        start: tuple[int, int],
        first_nbr: tuple[int, int],
        left_r: int,
        right_r: int,
        is_closed: bool,
    ) -> None:
        pts_grid = [start, first_nbr]
        visited_undir.add(_undir_key(start, first_nbr))
        prev = start
        curr = first_nbr
        while curr not in junctions:
            nbrs = adj_undir[curr]
            nxt = nbrs[0][0] if nbrs[0][0] != prev else nbrs[1][0]
            ek = _undir_key(curr, nxt)
            if ek in visited_undir:
                break
            visited_undir.add(ek)
            pts_grid.append(nxt)
            prev, curr = curr, nxt
            if is_closed and curr == start:
                break

        cid = len(chains)
        pts_arr = np.asarray(pts_grid, dtype=np.float64) / upscale
        is_border = (left_r == -1) or (right_r == -1)
        chain = EdgeChain(
            id=cid,
            start_v=pts_grid[0],
            end_v=pts_grid[-1],
            points=pts_arr.copy(),
            orig_points=pts_arr,
            right_region=right_r,
            left_region=left_r,
            is_closed=is_closed and (pts_grid[0] == pts_grid[-1]),
            is_canvas_border=is_border,
        )
        chains.append(chain)
        for idx in range(len(pts_grid) - 1):
            a, b = pts_grid[idx], pts_grid[idx + 1]
            edge_to_chain[(a, b)] = (cid, True)
            edge_to_chain[(b, a)] = (cid, False)

    # 1. Chains anchored at junctions
    for jv in sorted(junctions):
        for nbr, _d, lr, rr in adj_undir[jv]:
            if _undir_key(jv, nbr) not in visited_undir:
                _trace_chain(jv, nbr, lr, rr, is_closed=False)

    # 2. Remaining degree-2 closed loops
    for v in sorted(adj_undir.keys()):
        for nbr, _d, lr, rr in adj_undir[v]:
            if _undir_key(v, nbr) not in visited_undir:
                _trace_chain(v, nbr, lr, rr, is_closed=True)

    return chains, edge_to_chain


def _signed_area(pts: np.ndarray) -> float:
    """Shoelace signed area; positive = CW in screen coords (x right, y down)."""
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _trace_region_rings(
    labels: np.ndarray,
    num_regions: int,
    region_colors: np.ndarray,
    region_areas: np.ndarray,
    upscale: float,
    chains: list[EdgeChain],
    edge_to_chain: dict[tuple[tuple[int, int], tuple[int, int]], tuple[int, bool]],
    half_info: dict[tuple[tuple[int, int], tuple[int, int]], tuple[int, int]],
) -> list[RegionRings]:
    """Trace every region's exact outer and hole rings as signed EdgeChain sequences."""
    # Group all directed half-edges (u -> v) by right_region >= 0
    region_edges: list[dict[tuple[int, int], list[tuple[int, int]]]] = [
        {} for _ in range(num_regions)
    ]
    for (u, v), (_lr, rr) in half_info.items():
        if rr >= 0:
            region_edges[rr].setdefault(u, []).append(v)

    regions: list[RegionRings] = []
    s2 = upscale * upscale

    for r in range(num_regions):
        outgoing = region_edges[r]
        used: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        outer_rings: list[list[tuple[int, bool]]] = []
        hole_rings: list[list[tuple[int, bool]]] = []
        is_border = False

        for start_u in sorted(outgoing.keys()):
            for start_v in outgoing[start_u]:
                if (start_u, start_v) in used:
                    continue
                loop_edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
                pts_loop: list[tuple[int, int]] = [start_u]
                u, v = start_u, start_v
                while True:
                    used.add((u, v))
                    loop_edges.append((u, v))
                    pts_loop.append(v)
                    dx = v[0] - u[0]
                    dy = v[1] - u[1]
                    d_in = _DIRS.index((dx, dy))

                    # Non-crossing right-hugging turn priority: turn right, straight, turn left
                    nxt_v = None
                    for d_cand in ((d_in + 1) & 3, d_in, (d_in - 1) & 3, (d_in + 2) & 3):
                        cdx, cdy = _DIRS[d_cand]
                        cand_v = (v[0] + cdx, v[1] + cdy)
                        if cand_v in outgoing.get(v, ()):
                            nxt_v = cand_v
                            break
                    if nxt_v is None or (v, nxt_v) in used:
                        break
                    u, v = v, nxt_v

                # Convert half-edges into compressed signed EdgeChain refs
                ring_refs: list[tuple[int, bool]] = []
                for eu, ev in loop_edges:
                    cid, fwd = edge_to_chain[(eu, ev)]
                    if chains[cid].is_canvas_border:
                        is_border = True
                    if not ring_refs or ring_refs[-1] != (cid, fwd):
                        ring_refs.append((cid, fwd))

                # If closed loop wrapped onto same chain at start/end, collapse duplicate
                if len(ring_refs) > 1 and ring_refs[0] == ring_refs[-1]:
                    ring_refs.pop()

                s_area = _signed_area(np.asarray(pts_loop[:-1], dtype=np.float64) / upscale)
                if s_area >= 0.0:
                    outer_rings.append(ring_refs)
                else:
                    hole_rings.append(ring_refs)

        regions.append(
            RegionRings(
                region_id=r,
                color=region_colors[r],
                area_1x=float(region_areas[r]) / s2,
                outer_rings=outer_rings,
                hole_rings=hole_rings,
                is_border_region=is_border,
            )
        )

    return regions


def _compute_containment_tree(
    regions: list[RegionRings],
    chains: list[EdgeChain],
) -> list[int]:
    """Determine enclosing parent regions for non-border islands and sort draw order."""
    n = len(regions)
    # A region C is enclosed by P if all chains on C's outer ring border P (or neighbors inside P's hole).
    # Fast topological enclosure: check direct adjacency of C's outer ring chains.
    for reg in regions:
        if reg.is_border_region or not reg.outer_rings:
            continue
        nbr_len: dict[int, float] = {}
        for cid, fwd in reg.outer_rings[0]:
            ch = chains[cid]
            other = ch.left_region if fwd else ch.right_region
            if other >= 0 and other != reg.region_id:
                pts = ch.orig_points
                seg_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
                nbr_len[other] = nbr_len.get(other, 0.0) + seg_len
        if len(nbr_len) == 1:
            only_nbr = next(iter(nbr_len))
            # By the Jordan Curve Theorem, any non-border outer ring strictly encloses this region,
            # even when a thin hollow ring's area is smaller than its enclosed interior.
            if only_nbr != reg.region_id and (
                not regions[only_nbr].is_border_region or regions[only_nbr].area_1x > reg.area_1x
            ):
                reg.parent_region = only_nbr
        elif nbr_len:
            # Also check if a single larger region owns a hole that wraps C via majority perimeter
            best_nbr = max(nbr_len.items(), key=lambda kv: kv[1])[0]
            if regions[best_nbr].area_1x > 5.0 * reg.area_1x:
                reg.parent_region = best_nbr

    # Compute nesting depth
    for reg in regions:
        d = 0
        cur = reg.parent_region
        visited = {reg.region_id}
        while cur is not None and cur not in visited and len(visited) < 64:
            visited.add(cur)
            d += 1
            cur = regions[cur].parent_region
        reg.depth = d

    # Draw order: border/largest regions first, then shallower depth, then larger area
    order = sorted(
        range(n),
        key=lambda r: (regions[r].depth, -regions[r].area_1x, r),
    )
    return order


def _simplify_collinear_grid(pts: np.ndarray, eps: float = 0.01) -> np.ndarray:
    """Collapse strictly collinear interior vertices along orthogonal grid runs?
    Note: keep corner-turn vertices; subpixel shifting works best on 1-step or dense samples!
    So we do NOT collapse grid runs before subpixel relaxation; we return pts as-is.
    """
    return pts


def _bilinear_sample(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinearly sample HxWx3 float32 image at SVG coordinates xy (N x 2)."""
    h, w, _ = img.shape
    # Pixel (0, 0) center is at SVG coordinate (0.5, 0.5)
    px = np.clip(xy[:, 0] - 0.5, 0.0, float(w - 1))
    py = np.clip(xy[:, 1] - 0.5, 0.0, float(h - 1))

    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    fx = (px - x0)[:, None]
    fy = (py - y0)[:, None]

    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]
    return (
        c00 * (1.0 - fx) * (1.0 - fy)
        + c10 * fx * (1.0 - fy)
        + c01 * (1.0 - fx) * fy
        + c11 * fx * fy
    )


def _relax_chains(
    chains: list[EdgeChain],
    regions: list[RegionRings],
    raw_rgb: np.ndarray,
    config: VexelConfig,
) -> None:
    """Apply subpixel coverage shifting + constrained Taubin smoothing in-place."""
    raw_f = raw_rgb.astype(np.float32)
    h, w = raw_rgb.shape[:2]
    is_neural_sr = config.denoise_mode in {"onnx_sr", "onnx"}

    for ch in chains:
        if ch.is_canvas_border or len(ch.points) < 4:
            continue

        pts = ch.orig_points.copy()
        n = len(pts)

        # Compute rough polyline arc length to distinguish major contours from tiny details
        seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        total_len = float(np.sum(seg_lens))
        is_long = total_len >= config.long_edge_len

        bbox_w = float(pts[:, 0].max() - pts[:, 0].min())
        bbox_h = float(pts[:, 1].max() - pts[:, 1].min())
        min_dim = min(bbox_w, bbox_h)

        if is_neural_sr:
            # SR contours already sit on crisp upscaled edges: skip blurry 1x shift and use gentle Taubin
            max_shift = 0.60 if is_long else 0.30
            iters = config.long_edge_taubin_iters if is_long else 6
        else:
            base_max_shift = config.long_edge_shift_max if is_long else config.subpixel_shift_max
            if ch.is_closed and min_dim < 10.0:
                max_shift = min(base_max_shift, max(0.22, 0.14 * min_dim))
            else:
                max_shift = base_max_shift
            iters = config.long_edge_taubin_iters if is_long else config.taubin_iters

        # Step A: Subpixel coverage shift using raw_rgb along local right-hand normal
        if not is_neural_sr and ch.left_region >= 0 and ch.right_region >= 0:
            c_left = regions[ch.left_region].color.astype(np.float32)
            c_right = regions[ch.right_region].color.astype(np.float32)
            v = c_right - c_left
            v2 = float(np.dot(v, v))
            if v2 > 25.0 * 25.0:
                if ch.is_closed:
                    # Closed loop: pts[0] == pts[-1]
                    ring = pts[:-1]
                    tang = np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0)
                    t_norm = np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
                    tang = tang / t_norm
                    normals = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
                    sampled = _bilinear_sample(raw_f, ring)
                    alpha = np.dot(sampled - c_left[None, :], v) / v2
                    # Smooth noisy JPEG alpha slightly along chain
                    k_s = np.array([0.25, 0.5, 0.25], dtype=np.float64)
                    pad_a = np.pad(alpha, 1, mode="wrap")
                    alpha_s = pad_a[:-2] * k_s[0] + pad_a[1:-1] * k_s[1] + pad_a[2:] * k_s[2]
                    shift = np.clip(0.5 - alpha_s, -0.45, 0.45)[:, None]
                    ring = ring + shift * normals
                    pts[:-1] = ring
                    pts[-1] = ring[0]
                else:
                    tang = np.zeros_like(pts)
                    tang[1:-1] = pts[2:] - pts[:-2]
                    t_norm = np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
                    tang = tang / t_norm
                    normals = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
                    sampled = _bilinear_sample(raw_f, pts[1:-1])
                    alpha = np.dot(sampled - c_left[None, :], v) / v2
                    shift = np.clip(0.5 - alpha, -0.45, 0.45)[:, None]
                    pts[1:-1] = pts[1:-1] + shift * normals[1:-1]

        # Step B: Constrained Taubin smoothing (shrinkage-free low-pass filter)
        lam, mu = 0.50, -0.52

        if ch.is_closed:
            ring = pts[:-1].copy()
            orig_ring = ch.orig_points[:-1]
            for _ in range(iters):
                avg = 0.5 * (np.roll(ring, -1, axis=0) + np.roll(ring, 1, axis=0))
                ring = ring + lam * (avg - ring)
                avg = 0.5 * (np.roll(ring, -1, axis=0) + np.roll(ring, 1, axis=0))
                ring = ring + mu * (avg - ring)
                # Clamp displacement inside safe topological envelope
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

        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(w))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(h))
        ch.points = pts


def extract_planar_graph(
    seg: MacroSegmentation,
    raw_rgb: np.ndarray,
    config: VexelConfig,
) -> PlanarGraph:
    """Construct exact shared-boundary planar map and relax contours to subpixel precision."""
    h, w = raw_rgb.shape[:2]
    adj_undir, half_info = _build_crack_adjacency(seg.labels)
    chains, edge_to_chain = _extract_edge_chains(adj_undir, seg.upscale)
    regions = _trace_region_rings(
        seg.labels,
        len(seg.region_colors),
        seg.region_colors,
        seg.region_areas,
        seg.upscale,
        chains,
        edge_to_chain,
        half_info,
    )
    draw_order = _compute_containment_tree(regions, chains)
    _relax_chains(chains, regions, raw_rgb, config)

    return PlanarGraph(
        width=w,
        height=h,
        chains=chains,
        regions=regions,
        draw_order=draw_order,
    )
