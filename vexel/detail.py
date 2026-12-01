"""Low-contrast subtle pattern extraction via Steger subpixel ridges & circular arc fitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from vexel.color import srgb_to_oklab
from vexel.config import VexelConfig
from vexel.curves import (
    Segment,
    _estimate_split_tangent,
    _fit_open_span,
    _line_max_error,
    _normalize,
    _resample_polyline,
)
from vexel.segment import MacroSegmentation

if TYPE_CHECKING:
    from vexel.shadow import ShadowLayer


@dataclass(slots=True)
class DetailStroke:
    """Single smooth vector stroke inside a parent macro region."""

    segments: list[Segment]
    is_closed: bool


@dataclass(slots=True)
class DetailLayer:
    """Subtle detail strokes clipped to a specific macro region."""

    region_id: int
    color: np.ndarray          # uint8 (3,)
    stroke_width: float
    opacity: float
    strokes: list[DetailStroke]


def _gaussian_deriv_kernels(sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 1D separable Gaussian 0th, 1st, and 2nd derivative kernels."""
    rad = max(2, int(np.ceil(3.0 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    s2 = float(sigma * sigma)
    g0 = np.exp(-0.5 * (x * x) / s2)
    g0 /= np.sum(g0)
    # Positive sign because cv2.sepFilter2D computes correlation (sum f[x+k] * kernel[k]), not convolution
    g1 = (x / s2) * g0
    g2 = ((x * x - s2) / (s2 * s2)) * g0
    return g0.reshape(1, -1), g1.reshape(1, -1), g2.reshape(1, -1)


def _steger_ridge_map(
    field: np.ndarray,
    sigmas: tuple[float, ...] = (0.95, 1.25),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Multi-scale Steger subpixel curvilinear bright-ridge detector.

    Returns (strength, valid_peak, px, py, nx, ny, best_sigma).
    """
    h, w = field.shape
    best_strength = np.zeros((h, w), dtype=np.float32)
    best_valid = np.zeros((h, w), dtype=bool)
    best_px = np.zeros((h, w), dtype=np.float32)
    best_py = np.zeros((h, w), dtype=np.float32)
    best_nx = np.zeros((h, w), dtype=np.float32)
    best_ny = np.zeros((h, w), dtype=np.float32)
    best_sigma = np.full((h, w), sigmas[0], dtype=np.float32)

    for s in sigmas:
        g0, g1, g2 = _gaussian_deriv_kernels(s)
        rx = cv2.sepFilter2D(field, cv2.CV_32F, g1, g0, borderType=cv2.BORDER_REFLECT101)
        ry = cv2.sepFilter2D(field, cv2.CV_32F, g0, g1, borderType=cv2.BORDER_REFLECT101)
        rxx = cv2.sepFilter2D(field, cv2.CV_32F, g2, g0, borderType=cv2.BORDER_REFLECT101)
        ryy = cv2.sepFilter2D(field, cv2.CV_32F, g0, g2, borderType=cv2.BORDER_REFLECT101)
        rxy = cv2.sepFilter2D(field, cv2.CV_32F, g1, g1, borderType=cv2.BORDER_REFLECT101)

        tr = rxx + ryy
        diff = rxx - ryy
        disc = np.sqrt(diff * diff + 4.0 * rxy * rxy)
        # Most negative eigenvalue = curvature perpendicular to bright ridge
        l2 = 0.5 * (tr - disc)

        # Eigenvector for l2 choosing the better-conditioned pair
        use_x = np.abs(rxx - l2) >= np.abs(ryy - l2)
        nx = np.where(use_x, -rxy, ryy - l2)
        ny = np.where(use_x, rxx - l2, -rxy)
        nrm = np.maximum(np.sqrt(nx * nx + ny * ny), 1e-8)
        nx /= nrm
        ny /= nrm

        num = rx * nx + ry * ny
        den = rxx * nx * nx + 2.0 * rxy * nx * ny + ryy * ny * ny
        t = np.where(den < -1e-6, -num / np.minimum(den, -1e-6), 99.0)
        px = t * nx
        py = t * ny

        valid_s = (l2 < 0.0) & (np.abs(px) <= 0.62) & (np.abs(py) <= 0.62)
        strength_s = np.where(valid_s, (-l2) * (s ** 1.5), 0.0)

        better = strength_s > best_strength
        best_strength = np.where(better, strength_s, best_strength)
        best_valid = np.where(better, valid_s, best_valid)
        best_px = np.where(better, px, best_px)
        best_py = np.where(better, py, best_py)
        best_nx = np.where(better, nx, best_nx)
        best_ny = np.where(better, ny, best_ny)
        best_sigma = np.where(better, np.float32(s), best_sigma)

    return best_strength, best_valid, best_px, best_py, best_nx, best_ny, best_sigma


_NBR1 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
_NBR2 = [
    (dx, dy)
    for dy in range(-2, 3)
    for dx in range(-2, 3)
    if max(abs(dx), abs(dy)) == 2
]


def _link_steger_ridges(
    ridge_mask: np.ndarray,
    strength: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    t_high: float,
) -> list[tuple[np.ndarray, bool]]:
    """Orientation-aware subpixel Steger ridge linking across T-junctions & 1px dropouts."""
    h, w = ridge_mask.shape
    seed_ys, seed_xs = np.where(ridge_mask & (strength >= t_high))
    if len(seed_ys) < 3:
        return []

    seed_vals = strength[seed_ys, seed_xs]
    order = np.argsort(-seed_vals)
    visited = np.zeros((h, w), dtype=bool)
    chains: list[tuple[np.ndarray, bool]] = []

    def _subpt(x: int, y: int) -> tuple[float, float]:
        return (x + 0.5 + float(px[y, x]), y + 0.5 + float(py[y, x]))

    def _suppress_parallel(cx: int, cy: int, bx: int, by: int, dx_dir: float, dy_dir: float) -> None:
        sbx, sby = _subpt(bx, by)
        for ox, oy in _NBR1:
            ax, ay = cx + ox, cy + oy
            if not (0 <= ax < w and 0 <= ay < h):
                continue
            if visited[ay, ax] or not ridge_mask[ay, ax] or (ax == bx and ay == by):
                continue
            # Check tangent alignment and proximity to chosen point
            tx_a, ty_a = -float(ny[ay, ax]), float(nx[ay, ax])
            if abs(tx_a * dx_dir + ty_a * dy_dir) < 0.80:
                continue
            sax, say = _subpt(ax, ay)
            vx, vy = sax - sbx, say - sby
            if vx * vx + vy * vy <= 2.6:
                visited[ay, ax] = True

    def _trace_dir(
        sx: int,
        sy: int,
        dir_x0: float,
        dir_y0: float,
        initial_recent: set[tuple[int, int]],
    ) -> tuple[list[tuple[float, float]], bool]:
        pts: list[tuple[float, float]] = []
        cx, cy = sx, sy
        dx_dir, dy_dir = dir_x0, dir_y0
        recent: list[tuple[int, int]] = [(sx, sy)]
        recent_set = set(initial_recent)
        recent_set.add((sx, sy))
        closed_hit = False

        for _step in range(2000):
            scx, scy = _subpt(cx, cy)
            best_score = 1e9
            best_cand: tuple[int, int, float, float] | None = None

            # Search 1-ring unvisited first, then aligned 2-ring dropout bridge
            for ring, min_align, pen in ((_NBR1, 0.58, 0.0), (_NBR2, 0.86, 0.45)):
                for ox, oy in ring:
                    qx, qy = cx + ox, cy + oy
                    if not (0 <= qx < w and 0 <= qy < h):
                        continue
                    if visited[qy, qx] or not ridge_mask[qy, qx]:
                        continue
                    sqx, sqy = _subpt(qx, qy)
                    vx, vy = sqx - scx, sqy - scy
                    dist = float(np.hypot(vx, vy))
                    if dist < 0.25:
                        continue
                    ux, uy = vx / dist, vy / dist
                    step_dot = ux * dx_dir + uy * dy_dir
                    if step_dot < min_align:
                        continue
                    tx_q, ty_q = -float(ny[qy, qx]), float(nx[qy, qx])
                    tan_dot = abs(tx_q * dx_dir + ty_q * dy_dir)
                    if tan_dot < 0.55:
                        continue
                    # Penalize deviation in step angle + tangent mismatch + distance
                    score = (1.0 - step_dot) + 0.75 * (1.0 - tan_dot) + 0.12 * dist + pen
                    if score < best_score:
                        best_score = score
                        best_cand = (qx, qy, ux, uy)
                if best_cand is not None:
                    break

            if best_cand is not None:
                qx, qy, ux, uy = best_cand
                _suppress_parallel(cx, cy, qx, qy, dx_dir, dy_dir)
                visited[qy, qx] = True
                pts.append(_subpt(qx, qy))
                recent.append((qx, qy))
                recent_set.add((qx, qy))
                if len(recent) > 6:
                    old = recent.pop(0)
                    recent_set.discard(old)
                # Smooth EMA direction update
                nx_d = 0.60 * dx_dir + 0.40 * ux
                ny_d = 0.60 * dy_dir + 0.40 * uy
                nd = float(np.hypot(nx_d, ny_d))
                if nd > 1e-6:
                    dx_dir, dy_dir = nx_d / nd, ny_d / nd
                cx, cy = qx, qy
                continue

            # No unvisited step: check if an already-visited ridge pixel sits ahead (T-junction or loop close)
            best_j_dot = 0.72
            best_j_pt: tuple[int, int] | None = None
            for ox, oy in _NBR1:
                qx, qy = cx + ox, cy + oy
                if not (0 <= qx < w and 0 <= qy < h):
                    continue
                if not visited[qy, qx] or not ridge_mask[qy, qx]:
                    continue
                if (qx, qy) in recent_set:
                    if qx == sx and qy == sy and len(pts) >= 7:
                        closed_hit = True
                    continue
                sqx, sqy = _subpt(qx, qy)
                vx, vy = sqx - scx, sqy - scy
                dist = float(np.hypot(vx, vy))
                if dist < 0.25:
                    continue
                step_dot = (vx * dx_dir + vy * dy_dir) / dist
                if step_dot > best_j_dot:
                    best_j_dot = step_dot
                    best_j_pt = (qx, qy)
            if best_j_pt is not None:
                pts.append(_subpt(*best_j_pt))
            break

        return pts, closed_hit

    for idx in order.tolist():
        sy = int(seed_ys[idx])
        sx = int(seed_xs[idx])
        if visited[sy, sx]:
            continue
        visited[sy, sx] = True
        p0 = _subpt(sx, sy)
        tx0 = -float(ny[sy, sx])
        ty0 = float(nx[sy, sx])
        _suppress_parallel(sx, sy, sx, sy, tx0, ty0)

        fwd_pts, closed_fwd = _trace_dir(sx, sy, tx0, ty0, {(sx, sy)})
        if closed_fwd and len(fwd_pts) >= 7:
            arr = np.asarray([p0] + fwd_pts + [p0], dtype=np.float64)
            chains.append((arr, True))
            continue

        bwd_pts, _ = _trace_dir(sx, sy, -tx0, -ty0, {(sx, sy)})
        full = bwd_pts[::-1] + [p0] + fwd_pts
        if len(full) >= 4:
            arr = np.asarray(full, dtype=np.float64)
            is_cl = float(np.linalg.norm(arr[0] - arr[-1])) <= 1.6 and len(arr) >= 8
            if is_cl:
                arr = np.vstack([arr, arr[0]])
            chains.append((arr, is_cl))

    return chains


def _bridge_collinear_chains(
    chains: list[tuple[np.ndarray, bool]],
    resid_signed: np.ndarray,
    max_gap: float = 6.5,
) -> list[tuple[np.ndarray, bool]]:
    """Merge open chain endpoints that face each other across a tiny faint gap in O(N log N)."""
    open_list = [pts for pts, cl in chains if not cl]
    closed_list = [(pts, cl) for pts, cl in chains if cl]
    n = len(open_list)
    if n < 2:
        return list(chains)

    def _end_tangent(pts: np.ndarray, at_start: bool) -> np.ndarray:
        k = min(len(pts) - 1, 4)
        if at_start:
            return _normalize(pts[0] - pts[k])
        return _normalize(pts[-1] - pts[-1 - k])

    h, w = resid_signed.shape
    end_pts = np.empty((2 * n, 2), dtype=np.float64)
    end_tans = np.empty((2 * n, 2), dtype=np.float64)
    for i, pts in enumerate(open_list):
        end_pts[2 * i] = pts[0]
        end_pts[2 * i + 1] = pts[-1]
        end_tans[2 * i] = _end_tangent(pts, True)
        end_tans[2 * i + 1] = _end_tangent(pts, False)

    tree = cKDTree(end_pts)
    pairs = tree.query_pairs(r=max_gap)
    cands: list[tuple[float, int, int]] = []
    for a, b in pairs:
        if (a >> 1) == (b >> 1):
            continue
        vec = end_pts[b] - end_pts[a]
        dist = float(np.linalg.norm(vec))
        if dist < 0.8:
            continue
        d_ab = vec / dist
        if float(np.dot(end_tans[a], d_ab)) < 0.78 or float(np.dot(end_tans[b], -d_ab)) < 0.78:
            continue
        mid = 0.5 * (end_pts[a] + end_pts[b])
        mx = int(np.clip(round(mid[0] - 0.5), 0, w - 1))
        my = int(np.clip(round(mid[1] - 0.5), 0, h - 1))
        if float(resid_signed[my, mx]) <= 0.0:
            continue
        cands.append((dist, a, b))

    cands.sort(key=lambda x: x[0])

    used_end = np.zeros(2 * n, dtype=bool)
    link: dict[int, int] = {}
    uf_parent = list(range(n))

    def _find(x: int) -> int:
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    for _dist, a, b in cands:
        if used_end[a] or used_end[b]:
            continue
        ca, cb = a >> 1, b >> 1
        ra, rb = _find(ca), _find(cb)
        if ra == rb:
            continue
        used_end[a] = True
        used_end[b] = True
        link[a] = b
        link[b] = a
        uf_parent[rb] = ra

    visited_chain = np.zeros(n, dtype=bool)
    merged_open: list[tuple[np.ndarray, bool]] = []
    for i in range(n):
        if visited_chain[i]:
            continue
        start_end = 2 * i
        if start_end in link and (2 * i + 1) not in link:
            start_end = 2 * i + 1
        elif start_end in link:
            cur = 2 * i
            while cur in link:
                nxt_other = link[cur] ^ 1
                if nxt_other in link:
                    cur = nxt_other
                else:
                    start_end = nxt_other
                    break

        parts: list[np.ndarray] = []
        cur_end = start_end
        while True:
            cid = cur_end >> 1
            visited_chain[cid] = True
            pts = open_list[cid]
            if (cur_end & 1) == 0:
                parts.append(pts)
                exit_end = 2 * cid + 1
            else:
                parts.append(pts[::-1])
                exit_end = 2 * cid
            if exit_end not in link:
                break
            cur_end = link[exit_end]
            if visited_chain[cur_end >> 1]:
                break

        merged_open.append((np.vstack(parts), False))

    return closed_list + merged_open


def _step_to_boundary(
    pt: np.ndarray,
    t_out: np.ndarray,
    mask_1x: np.ndarray,
    max_ext: float,
) -> np.ndarray:
    """Walk outward along t_out in 0.25px steps up to max_ext, stopping strictly inside mask_1x."""
    h, w = mask_1x.shape
    best = pt
    step = 0.25
    n_steps = int(max_ext / step)
    for k in range(1, n_steps + 1):
        cand = pt + t_out * (k * step)
        px = int(round(cand[0] - 0.5))
        py = int(round(cand[1] - 0.5))
        if px < 0 or px >= w or py < 0 or py >= h or not mask_1x[py, px]:
            break
        best = cand
    return best


def _extend_boundary_endpoints(
    chains: list[tuple[np.ndarray, bool]],
    mask_1x: np.ndarray,
    ext_len: float = 3.5,
) -> list[tuple[np.ndarray, bool]]:
    """Extend open stroke tips flush up to the region border without bleeding outside."""
    dist_outside = cv2.distanceTransform(mask_1x.astype(np.uint8), cv2.DIST_L2, 3)
    h, w = mask_1x.shape
    out: list[tuple[np.ndarray, bool]] = []

    for pts, is_closed in chains:
        if is_closed or len(pts) < 4:
            out.append((pts, is_closed))
            continue
        p = pts.copy()
        sx = int(np.clip(round(p[0, 0] - 0.5), 0, w - 1))
        sy = int(np.clip(round(p[0, 1] - 0.5), 0, h - 1))
        if dist_outside[sy, sx] <= 4.0:
            k = min(len(p) - 1, 4)
            t_out = _normalize(p[0] - p[k])
            p[0] = _step_to_boundary(p[0], t_out, mask_1x, ext_len)

        ex = int(np.clip(round(p[-1, 0] - 0.5), 0, w - 1))
        ey = int(np.clip(round(p[-1, 1] - 0.5), 0, h - 1))
        if dist_outside[ey, ex] <= 4.0:
            k = min(len(p) - 1, 4)
            t_out = _normalize(p[-1] - p[-1 - k])
            p[-1] = _step_to_boundary(p[-1], t_out, mask_1x, ext_len)

        out.append((p, is_closed))
    return out


def _taubin_fair_polyline(
    pts: np.ndarray,
    is_closed: bool,
    iters: int = 6,
    max_shift: float = 0.55,
) -> np.ndarray:
    """Apply displacement-clamped shrinkage-free Taubin smoothing to subpixel points."""
    if len(pts) < 5:
        return pts
    out = pts.copy()
    lam, mu = 0.50, -0.52
    if is_closed:
        ring = out[:-1].copy()
        orig = pts[:-1]
        for _ in range(iters):
            avg = 0.5 * (np.roll(ring, -1, axis=0) + np.roll(ring, 1, axis=0))
            ring = ring + lam * (avg - ring)
            avg = 0.5 * (np.roll(ring, -1, axis=0) + np.roll(ring, 1, axis=0))
            ring = ring + mu * (avg - ring)
            disp = ring - orig
            d_n = np.linalg.norm(disp, axis=1, keepdims=True)
            ring = orig + disp * np.minimum(1.0, max_shift / np.maximum(d_n, 1e-8))
        out[:-1] = ring
        out[-1] = ring[0]
        return out

    orig_mid = pts[1:-1]
    for _ in range(iters):
        avg = 0.5 * (out[:-2] + out[2:])
        out[1:-1] = out[1:-1] + lam * (avg - out[1:-1])
        avg = 0.5 * (out[:-2] + out[2:])
        out[1:-1] = out[1:-1] + mu * (avg - out[1:-1])
        disp = out[1:-1] - orig_mid
        d_n = np.linalg.norm(disp, axis=1, keepdims=True)
        out[1:-1] = orig_mid + disp * np.minimum(1.0, max_shift / np.maximum(d_n, 1e-8))
    return out


def _try_fit_circular_arc(pts: np.ndarray) -> list[Segment] | None:
    """Snap smooth curved open stroke to exact circular-arc cubic Bezier segment(s)."""
    if len(pts) < 5:
        return None

    mean = pts.mean(axis=0)
    uv = pts - mean[None, :]
    u = uv[:, 0]
    v = uv[:, 1]
    z = u * u + v * v
    a_mat = np.column_stack([u, v, np.ones_like(u)])
    try:
        sol, _, _, _ = np.linalg.lstsq(a_mat, z, rcond=None)
    except np.linalg.LinAlgError:
        return None

    cx_rel = 0.5 * float(sol[0])
    cy_rel = 0.5 * float(sol[1])
    r2 = cx_rel * cx_rel + cy_rel * cy_rel + float(sol[2])
    if r2 <= 16.0:
        return None
    r = float(np.sqrt(r2))
    if not (4.0 <= r <= 350.0):
        return None

    cx = float(mean[0]) + cx_rel
    cy = float(mean[1]) + cy_rel
    radial_err = np.abs(np.linalg.norm(pts - np.array([cx, cy])[None, :], axis=1) - r)
    if float(radial_err.max()) > 0.78 or float(radial_err.mean()) > 0.34:
        return None

    thetas = np.unwrap(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
    diffs = np.diff(thetas)
    sweep = float(thetas[-1] - thetas[0])
    if not (0.15 <= abs(sweep) <= 4.75):
        return None
    if sweep > 0 and np.any(diffs < -0.18):
        return None
    if sweep < 0 and np.any(diffs > 0.18):
        return None

    # Emit exact G1/G2 circular-arc cubic Beziers spanning at most 120 deg per segment
    n_pieces = max(1, int(np.ceil(abs(sweep) / (2.0 * np.pi / 3.0))))
    dt = sweep / n_pieces
    k = r * (4.0 / 3.0) * float(np.tan(abs(dt) / 4.0))
    sgn = 1.0 if dt >= 0 else -1.0

    segs: list[Segment] = []
    for i in range(n_pieces):
        a0 = float(thetas[0]) + i * dt
        a1 = a0 + dt
        p0 = np.array([cx + r * np.cos(a0), cy + r * np.sin(a0)], dtype=np.float64)
        p3 = np.array([cx + r * np.cos(a1), cy + r * np.sin(a1)], dtype=np.float64)
        t0 = np.array([-np.sin(a0), np.cos(a0)], dtype=np.float64) * sgn
        t1 = np.array([-np.sin(a1), np.cos(a1)], dtype=np.float64) * sgn
        p1 = p0 + t0 * k
        p2 = p3 - t1 * k
        segs.append(Segment("C", p0, p1, p2, p3, smooth_end=(i < n_pieces - 1)))
    return segs


def _fit_stroke_chain(pts: np.ndarray, is_closed: bool, config: VexelConfig) -> DetailStroke | None:
    """Fair subpixel chain and fit to straight lines, exact circular arcs, or smooth G1 Beziers."""
    total_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    if total_len < 6.0:
        return None

    faired = _taubin_fair_polyline(pts, is_closed, iters=6, max_shift=0.55)
    res = _resample_polyline(faired, step=0.95)
    if len(res) < 3:
        return None

    if not is_closed:
        if _line_max_error(res) <= 0.50:
            seg = Segment("L", res[0].copy(), res[0].copy(), res[-1].copy(), res[-1].copy(), smooth_end=False)
            return DetailStroke([seg], is_closed=False)
        arc_segs = _try_fit_circular_arc(res)
        if arc_segs is not None:
            return DetailStroke(arc_segs, is_closed=False)

    tol = 0.85
    if is_closed and len(res) >= 6:
        ring = res[:-1]
        m = len(ring)
        i_far = int(np.argmax(np.linalg.norm(ring - ring[0][None, :], axis=1)))
        if i_far <= 1 or i_far >= m - 1:
            i_far = m // 2
        t_a = _normalize(ring[1] - ring[-1])
        t_b = _normalize(ring[(i_far + 1) % m] - ring[i_far - 1])
        p1 = ring[: i_far + 1]
        p2 = np.vstack([ring[i_far:], ring[0]])
        s1 = _fit_open_span(p1, 0, len(p1) - 1, t_a, -t_b, tol, config.line_tol, True, True)
        s2 = _fit_open_span(p2, 0, len(p2) - 1, t_b, -t_a, tol, config.line_tol, True, True)
        return DetailStroke(s1 + s2, is_closed=True)

    t1 = _estimate_split_tangent(res, 0, span_px=2.5)
    t2 = -_estimate_split_tangent(res, len(res) - 1, span_px=2.5)
    segs = _fit_open_span(res, 0, len(res) - 1, t1, t2, tol, config.line_tol, False, False)
    return DetailStroke(segs, is_closed=False)


def extract_detail_layers(
    raw_rgb: np.ndarray,
    seg: MacroSegmentation,
    config: VexelConfig,
    shadow_layers: list[ShadowLayer] | None = None,
) -> list[DetailLayer]:
    """Extract low-contrast subtle line/pattern layers inside large macro regions."""
    if not config.enable_detail_layer:
        return []

    h, w = raw_rgb.shape[:2]
    ok_L = srgb_to_oklab(raw_rgb)[:, :, 0] * 100.0
    shadow_by_bg = {sl.bg_region_id: sl for sl in (shadow_layers or [])}
    layers: list[DetailLayer] = []
    s2 = seg.upscale * seg.upscale
    k5 = np.ones((5, 5), dtype=np.uint8)

    for r in range(len(seg.region_colors)):
        area_1x = float(seg.region_areas[r]) / s2
        if area_1x < config.detail_min_region_area:
            continue

        mask_macro = (seg.labels == r).astype(np.float32)
        mask_1x = cv2.resize(mask_macro, (w, h), interpolation=cv2.INTER_AREA) >= 0.70
        if int(mask_1x.sum()) < config.detail_min_region_area:
            continue

        core = cv2.erode(mask_1x.astype(np.uint8), k5) > 0
        if int(core.sum()) < 500:
            continue

        m_f = core.astype(np.float32)
        sl_info = shadow_by_bg.get(r)
        if sl_info is not None:
            alpha_smooth = cv2.GaussianBlur(sl_info.alpha_map_1x, (0, 0), 1.5)
            denom = np.maximum(1.0 - alpha_smooth, 0.40)
            rgb_unsh = np.clip(raw_rgb.astype(np.float32) / denom[:, :, None], 0.0, 255.0).astype(np.uint8)
            ok_L_region = srgb_to_oklab(rgb_unsh)[:, :, 0] * 100.0
        else:
            ok_L_region = ok_L

        sigma_bg = 9.0
        num = cv2.GaussianBlur(ok_L_region * m_f, (0, 0), sigma_bg, borderType=cv2.BORDER_REFLECT101)
        den = cv2.GaussianBlur(m_f, (0, 0), sigma_bg, borderType=cv2.BORDER_REFLECT101)
        bg = num / np.maximum(den, 1e-4)
        resid = (ok_L_region - bg) * m_f

        sb, vb, pxb, pyb, nxb, nyb, sigb = _steger_ridge_map(resid)
        sd, vd, pxd, pyd, nxd, nyd, sigd = _steger_ridge_map(-resid)
        sb *= m_f
        sd *= m_f

        p99_b = float(np.percentile(sb[core], 99))
        p50_b = float(np.percentile(sb[core], 50))
        p99_d = float(np.percentile(sd[core], 99))
        p50_d = float(np.percentile(sd[core], 50))
        res_p99_b = float(np.percentile(resid[core], 99))
        res_p99_d = float(np.percentile(-resid[core], 99))

        score_b = p99_b * (res_p99_b >= 0.80)
        score_d = p99_d * (res_p99_d >= 0.80)
        if max(score_b, score_d) < 0.45:
            continue

        is_bright = score_b >= 0.85 * score_d
        if is_bright:
            strength, valid_pk, px, py, nx, ny, sig_map = sb, vb, pxb, pyb, nxb, nyb, sigb
            p99, p50, res_p99 = p99_b, p50_b, res_p99_b
            resid_signed = resid
        else:
            strength, valid_pk, px, py, nx, ny, sig_map = sd, vd, pxd, pyd, nxd, nyd, sigd
            p99, p50, res_p99 = p99_d, p50_d, res_p99_d
            resid_signed = -resid

        if res_p99 < 0.80 or p99 / max(p50, 1e-4) < 4.0:
            continue

        pos = strength[core & valid_pk & (strength >= 0.20)]
        if len(pos) < 12:
            continue

        t_high = max(0.52, float(np.percentile(pos, 45)))
        t_low = max(0.24, 0.45 * t_high)

        # Hysteresis ridge mask strictly on valid Steger peak pixels
        cand = valid_pk & (strength >= t_low) & core
        cc_lbl, cc_n = ndimage.label(cand, structure=np.ones((3, 3), dtype=np.int32))
        if cc_n == 0:
            continue
        strong_ids = np.unique(cc_lbl[cand & (strength >= t_high)])
        strong_ids = strong_ids[strong_ids > 0]
        if len(strong_ids) == 0:
            continue
        keep_cc = np.zeros(cc_n + 1, dtype=bool)
        keep_cc[strong_ids] = True
        cc_sizes = np.bincount(cc_lbl.ravel(), minlength=cc_n + 1)
        keep_cc &= cc_sizes >= 6
        ridge_mask = keep_cc[cc_lbl]
        if not np.any(ridge_mask):
            continue

        chains = _link_steger_ridges(ridge_mask, strength, px, py, nx, ny, t_high)
        chains = _bridge_collinear_chains(chains, resid_signed, max_gap=6.5)
        chains = _extend_boundary_endpoints(chains, mask_1x, ext_len=3.5)

        strokes: list[DetailStroke] = []
        for pts, is_closed in chains:
            st = _fit_stroke_chain(pts, is_closed, config)
            if st is not None:
                strokes.append(st)

        if not strokes:
            continue

        spine_sample = ridge_mask & (strength >= t_high) & core
        if sl_info is not None:
            unsh_spine = spine_sample & (sl_info.alpha_map_1x < 0.02)
            if int(unsh_spine.sum()) >= 10:
                spine_sample = unsh_spine
        if int(spine_sample.sum()) < 10:
            spine_sample = ridge_mask & core
        sample_rgb = raw_rgb[spine_sample]
        q_pct = 75 if is_bright else 25
        stroke_color = np.clip(np.rint(np.percentile(sample_rgb, q_pct, axis=0)), 0, 255).astype(np.uint8)

        med_sigma = float(np.median(sig_map[spine_sample]))
        stroke_width = float(np.clip(1.30 * med_sigma, 1.35, 2.0))

        layers.append(
            DetailLayer(
                region_id=r,
                color=stroke_color,
                stroke_width=stroke_width,
                opacity=0.96,
                strokes=strokes,
            )
        )

    return layers
