"""Perceptual corner detection, primitive snapping, and minimal-anchor G1 Bezier fitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from vexel.config import VexelConfig
from vexel.planar import EdgeChain, PlanarGraph, RegionRings


@dataclass(slots=True)
class Segment:
    """Line or cubic Bezier curve segment in 1x image coordinates."""

    kind: Literal["L", "C"]
    p0: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    p3: np.ndarray
    smooth_end: bool = False

    def reversed(self) -> "Segment":
        """Return geometrically identical segment traversed from p3 to p0."""
        return Segment(
            kind=self.kind,
            p0=self.p3.copy(),
            p1=self.p2.copy(),
            p2=self.p1.copy(),
            p3=self.p0.copy(),
            smooth_end=self.smooth_end,
        )


@dataclass(slots=True)
class PrimitiveCircle:
    """Exact SVG <circle> primitive."""

    cx: float
    cy: float
    r: float


@dataclass(slots=True)
class PrimitiveEllipse:
    """Exact SVG <ellipse> primitive."""

    cx: float
    cy: float
    rx: float
    ry: float
    angle_deg: float


@dataclass(slots=True)
class FittedChain:
    """Fitted geometric representation of one shared EdgeChain."""

    chain_id: int
    segments: list[Segment]
    primitive: PrimitiveCircle | PrimitiveEllipse | None
    is_closed: bool
    is_canvas_border: bool
    left_region: int = -1
    right_region: int = -1


@dataclass(slots=True)
class VectorGraph:
    """Complete fitted planar vector graph."""

    width: int
    height: int
    fitted_chains: list[FittedChain]
    regions: list[RegionRings]
    draw_order: list[int]


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.array([1.0, 0.0], dtype=np.float64)
    return v / n


def _rdp_simplify(pts: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification preserving endpoints."""
    if len(pts) <= 2:
        return pts.copy()
    start = pts[0]
    end = pts[-1]
    vec = end - start
    v_len = float(np.linalg.norm(vec))
    if v_len < 1e-9:
        dists = np.linalg.norm(pts[1:-1] - start[None, :], axis=1)
    else:
        u = vec / v_len
        rel = pts[1:-1] - start[None, :]
        proj = np.clip(np.dot(rel, u), 0.0, v_len)[:, None] * u[None, :]
        dists = np.linalg.norm(rel - proj, axis=1)
    idx = int(np.argmax(dists)) + 1
    dmax = float(dists[idx - 1])
    if dmax > eps:
        left = _rdp_simplify(pts[: idx + 1], eps)
        right = _rdp_simplify(pts[idx:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([start, end])


def _resample_polyline(pts: np.ndarray, step: float) -> np.ndarray:
    """Resample polyline to approximately uniform arc-length spacing while preserving endpoints."""
    if len(pts) <= 3:
        return pts.copy()
    diffs = np.diff(pts, axis=0)
    lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = float(cum[-1])
    if total < step * 1.5:
        return pts.copy()
    n_samples = max(3, int(round(total / step)) + 1)
    target_s = np.linspace(0.0, total, n_samples)
    xs = np.interp(target_s, cum, pts[:, 0])
    ys = np.interp(target_s, cum, pts[:, 1])
    out = np.stack([xs, ys], axis=1)
    out[0] = pts[0]
    out[-1] = pts[-1]
    return out


def _circle_bezier_segments(cx: float, cy: float, rx: float, ry: float, angle_deg: float = 0.0) -> list[Segment]:
    """Build 4 exact kappa=0.55228475 cubic Bezier segments approximating an ellipse/circle."""
    k = 0.5522847498
    rad = np.deg2rad(angle_deg)
    ca, sa = float(np.cos(rad)), float(np.sin(rad))
    rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
    center = np.array([cx, cy], dtype=np.float64)

    # Local unit-circle-scaled anchor & handle coords (CW in screen space)
    ctrl_local = [
        ((rx, 0.0), (rx, k * ry), (k * rx, ry), (0.0, ry)),
        ((0.0, ry), (-k * rx, ry), (-rx, k * ry), (-rx, 0.0)),
        ((-rx, 0.0), (-rx, -k * ry), (-k * rx, -ry), (0.0, -ry)),
        ((0.0, -ry), (k * rx, -ry), (rx, -k * ry), (rx, 0.0)),
    ]
    segs: list[Segment] = []
    for p0, p1, p2, p3 in ctrl_local:
        pts = np.asarray([p0, p1, p2, p3], dtype=np.float64) @ rot.T + center[None, :]
        segs.append(Segment("C", pts[0], pts[1], pts[2], pts[3], smooth_end=True))
    return segs


def _ring_polygon_area(ring_pts: np.ndarray) -> float:
    """Absolute polygon area enclosed by closed ring vertices (no duplicate endpoint)."""
    if len(ring_pts) < 3:
        return 0.0
    x = ring_pts[:, 0]
    y = ring_pts[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _try_fit_primitive(
    ring_pts: np.ndarray,
    config: VexelConfig,
) -> tuple[PrimitiveCircle | PrimitiveEllipse, list[Segment]] | None:
    """Attempt Pratt circle fit or ellipse fit on a closed junction-free loop."""
    if len(ring_pts) < 6:
        return None
    perim = float(np.sum(np.linalg.norm(np.diff(np.vstack([ring_pts, ring_pts[0]]), axis=0), axis=1)))
    if perim > 260.0 or perim < 4.0:
        return None
    poly_area = _ring_polygon_area(ring_pts)
    if poly_area < 2.0:
        return None
    min_bins = 8 if len(ring_pts) >= 16 else 4

    # 1. Centered Pratt/Kasa circle fit
    mean = ring_pts.mean(axis=0)
    uv = ring_pts - mean[None, :]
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
    if r2 > 1.0:
        r = float(np.sqrt(r2))
        cx = float(mean[0]) + cx_rel
        cy = float(mean[1]) + cy_rel
        radial_err = np.abs(np.linalg.norm(ring_pts - np.array([cx, cy])[None, :], axis=1) - r)
        tol_c = min(config.circle_tol, 0.12 * r)
        circ_area = np.pi * r * r
        circ_perim = 2.0 * np.pi * r
        area_ok = 0.80 <= (poly_area / max(circ_area, 1e-6)) <= 1.20
        perim_ok = 0.82 <= (perim / max(circ_perim, 1e-6)) <= 1.18
        if area_ok and perim_ok and float(radial_err.max()) <= tol_c and float(radial_err.mean()) <= 0.5 * tol_c:
            # Verify full angular coverage (prevents curved arc fragments from snapping into solid discs)
            ang = np.arctan2(ring_pts[:, 1] - cy, ring_pts[:, 0] - cx)
            bins = np.floor((ang + np.pi) / (2.0 * np.pi / min_bins)).astype(np.int32)
            if len(np.unique(bins % min_bins)) >= min_bins:
                return PrimitiveCircle(cx, cy, r), _circle_bezier_segments(cx, cy, r, r, 0.0)

    # 2. Rotated ellipse fit for buds/petals with aspect ratio 1.15..3.5
    if len(ring_pts) >= 8:
        try:
            (ecx, ecy), (w_e, h_e), angle_deg = cv2.fitEllipse(ring_pts.astype(np.float32))
        except cv2.error:
            return None
        rx = 0.5 * float(w_e)
        ry = 0.5 * float(h_e)
        if min(rx, ry) >= 1.2 and max(rx, ry) / min(rx, ry) <= 3.5:
            ell_area = np.pi * rx * ry
            ell_perim = np.pi * (3.0 * (rx + ry) - np.sqrt(max((3.0 * rx + ry) * (rx + 3.0 * ry), 1e-6)))
            area_ok = 0.80 <= (poly_area / max(ell_area, 1e-6)) <= 1.20
            perim_ok = 0.82 <= (perim / max(ell_perim, 1e-6)) <= 1.18
            if not (area_ok and perim_ok):
                return None

            rad = np.deg2rad(angle_deg)
            ca, sa = float(np.cos(rad)), float(np.sin(rad))
            rel = ring_pts - np.array([ecx, ecy])[None, :]
            xr = rel[:, 0] * ca + rel[:, 1] * sa
            yr = -rel[:, 0] * sa + rel[:, 1] * ca
            ang_e = np.arctan2(yr / ry, xr / rx)
            bins_e = np.floor((ang_e + np.pi) / (2.0 * np.pi / min_bins)).astype(np.int32)
            if len(np.unique(bins_e % min_bins)) < min_bins:
                return None

            d_norm = np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2)
            # First-order normal distance approximation
            grad_norm = np.sqrt((xr / (rx * rx)) ** 2 + (yr / (ry * ry)) ** 2)
            geom_err = np.abs(0.5 * (d_norm * d_norm - 1.0)) / np.maximum(grad_norm, 1e-6)
            tol_e = min(config.circle_tol, 0.10 * min(rx, ry))
            if float(geom_err.max()) <= tol_e and float(geom_err.mean()) <= 0.5 * tol_e:
                return (
                    PrimitiveEllipse(float(ecx), float(ecy), rx, ry, float(angle_deg)),
                    _circle_bezier_segments(float(ecx), float(ecy), rx, ry, float(angle_deg)),
                )

    return None


def _detect_corners(
    pts: np.ndarray,
    is_closed: bool,
    config: VexelConfig,
) -> list[int]:
    """Detect perceptual C0 corner indices on resampled polyline pts."""
    n = len(pts)
    if n < 5:
        return [] if is_closed else [0, n - 1]

    work = pts[:-1] if is_closed else pts
    m = len(work)
    if m < 4:
        return [] if is_closed else [0, n - 1]

    if is_closed:
        diffs = np.linalg.norm(np.roll(work, -1, axis=0) - work, axis=1)
        total_len = float(np.sum(diffs))
        cum = np.concatenate([[0.0], np.cumsum(diffs[:-1])])
    else:
        diffs = np.linalg.norm(np.diff(work, axis=0), axis=1)
        total_len = float(np.sum(diffs))
        cum = np.concatenate([[0.0], np.cumsum(diffs)])

    if total_len < 4.0:
        return [] if is_closed else [0, n - 1]

    arm = float(np.clip(0.12 * total_len, 2.2, 6.5))
    if total_len < 20.0:
        arm = max(1.6, 0.18 * total_len)

    # Approximate step spacing to map arc-length arm to index offset
    mean_ds = max(total_len / max(m - (0 if is_closed else 1), 1), 1e-4)
    k_arm = max(2, int(round(arm / mean_ds)))
    if not is_closed and 2 * k_arm >= m:
        k_arm = max(1, (m - 1) // 3)

    angles = np.zeros(m, dtype=np.float64)
    for i in range(m):
        if is_closed:
            ip = (i - k_arm) % m
            inext = (i + k_arm) % m
        else:
            if cum[i] < 1.2 or (total_len - cum[i]) < 1.2:
                continue
            ip = max(0, i - k_arm)
            inext = min(m - 1, i + k_arm)
            if ip == i or inext == i:
                continue
        v1 = _normalize(work[i] - work[ip])
        v2 = _normalize(work[inext] - work[i])
        dot = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
        angles[i] = float(np.rad2deg(np.arccos(dot)))

    thresh = float(config.corner_angle_deg)
    win = max(2, k_arm)
    candidates: list[tuple[float, int]] = []
    for i in range(m):
        ang = angles[i]
        if ang < thresh:
            continue
        if is_closed:
            nbr_idx = [(i + d) % m for d in range(-win, win + 1) if d != 0]
            wide_idx = [(i + d) % m for d in range(-2 * win, 2 * win + 1)]
        else:
            if i == 0 or i == m - 1:
                continue
            nbr_idx = [j for j in range(max(0, i - win), min(m, i + win + 1)) if j != i]
            wide_idx = list(range(max(0, i - 2 * win), min(m, i + 2 * win + 1)))
        if not nbr_idx:
            continue
        if ang >= float(np.max(angles[nbr_idx])):
            # Prominence check prevents circular arcs from generating false corners
            base = float(np.median(angles[wide_idx]))
            if (ang - base) >= 16.0 or ang >= max(thresh + 24.0, 68.0):
                candidates.append((ang, i))

    # Non-maximum suppression enforcing >= 2.5 px arc spacing
    candidates.sort(key=lambda x: -x[0])
    chosen: list[int] = []
    min_sep = 2.5
    for _ang, idx in candidates:
        ok = True
        for c in chosen:
            if is_closed:
                d = abs(cum[idx] - cum[c])
                d = min(d, total_len - d)
            else:
                d = abs(cum[idx] - cum[c])
            if d < min_sep:
                ok = False
                break
        if ok:
            chosen.append(idx)

    chosen.sort()
    if is_closed:
        return chosen
    res = [0] + [c for c in chosen if 0 < c < m - 1] + [m - 1]
    return res


def _eval_cubic(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, u: np.ndarray) -> np.ndarray:
    u1 = 1.0 - u
    b0 = (u1 * u1 * u1)[:, None]
    b1 = (3.0 * u * u1 * u1)[:, None]
    b2 = (3.0 * u * u * u1)[:, None]
    b3 = (u * u * u)[:, None]
    return b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3


def _eval_cubic_derivs(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    u1 = 1.0 - u
    d1 = (
        3.0 * (u1 * u1)[:, None] * (p1 - p0)
        + 6.0 * (u1 * u)[:, None] * (p2 - p1)
        + 3.0 * (u * u)[:, None] * (p3 - p2)
    )
    d2 = 6.0 * u1[:, None] * (p2 - 2.0 * p1 + p0) + 6.0 * u[:, None] * (p3 - 2.0 * p2 + p1)
    return d1, d2


def _chord_params(pts: np.ndarray) -> np.ndarray:
    if len(pts) <= 2:
        return np.array([0.0, 1.0], dtype=np.float64)
    lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    tot = float(cum[-1])
    if tot < 1e-12:
        return np.linspace(0.0, 1.0, len(pts))
    u = cum / tot
    u[-1] = 1.0
    return u


def _schneider_fit_cubic(
    pts: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cubic handles (p1, p2) given endpoints and inward unit tangents t1, t2."""
    p0 = pts[0]
    p3 = pts[-1]
    chord = float(np.linalg.norm(p3 - p0))
    poly_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    if len(pts) <= 2 or poly_len < 1e-9:
        d = max(chord / 3.0, 1e-4)
        return p0 + t1 * d, p3 + t2 * d

    u1 = 1.0 - u
    b0 = u1 * u1 * u1
    b1 = 3.0 * u * u1 * u1
    b2 = 3.0 * u * u * u1
    b3 = u * u * u

    a1 = b1[:, None] * t1[None, :]
    a2 = b2[:, None] * t2[None, :]

    c00 = float(np.sum(a1 * a1))
    c01 = float(np.sum(a1 * a2))
    c11 = float(np.sum(a2 * a2))

    base = (b0 + b1)[:, None] * p0[None, :] + (b2 + b3)[:, None] * p3[None, :]
    x = pts - base
    x0 = float(np.sum(x * a1))
    x1 = float(np.sum(x * a2))

    det = c00 * c11 - c01 * c01
    if abs(det) > 1e-9:
        alpha1 = (c11 * x0 - c01 * x1) / det
        alpha2 = (c00 * x1 - c01 * x0) / det
    else:
        alpha1 = alpha2 = -1.0

    # Guard against wild overshoot or collapsed/negative handles
    seg_ref = max(chord, 0.25 * poly_len, 1e-4)
    max_alpha = max(1.15 * poly_len, 1.5 * chord, 1.0)
    min_alpha = 1e-3 * seg_ref
    if (
        alpha1 < min_alpha
        or alpha2 < min_alpha
        or alpha1 > max_alpha
        or alpha2 > max_alpha
    ):
        d = max(chord / 3.0, poly_len / 3.0 * 0.85, 1e-4)
        alpha1 = min(d, max_alpha)
        alpha2 = min(d, max_alpha)

    return p0 + t1 * alpha1, p3 + t2 * alpha2


def _max_curve_error(
    pts: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    u: np.ndarray,
) -> tuple[float, int]:
    q = _eval_cubic(p0, p1, p2, p3, u)
    dists = np.linalg.norm(pts - q, axis=1)
    idx = int(np.argmax(dists))
    return float(dists[idx]), idx


def _fit_single_cubic(
    pts: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    max_iters: int = 4,
) -> tuple[Segment, float, int]:
    """Fit one cubic Bezier with Newton-Raphson parameter refinement."""
    p0, p3 = pts[0], pts[-1]
    u = _chord_params(pts)
    p1, p2 = _schneider_fit_cubic(pts, t1, t2, u)
    best_err, best_idx = _max_curve_error(pts, p0, p1, p2, p3, u)
    best_p1, best_p2 = p1, p2

    if len(pts) > 3 and best_err > 1e-4:
        for _ in range(max_iters):
            q = _eval_cubic(p0, best_p1, best_p2, p3, u)
            d1, d2 = _eval_cubic_derivs(p0, best_p1, best_p2, p3, u)
            diff = q - pts
            num = np.sum(diff * d1, axis=1)
            den = np.sum(d1 * d1, axis=1) + np.sum(diff * d2, axis=1)
            step = np.where(np.abs(den) > 1e-12, num / den, 0.0)
            u_new = np.clip(u - step, 0.0, 1.0)
            u_new[0] = 0.0
            u_new[-1] = 1.0
            # Keep strictly monotonic parameters
            if not np.all(np.diff(u_new) >= -1e-6):
                break
            u = np.maximum.accumulate(u_new)
            p1_new, p2_new = _schneider_fit_cubic(pts, t1, t2, u)
            err_new, idx_new = _max_curve_error(pts, p0, p1_new, p2_new, p3, u)
            if err_new < best_err:
                best_err = err_new
                best_idx = idx_new
                best_p1, best_p2 = p1_new, p2_new
            else:
                break

    return Segment("C", p0.copy(), best_p1.copy(), best_p2.copy(), p3.copy()), best_err, best_idx


def _line_max_error(pts: np.ndarray) -> float:
    """Maximum distance from polyline points to segment pts[0] -> pts[-1]."""
    if len(pts) <= 2:
        return 0.0
    p0, p3 = pts[0], pts[-1]
    vec = p3 - p0
    v_len = float(np.linalg.norm(vec))
    if v_len < 1e-9:
        return float(np.max(np.linalg.norm(pts[1:-1] - p0[None, :], axis=1)))
    u = vec / v_len
    rel = pts[1:-1] - p0[None, :]
    proj = np.clip(np.dot(rel, u), 0.0, v_len)[:, None] * u[None, :]
    return float(np.max(np.linalg.norm(rel - proj, axis=1)))


def _estimate_split_tangent(pts: np.ndarray, idx: int, span_px: float = 3.0) -> np.ndarray:
    """Estimate smooth unit tangent vector at pts[idx] in the forward direction."""
    n = len(pts)
    lo = idx
    acc = 0.0
    while lo > 0 and acc < span_px:
        acc += float(np.linalg.norm(pts[lo] - pts[lo - 1]))
        lo -= 1
    hi = idx
    acc = 0.0
    while hi < n - 1 and acc < span_px:
        acc += float(np.linalg.norm(pts[hi + 1] - pts[hi]))
        hi += 1
    return _normalize(pts[hi] - pts[lo])


def _fit_span(
    pts: np.ndarray,
    start_idx: int,
    end_idx: int,
    t1: np.ndarray,
    t2: np.ndarray,
    tol: float,
    line_tol: float,
    smooth_start: bool,
    smooth_end: bool,
    depth: int = 0,
) -> list[tuple[int, int, Segment]]:
    """Recursively fit span pts[start_idx..end_idx] with G1 cubic Beziers or straight lines."""
    sub = pts[start_idx : end_idx + 1]
    if len(sub) <= 2 or _line_max_error(sub) <= line_tol:
        # Only emit a straight line if endpoints aren't tangent-locked, or tangents align with chord
        chord_vec = sub[-1] - sub[0]
        c_len = float(np.linalg.norm(chord_vec))
        if c_len > 1e-8:
            c_dir = chord_vec / c_len
            ok_start = (not smooth_start) or (float(np.dot(t1, c_dir)) >= 0.996)
            ok_end = (not smooth_end) or (float(np.dot(-t2, c_dir)) >= 0.996)
        else:
            ok_start = not smooth_start
            ok_end = not smooth_end
        if (not smooth_start and not smooth_end) or (ok_start and ok_end):
            seg = Segment(
                "L",
                sub[0].copy(),
                sub[0].copy(),
                sub[-1].copy(),
                sub[-1].copy(),
                smooth_end=smooth_end and ok_end,
            )
            return [(start_idx, end_idx, seg)]

    seg, err, local_split = _fit_single_cubic(sub, t1, t2)
    seg.smooth_end = smooth_end
    if err <= tol or len(sub) <= 3 or depth >= 10:
        return [(start_idx, end_idx, seg)]

    split = start_idx + int(np.clip(local_split, 1, len(sub) - 2))
    t_mid = _estimate_split_tangent(pts, split, span_px=3.0)
    left = _fit_span(
        pts, start_idx, split, t1, -t_mid, tol, line_tol, smooth_start=smooth_start, smooth_end=True, depth=depth + 1
    )
    right = _fit_span(
        pts, split, end_idx, t_mid, t2, tol, line_tol, smooth_start=True, smooth_end=smooth_end, depth=depth + 1
    )
    return left + right


def _mdl_merge_span(
    pts: np.ndarray,
    pieces: list[tuple[int, int, Segment]],
    t_start: np.ndarray,
    t_end: np.ndarray,
    tol: float,
    line_tol: float,
    smooth_start: bool,
) -> list[tuple[int, int, Segment]]:
    """Greedily merge adjacent G1 pieces when a single Bezier fits within tol * 1.05."""
    if len(pieces) <= 1:
        return pieces

    merged = list(pieces)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        nxt: list[tuple[int, int, Segment]] = []
        i = 0
        while i < len(merged):
            if i + 1 < len(merged) and merged[i][2].smooth_end:
                i0, _, s1 = merged[i]
                _, i1, s2 = merged[i + 1]
                sub = pts[i0 : i1 + 1]
                t_in = _normalize(s1.p1 - s1.p0) if s1.kind == "C" else _normalize(s1.p3 - s1.p0)
                t_out = _normalize(s2.p2 - s2.p3) if s2.kind == "C" else _normalize(s2.p0 - s2.p3)
                is_first_locked = smooth_start if i == 0 else (nxt[-1][2].smooth_end if nxt else False)
                if _line_max_error(sub) <= line_tol:
                    c_vec = sub[-1] - sub[0]
                    c_len = float(np.linalg.norm(c_vec))
                    c_dir = c_vec / max(c_len, 1e-8)
                    ok_s = (not is_first_locked) or (float(np.dot(t_in, c_dir)) >= 0.996)
                    ok_e = (not s2.smooth_end) or (float(np.dot(-t_out, c_dir)) >= 0.996)
                    if ok_s and ok_e:
                        cand = Segment("L", sub[0].copy(), sub[0].copy(), sub[-1].copy(), sub[-1].copy(), smooth_end=s2.smooth_end)
                        nxt.append((i0, i1, cand))
                        i += 2
                        changed = True
                        continue
                cand, err, _ = _fit_single_cubic(sub, t_in, t_out)
                if err <= tol * 1.05:
                    cand.smooth_end = s2.smooth_end
                    nxt.append((i0, i1, cand))
                    i += 2
                    changed = True
                    continue
            nxt.append(merged[i])
            i += 1
        merged = nxt
    return merged


def _fit_open_span(
    pts: np.ndarray,
    i0: int,
    i1: int,
    t1: np.ndarray,
    t2: np.ndarray,
    tol: float,
    line_tol: float,
    smooth_start: bool,
    smooth_end: bool,
) -> list[Segment]:
    pieces = _fit_span(
        pts, i0, i1, t1, t2, tol, line_tol, smooth_start=smooth_start, smooth_end=smooth_end
    )
    pieces = _mdl_merge_span(pts, pieces, t1, t2, tol, line_tol, smooth_start=smooth_start)
    return [seg for _, _, seg in pieces]


def _fit_chain(chain: EdgeChain, config: VexelConfig) -> FittedChain:
    """Fit one planar EdgeChain into lines, primitive circle/ellipse, or minimal-anchor G1 Beziers."""
    pts = chain.points
    lr, rr = chain.left_region, chain.right_region
    if chain.is_canvas_border:
        simp = _rdp_simplify(pts, eps=0.05)
        segs = [
            Segment("L", simp[k].copy(), simp[k].copy(), simp[k + 1].copy(), simp[k + 1].copy(), smooth_end=False)
            for k in range(len(simp) - 1)
        ]
        return FittedChain(chain.id, segs, None, chain.is_closed, True, lr, rr)

    if len(pts) <= 2:
        seg = Segment("L", pts[0].copy(), pts[0].copy(), pts[-1].copy(), pts[-1].copy(), smooth_end=False)
        return FittedChain(chain.id, [seg], None, chain.is_closed, False, lr, rr)

    # Check geometric circle/ellipse primitives on junction-free closed loops
    if chain.is_closed:
        ring = pts[:-1]
        prim = _try_fit_primitive(ring, config)
        if prim is not None:
            p_obj, p_segs = prim
            return FittedChain(chain.id, p_segs, p_obj, True, False, lr, rr)

    total_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    if total_len < 80.0:
        tol = float(config.small_curve_tol)
    elif total_len > 240.0:
        tol = float(config.curve_tol)
    else:
        alpha = (total_len - 80.0) / 160.0
        tol = (1.0 - alpha) * float(config.small_curve_tol) + alpha * float(config.curve_tol)

    ds = 0.55 if total_len < 60.0 else 0.90
    if chain.is_closed:
        ring_res = _resample_polyline(pts[:-1], step=ds)
        # Ensure ring_res closes properly for corner detection
        work_pts = np.vstack([ring_res, ring_res[0]])
    else:
        work_pts = _resample_polyline(pts, step=ds)

    corners = _detect_corners(work_pts, chain.is_closed, config)

    if chain.is_closed:
        m = len(work_pts) - 1
        if m < 3:
            seg = Segment("L", work_pts[0].copy(), work_pts[0].copy(), work_pts[-1].copy(), work_pts[-1].copy())
            return FittedChain(chain.id, [seg], None, True, False, lr, rr)
        if not corners:
            # 0-corner smooth loop: split across max-diameter pair with G1 tangents
            p_ref = work_pts[0]
            i_far = int(np.argmax(np.linalg.norm(work_pts[:m] - p_ref[None, :], axis=1)))
            if i_far == 0:
                i_far = m // 2
            a, b = (0, i_far) if i_far > 0 else (0, m // 2)
            # Reorder closed array starting at a
            ring = np.roll(work_pts[:m], -a, axis=0)
            b_shift = (b - a) % m
            if b_shift <= 1 or b_shift >= m - 1:
                b_shift = m // 2
            t_a = _normalize(ring[1] - ring[-1])
            t_b = _normalize(ring[b_shift + 1] - ring[b_shift - 1])

            pts_1 = np.vstack([ring[: b_shift + 1]])
            pts_2 = np.vstack([ring[b_shift:], ring[0]])
            segs_1 = _fit_open_span(
                pts_1, 0, len(pts_1) - 1, t_a, -t_b, tol, config.line_tol, smooth_start=True, smooth_end=True
            )
            segs_2 = _fit_open_span(
                pts_2, 0, len(pts_2) - 1, t_b, -t_a, tol, config.line_tol, smooth_start=True, smooth_end=True
            )
            all_segs = segs_1 + segs_2
            return FittedChain(chain.id, all_segs, None, True, False, lr, rr)

        # Closed loop with >= 1 corner: rotate ring to start at corners[0]
        c0 = corners[0]
        ring = np.roll(work_pts[:m], -c0, axis=0)
        rel_corners = [((c - c0) % m) for c in corners] + [m]
        ring_closed = np.vstack([ring, ring[0]])
        all_segs: list[Segment] = []
        for k in range(len(rel_corners) - 1):
            i0, i1 = rel_corners[k], rel_corners[k + 1]
            span = ring_closed[i0 : i1 + 1]
            t1 = _estimate_split_tangent(span, 0, span_px=2.5)
            t2 = -_estimate_split_tangent(span, len(span) - 1, span_px=2.5)
            all_segs.extend(
                _fit_open_span(
                    span, 0, len(span) - 1, t1, t2, tol, config.line_tol, smooth_start=False, smooth_end=False
                )
            )
        return FittedChain(chain.id, all_segs, None, True, False, lr, rr)

    # Open chain between junction vertices
    all_segs = []
    for k in range(len(corners) - 1):
        i0, i1 = corners[k], corners[k + 1]
        span = work_pts[i0 : i1 + 1]
        t1 = _estimate_split_tangent(span, 0, span_px=2.5)
        t2 = -_estimate_split_tangent(span, len(span) - 1, span_px=2.5)
        all_segs.extend(
            _fit_open_span(
                span, 0, len(span) - 1, t1, t2, tol, config.line_tol, smooth_start=False, smooth_end=False
            )
        )
    return FittedChain(chain.id, all_segs, None, False, False, lr, rr)


def fit_planar_curves(graph: PlanarGraph, config: VexelConfig) -> VectorGraph:
    """Fit all shared EdgeChains in a PlanarGraph to minimal-anchor curves and primitives."""
    fitted = [_fit_chain(ch, config) for ch in graph.chains]
    return VectorGraph(
        width=graph.width,
        height=graph.height,
        fitted_chains=fitted,
        regions=graph.regions,
        draw_order=graph.draw_order,
    )
