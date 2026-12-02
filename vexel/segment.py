"""Anti-aliasing-free macro segmentation in perceptual OKLab space."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from vexel.color import rgb_to_hex, srgb_to_oklab
from vexel.config import VexelConfig


@dataclass(slots=True)
class MacroSegmentation:
    """Segmented connected-component map at macro resolution."""

    labels: np.ndarray            # Hs x Ws int32, contiguous 0..R-1
    region_colors: np.ndarray     # R x 3 uint8
    region_areas: np.ndarray      # R int64 (in macro pixels)
    palette_rgb: np.ndarray       # K x 3 uint8
    region_palette_idx: np.ndarray  # R int32
    upscale: float


def _quantize_candidates(
    rgb_samples: np.ndarray,
    ok_samples: np.ndarray,
    weights: np.ndarray | None = None,
    step: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bucket pixels in quantized RGB bins and return weighted mean OKLab, mean RGB, counts."""
    if len(rgb_samples) == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float64),
        )
    q = (rgb_samples.astype(np.uint32) // step)
    keys = (q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]
    uniq, inv = np.unique(keys, return_inverse=True)
    w = np.ones(len(rgb_samples), dtype=np.float64) if weights is None else weights.astype(np.float64)

    n = len(uniq)
    sum_w = np.bincount(inv, weights=w, minlength=n).astype(np.float64)
    ok_mean = np.zeros((n, 3), dtype=np.float32)
    rgb_mean = np.zeros((n, 3), dtype=np.float32)
    for c in range(3):
        ok_mean[:, c] = np.bincount(inv, weights=ok_samples[:, c] * w, minlength=n) / np.maximum(sum_w, 1e-8)
        rgb_mean[:, c] = np.bincount(inv, weights=rgb_samples[:, c] * w, minlength=n) / np.maximum(sum_w, 1e-8)
    return ok_mean, rgb_mean, sum_w


def _discover_palette(
    macro_rgb: np.ndarray,
    ok_img: np.ndarray,
    grad: np.ndarray,
    upscale: float,
    config: VexelConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Discover clean OKLab/RGB palette centers from global + tile-salient interior pixels."""
    hs, ws = macro_rgb.shape[:2]
    p_thresh = float(np.percentile(grad, config.grad_interior_percentile))
    flat_thresh = max(0.015, p_thresh)
    flat_raw = grad <= flat_thresh
    k3 = np.ones((3, 3), dtype=np.uint8)
    flat_mask = cv2.erode(flat_raw.astype(np.uint8), k3) > 0
    if flat_mask.mean() < 0.05:
        flat_mask = grad <= max(0.035, float(np.percentile(grad, 70.0)))

    # Valley/spine mask catches centerlines of 1-2px twigs and stamens where Sobel dips locally
    grad_blur = cv2.GaussianBlur(grad, (5, 5), 1.0)
    spine_mask = (grad < 0.045) & (grad <= grad_blur * 0.90 + 0.005)
    sample_mask = flat_mask | spine_mask

    # 1. Global interior candidates (strided for speed)
    stride = max(1, int(np.sqrt((hs * ws) / 60000.0)))
    sub_mask = sample_mask[::stride, ::stride]
    sub_rgb = macro_rgb[::stride, ::stride][sub_mask]
    sub_ok = ok_img[::stride, ::stride][sub_mask]
    cand_ok_list = []
    cand_rgb_list = []
    cand_w_list = []
    if len(sub_rgb) > 0:
        ok_g, rgb_g, w_g = _quantize_candidates(sub_rgb, sub_ok, step=6)
        cand_ok_list.append(ok_g)
        cand_rgb_list.append(rgb_g)
        cand_w_list.append(w_g * (stride * stride))

    # 2. Spatial tile-salient modes so tiny flowers/icons are never starved by background
    tile_sz = max(48, int(round(64.0 * upscale)))
    min_tile_px = max(8, int(round(4.0 * upscale * upscale)))
    for y0 in range(0, hs, tile_sz):
        y1 = min(hs, y0 + tile_sz)
        for x0 in range(0, ws, tile_sz):
            x1 = min(ws, x0 + tile_sz)
            t_mask = sample_mask[y0:y1, x0:x1]
            if int(t_mask.sum()) < min_tile_px:
                continue
            t_rgb = macro_rgb[y0:y1, x0:x1][t_mask]
            t_ok = ok_img[y0:y1, x0:x1][t_mask]
            ok_t, rgb_t, w_t = _quantize_candidates(t_rgb, t_ok, step=8)
            keep = w_t >= min_tile_px
            if not np.any(keep):
                continue
            ok_t, rgb_t, w_t = ok_t[keep], rgb_t[keep], w_t[keep]
            order = np.argsort(-w_t)[:6]
            cand_ok_list.append(ok_t[order])
            cand_rgb_list.append(rgb_t[order])
            # Give local modes enough presence to form distinct clusters without warping large means
            cand_w_list.append(np.maximum(w_t[order], 20.0))

    if not cand_ok_list:
        mean_rgb = macro_rgb.reshape(-1, 3).mean(axis=0, keepdims=True).astype(np.float32)
        mean_ok = srgb_to_oklab(mean_rgb / 255.0)
        return mean_ok, mean_rgb

    cand_ok = np.concatenate(cand_ok_list, axis=0)
    cand_rgb = np.concatenate(cand_rgb_list, axis=0)
    cand_w = np.concatenate(cand_w_list, axis=0)

    # Greedy leader clustering in OKLab
    order = np.argsort(-cand_w)
    centers_ok: list[np.ndarray] = []
    centers_rgb: list[np.ndarray] = []
    centers_w: list[float] = []
    radius = float(config.delta_e_macro)

    for idx in order:
        ok_v = cand_ok[idx]
        rgb_v = cand_rgb[idx]
        w_v = float(cand_w[idx])
        if not centers_ok:
            centers_ok.append(ok_v.copy())
            centers_rgb.append(rgb_v.copy())
            centers_w.append(w_v)
            continue
        c_arr = np.asarray(centers_ok, dtype=np.float32)
        dists = np.linalg.norm(c_arr - ok_v[None, :], axis=1)
        best = int(np.argmin(dists))
        if dists[best] <= radius:
            tot = centers_w[best] + w_v
            centers_ok[best] = (centers_ok[best] * centers_w[best] + ok_v * w_v) / tot
            centers_rgb[best] = (centers_rgb[best] * centers_w[best] + rgb_v * w_v) / tot
            centers_w[best] = tot
        else:
            centers_ok.append(ok_v.copy())
            centers_rgb.append(rgb_v.copy())
            centers_w.append(w_v)

    # Finalize cluster deduplication if weighted updates drifted two centers closer than 0.9 * radius
    merged = True
    while merged and len(centers_ok) > 2:
        merged = False
        c_arr = np.asarray(centers_ok, dtype=np.float32)
        diff = c_arr[:, None, :] - c_arr[None, :, :]
        dmat = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dmat, 1e9)
        i, j = np.unravel_index(int(np.argmin(dmat)), dmat.shape)
        if float(dmat[i, j]) <= 0.90 * radius:
            if i > j:
                i, j = j, i
            tot = centers_w[i] + centers_w[j]
            centers_ok[i] = (centers_ok[i] * centers_w[i] + centers_ok[j] * centers_w[j]) / tot
            centers_rgb[i] = (centers_rgb[i] * centers_w[i] + centers_rgb[j] * centers_w[j]) / tot
            centers_w[i] = tot
            centers_ok.pop(j)
            centers_rgb.pop(j)
            centers_w.pop(j)
            merged = True

    # Inject user-pinned colors (e.g., from Studio eyedropper) into candidate centers
    if config.pinned_colors:
        for pr, pg, pb in config.pinned_colors:
            p_rgb = np.array([float(pr), float(pg), float(pb)], dtype=np.float32)
            p_ok = srgb_to_oklab(p_rgb / 255.0)
            if centers_ok:
                c_arr = np.asarray(centers_ok, dtype=np.float32)
                if float(np.min(np.linalg.norm(c_arr - p_ok[None, :], axis=1))) <= 0.025:
                    continue
            centers_ok.append(p_ok)
            centers_rgb.append(p_rgb)
            centers_w.append(1e6)

    # Cap at max_colors by merging closest pairs in OKLab
    while len(centers_ok) > config.max_colors:
        c_arr = np.asarray(centers_ok, dtype=np.float32)
        diff = c_arr[:, None, :] - c_arr[None, :, :]
        dmat = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dmat, 1e9)
        i, j = np.unravel_index(int(np.argmin(dmat)), dmat.shape)
        if i > j:
            i, j = j, i
        tot = centers_w[i] + centers_w[j]
        centers_ok[i] = (centers_ok[i] * centers_w[i] + centers_ok[j] * centers_w[j]) / tot
        centers_rgb[i] = (centers_rgb[i] * centers_w[i] + centers_rgb[j] * centers_w[j]) / tot
        centers_w[i] = tot
        centers_ok.pop(j)
        centers_rgb.pop(j)
        centers_w.pop(j)

    return np.asarray(centers_ok, dtype=np.float32), np.asarray(centers_rgb, dtype=np.float32), flat_mask


def _assign_oklab(ok_img: np.ndarray, palette_ok: np.ndarray) -> np.ndarray:
    """Assign every pixel to its nearest OKLab palette index (memory-chunked by rows)."""
    hs, ws, _ = ok_img.shape
    labels = np.empty((hs, ws), dtype=np.int32)
    chunk = 128
    for y0 in range(0, hs, chunk):
        y1 = min(hs, y0 + chunk)
        block = ok_img[y0:y1].reshape(-1, 3)
        diff = block[:, None, :] - palette_ok[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        labels[y0:y1] = np.argmin(d2, axis=1).reshape(y1 - y0, ws)
    return labels


def _compute_adjacency(labels: np.ndarray, num_labels: int) -> tuple[np.ndarray, dict[tuple[int, int], int]]:
    """Compute per-label total perimeter and pairwise boundary crack counts in one vectorized pass."""
    adj: dict[tuple[int, int], int] = {}
    tot_border = np.zeros(num_labels, dtype=np.int64)

    for a, b in (
        (labels[:-1, :], labels[1:, :]),
        (labels[:, :-1], labels[:, 1:]),
    ):
        diff = a != b
        if not np.any(diff):
            continue
        u = a[diff].astype(np.int64)
        v = b[diff].astype(np.int64)
        lo = np.minimum(u, v)
        hi = np.maximum(u, v)
        keys = (lo << 32) | hi
        ukeys, cnts = np.unique(keys, return_counts=True)
        for k, cnt in zip(ukeys.tolist(), cnts.tolist()):
            lu = int(k >> 32)
            lv = int(k & 0xFFFFFFFF)
            pair = (lu, lv)
            adj[pair] = adj.get(pair, 0) + cnt
            tot_border[lu] += cnt
            tot_border[lv] += cnt

    return tot_border, adj


def _prune_collinear_transition_colors(
    labels: np.ndarray,
    palette_ok: np.ndarray,
    palette_rgb: np.ndarray,
    flat_mask: np.ndarray,
    grad: np.ndarray,
    upscale: float,
    pinned_ok: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Defense #1: drop minor palette colors that are purely optical blends on A/B borders."""
    k = len(palette_ok)
    if k <= 2:
        return palette_ok, palette_rgb

    total_px = float(labels.size)
    counts = np.bincount(labels.ravel(), minlength=k)
    tot_border, adj = _compute_adjacency(labels, k)

    # Distance from any label boundary gives ribbon thickness
    is_edge = np.zeros(labels.shape, dtype=np.uint8)
    is_edge[:-1, :] |= (labels[:-1, :] != labels[1:, :]).astype(np.uint8)
    is_edge[1:, :] |= (labels[:-1, :] != labels[1:, :]).astype(np.uint8)
    is_edge[:, :-1] |= (labels[:, :-1] != labels[:, 1:]).astype(np.uint8)
    is_edge[:, 1:] |= (labels[:, :-1] != labels[:, 1:]).astype(np.uint8)
    dt = cv2.distanceTransform(1 - is_edge, cv2.DIST_L2, 3)

    # Build neighbor map
    nbrs: list[list[tuple[int, int]]] = [[] for _ in range(k)]
    for (u, v), w in adj.items():
        nbrs[u].append((v, w))
        nbrs[v].append((u, w))

    keep = np.ones(k, dtype=bool)
    for m in range(k):
        if counts[m] == 0:
            keep[m] = False
            continue
        if pinned_ok is not None and len(pinned_ok) > 0:
            if float(np.min(np.linalg.norm(pinned_ok - palette_ok[m][None, :], axis=1))) <= 0.035:
                continue
        if counts[m] / total_px >= 0.04 or tot_border[m] == 0 or len(nbrs[m]) < 2:
            continue
        top = sorted(nbrs[m], key=lambda x: -x[1])
        a, w_a = top[0]
        b, w_b = top[1]
        if counts[a] < 2 * counts[m] or counts[b] < 2 * counts[m]:
            continue
        if (w_a + w_b) < 0.65 * tot_border[m]:
            continue

        # Test RGB collinearity onto segment C_a <-> C_b
        ca = palette_rgb[a]
        cb = palette_rgb[b]
        cm = palette_rgb[m]
        v = cb - ca
        v2 = float(np.dot(v, v))
        if v2 < 1e-6:
            continue
        t = float(np.dot(cm - ca, v) / v2)
        if not (0.04 <= t <= 0.96):
            continue
        proj = ca + t * v
        d_perp = float(np.linalg.norm(cm - proj))
        if d_perp > 20.0:
            continue

        mask_m = labels == m
        flat_frac = float(flat_mask[mask_m].mean())
        p90_dt = float(np.percentile(dt[mask_m], 90))
        med_grad = float(np.median(grad[mask_m]))
        # Real shading has flat interior patches; AA transition bands are steep thin ribbons
        if p90_dt <= 1.65 * upscale or (flat_frac < 0.25 and med_grad > 0.018):
            keep[m] = False

    if int(keep.sum()) < 1:
        keep[int(np.argmax(counts))] = True
    return palette_ok[keep], palette_rgb[keep]


def _connected_components_4(labels: np.ndarray, num_palette: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute 4-connected component IDs across all palette labels."""
    hs, ws = labels.shape
    comp_map = np.empty((hs, ws), dtype=np.int32)
    comp_palette: list[np.ndarray] = []
    offset = 0
    for k in range(num_palette):
        mask = (labels == k).astype(np.uint8)
        n_cc, cc = cv2.connectedComponents(mask, connectivity=4)
        if n_cc <= 1:
            continue
        fg = cc > 0
        comp_map[fg] = cc[fg] - 1 + offset
        comp_palette.append(np.full(n_cc - 1, k, dtype=np.int32))
        offset += n_cc - 1
    pal_arr = np.concatenate(comp_palette) if comp_palette else np.zeros((0,), dtype=np.int32)
    return comp_map, pal_arr


def _deblend_boundary_slivers(
    comp_map: np.ndarray,
    comp_pal: np.ndarray,
    palette_rgb: np.ndarray,
    macro_rgb: np.ndarray,
    upscale: float,
) -> np.ndarray:
    """Defense #2: dissolve thin anti-aliasing / JPEG-ringing slivers back into their two parent regions."""
    n_comp = len(comp_pal)
    if n_comp <= 2:
        return comp_pal[comp_map]

    areas = np.bincount(comp_map.ravel(), minlength=n_comp)
    tot_border, adj = _compute_adjacency(comp_map, n_comp)

    is_edge = np.zeros(comp_map.shape, dtype=np.uint8)
    is_edge[:-1, :] |= (comp_map[:-1, :] != comp_map[1:, :]).astype(np.uint8)
    is_edge[1:, :] |= (comp_map[:-1, :] != comp_map[1:, :]).astype(np.uint8)
    is_edge[:, :-1] |= (comp_map[:, :-1] != comp_map[:, 1:]).astype(np.uint8)
    is_edge[:, 1:] |= (comp_map[:, :-1] != comp_map[:, 1:]).astype(np.uint8)
    dt = cv2.distanceTransform(1 - is_edge, cv2.DIST_L2, 3)
    max_dt = ndimage.maximum(dt, labels=comp_map, index=np.arange(n_comp))

    nbrs: list[list[tuple[int, int]]] = [[] for _ in range(n_comp)]
    for (u, v), w in adj.items():
        nbrs[u].append((v, w))
        nbrs[v].append((u, w))

    # Precompute bounding boxes to localize pixel projection cleanly
    slices = ndimage.find_objects(comp_map + 1)
    out_labels = comp_pal[comp_map].copy()
    palette_ok = srgb_to_oklab(palette_rgb / 255.0)
    scale2 = upscale * upscale
    total_area_1x = float(comp_map.size) / scale2
    major_thresh_1x = max(2000.0, 0.04 * total_area_1x)
    hs, ws = comp_map.shape
    corridor_pad = max(6, int(round(3.5 * upscale)))
    r_dil = max(4, int(round(2.5 * upscale)))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1))

    for c in range(n_comp):
        area_1x = areas[c] / scale2
        if max_dt[c] > 2.2 * upscale or tot_border[c] == 0 or not nbrs[c]:
            continue
        perim_c = max(float(tot_border[c]), 1.0)
        compactness_c = 4.0 * np.pi * float(areas[c]) / (perim_c * perim_c)
        is_thin_seam_ribbon = (
            max_dt[c] <= 1.35 * upscale
            and area_1x < 0.015 * total_area_1x
            and compactness_c < 0.08
        )
        if area_1x >= 150.0 and not is_thin_seam_ribbon:
            continue

        # Multi-band AA/ringing seam-corridor check: catches multi-color transition rainbows
        # trapped strictly within a few pixels of two major regions' shared boundary.
        if area_1x < 95.0 and max_dt[c] <= 1.55 * upscale:
            sl = slices[c]
            if sl is not None:
                y0 = max(0, sl[0].start - corridor_pad)
                y1 = min(hs, sl[0].stop + corridor_pad)
                x0 = max(0, sl[1].start - corridor_pad)
                x1 = min(ws, sl[1].stop + corridor_pad)
                win = comp_map[y0:y1, x0:x1]
                u_ids, u_cnts = np.unique(win, return_counts=True)
                maj_by_pal: dict[int, tuple[int, int]] = {}
                my_pal = int(comp_pal[c])
                for uid, cnt in zip(u_ids.tolist(), u_cnts.tolist()):
                    if uid == c or (areas[uid] / scale2) < major_thresh_1x:
                        continue
                    pk = int(comp_pal[uid])
                    if pk == my_pal:
                        continue
                    if pk not in maj_by_pal or cnt > maj_by_pal[pk][0]:
                        maj_by_pal[pk] = (int(cnt), int(uid))
                if len(maj_by_pal) >= 2:
                    top_maj = sorted(maj_by_pal.values(), reverse=True)
                    comp_a = top_maj[0][1]
                    comp_b = top_maj[1][1]
                    pa_m = int(comp_pal[comp_a])
                    pb_m = int(comp_pal[comp_b])
                    near_a = cv2.dilate((win == comp_a).astype(np.uint8), k_dil) > 0
                    near_b = cv2.dilate((win == comp_b).astype(np.uint8), k_dil) > 0
                    c_mask_win = win == c
                    frac_corridor = float((near_a & near_b)[c_mask_win].mean())
                    if frac_corridor >= 0.70:
                        ca = palette_rgb[pa_m]
                        cb = palette_rgb[pb_m]
                        cc_col = palette_rgb[my_pal]
                        v = ca - cb
                        v2 = float(np.dot(v, v))
                        if v2 >= 1e-6:
                            t = float(np.dot(cc_col - cb, v) / v2)
                            proj = cb + np.clip(t, 0.0, 1.0) * v
                            d_perp = float(np.linalg.norm(cc_col - proj))
                            if d_perp < 38.0 or area_1x < 25.0:
                                sub_mask = comp_map[sl] == c
                                pts_rgb = macro_rgb[sl][sub_mask].astype(np.float32)
                                alpha = np.dot(pts_rgb - cb[None, :], v) / v2
                                out_labels[sl][sub_mask] = np.where(
                                    alpha >= 0.5, pa_m, pb_m
                                ).astype(np.int32)
                                continue

        # Aggregate neighbor borders by palette color so fragmented 1px boundary chips
        # on one side don't disguise a ringing sliver's true parent colors.
        pal_border: dict[int, int] = {}
        pal_best_comp: dict[int, int] = {}
        for nb, w in nbrs[c]:
            pk = int(comp_pal[nb])
            pal_border[pk] = pal_border.get(pk, 0) + w
            if pk not in pal_best_comp or areas[nb] > areas[pal_best_comp[pk]]:
                pal_best_comp[pk] = nb

        top_pals = sorted(pal_border.items(), key=lambda x: -x[1])
        pa, w_a = top_pals[0]
        a = pal_best_comp[pa]
        area_a_1x = areas[a] / scale2

        # Handle ringing slivers enclosed 1px inside a major region near a second major field
        if len(top_pals) == 1 or (w_a >= 0.72 * tot_border[c] and area_a_1x >= major_thresh_1x):
            if area_1x < 85.0 and max_dt[c] <= 1.55 * upscale and area_a_1x >= major_thresh_1x:
                sl = slices[c]
                if sl is not None:
                    y0 = max(0, sl[0].start - 4)
                    y1 = min(hs, sl[0].stop + 4)
                    x0 = max(0, sl[1].start - 4)
                    x1 = min(ws, sl[1].stop + 4)
                    win = comp_map[y0:y1, x0:x1]
                    u_ids, u_cnts = np.unique(win, return_counts=True)
                    majors = [
                        (int(cnt), int(uid))
                        for uid, cnt in zip(u_ids.tolist(), u_cnts.tolist())
                        if uid != c
                        and comp_pal[uid] != pa
                        and (areas[uid] / scale2) >= major_thresh_1x
                    ]
                    if majors:
                        majors.sort(reverse=True)
                        b = majors[0][1]
                        ca = palette_rgb[pa]
                        cb = palette_rgb[comp_pal[b]]
                        v = ca - cb
                        v2 = float(np.dot(v, v))
                        if v2 >= 1e-6:
                            sub_mask = comp_map[sl] == c
                            pts_rgb = macro_rgb[sl][sub_mask].astype(np.float32)
                            alpha = np.dot(pts_rgb - cb[None, :], v) / v2
                            out_labels[sl][sub_mask] = np.where(
                                alpha >= 0.5, pa, comp_pal[b]
                            ).astype(np.int32)
                            continue

        if len(top_pals) < 2:
            continue
        pb, w_b = top_pals[1]
        b = pal_best_comp[pb]

        if areas[a] < 4 * areas[c] or areas[b] < 4 * areas[c]:
            continue
        if (w_a + w_b) < 0.72 * tot_border[c]:
            continue

        ca = palette_rgb[pa]
        cb = palette_rgb[pb]
        my_pal = int(comp_pal[c])
        cc_col = palette_rgb[my_pal]
        v = ca - cb
        v2 = float(np.dot(v, v))
        if v2 < 1e-6:
            continue
        t = float(np.dot(cc_col - cb, v) / v2)
        proj = cb + np.clip(t, 0.0, 1.0) * v
        d_perp = float(np.linalg.norm(cc_col - proj))
        d_line_perp = float(np.linalg.norm(cc_col - (cb + t * v)))

        is_blend = area_1x < 150.0 and (-0.08 <= t <= 1.08) and (d_perp < 28.0)
        area_b_1x = areas[b] / scale2
        is_major_ringing = (
            area_a_1x >= major_thresh_1x
            and area_b_1x >= major_thresh_1x
            and max_dt[c] <= 1.65 * upscale
            and area_1x < 95.0
        )
        min_de_parent = min(
            float(np.linalg.norm(palette_ok[my_pal] - palette_ok[pa])),
            float(np.linalg.norm(palette_ok[my_pal] - palette_ok[pb])),
        )
        is_sr_overshoot_ribbon = (
            area_a_1x >= major_thresh_1x
            and area_b_1x >= major_thresh_1x
            and (w_a + w_b) >= 0.85 * tot_border[c]
            and max_dt[c] <= 1.35 * upscale
            and (-0.22 <= t <= 1.22)
            and (d_line_perp < 28.0)
            and (min_de_parent <= 0.14)
        )

        if not (is_blend or is_major_ringing or is_sr_overshoot_ribbon):
            continue

        sl = slices[c]
        if sl is None:
            continue
        sub_mask = comp_map[sl] == c
        pts_rgb = macro_rgb[sl][sub_mask].astype(np.float32)
        alpha = np.dot(pts_rgb - cb[None, :], v) / v2
        choose_a = alpha >= 0.5
        new_vals = np.where(choose_a, pa, pb).astype(np.int32)
        out_labels[sl][sub_mask] = new_vals

    return out_labels


def _unify_thin_stroke_fragments(
    labels: np.ndarray,
    palette_ok: np.ndarray,
    upscale: float,
) -> np.ndarray:
    """Fuse multi-shade fragments of thin ink strokes (< 25 px^2) into their main stroke before de-blending."""
    scale2 = upscale * upscale
    cur_labels = labels.copy()
    num_pal = len(palette_ok)
    if num_pal <= 2:
        return cur_labels

    for _pass in range(3):
        comp_map, comp_pal = _connected_components_4(cur_labels, num_pal)
        n_comp = len(comp_pal)
        if n_comp <= 2:
            return cur_labels

        areas = np.bincount(comp_map.ravel(), minlength=n_comp)
        _, adj = _compute_adjacency(comp_map, n_comp)

        best_nbr = np.full(n_comp, -1, dtype=np.int32)
        best_de = np.full(n_comp, 1e9, dtype=np.float64)
        for (u, v), _w in adj.items():
            de = float(np.linalg.norm(palette_ok[comp_pal[u]] - palette_ok[comp_pal[v]]))
            if de > 0.16:
                continue
            au_1x = float(areas[u]) / scale2
            av_1x = float(areas[v]) / scale2
            # Fuse only into non-background neighbors (<= 400 px^2) at least as large
            if av_1x <= 400.0 and areas[v] >= areas[u] and de < best_de[u]:
                best_de[u] = de
                best_nbr[u] = v
            if au_1x <= 400.0 and areas[u] >= areas[v] and de < best_de[v]:
                best_de[v] = de
                best_nbr[v] = u

        merge_to = np.arange(n_comp, dtype=np.int32)
        changed = False
        for c in range(n_comp):
            if (float(areas[c]) / scale2) < 25.0 and best_nbr[c] >= 0:
                merge_to[c] = int(best_nbr[c])
                changed = True

        if not changed:
            return cur_labels

        for c in range(n_comp):
            root = c
            seen = 0
            while merge_to[root] != root and seen < 32:
                root = int(merge_to[root])
                seen += 1
            merge_to[c] = root
        cur_labels = comp_pal[merge_to[comp_map]]

    return cur_labels


def _cleanup_small_components(
    labels: np.ndarray,
    palette_ok: np.ndarray,
    upscale: float,
    config: VexelConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge tiny noise specks while protecting compact high-contrast micro-features."""
    scale2 = upscale * upscale
    min_macro_area = config.min_region_area * scale2
    is_neural_sr = config.denoise_mode in {"onnx_sr", "onnx"}
    micro_min = min(float(config.micro_feature_min_area), 1.5) if is_neural_sr else float(config.micro_feature_min_area)
    micro_macro_area = micro_min * scale2
    min_contrast_thresh = 0.12 if is_neural_sr else 0.14
    min_comp_thresh = 0.22 if is_neural_sr else 0.26
    min_dt_thresh = (0.50 if is_neural_sr else 0.65) * upscale
    min_area_fallback = 4.0 if is_neural_sr else 6.0

    cur_labels = labels.copy()
    for _pass in range(3):
        comp_map, comp_pal = _connected_components_4(cur_labels, len(palette_ok))
        n_comp = len(comp_pal)
        if n_comp <= 1:
            return comp_map, comp_pal

        areas = np.bincount(comp_map.ravel(), minlength=n_comp)
        tot_border, adj = _compute_adjacency(comp_map, n_comp)

        is_edge = np.zeros(comp_map.shape, dtype=np.uint8)
        is_edge[:-1, :] |= (comp_map[:-1, :] != comp_map[1:, :]).astype(np.uint8)
        is_edge[1:, :] |= (comp_map[:-1, :] != comp_map[1:, :]).astype(np.uint8)
        is_edge[:, :-1] |= (comp_map[:, :-1] != comp_map[:, 1:]).astype(np.uint8)
        is_edge[:, 1:] |= (comp_map[:, :-1] != comp_map[:, 1:]).astype(np.uint8)
        dt = cv2.distanceTransform(1 - is_edge, cv2.DIST_L2, 3)
        max_dt = ndimage.maximum(dt, labels=comp_map, index=np.arange(n_comp))

        # Select best neighbor via color-affinity-weighted perimeter so twig/petal sub-pieces
        # merge into similarly colored neighbors rather than contrasting backgrounds.
        best_nbr = np.full(n_comp, -1, dtype=np.int32)
        best_score = np.full(n_comp, -1.0, dtype=np.float64)
        min_contrast = np.full(n_comp, 1e9, dtype=np.float64)
        for (u, v), w in adj.items():
            de = float(np.linalg.norm(palette_ok[comp_pal[u]] - palette_ok[comp_pal[v]]))
            min_contrast[u] = min(min_contrast[u], de)
            min_contrast[v] = min(min_contrast[v], de)
            score = float(w) / ((de + 0.035) ** 2)
            if score > best_score[u]:
                best_score[u] = score
                best_nbr[u] = v
            if score > best_score[v]:
                best_score[v] = score
                best_nbr[v] = u

        # Determine which tiny components to merge into their affinity neighbor
        merge_to = np.arange(n_comp, dtype=np.int32)
        changed = False
        for c in range(n_comp):
            a = float(areas[c])
            if a >= min_macro_area:
                continue
            nbr = int(best_nbr[c])
            if nbr < 0:
                continue

            # Protect high-contrast micro-features (buds, pollen dots, fine stamens)
            if a >= micro_macro_area:
                contrast = min_contrast[c]
                perim = max(float(tot_border[c]), 1.0)
                compactness = 4.0 * np.pi * a / (perim * perim)
                area_1x = a / scale2
                if contrast >= min_contrast_thresh and (
                    compactness >= min_comp_thresh or max_dt[c] >= min_dt_thresh or area_1x >= min_area_fallback
                ):
                    continue

            merge_to[c] = nbr
            changed = True

        if not changed:
            return comp_map, comp_pal

        # Path compression so chains resolve cleanly in one remap
        for c in range(n_comp):
            root = c
            seen = 0
            while merge_to[root] != root and seen < 32:
                root = int(merge_to[root])
                seen += 1
            merge_to[c] = root

        merged_comp = merge_to[comp_map]
        cur_labels = comp_pal[merged_comp]

    return _connected_components_4(cur_labels, len(palette_ok))


def _recompute_region_colors(
    comp_map: np.ndarray,
    n_comp: int,
    denoised_rgb: np.ndarray,
    upscale: float,
) -> np.ndarray:
    """Compute clean region fill colors from the deepest interior pixels of each component."""
    hs, ws = comp_map.shape
    if denoised_rgb.shape[:2] != (hs, ws):
        ref_rgb = cv2.resize(denoised_rgb, (ws, hs), interpolation=cv2.INTER_NEAREST)
    else:
        ref_rgb = denoised_rgb

    is_edge = np.zeros((hs, ws), dtype=np.uint8)
    is_edge[:-1, :] |= (comp_map[:-1, :] != comp_map[1:, :]).astype(np.uint8)
    is_edge[1:, :] |= (comp_map[:-1, :] != comp_map[1:, :]).astype(np.uint8)
    is_edge[:, :-1] |= (comp_map[:, :-1] != comp_map[:, 1:]).astype(np.uint8)
    is_edge[:, 1:] |= (comp_map[:, :-1] != comp_map[:, 1:]).astype(np.uint8)
    dt = cv2.distanceTransform(1 - is_edge, cv2.DIST_L2, 3)
    max_dt = ndimage.maximum(dt, labels=comp_map, index=np.arange(n_comp))

    # Use core pixels with dt >= 0.45 * max_dt to exclude edge blend contamination
    core_thresh = 0.45 * max_dt[comp_map]
    core_mask = dt >= core_thresh

    flat_id = comp_map[core_mask]
    flat_rgb = ref_rgb[core_mask].astype(np.float64)
    counts = np.bincount(flat_id, minlength=n_comp)

    colors = np.zeros((n_comp, 3), dtype=np.uint8)
    for ch in range(3):
        sums = np.bincount(flat_id, weights=flat_rgb[:, ch], minlength=n_comp)
        mean_ch = sums / np.maximum(counts, 1)
        colors[:, ch] = np.clip(np.rint(mean_ch), 0, 255).astype(np.uint8)

    # Fallback if any component had 0 core pixels
    missing = counts == 0
    if np.any(missing):
        all_id = comp_map.ravel()
        all_rgb = ref_rgb.reshape(-1, 3).astype(np.float64)
        all_cnt = np.bincount(all_id, minlength=n_comp)
        for ch in range(3):
            sums = np.bincount(all_id, weights=all_rgb[:, ch], minlength=n_comp)
            colors[missing, ch] = np.clip(
                np.rint(sums[missing] / np.maximum(all_cnt[missing], 1)), 0, 255
            ).astype(np.uint8)

    return colors


def _recompute_palette_class_colors(
    comp_map: np.ndarray,
    comp_pal: np.ndarray,
    num_palette: int,
    denoised_rgb: np.ndarray,
) -> np.ndarray:
    """Compute one unified core-interior RGB color per palette index for low-color modes."""
    class_map = comp_pal[comp_map]
    class_colors = _recompute_region_colors(class_map, max(1, num_palette), denoised_rgb, 1.0)
    return class_colors[comp_pal]


def _hex_to_rgb(hx: str) -> np.ndarray | None:
    s = hx.strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.uint8)
    except ValueError:
        return None


def _apply_color_merges(
    comp_map: np.ndarray,
    region_colors: np.ndarray,
    color_merges: tuple[tuple[str, str], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Topologically fuse regions mapped by color_merges (src_hex -> dst_hex)."""
    if not color_merges or len(region_colors) <= 1:
        return comp_map, region_colors

    merge_map: dict[str, str] = {}
    for src, dst in color_merges:
        s = src.strip().lower()
        d = dst.strip().lower()
        if s and d and s != d:
            merge_map[s] = d
    if not merge_map:
        return comp_map, region_colors

    # Resolve transitive merge chains
    resolved: dict[str, str] = {}
    for s in merge_map:
        cur = s
        for _ in range(16):
            nxt = merge_map.get(cur)
            if nxt is None or nxt == cur:
                break
            cur = nxt
        resolved[s] = cur

    n_reg = len(region_colors)
    new_colors = region_colors.copy()
    any_changed = False
    for r in range(n_reg):
        hx = rgb_to_hex(region_colors[r]).lower()
        if hx in resolved:
            tgt_rgb = _hex_to_rgb(resolved[hx])
            if tgt_rgb is not None:
                new_colors[r] = tgt_rgb
                any_changed = True

    if not any_changed:
        return comp_map, region_colors

    # Build contiguous color class per region and re-run 4-connected fusion
    class_by_hex: dict[str, int] = {}
    class_rgb_list: list[np.ndarray] = []
    reg_to_class = np.empty(n_reg, dtype=np.int32)
    for r in range(n_reg):
        hx = rgb_to_hex(new_colors[r]).lower()
        cid = class_by_hex.get(hx)
        if cid is None:
            cid = len(class_rgb_list)
            class_by_hex[hx] = cid
            class_rgb_list.append(new_colors[r])
        reg_to_class[r] = cid

    class_map = reg_to_class[comp_map]
    fused_map, fused_pal = _connected_components_4(class_map, len(class_rgb_list))
    fused_colors = np.asarray(class_rgb_list, dtype=np.uint8)[fused_pal]
    return fused_map, fused_colors


def segment_macro(
    raw_rgb: np.ndarray,
    macro_rgb: np.ndarray,
    config: VexelConfig,
    denoised_rgb: np.ndarray | None = None,
) -> MacroSegmentation:
    """Segment macro image into clean, fringe-free connected components."""
    ok_img = srgb_to_oklab(macro_rgb)

    if config.monochrome:
        L_u8 = np.clip(np.rint(ok_img[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
        thresh, _ = cv2.threshold(L_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        labels = (L_u8 >= thresh).astype(np.int32)
        palette_rgb = np.array([[0.0, 0.0, 0.0], [255.0, 255.0, 255.0]], dtype=np.float32)
        palette_ok = srgb_to_oklab(palette_rgb / 255.0)
        comp_map, comp_pal = _cleanup_small_components(
            labels, palette_ok, config.upscale, config
        )
        n_comp = len(comp_pal)
        pal_u8 = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8)
        region_colors = pal_u8[comp_pal]
        if config.color_merges:
            comp_map, region_colors = _apply_color_merges(comp_map, region_colors, config.color_merges)
            n_comp = len(region_colors)
            reg_ok_cur = srgb_to_oklab(region_colors.astype(np.float32) / 255.0)
            comp_pal = np.argmin(
                np.linalg.norm(reg_ok_cur[:, None, :] - palette_ok[None, :, :], axis=2), axis=1
            ).astype(np.int32)
        region_areas = np.bincount(comp_map.ravel(), minlength=n_comp).astype(np.int64)
        return MacroSegmentation(
            labels=comp_map,
            region_colors=region_colors,
            region_areas=region_areas,
            palette_rgb=pal_u8,
            region_palette_idx=comp_pal,
            upscale=config.upscale,
        )

    gx = cv2.Sobel(ok_img, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(ok_img, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.sqrt(np.sum(gx * gx + gy * gy, axis=2))

    palette_ok, palette_rgb, flat_mask = _discover_palette(
        macro_rgb, ok_img, grad, config.upscale, config
    )
    pinned_ok = None
    if config.pinned_colors:
        p_arr = np.asarray(config.pinned_colors, dtype=np.float32) / 255.0
        pinned_ok = srgb_to_oklab(p_arr)

    prelim = _assign_oklab(ok_img, palette_ok)

    # Defense #1: prune collinear anti-aliasing blend colors
    palette_ok, palette_rgb = _prune_collinear_transition_colors(
        prelim, palette_ok, palette_rgb, flat_mask, grad, config.upscale, pinned_ok=pinned_ok
    )
    labels = _assign_oklab(ok_img, palette_ok)
    is_neural_sr = config.denoise_mode in {"onnx_sr", "onnx"}
    if is_neural_sr:
        labels = _unify_thin_stroke_fragments(labels, palette_ok, config.upscale)

    # Defense #2: de-blend ringing/fringe slivers along two-color boundaries
    comp_map, comp_pal = _connected_components_4(labels, len(palette_ok))
    labels = _deblend_boundary_slivers(
        comp_map, comp_pal, palette_rgb, macro_rgb, config.upscale
    )

    # Cleanup specks with micro-feature protection
    comp_map, comp_pal = _cleanup_small_components(
        labels, palette_ok, config.upscale, config
    )

    n_comp = len(comp_pal)
    if is_neural_sr:
        ref = macro_rgb
    else:
        ref = denoised_rgb if denoised_rgb is not None else raw_rgb
    if config.max_colors <= 4:
        region_colors = _recompute_palette_class_colors(comp_map, comp_pal, len(palette_ok), ref)
    else:
        region_colors = _recompute_region_colors(comp_map, n_comp, ref, config.upscale)
    if config.color_merges:
        comp_map, region_colors = _apply_color_merges(comp_map, region_colors, config.color_merges)
        n_comp = len(region_colors)
        # Re-index comp_pal to nearest palette entry
        pal_ok_cur = srgb_to_oklab(palette_rgb / 255.0)
        reg_ok_cur = srgb_to_oklab(region_colors.astype(np.float32) / 255.0)
        comp_pal = np.argmin(
            np.linalg.norm(reg_ok_cur[:, None, :] - pal_ok_cur[None, :, :], axis=2), axis=1
        ).astype(np.int32)

    region_areas = np.bincount(comp_map.ravel(), minlength=n_comp).astype(np.int64)
    pal_u8 = np.clip(np.rint(palette_rgb), 0, 255).astype(np.uint8)

    return MacroSegmentation(
        labels=comp_map,
        region_colors=region_colors,
        region_areas=region_areas,
        palette_rgb=pal_u8,
        region_palette_idx=comp_pal,
        upscale=config.upscale,
    )
