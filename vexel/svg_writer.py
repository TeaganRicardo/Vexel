"""SVG serialization for fitted planar/layered vector graphs and detail layers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vexel.color import rgb_to_hex
from vexel.config import VexelConfig
from vexel.curves import FittedChain, PrimitiveCircle, PrimitiveEllipse, Segment, VectorGraph
from vexel.detail import DetailLayer
from vexel.planar import RegionRings

if TYPE_CHECKING:
    from vexel.shadow import ShadowLayer


@dataclass(slots=True)
class SvgStats:
    """Summary geometry statistics of an emitted SVG."""

    macro_paths: int
    detail_paths: int
    total_anchors: int
    total_segments: int
    circle_count: int
    ellipse_count: int
    svg_bytes: int
    sliver_count: int
    shadow_paths: int = 0


def _fmt(v: float) -> str:
    s = f"{v:.2f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def _segments_to_subpath(segs: list[Segment], close: bool = True) -> str:
    if not segs:
        return ""
    parts = [f"M{_fmt(segs[0].p0[0])} {_fmt(segs[0].p0[1])}"]
    for s in segs:
        if s.kind == "L":
            parts.append(f"L{_fmt(s.p3[0])} {_fmt(s.p3[1])}")
        else:
            parts.append(
                f"C{_fmt(s.p1[0])} {_fmt(s.p1[1])} "
                f"{_fmt(s.p2[0])} {_fmt(s.p2[1])} "
                f"{_fmt(s.p3[0])} {_fmt(s.p3[1])}"
            )
    if close:
        parts.append("Z")
    return "".join(parts)


def _ring_segments(ring_refs: list[tuple[int, bool]], fitted_chains: list[FittedChain]) -> list[Segment]:
    segs: list[Segment] = []
    for cid, fwd in ring_refs:
        fc = fitted_chains[cid]
        if fwd:
            segs.extend(fc.segments)
        else:
            segs.extend(s.reversed() for s in reversed(fc.segments))
    return segs


def _ring_to_d(ring_refs: list[tuple[int, bool]], fitted_chains: list[FittedChain]) -> str:
    return _segments_to_subpath(_ring_segments(ring_refs, fitted_chains), close=True)


def _needed_holes(
    reg: RegionRings,
    vgraph: VectorGraph,
    draw_pos: dict[int, int],
    config: VexelConfig,
) -> list[list[tuple[int, bool]]]:
    """Return hole rings that must be cut out (all in planar mode; only earlier/sibling ones in layered)."""
    if config.output_mode == "planar":
        return reg.hole_rings

    # In layered mode, keep a hole only if any bordering inside region draws BEFORE reg
    kept: list[list[tuple[int, bool]]] = []
    my_pos = draw_pos[reg.region_id]
    for h_ring in reg.hole_rings:
        need_cut = False
        for cid, fwd in h_ring:
            fc = vgraph.fitted_chains[cid]
            other = fc.left_region if fwd else fc.right_region
            if other < 0 or draw_pos[other] < my_pos:
                need_cut = True
                break
        if need_cut:
            kept.append(h_ring)
    return kept


def _compute_sliver_count(vgraph: VectorGraph) -> int:
    """Count suspicious tiny non-compact regions (< 25 px^2 and low compactness) as fringe indicator."""
    slivers = 0
    for reg in vgraph.regions:
        if reg.area_1x >= 25.0 or not reg.outer_rings:
            continue
        segs = _ring_segments(reg.outer_rings[0], vgraph.fitted_chains)
        if not segs:
            continue
        perim = sum(float(((s.p3 - s.p0) ** 2).sum() ** 0.5) for s in segs)
        if perim > 1e-6:
            compactness = 4.0 * 3.14159265 * reg.area_1x / (perim * perim)
            if compactness < 0.22:
                slivers += 1
    return slivers


def write_svg(
    vgraph: VectorGraph,
    detail_layers: list[DetailLayer],
    config: VexelConfig,
    shadow_layers: list[ShadowLayer] | None = None,
) -> tuple[str, SvgStats]:
    """Serialize VectorGraph, DetailLayers, and ShadowLayers to a standards-compliant SVG string."""
    detail_by_region = {dl.region_id: dl for dl in detail_layers}
    shadow_by_region = {sl.bg_region_id: sl for sl in (shadow_layers or [])}
    draw_pos = {rid: idx for idx, rid in enumerate(vgraph.draw_order)}

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{vgraph.width}" height="{vgraph.height}" '
        f'viewBox="0 0 {vgraph.width} {vgraph.height}">'
    ]

    # Emit <defs><clipPath> for any region with DetailLayer or ShadowLayer
    clipped_rids = sorted(set(detail_by_region) | set(shadow_by_region))
    if clipped_rids:
        lines.append("  <defs>")
        for rid in clipped_rids:
            reg = vgraph.regions[rid]
            holes = _needed_holes(reg, vgraph, draw_pos, config)
            clip_d = "".join(_ring_to_d(r, vgraph.fitted_chains) for r in reg.outer_rings + holes)
            rule_attr = ' clip-rule="evenodd"' if holes else ""
            lines.append(f'    <clipPath id="clip-r{rid}">')
            lines.append(f'      <path d="{clip_d}"{rule_attr}/>')
            lines.append("    </clipPath>")
        lines.append("  </defs>")

    macro_paths = 0
    detail_paths = 0
    shadow_paths = 0
    circle_count = 0
    ellipse_count = 0

    def _emit_region_element(rid: int) -> tuple[str, int, int]:
        reg = vgraph.regions[rid]
        fill_hex = rgb_to_hex(reg.color)
        holes = _needed_holes(reg, vgraph, draw_pos, config)

        if len(reg.outer_rings) == 1 and not holes and len(reg.outer_rings[0]) == 1:
            cid, _fwd = reg.outer_rings[0][0]
            prim = vgraph.fitted_chains[cid].primitive
            if isinstance(prim, PrimitiveCircle):
                el = (
                    f'<circle cx="{_fmt(prim.cx)}" cy="{_fmt(prim.cy)}" '
                    f'r="{_fmt(prim.r)}" fill="{fill_hex}" data-color="{fill_hex}"/>'
                )
                return el, 1, 0
            if isinstance(prim, PrimitiveEllipse):
                el = (
                    f'<ellipse cx="{_fmt(prim.cx)}" cy="{_fmt(prim.cy)}" '
                    f'rx="{_fmt(prim.rx)}" ry="{_fmt(prim.ry)}" '
                    f'transform="rotate({_fmt(prim.angle_deg)} {_fmt(prim.cx)} {_fmt(prim.cy)})" '
                    f'fill="{fill_hex}" data-color="{fill_hex}"/>'
                )
                return el, 0, 1

        d_str = "".join(_ring_to_d(r, vgraph.fitted_chains) for r in reg.outer_rings + holes)
        rule_attr = ' fill-rule="evenodd"' if holes else ""
        if config.output_mode == "layered" and config.seam_stroke_width > 0 and reg.area_1x >= 40.0:
            stroke_attr = (
                f' stroke="{fill_hex}" stroke-width="{_fmt(config.seam_stroke_width)}" '
                f'stroke-linejoin="round"'
            )
        else:
            stroke_attr = ""
        el = f'<path d="{d_str}" fill="{fill_hex}" data-color="{fill_hex}"{rule_attr}{stroke_attr}/>'
        return el, 0, 0

    def _emit_detail_group(rid: int) -> tuple[list[str], int]:
        dl = detail_by_region[rid]
        dl_hex = rgb_to_hex(dl.color)
        g_lines = [
            f'  <g data-role="detail" clip-path="url(#clip-r{rid})" fill="none" '
            f'stroke="{dl_hex}" stroke-width="{_fmt(dl.stroke_width)}" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="{_fmt(dl.opacity)}">'
        ]
        cnt = 0
        for st in dl.strokes:
            st_d = _segments_to_subpath(st.segments, close=st.is_closed)
            if st_d:
                g_lines.append(f'    <path d="{st_d}"/>')
                cnt += 1
        g_lines.append("  </g>")
        return g_lines, cnt

    def _emit_shadow_group(rid: int) -> tuple[list[str], int]:
        sl = shadow_by_region[rid]
        g_lines = [f'  <g data-role="shadow" clip-path="url(#clip-r{rid})">']
        cnt = 0
        for sh in sl.shapes:
            parts = [_segments_to_subpath(r_segs, close=True) for r_segs in (sh.outer_rings + sh.hole_rings)]
            d_str = "".join(p for p in parts if p)
            if not d_str:
                continue
            rule_attr = ' fill-rule="evenodd"' if sh.hole_rings else ""
            g_lines.append(
                f'    <path d="{d_str}" fill="#000000" fill-opacity="{_fmt(sh.alpha)}"{rule_attr}/>'
            )
            cnt += 1
        g_lines.append("  </g>")
        return g_lines, cnt

    if config.group_by == "color":
        # Group by color (preserving nesting depth in layered mode to keep occlusion exact)
        groups: dict[tuple[int, str], list[int]] = {}
        group_order: list[tuple[int, str]] = []
        for rid in vgraph.draw_order:
            reg = vgraph.regions[rid]
            if not reg.outer_rings:
                continue
            key = (0 if config.output_mode == "planar" else reg.depth, rgb_to_hex(reg.color))
            if key not in groups:
                groups[key] = []
                group_order.append(key)
            groups[key].append(rid)

        for key in group_order:
            _depth, g_hex = key
            lines.append(f'  <g data-color="{g_hex}">')
            pending_overlays: list[int] = []
            for rid in groups[key]:
                el, c_inc, e_inc = _emit_region_element(rid)
                lines.append(f"    {el}")
                macro_paths += 1
                circle_count += c_inc
                ellipse_count += e_inc
                if rid in detail_by_region or rid in shadow_by_region:
                    pending_overlays.append(rid)
            lines.append("  </g>")
            for rid in pending_overlays:
                if rid in detail_by_region:
                    d_lines, d_cnt = _emit_detail_group(rid)
                    lines.extend(d_lines)
                    detail_paths += d_cnt
                if rid in shadow_by_region:
                    s_lines, s_cnt = _emit_shadow_group(rid)
                    lines.extend(s_lines)
                    shadow_paths += s_cnt
    else:
        for rid in vgraph.draw_order:
            reg = vgraph.regions[rid]
            if not reg.outer_rings:
                continue
            el, c_inc, e_inc = _emit_region_element(rid)
            lines.append(f"  {el}")
            macro_paths += 1
            circle_count += c_inc
            ellipse_count += e_inc
            if rid in detail_by_region:
                d_lines, d_cnt = _emit_detail_group(rid)
                lines.extend(d_lines)
                detail_paths += d_cnt
            if rid in shadow_by_region:
                s_lines, s_cnt = _emit_shadow_group(rid)
                lines.extend(s_lines)
                shadow_paths += s_cnt

    lines.append("</svg>")
    svg_text = "\n".join(lines) + "\n"

    # Count unique shared-chain segments & anchors (excluding canvas borders)
    total_segments = 0
    total_anchors = 0
    for fc in vgraph.fitted_chains:
        if fc.is_canvas_border:
            continue
        n_seg = len(fc.segments)
        total_segments += n_seg
        total_anchors += n_seg if fc.is_closed else (n_seg + 1)

    for dl in detail_layers:
        for st in dl.strokes:
            n_seg = len(st.segments)
            total_segments += n_seg
            total_anchors += n_seg if st.is_closed else (n_seg + 1)

    for sl in shadow_layers or ():
        for sh in sl.shapes:
            for r_segs in sh.outer_rings + sh.hole_rings:
                n_seg = len(r_segs)
                total_segments += n_seg
                total_anchors += n_seg

    stats = SvgStats(
        macro_paths=macro_paths,
        detail_paths=detail_paths,
        total_anchors=total_anchors,
        total_segments=total_segments,
        circle_count=circle_count,
        ellipse_count=ellipse_count,
        svg_bytes=len(svg_text.encode("utf-8")),
        sliver_count=_compute_sliver_count(vgraph),
        shadow_paths=shadow_paths,
    )
    return svg_text, stats
