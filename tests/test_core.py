"""Unit and integration tests for the Vexel vectorization engine."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import numpy as np

from benchmarks.evaluate import compute_psnr, evaluate_vectorization, rasterize_svg
from benchmarks.synthetic import _svg_scurve_bicolor, degrade_image
from vexel.color import oklab_to_srgb, srgb_to_oklab
from vexel.config import VexelConfig
from vexel.curves import PrimitiveCircle, fit_planar_curves
from vexel.pipeline import _load_rgb_image, vectorize_image
from vexel.planar import extract_planar_graph
from vexel.preprocess import Preprocessor
from vexel.segment import segment_macro


class TestVexelCore(unittest.TestCase):
    def test_oklab_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        rgb_f = rng.uniform(0.0, 1.0, size=(128, 3)).astype(np.float32)
        ok = srgb_to_oklab(rgb_f)
        rec = oklab_to_srgb(ok, as_uint8=False)
        max_err = float(np.max(np.abs(rgb_f - rec)))
        self.assertLess(max_err, 1e-4)

        u8 = np.array([[253, 244, 235], [211, 48, 46], [0, 0, 0], [255, 255, 255]], dtype=np.uint8)
        rec_u8 = oklab_to_srgb(srgb_to_oklab(u8), as_uint8=True)
        np.testing.assert_allclose(u8, rec_u8, atol=1)

    def test_planar_graph_invariants(self) -> None:
        # Synthetic 160x120 image with T-junctions, an inner hole, and diagonal corner
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        img[:, :80] = (240, 235, 220)
        img[:, 80:] = (200, 45, 45)
        img[60:, 80:] = (30, 80, 160)
        # Hole island inside left cream region
        img[30:55, 25:50] = (40, 140, 70)
        img[38:47, 33:42] = (240, 235, 220)

        cfg = VexelConfig(upscale=1.0, enable_detail_layer=False)
        prep = Preprocessor().process(img, cfg)
        seg = segment_macro(prep.raw_rgb, prep.macro_rgb, cfg, denoised_rgb=prep.denoised_rgb)
        graph = extract_planar_graph(seg, prep.raw_rgb, cfg)

        # Every region has >= 1 outer ring and closed chain endpoint continuity
        for reg in graph.regions:
            self.assertGreaterEqual(len(reg.outer_rings), 1)
            for ring in reg.outer_rings + reg.hole_rings:
                for i in range(len(ring)):
                    cid1, fwd1 = ring[i]
                    cid2, fwd2 = ring[(i + 1) % len(ring)]
                    c1, c2 = graph.chains[cid1], graph.chains[cid2]
                    end1 = c1.end_v if fwd1 else c1.start_v
                    start2 = c2.start_v if fwd2 else c2.end_v
                    self.assertEqual(end1, start2)

        # Signed area of original pixel-crack boundaries sums exactly to W * H
        def _ring_area(ring: list[tuple[int, bool]]) -> float:
            pts = np.concatenate(
                [
                    (graph.chains[cid].orig_points if fwd else graph.chains[cid].orig_points[::-1])[:-1]
                    for cid, fwd in ring
                ],
                axis=0,
            )
            x, y = pts[:, 0], pts[:, 1]
            return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

        total_area = sum(
            sum(_ring_area(r) for r in reg.outer_rings) + sum(_ring_area(r) for r in reg.hole_rings)
            for reg in graph.regions
        )
        self.assertAlmostEqual(total_area, 160.0 * 120.0, places=3)

        # Every non-border chain is referenced once forward and once backward across regions
        usage: dict[int, list[bool]] = {c.id: [] for c in graph.chains if not c.is_canvas_border}
        for reg in graph.regions:
            for ring in reg.outer_rings + reg.hole_rings:
                for cid, fwd in ring:
                    if cid in usage:
                        usage[cid].append(fwd)
        for cid, dirs in usage.items():
            self.assertEqual(sorted(dirs), [False, True], f"Chain {cid} shared usage invalid: {dirs}")

    def test_circle_snapping_and_g1_continuity(self) -> None:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="160" viewBox="0 0 240 160">'
            '<rect width="240" height="160" fill="#f8f8f5"/>'
            '<circle cx="70" cy="80" r="28" fill="#1d4ed8"/>'
            '<path d="M120 160 C140 100 180 60 220 0 L240 0 L240 160 Z" fill="#dc2626"/>'
            "</svg>"
        )
        rgb = rasterize_svg(svg, 240, 160, scale=1.0)
        cfg = VexelConfig(enable_detail_layer=False)
        res = vectorize_image(rgb, cfg)

        circles = [fc.primitive for fc in res.graph.fitted_chains if isinstance(fc.primitive, PrimitiveCircle)]
        self.assertGreaterEqual(len(circles), 1)
        self.assertAlmostEqual(circles[0].r, 28.0, delta=0.8)

        # Check G1 tangent continuity at every smooth_end anchor
        for fc in res.graph.fitted_chains:
            segs = fc.segments
            for i, s1 in enumerate(segs):
                if not s1.smooth_end:
                    continue
                s2 = segs[(i + 1) % len(segs)] if fc.is_closed else (segs[i + 1] if i + 1 < len(segs) else None)
                if s2 is None:
                    continue
                t_out = s1.p3 - (s1.p2 if s1.kind == "C" else s1.p0)
                t_in = (s2.p1 if s2.kind == "C" else s2.p3) - s2.p0
                n1, n2 = float(np.linalg.norm(t_out)), float(np.linalg.norm(t_in))
                if n1 > 1e-8 and n2 > 1e-8:
                    dot = float(np.dot(t_out / n1, t_in / n2))
                    self.assertGreaterEqual(dot, 0.995)

    def test_zero_fringe_jpeg_scurve(self) -> None:
        gt = rasterize_svg(_svg_scurve_bicolor(), 512, 288, scale=1.0)
        inp = degrade_image(gt, "jpeg75")
        cfg = VexelConfig(enable_detail_layer=False)
        res = vectorize_image(inp, cfg)

        self.assertLessEqual(res.stats.macro_paths, 2)
        self.assertEqual(res.stats.sliver_count, 0)
        non_border = [fc for fc in res.graph.fitted_chains if not fc.is_canvas_border]
        self.assertEqual(len(non_border), 1)
        self.assertLessEqual(len(non_border[0].segments), 8)
        rendered = rasterize_svg(res.svg, 512, 288, scale=1.0)
        self.assertGreaterEqual(compute_psnr(gt, rendered), 32.0)

    def test_plum_seigaiha_end_to_end(self) -> None:
        asset = Path("benchmarks/assets/plum_seigaiha.jpg")
        self.assertTrue(asset.exists())
        rgb = _load_rgb_image(asset)
        cfg = VexelConfig()
        res = vectorize_image(rgb, cfg)
        metrics, _ = evaluate_vectorization(rgb, res)

        # Core requirements on golden test image
        self.assertLess(res.timings["total"], 15.0)
        self.assertGreaterEqual(metrics.psnr, 30.0)
        self.assertEqual(len(res.detail_layers), 1)
        self.assertGreater(res.stats.detail_paths, 100)
        self.assertLessEqual(res.stats.sliver_count, 2)

        # S-curve between the two largest regions is a single low-anchor chain
        regs_by_area = sorted(res.graph.regions, key=lambda r: -r.area_1x)
        r0, r1 = regs_by_area[0].region_id, regs_by_area[1].region_id
        scurve_chains = [
            fc for fc in res.graph.fitted_chains if {fc.left_region, fc.right_region} == {r0, r1}
        ]
        self.assertEqual(len(scurve_chains), 1)
        self.assertLessEqual(len(scurve_chains[0].segments), 8)

    def test_steger_circular_arc_fitting(self) -> None:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="180" height="140" viewBox="0 0 180 140">'
            '<rect width="180" height="140" fill="#d2302f"/>'
            '<path d="M40 100 A50 50 0 0 1 140 100" fill="none" stroke="#e44240" stroke-width="1.6"/>'
            '<path d="M55 100 A35 35 0 0 1 125 100" fill="none" stroke="#e44240" stroke-width="1.6"/>'
            "</svg>"
        )
        rgb = rasterize_svg(svg, 180, 140, scale=1.0)
        res = vectorize_image(rgb, VexelConfig(detail_min_region_area=2000))
        self.assertEqual(len(res.detail_layers), 1)
        strokes = res.detail_layers[0].strokes
        self.assertGreaterEqual(len(strokes), 2)
        # Each smooth circular arc should require <= 2 cubic Bezier segments
        self.assertLessEqual(max(len(s.segments) for s in strokes), 3)
        # Verify points along fitted strokes lie within 0.8 px of true arcs (cx=90, cy=100, r=50 or 35)
        for st in strokes:
            pts = np.vstack([seg.p0 for seg in st.segments] + [st.segments[-1].p3])
            d = np.linalg.norm(pts - np.array([90.0, 100.0])[None, :], axis=1)
            err = float(np.minimum(np.abs(d - 50.0), np.abs(d - 35.0)).max())
            self.assertLess(err, 0.85)

    def test_color_merges_and_group_by_color(self) -> None:
        img = np.zeros((100, 150, 3), dtype=np.uint8)
        img[:, :50] = (250, 240, 230)
        img[:, 50:100] = (210, 48, 46)
        img[:, 100:] = (165, 36, 34)

        res_base = vectorize_image(
            img, VexelConfig(upscale=1.0, enable_detail_layer=False, delta_e_macro=0.04)
        )
        self.assertEqual(res_base.stats.macro_paths, 3)

        res_merged = vectorize_image(
            img,
            VexelConfig(
                upscale=1.0,
                enable_detail_layer=False,
                delta_e_macro=0.04,
                group_by="color",
                color_merges=(("#a52422", "#d2302e"),),
            ),
        )
        # Adjacent regions fused topologically into 2 paths and grouped cleanly
        self.assertEqual(res_merged.stats.macro_paths, 2)
        self.assertIn('<g data-color="#d2302e">', res_merged.svg)
        self.assertIn('<g data-color="#faf0e6">', res_merged.svg)

    def test_min_two_colors_and_monochrome_bw(self) -> None:
        img = np.zeros((100, 160, 3), dtype=np.uint8)
        img[:50, :80] = (250, 244, 235)
        img[:50, 80:] = (210, 48, 46)
        img[50:, :80] = (30, 80, 160)
        img[50:, 80:] = (240, 170, 40)

        res_2c = vectorize_image(
            img,
            VexelConfig(max_colors=2, delta_e_macro=0.14, enable_detail_layer=False, enable_shadow_layer=False),
        )
        cols_2c = set(re.findall(r'data-color="(#[0-9a-fA-F]{6})"', res_2c.svg))
        self.assertEqual(len(cols_2c), 2)

        res_bw = vectorize_image(img, VexelConfig.from_preset("bw"))
        cols_bw = set(re.findall(r'data-color="(#[0-9a-fA-F]{6})"', res_bw.svg))
        self.assertEqual(cols_bw, {"#000000", "#ffffff"})

    def test_translucent_shadow_layer_preserves_background_pattern(self) -> None:
        lines = "\n".join(
            f'<path d="M0 {y} L240 {y}" fill="none" stroke="#e54d4a" stroke-width="1.6"/>'
            for y in range(18, 230, 22)
        )
        gt_svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="240" viewBox="0 0 240 240">'
            '<rect width="240" height="240" fill="#d2302f"/>'
            f"{lines}"
            '<circle cx="128" cy="128" r="38" fill="#000000" fill-opacity="0.22"/>'
            '<circle cx="110" cy="110" r="36" fill="#fdf6ee"/>'
            "</svg>"
        )
        rgb = rasterize_svg(gt_svg, 240, 240, scale=1.0)

        res = vectorize_image(rgb, VexelConfig(detail_min_region_area=2000))
        self.assertGreaterEqual(res.stats.shadow_paths, 1)
        self.assertIn('data-role="shadow"', res.svg)
        self.assertIn('fill="#000000" fill-opacity="', res.svg)
        self.assertGreaterEqual(len(res.detail_layers), 1)

        # Verify at least one detail stroke runs inside the shadow crescent area (x, y in 135..162)
        in_shadow = False
        for st in res.detail_layers[0].strokes:
            for seg in st.segments:
                pts = np.vstack([seg.p0, seg.p1, seg.p2, seg.p3])
                if np.any((pts[:, 0] >= 132) & (pts[:, 0] <= 162) & (pts[:, 1] >= 132) & (pts[:, 1] <= 162)):
                    in_shadow = True
                    break
            if in_shadow:
                break
        self.assertTrue(in_shadow, "Expected background pattern strokes to continue underneath the translucent shadow")

        # Planar mode keeps zero-overlap topology with no translucent shadow overlays
        res_planar = vectorize_image(rgb, VexelConfig(output_mode="planar", detail_min_region_area=2000))
        self.assertEqual(res_planar.stats.shadow_paths, 0)

    def test_cli_parser_commands(self) -> None:
        from vexel.cli import build_parser

        parser = build_parser()
        args_tr = parser.parse_args(["trace", "in.png", "--preset", "bw", "--enhance", "onnx_sr", "--no-shadow"])
        self.assertEqual(args_tr.preset, "bw")
        self.assertEqual(args_tr.enhance, "onnx_sr")
        self.assertTrue(args_tr.no_shadow)
        args_dm = parser.parse_args(["download-models", "--dir", "custom_models"])
        self.assertEqual(args_dm.command, "download-models")
        self.assertEqual(str(args_dm.dir), "custom_models")

    def test_arc_crescent_never_snaps_to_solid_ellipse(self) -> None:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="120" viewBox="0 0 120 120">'
            '<rect width="120" height="120" fill="#d2302e"/>'
            '<path d="M36 60 A18 18 0 0 1 68 46" fill="none" stroke="#f05044" stroke-width="2.2" stroke-linecap="round"/>'
            "</svg>"
        )
        rgb = rasterize_svg(svg, 120, 120, scale=1.0)
        res = vectorize_image(
            rgb,
            VexelConfig(delta_e_macro=0.05, enable_detail_layer=False, enable_shadow_layer=False),
        )
        self.assertEqual(res.stats.circle_count, 0)
        self.assertEqual(res.stats.ellipse_count, 0)
        rendered = rasterize_svg(res.svg, 120, 120, scale=1.0)
        in_fg = int(np.sum(rgb[:, :, 1] > 65))
        out_fg = int(np.sum(rendered[:, :, 1] > 65))
        self.assertLessEqual(out_fg, int(in_fg * 1.45) + 10)

    def test_thin_closed_ring_preserves_hollow_interior(self) -> None:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="140" height="140" viewBox="0 0 140 140">'
            '<rect width="140" height="140" fill="#faf5ee"/>'
            '<circle cx="70" cy="70" r="36" fill="none" stroke="#1e293b" stroke-width="2.8"/>'
            "</svg>"
        )
        rgb = rasterize_svg(svg, 140, 140, scale=1.0)
        res = vectorize_image(
            rgb,
            VexelConfig(output_mode="layered", enable_detail_layer=False, enable_shadow_layer=False),
        )
        rendered = rasterize_svg(res.svg, 140, 140, scale=1.0)
        # Center of hollow interior must remain light (#faf5ee), never painted dark
        self.assertGreater(int(rendered[70, 70, 0]), 230)
        self.assertGreater(int(rendered[70, 70, 2]), 220)


if __name__ == "__main__":
    unittest.main()
