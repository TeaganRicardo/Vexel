"""Unit and integration tests for local GPU/CPU ONNX neural preprocessing (M3)."""

from __future__ import annotations

import unittest

import numpy as np

from benchmarks.evaluate import compute_psnr, rasterize_svg
from benchmarks.synthetic import _svg_wave_panel, degrade_image
from vexel import VexelConfig, vectorize_image
from vexel.neural import get_neural_status, run_neural_denoise, run_neural_sr_x4


class TestVexelNeural(unittest.TestCase):
    def test_neural_status_and_models_discovered(self) -> None:
        st = get_neural_status()
        self.assertIn("ort_available", st)
        self.assertIn("models", st)
        self.assertTrue(st["ort_available"])
        self.assertTrue(st["models"]["denoiser"])
        self.assertTrue(st["models"]["sr"])

    def test_tiled_denoise_and_sr_preserve_colors_and_dimensions(self) -> None:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="127" height="95" viewBox="0 0 127 95">'
            '<rect width="127" height="95" fill="#fdf4eb"/>'
            '<rect x="55" y="0" width="72" height="95" fill="#d2302f"/>'
            '<circle cx="45" cy="48" r="22" fill="#d6ac77"/>'
            '<line x1="20" y1="48" x2="90" y2="48" stroke="#c98f57" stroke-width="1.5"/>'
            "</svg>"
        )
        gt = rasterize_svg(svg, 127, 95, scale=1.0)
        degraded = degrade_image(gt, "jpeg75")

        den = run_neural_denoise(degraded, tile_size=96, overlap=16)
        self.assertEqual(den.shape, (95, 127, 3))
        self.assertEqual(den.dtype, np.uint8)
        self.assertGreaterEqual(compute_psnr(gt, den), 28.0)

        sr = run_neural_sr_x4(degraded, tile_size=96, overlap=16)
        self.assertEqual(sr.shape, (95 * 4, 127 * 4, 3))
        self.assertEqual(sr.dtype, np.uint8)
        # Verify red background stays red (not blue-swapped!)
        self.assertGreater(float(sr[10, -20, 0]), 180.0)
        self.assertLess(float(sr[10, -20, 2]), 90.0)

    def test_end_to_end_neural_sr_vectorization(self) -> None:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="120" viewBox="0 0 160 120">'
            '<rect width="160" height="120" fill="#f8f6f2"/>'
            '<circle cx="80" cy="60" r="34" fill="#d2302f"/>'
            '<circle cx="80" cy="60" r="14" fill="#fdf4eb"/>'
            "</svg>"
        )
        gt = rasterize_svg(svg, 160, 120, scale=1.0)
        noisy = degrade_image(gt, "jpeg75")

        res = vectorize_image(
            noisy,
            VexelConfig(denoise_mode="onnx_sr", upscale=2.0, enable_detail_layer=False),
        )
        self.assertIn("<svg", res.svg)
        self.assertEqual(res.stats.sliver_count, 0)
        rendered = rasterize_svg(res.svg, 160, 120, scale=1.0)
        self.assertGreaterEqual(compute_psnr(gt, rendered), 31.0)

    def test_wave_panel_onnx_sr_no_spurious_circle_or_seam_sliver(self) -> None:
        gt = rasterize_svg(_svg_wave_panel(), 512, 288, scale=1.0)
        noisy = degrade_image(gt, "jpeg75")
        res = vectorize_image(noisy, VexelConfig(denoise_mode="onnx_sr", upscale=3.0))
        self.assertEqual(res.stats.circle_count, 0)
        self.assertEqual(res.stats.ellipse_count, 0)
        self.assertLessEqual(res.stats.macro_paths, 4)
        self.assertLessEqual(res.stats.sliver_count, 1)
        # Ensure no S-curve overshoot dark-red sliver or giant >35 px^2 nested blob exists
        nested = [r for r in res.graph.regions if r.depth > 0]
        self.assertTrue(all(r.area_1x < 35.0 for r in nested))
        dark_overshoots = [r for r in res.graph.regions if r.area_1x < 1000.0 and int(r.color[0]) < 195]
        self.assertEqual(dark_overshoots, [])
        rendered = rasterize_svg(res.svg, 512, 288, scale=1.0)
        self.assertGreaterEqual(compute_psnr(gt, rendered), 34.0)


if __name__ == "__main__":
    unittest.main()
