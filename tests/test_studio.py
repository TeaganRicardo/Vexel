"""Integration tests for the Vexel Studio local HTTP server and API."""

from __future__ import annotations

import base64
import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

from vexel.studio import create_studio_server


class TestVexelStudioServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_studio_server(host="127.0.0.1", port=0, repo_root=Path.cwd())
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def _get(self, path: str) -> tuple[int, str, bytes]:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()

    def test_static_routes_and_traversal_block(self) -> None:
        code, ct, body = self._get("/")
        self.assertEqual(code, 200)
        self.assertIn("text/html", ct)
        self.assertIn("Vexel Studio", body.decode("utf-8"))

        for asset, expected_ct in (
            ("/static/styles.css", "text/css"),
            ("/static/app.js", "application/javascript"),
            ("/static/favicon.svg", "image/svg+xml"),
        ):
            c, act, abody = self._get(asset)
            self.assertEqual(c, 200)
            self.assertIn(expected_ct, act)
            self.assertGreater(len(abody), 50)

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"{self.base_url}/static/../../pyproject.toml", timeout=5)
        self.assertEqual(ctx.exception.code, 404)
        ctx.exception.close()

    def test_health_and_samples(self) -> None:
        code, _, body = self._get("/api/health")
        self.assertEqual(code, 200)
        health = json.loads(body.decode("utf-8"))
        self.assertEqual(health["status"], "ok")

        code_m, _, mbody = self._get("/api/models")
        self.assertEqual(code_m, 200)
        models_info = json.loads(mbody.decode("utf-8"))
        self.assertIn("ort_available", models_info)
        self.assertIn("models", models_info)

        code, _, sbody = self._get("/api/samples")
        self.assertEqual(code, 200)
        samples = json.loads(sbody.decode("utf-8"))["samples"]
        self.assertGreaterEqual(len(samples), 1)
        self.assertEqual(samples[0]["filename"], "plum_seigaiha.jpg")

        sc, sct, sbytes = self._get(samples[0]["url"])
        self.assertEqual(sc, 200)
        self.assertIn("image/", sct)
        self.assertGreater(len(sbytes), 1000)

    def test_trace_base64_and_progress(self) -> None:
        im = Image.new("RGB", (120, 80), (245, 240, 230))
        draw = ImageDraw.Draw(im)
        draw.ellipse([25, 15, 75, 65], fill=(210, 48, 46))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        req_data = json.dumps(
            {
                "job_id": "test_job_1",
                "image_base64": b64,
                "config": {"preset": "logo", "enable_detail_layer": False},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/trace",
            data=req_data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            self.assertEqual(resp.status, 200)
            out = json.loads(resp.read().decode("utf-8"))

        self.assertIn("<svg", out["svg"])
        self.assertEqual(out["width"], 120)
        self.assertEqual(out["height"], 80)
        self.assertGreaterEqual(out["stats"]["macro_paths"], 2)
        self.assertEqual(out["stats"]["sliver_count"], 0)
        self.assertGreaterEqual(len(out["palette"]), 2)
        self.assertIn("anchors", out["overlay"])
        self.assertIn("handles", out["overlay"])
        self.assertGreater(len(out["overlay"]["anchors"]), 0)

        _, _, pbody = self._get("/api/progress/test_job_1")
        prog = json.loads(pbody.decode("utf-8"))
        self.assertEqual(prog["stage"], "done")
        self.assertAlmostEqual(prog["pct"], 1.0)

    def test_trace_color_merges_pinned_and_group_by(self) -> None:
        im = Image.new("RGB", (120, 80), (245, 240, 230))
        draw = ImageDraw.Draw(im)
        draw.rectangle([40, 0, 80, 80], fill=(210, 48, 46))
        draw.rectangle([80, 0, 120, 80], fill=(165, 36, 34))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        req_data = json.dumps(
            {
                "image_base64": b64,
                "config": {
                    "upscale": 1.0,
                    "delta_e_macro": 0.04,
                    "enable_detail_layer": False,
                    "group_by": "color",
                    "pinned_colors": [[210, 48, 46]],
                    "color_merges": [["#a52422", "#d2302e"]],
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/trace",
            data=req_data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            self.assertEqual(resp.status, 200)
            out = json.loads(resp.read().decode("utf-8"))

        self.assertEqual(out["stats"]["macro_paths"], 2)
        self.assertIn('<g data-color="#d2302e">', out["svg"])
        self.assertIn("shadow_paths", out["stats"])

    def test_trace_bw_preset_and_two_color_cap(self) -> None:
        im = Image.new("RGB", (120, 90), (248, 242, 232))
        draw = ImageDraw.Draw(im)
        draw.rectangle([40, 0, 80, 90], fill=(210, 48, 46))
        draw.rectangle([80, 0, 120, 90], fill=(35, 85, 165))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        for cfg_payload, max_expected in (
            ({"preset": "bw"}, 2),
            ({"max_colors": 2, "delta_e_macro": 0.14, "enable_detail_layer": False}, 2),
        ):
            req_data = json.dumps({"image_base64": b64, "config": cfg_payload}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/api/trace",
                data=req_data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                self.assertEqual(resp.status, 200)
                out = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(len(out["palette"]), max_expected)
            if cfg_payload.get("preset") == "bw":
                self.assertEqual({sw["hex"] for sw in out["palette"]}, {"#000000", "#ffffff"})


if __name__ == "__main__":
    unittest.main()
