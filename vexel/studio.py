"""Local threaded HTTP server and API for Vexel Studio GUI."""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import socket
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import cv2
import numpy as np
from PIL import Image

from vexel import __version__
from vexel.color import rgb_to_hex, srgb_to_oklab
from vexel.config import VexelConfig
from vexel.pipeline import VectorizeResult, _decode_pil_to_rgb, _load_rgb_image, vectorize_image

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    _MEIPASS = Path(sys._MEIPASS)
    _STATIC_DIR = _MEIPASS / "vexel" / "static"
    _REPO_ROOT = _MEIPASS
else:
    _PACKAGE_DIR = Path(__file__).resolve().parent
    _STATIC_DIR = _PACKAGE_DIR / "static"
    _REPO_ROOT = _PACKAGE_DIR.parent

_ALLOWED_STATIC = {
    "styles.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
    "favicon.svg": "image/svg+xml; charset=utf-8",
}

_STAGE_LABELS = {
    "queued": "准备矢量化...",
    "preprocess": "图像预处理 / 本地 AI 画质增强...",
    "segment": "OKLab 色彩聚类与反杂边分割...",
    "planar": "构建平面共享边界图与亚像素松弛...",
    "curves": "角点识别与极简 G1 贝塞尔拟合...",
    "detail": "多尺度 Hessian 暗纹图案提取...",
    "svg": "装配 SVG 路径与分层结构...",
    "done": "矢量化完成",
    "error": "处理失败",
}

_PROGRESS_LOCK = threading.Lock()
_PROGRESS_STATE: dict[str, dict[str, Any]] = {}


def _set_progress(job_id: str | None, stage: str, pct: float) -> None:
    if not job_id:
        return
    with _PROGRESS_LOCK:
        _PROGRESS_STATE[job_id] = {
            "stage": stage,
            "label": _STAGE_LABELS.get(stage, stage),
            "pct": float(pct),
        }
        # Bound cache size cleanly
        if len(_PROGRESS_STATE) > 64:
            oldest = next(iter(_PROGRESS_STATE))
            _PROGRESS_STATE.pop(oldest, None)


def _get_progress(job_id: str) -> dict[str, Any]:
    with _PROGRESS_LOCK:
        return dict(
            _PROGRESS_STATE.get(
                job_id,
                {"stage": "queued", "label": _STAGE_LABELS["queued"], "pct": 0.0},
            )
        )


def _discover_samples(base_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Discover local sample images under benchmarks/assets and benchmarks/outputs/synthetic."""
    root = base_dir or _REPO_ROOT
    candidates: list[tuple[str, Path, str]] = []

    assets_dir = root / "benchmarks" / "assets"
    if assets_dir.is_dir():
        for p in sorted(assets_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                label = "Plum Seigaiha (黄金测试图)" if p.name == "plum_seigaiha.jpg" else p.stem
                candidates.append((f"asset_{p.stem}", p, label))

    syn_dir = root / "benchmarks" / "outputs" / "synthetic"
    if syn_dir.is_dir():
        for p in sorted(syn_dir.glob("*_in.png")):
            candidates.append((f"syn_{p.stem[:-3]}", p, f"示例 · {p.stem[:-3]}"))

    # Sort plum_seigaiha first
    candidates.sort(key=lambda item: (0 if item[1].name == "plum_seigaiha.jpg" else 1, item[0]))

    samples: dict[str, dict[str, Any]] = {}
    for sid, path, name in candidates:
        try:
            with Image.open(path) as im:
                w, h = im.size
        except OSError:
            continue
        samples[sid] = {
            "id": sid,
            "name": name,
            "filename": path.name,
            "width": int(w),
            "height": int(h),
            "url": f"/api/sample/{sid}",
            "path": path,
        }
    return samples


def _compute_quality_metrics(orig_rgb: np.ndarray, svg_text: str) -> tuple[float | None, float | None]:
    """Compute PSNR and SSIM via PyMuPDF rasterization when available."""
    try:
        import pymupdf
    except ImportError:
        return None, None

    h, w = orig_rgb.shape[:2]
    try:
        doc = pymupdf.open(stream=svg_text.encode("utf-8"), filetype="svg")
        try:
            page = doc[0]
            rw = max(float(page.rect.width), 1e-6)
            rh = max(float(page.rect.height), 1e-6)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(w / rw, h / rh), alpha=False)
            rendered = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                rendered = rendered[:, :, :3]
            if (pix.width, pix.height) != (w, h):
                rendered = cv2.resize(rendered, (w, h), interpolation=cv2.INTER_AREA)
        finally:
            doc.close()
    except Exception:
        return None, None

    diff = orig_rgb.astype(np.float64) - rendered.astype(np.float64)
    mse = float(np.mean(diff * diff))
    psnr = 99.0 if mse <= 1e-12 else float(10.0 * np.log10((255.0 * 255.0) / mse))

    ga = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gb = cv2.cvtColor(rendered, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(ga, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gb, (11, 11), 1.5)
    sig1_sq = cv2.GaussianBlur(ga * ga, (11, 11), 1.5) - mu1 * mu1
    sig2_sq = cv2.GaussianBlur(gb * gb, (11, 11), 1.5) - mu2 * mu2
    sig12 = cv2.GaussianBlur(ga * gb, (11, 11), 1.5) - mu1 * mu2
    num = (2.0 * mu1 * mu2 + c1) * (2.0 * sig12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (sig1_sq + sig2_sq + c2)
    ssim = float(np.mean(num / np.maximum(den, 1e-12)))
    return round(psnr, 2), round(ssim, 4)


def _extract_overlay(res: VectorizeResult) -> dict[str, list[list[float]]]:
    """Build compact deduplicated anchors and Bezier handles for live overlay rendering."""
    anchor_map: dict[tuple[float, float], int] = {}
    handles: list[list[float]] = []

    def _put_anchor(pt: np.ndarray, is_smooth: int) -> None:
        key = (round(float(pt[0]), 2), round(float(pt[1]), 2))
        prev = anchor_map.get(key)
        # Prefer showing C0 corner/junction (0) if any chain marks this point as sharp
        if prev is None or is_smooth == 0:
            anchor_map[key] = is_smooth

    for fc in res.graph.fitted_chains:
        if fc.is_canvas_border or not fc.segments:
            continue
        segs = fc.segments
        if not fc.is_closed:
            _put_anchor(segs[0].p0, 0)
        for i, seg in enumerate(segs):
            is_last = i == len(segs) - 1
            if is_last and not fc.is_closed:
                smooth_flag = 0
            else:
                smooth_flag = 1 if seg.smooth_end else 0
            _put_anchor(seg.p3, smooth_flag)
            if seg.kind == "C":
                x0, y0 = round(float(seg.p0[0]), 2), round(float(seg.p0[1]), 2)
                x1, y1 = round(float(seg.p1[0]), 2), round(float(seg.p1[1]), 2)
                x2, y2 = round(float(seg.p2[0]), 2), round(float(seg.p2[1]), 2)
                x3, y3 = round(float(seg.p3[0]), 2), round(float(seg.p3[1]), 2)
                handles.append([x0, y0, x1, y1])
                handles.append([x3, y3, x2, y2])

    anchors = [[x, y, float(s)] for (x, y), s in anchor_map.items()]
    return {"anchors": anchors, "handles": handles}


def _extract_palette(res: VectorizeResult) -> list[dict[str, Any]]:
    """Group regions into perceptual OKLab color swatches, sorted descending by area."""
    total_area = max(float(res.graph.width * res.graph.height), 1.0)
    by_hex: dict[str, tuple[np.ndarray, float, int]] = {}
    for reg in res.graph.regions:
        hx = rgb_to_hex(reg.color)
        if hx in by_hex:
            col, area_sum, cnt = by_hex[hx]
            by_hex[hx] = (col, area_sum + float(reg.area_1x), cnt + 1)
        else:
            by_hex[hx] = (reg.color.astype(np.float32), float(reg.area_1x), 1)

    # Sort descending by area and merge visually near-identical swatches (OKLab <= 0.038)
    ordered = sorted(by_hex.items(), key=lambda kv: -kv[1][1])
    groups: list[dict[str, Any]] = []
    group_ok: list[np.ndarray] = []

    for hx, (col_rgb, area_val, reg_cnt) in ordered:
        ok = srgb_to_oklab(col_rgb / 255.0)
        matched = -1
        best_d = 0.038
        for idx, g_ok in enumerate(group_ok):
            d = float(np.linalg.norm(ok - g_ok))
            if d <= best_d:
                best_d = d
                matched = idx
        if matched >= 0:
            g = groups[matched]
            g["area"] += area_val
            g["regions"] += reg_cnt
            g["hexes"].append(hx)
        else:
            group_ok.append(ok)
            groups.append({
                "hex": hx,
                "hexes": [hx],
                "area": area_val,
                "regions": reg_cnt,
            })

    return [
        {
            "hex": g["hex"],
            "hexes": g["hexes"],
            "area_pct": round(100.0 * g["area"] / total_area, 2),
            "regions": g["regions"],
        }
        for g in groups
    ]


def _parse_config(raw_cfg: dict[str, Any] | None) -> VexelConfig:
    """Safely parse and clamp user config JSON into a valid VexelConfig."""
    if not raw_cfg:
        return VexelConfig()
    preset = str(raw_cfg.get("preset", "default"))
    if preset not in {"default", "logo", "illustration", "bw"}:
        preset = "default"

    overrides: dict[str, Any] = {}
    float_bounds = {
        "upscale": (1.0, 4.0),
        "delta_e_macro": (0.02, 0.25),
        "corner_angle_deg": (15.0, 85.0),
        "curve_tol": (0.15, 3.0),
        "small_curve_tol": (0.15, 2.5),
        "line_tol": (0.10, 2.0),
        "circle_tol": (0.15, 2.5),
        "seam_stroke_width": (0.0, 1.5),
    }
    for key, (lo, hi) in float_bounds.items():
        if key in raw_cfg and raw_cfg[key] is not None:
            overrides[key] = float(np.clip(float(raw_cfg[key]), lo, hi))

    int_bounds = {
        "max_colors": (2, 48),
        "min_region_area": (2, 200),
        "micro_feature_min_area": (1, 64),
    }
    for key, (lo, hi) in int_bounds.items():
        if key in raw_cfg and raw_cfg[key] is not None:
            overrides[key] = int(np.clip(int(raw_cfg[key]), lo, hi))

    if "enable_detail_layer" in raw_cfg:
        overrides["enable_detail_layer"] = bool(raw_cfg["enable_detail_layer"])
    if "enable_shadow_layer" in raw_cfg:
        overrides["enable_shadow_layer"] = bool(raw_cfg["enable_shadow_layer"])
    if "monochrome" in raw_cfg:
        overrides["monochrome"] = bool(raw_cfg["monochrome"])
    if raw_cfg.get("output_mode") in {"layered", "planar"}:
        overrides["output_mode"] = str(raw_cfg["output_mode"])
    if raw_cfg.get("group_by") in {"layer", "color"}:
        overrides["group_by"] = str(raw_cfg["group_by"])
    if raw_cfg.get("denoise_mode") in {"classical", "onnx_denoise", "onnx_sr", "onnx"}:
        overrides["denoise_mode"] = str(raw_cfg["denoise_mode"])

    if isinstance(raw_cfg.get("pinned_colors"), list):
        pinned: list[tuple[int, int, int]] = []
        for item in raw_cfg["pinned_colors"][:16]:
            if isinstance(item, str) and item.lstrip("#") and len(item.lstrip("#")) == 6:
                s = item.lstrip("#")
                try:
                    pinned.append((int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)))
                except ValueError:
                    continue
            elif isinstance(item, (list, tuple)) and len(item) >= 3:
                pinned.append((
                    int(np.clip(int(item[0]), 0, 255)),
                    int(np.clip(int(item[1]), 0, 255)),
                    int(np.clip(int(item[2]), 0, 255)),
                ))
        overrides["pinned_colors"] = tuple(pinned)

    if isinstance(raw_cfg.get("color_merges"), list):
        merges: list[tuple[str, str]] = []
        for pair in raw_cfg["color_merges"][:64]:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                merges.append((str(pair[0]), str(pair[1])))
        overrides["color_merges"] = tuple(merges)

    # Keep small_curve_tol scaled sensibly with curve_tol unless explicitly overridden
    if "curve_tol" in overrides and "small_curve_tol" not in overrides:
        overrides["small_curve_tol"] = float(np.clip(overrides["curve_tol"] * 0.58, 0.20, 1.5))

    return VexelConfig.from_preset(preset, **overrides)


def _decode_image_base64(data_str: str) -> np.ndarray:
    if "," in data_str and data_str.lstrip().startswith("data:"):
        data_str = data_str.split(",", 1)[1]
    raw_bytes = base64.b64decode(data_str)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        return _decode_pil_to_rgb(im)


class StudioHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving Vexel Studio UI and local vectorization API."""

    server_version = f"VexelStudio/{__version__}"
    repo_root: Path = _REPO_ROOT

    def log_message(self, format: str, *args: object) -> None:
        # Suppress noisy per-request stderr logs during tests and normal UI polling
        return

    def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(code, raw, "application/json; charset=utf-8")

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)

        if path == "/" or path == "/index.html":
            index_path = _STATIC_DIR / "index.html"
            if not index_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "index.html not found"})
                return
            self._send_bytes(HTTPStatus.OK, index_path.read_bytes(), "text/html; charset=utf-8")
            return

        if path.startswith("/static/"):
            rel = path[len("/static/") :]
            if rel not in _ALLOWED_STATIC:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static resource not found"})
                return
            target = (_STATIC_DIR / rel).resolve()
            if target.parent != _STATIC_DIR.resolve() or not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static resource missing"})
                return
            self._send_bytes(HTTPStatus.OK, target.read_bytes(), _ALLOWED_STATIC[rel])
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "version": __version__})
            return

        if path == "/api/models":
            from vexel.neural import get_neural_status

            self._send_json(HTTPStatus.OK, get_neural_status())
            return

        if path == "/api/samples":
            samples = _discover_samples(self.repo_root)
            items = [
                {
                    "id": v["id"],
                    "name": v["name"],
                    "filename": v["filename"],
                    "width": v["width"],
                    "height": v["height"],
                    "url": v["url"],
                }
                for v in samples.values()
            ]
            self._send_json(HTTPStatus.OK, {"samples": items})
            return

        if path.startswith("/api/sample/"):
            sid = path[len("/api/sample/") :]
            samples = _discover_samples(self.repo_root)
            info = samples.get(sid)
            if info is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown sample '{sid}'"})
                return
            fpath: Path = info["path"]
            mime, _ = mimetypes.guess_type(fpath.name)
            self._send_bytes(HTTPStatus.OK, fpath.read_bytes(), mime or "application/octet-stream")
            return

        if path.startswith("/api/progress/"):
            job_id = path[len("/api/progress/") :]
            self._send_json(HTTPStatus.OK, _get_progress(job_id))
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path != "/api/trace":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return
        if length <= 0 or length > 64 * 1024 * 1024:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid request payload size"})
            return

        try:
            body = self.rfile.read(length)
            req = json.loads(body.decode("utf-8"))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
            return

        job_id = req.get("job_id")
        if job_id is not None:
            job_id = str(job_id)
            _set_progress(job_id, "queued", 0.02)

        try:
            if req.get("image_base64"):
                rgb = _decode_image_base64(str(req["image_base64"]))
            elif req.get("sample_id"):
                sid = str(req["sample_id"])
                samples = _discover_samples(self.repo_root)
                info = samples.get(sid)
                if info is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown sample_id '{sid}'"})
                    return
                rgb = _load_rgb_image(info["path"])
            else:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide image_base64 or sample_id"})
                return

            cfg = _parse_config(req.get("config"))
            res = vectorize_image(
                rgb,
                config=cfg,
                progress_cb=(lambda stg, pct: _set_progress(job_id, stg, pct)) if job_id else None,
            )
            psnr, ssim = _compute_quality_metrics(rgb, res.svg)
            st = res.stats
            detail_color = rgb_to_hex(res.detail_layers[0].color) if res.detail_layers else None

            payload = {
                "svg": res.svg,
                "width": res.graph.width,
                "height": res.graph.height,
                "stats": {
                    "macro_paths": st.macro_paths,
                    "detail_paths": st.detail_paths,
                    "shadow_paths": st.shadow_paths,
                    "total_anchors": st.total_anchors,
                    "total_segments": st.total_segments,
                    "circle_count": st.circle_count,
                    "ellipse_count": st.ellipse_count,
                    "svg_bytes": st.svg_bytes,
                    "svg_kib": round(st.svg_bytes / 1024.0, 2),
                    "sliver_count": st.sliver_count,
                    "psnr": psnr,
                    "ssim": ssim,
                },
                "timings": {k: round(v, 3) for k, v in res.timings.items()},
                "palette": _extract_palette(res),
                "overlay": _extract_overlay(res),
                "detail_stroke_color": detail_color,
            }
            self._send_json(HTTPStatus.OK, payload)
        except Exception as exc:
            _set_progress(job_id, "error", 1.0)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def create_studio_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    repo_root: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer for Vexel Studio."""

    class _BoundHandler(StudioHandler):
        pass

    _BoundHandler.repo_root = repo_root or _REPO_ROOT
    return ThreadingHTTPServer((host, port), _BoundHandler)


def _find_available_port(host: str, start_port: int, max_tries: int = 20) -> int:
    if start_port == 0:
        return 0
    for offset in range(max_tries):
        cand = start_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, cand))
                return cand
            except OSError:
                continue
    return 0


def run_studio(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Launch Vexel Studio HTTP server locally and optionally open default browser."""
    chosen_port = _find_available_port(host, port)
    server = create_studio_server(host=host, port=chosen_port)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"Vexel Studio v{__version__} running locally at {url}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Vexel Studio...")
    finally:
        server.server_close()
