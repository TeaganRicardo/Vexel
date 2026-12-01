"""Local GPU/CPU ONNX neural preprocessing (inkvec-denoiser-001 & RealESRGAN anime 4x SR)."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

DENOISER_FILENAME = "restorer.onnx"
SR_FILENAME = "RealESRGAN_x4plus_anime_6B.onnx"

_LOCK = threading.Lock()
_SESSIONS: dict[str, tuple[Any, str]] = {}


def _candidate_model_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("VEXEL_MODELS_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir))

    if getattr(sys, "frozen", False):
        dirs.append(Path(sys.executable).resolve().parent / "models")
        if hasattr(sys, "_MEIPASS"):
            dirs.append(Path(sys._MEIPASS) / "models")
    else:
        dirs.append(Path(__file__).resolve().parent.parent / "models")

    dirs.append(Path.home() / ".cache" / "vexel" / "models")
    return dirs


def find_model_path(filename: str) -> Path | None:
    """Locate an ONNX model file across standard local Vexel directories."""
    for base in _candidate_model_dirs():
        cand = base / filename
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def _import_ort() -> Any | None:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
        return ort
    except ImportError:
        return None


def _provider_label(providers: list[str]) -> str:
    if "DmlExecutionProvider" in providers:
        return "DirectML GPU"
    if "CUDAExecutionProvider" in providers:
        return "CUDA GPU"
    if "CPUExecutionProvider" in providers:
        return "CPU"
    return "Unavailable"


def get_neural_status() -> dict[str, Any]:
    """Inspect ONNX Runtime provider availability and discovered local model weights."""
    ort = _import_ort()
    providers = list(ort.get_available_providers()) if ort is not None else []
    den_path = find_model_path(DENOISER_FILENAME)
    sr_path = find_model_path(SR_FILENAME)
    gpu_accel = any(p in providers for p in ("DmlExecutionProvider", "CUDAExecutionProvider"))
    default_dir = _candidate_model_dirs()[0]
    return {
        "ort_available": ort is not None,
        "providers": providers,
        "gpu_accelerated": gpu_accel,
        "provider_label": _provider_label(providers),
        "models": {
            "denoiser": den_path is not None,
            "sr": sr_path is not None,
        },
        "models_dir": str((den_path or sr_path).parent if (den_path or sr_path) else default_dir),
    }


def _get_session(filename: str) -> tuple[Any, str]:
    with _LOCK:
        cached = _SESSIONS.get(filename)
        if cached is not None:
            return cached

        ort = _import_ort()
        if ort is None:
            raise RuntimeError(
                "onnxruntime is not installed. Install onnxruntime-directml (Windows GPU) or onnxruntime."
            )

        model_path = find_model_path(filename)
        if model_path is None:
            searched = ", ".join(str(d) for d in _candidate_model_dirs())
            raise FileNotFoundError(
                f"Local ONNX model '{filename}' not found. Searched: {searched}"
            )

        avail = list(ort.get_available_providers())
        preferred = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        if not preferred:
            preferred = ["CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # DirectML recommends disabling mem pattern and using sequential execution on dynamic tile shapes
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        try:
            sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=preferred)
        except Exception:
            if preferred == ["CPUExecutionProvider"]:
                raise
            sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

        active = sess.get_providers()
        label = _provider_label(active)
        _SESSIONS[filename] = (sess, label)
        return sess, label


def _tile_positions(dim: int, tile: int, overlap: int) -> list[tuple[int, int]]:
    if dim <= tile:
        return [(0, dim)]
    stride = max(16, tile - overlap)
    starts = list(range(0, max(1, dim - tile + 1), stride))
    if starts[-1] + tile < dim:
        starts.append(dim - tile)
    # Deduplicate while preserving ascending order
    out: list[tuple[int, int]] = []
    for s in starts:
        pair = (s, min(dim, s + tile))
        if not out or out[-1] != pair:
            out.append(pair)
    return out


def _feather_weight(h_t: int, w_t: int, y0: int, y1: int, x0: int, x1: int, h: int, w: int, ov: int) -> np.ndarray:
    wy = np.ones(h_t, dtype=np.float32)
    wx = np.ones(w_t, dtype=np.float32)
    if ov > 0:
        ramp = np.linspace(0.05, 1.0, ov, dtype=np.float32)
        if y0 > 0:
            n = min(ov, h_t)
            wy[:n] = np.minimum(wy[:n], ramp[:n])
        if y1 < h:
            n = min(ov, h_t)
            wy[-n:] = np.minimum(wy[-n:], ramp[:n][::-1])
        if x0 > 0:
            n = min(ov, w_t)
            wx[:n] = np.minimum(wx[:n], ramp[:n])
        if x1 < w:
            n = min(ov, w_t)
            wx[-n:] = np.minimum(wx[-n:], ramp[:n][::-1])
    return (wy[:, None] * wx[None, :])[:, :, None]


def run_neural_denoise(
    rgb: np.ndarray,
    tile_size: int = 256,
    overlap: int = 32,
) -> np.ndarray:
    """Restore JPEG/WebP compression damage via Logolabs inkvec-denoiser-001 (restorer.onnx)."""
    sess, _ = _get_session(DENOISER_FILENAME)
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    h, w = rgb.shape[:2]
    src = rgb.astype(np.float32) / 255.0
    acc = np.zeros((h, w, 3), dtype=np.float32)
    wsum = np.zeros((h, w, 1), dtype=np.float32)

    ys = _tile_positions(h, tile_size, overlap)
    xs = _tile_positions(w, tile_size, overlap)
    mult = 16

    for y0, y1 in ys:
        th = y1 - y0
        ph = -(-th // mult) * mult
        for x0, x1 in xs:
            tw = x1 - x0
            pw = -(-tw // mult) * mult
            patch = src[y0:y1, x0:x1]
            if ph != th or pw != tw:
                patch = np.pad(patch, ((0, ph - th), (0, pw - tw), (0, 0)), mode="edge")
            inp = patch.transpose(2, 0, 1)[None].astype(np.float32)
            (pred,) = sess.run([out_name], {in_name: inp})
            tile_out = pred[0].transpose(1, 2, 0)[:th, :tw]
            wt = _feather_weight(th, tw, y0, y1, x0, x1, h, w, overlap)
            acc[y0:y1, x0:x1] += tile_out * wt
            wsum[y0:y1, x0:x1] += wt

    out = acc / np.maximum(wsum, 1e-6)
    # Apply inkvec-denoiser's documented quantization & extreme snap post-processing
    out = np.round(np.clip(out, 0.0, 1.0) * 255.0) / 255.0
    snap_lvl = 6.0 / 255.0
    snap_hi = np.all(out >= 1.0 - snap_lvl, axis=-1, keepdims=True)
    snap_lo = np.all(out <= snap_lvl, axis=-1, keepdims=True)
    out = np.where(snap_hi, 1.0, np.where(snap_lo, 0.0, out))
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def run_neural_sr_x4(
    rgb: np.ndarray,
    tile_size: int = 256,
    overlap: int = 24,
) -> np.ndarray:
    """4x flat-art/illustration super-resolution via RealESRGAN_x4plus_anime_6B.onnx."""
    sess, _ = _get_session(SR_FILENAME)
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    h, w = rgb.shape[:2]
    scale = 4
    out_h, out_w = h * scale, w * scale
    src = rgb.astype(np.float32) / 255.0
    acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
    wsum = np.zeros((out_h, out_w, 1), dtype=np.float32)

    ys = _tile_positions(h, tile_size, overlap)
    xs = _tile_positions(w, tile_size, overlap)
    mult = 8

    for y0, y1 in ys:
        th = y1 - y0
        ph = -(-th // mult) * mult
        for x0, x1 in xs:
            tw = x1 - x0
            pw = -(-tw // mult) * mult
            patch = src[y0:y1, x0:x1]
            if ph != th or pw != tw:
                patch = np.pad(patch, ((0, ph - th), (0, pw - tw), (0, 0)), mode="edge")
            inp = patch.transpose(2, 0, 1)[None].astype(np.float32)
            (pred,) = sess.run([out_name], {in_name: inp})
            tile_out = np.clip(pred[0].transpose(1, 2, 0)[: th * scale, : tw * scale], 0.0, 1.0)
            wt = _feather_weight(
                th * scale,
                tw * scale,
                y0 * scale,
                y1 * scale,
                x0 * scale,
                x1 * scale,
                out_h,
                out_w,
                overlap * scale,
            )
            acc[y0 * scale : y1 * scale, x0 * scale : x1 * scale] += tile_out * wt
            wsum[y0 * scale : y1 * scale, x0 * scale : x1 * scale] += wt

    out = acc / np.maximum(wsum, 1e-6)
    return np.clip(np.rint(np.clip(out, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
