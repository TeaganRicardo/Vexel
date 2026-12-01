"""Preprocessing stage: edge-preserving denoising, anti-ringing upsampling, and local GPU ONNX enhancement."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from vexel.config import VexelConfig


@dataclass(slots=True)
class PreprocessResult:
    """Processed image buffers at native 1x and macro segmentation scales."""

    raw_rgb: np.ndarray       # H x W x 3 uint8 (always preserved unmodified for detail extraction)
    denoised_rgb: np.ndarray  # H x W x 3 uint8
    macro_rgb: np.ndarray     # Hs x Ws x 3 uint8
    upscale: float


def _resize_sr_to_target(sr_4x: np.ndarray, ws: int, hs: int) -> np.ndarray:
    sh, sw = sr_4x.shape[:2]
    if (sw, sh) == (ws, hs):
        return sr_4x
    interp = cv2.INTER_AREA if (ws < sw or hs < sh) else cv2.INTER_CUBIC
    return cv2.resize(sr_4x, (ws, hs), interpolation=interp)


def _classical_upsample(denoised: np.ndarray, upscale: float) -> tuple[np.ndarray, float]:
    h, w = denoised.shape[:2]
    if upscale <= 1.0 + 1e-6:
        return denoised.copy(), 1.0

    ws = max(1, int(round(w * upscale)))
    hs = max(1, int(round(h * upscale)))
    up = cv2.resize(denoised, (ws, hs), interpolation=cv2.INTER_LANCZOS4)

    # Clamped unsharp mask: sharpens edge ramps without introducing Gibbs ringing.
    up_f = up.astype(np.float32)
    blur = cv2.GaussianBlur(up_f, (0, 0), sigmaX=1.0)
    sharp = up_f + 0.35 * (up_f - blur)
    k3 = np.ones((3, 3), dtype=np.uint8)
    local_min = cv2.erode(up_f, k3)
    local_max = cv2.dilate(up_f, k3)
    macro_rgb = np.clip(np.rint(np.clip(sharp, local_min, local_max)), 0, 255).astype(np.uint8)
    return macro_rgb, float(ws) / float(w)


class Preprocessor:
    """Edge-preserving preprocessor supporting classical and local ONNX neural modes."""

    def process(self, rgb: np.ndarray, config: VexelConfig) -> PreprocessResult:
        """Prepare native and upscaled buffers from an input RGB uint8 image."""
        raw = np.asarray(rgb)
        if raw.ndim != 3 or raw.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB image, got shape {raw.shape}")
        if raw.dtype != np.uint8:
            raw = np.clip(np.rint(raw), 0, 255).astype(np.uint8)

        h, w = raw.shape[:2]
        upscale = float(config.upscale)
        ws = max(1, int(round(w * upscale)))
        hs = max(1, int(round(h * upscale)))

        if config.denoise_mode == "onnx_denoise":
            from vexel.neural import run_neural_denoise

            denoised = run_neural_denoise(raw)
            macro_rgb, actual_scale = _classical_upsample(denoised, upscale)
            return PreprocessResult(
                raw_rgb=raw,
                denoised_rgb=denoised,
                macro_rgb=macro_rgb,
                upscale=actual_scale,
            )

        if config.denoise_mode == "onnx_sr":
            from vexel.neural import run_neural_sr_x4

            sr_4x = run_neural_sr_x4(raw)
            denoised = cv2.resize(sr_4x, (w, h), interpolation=cv2.INTER_AREA)
            if upscale <= 1.0 + 1e-6:
                macro_rgb = denoised.copy()
                actual_scale = 1.0
            else:
                macro_rgb = _resize_sr_to_target(sr_4x, ws, hs)
                actual_scale = float(ws) / float(w)
            return PreprocessResult(
                raw_rgb=raw,
                denoised_rgb=denoised,
                macro_rgb=macro_rgb,
                upscale=actual_scale,
            )

        if config.denoise_mode == "onnx":
            from vexel.neural import run_neural_denoise, run_neural_sr_x4

            denoised = run_neural_denoise(raw)
            if upscale <= 1.0 + 1e-6:
                return PreprocessResult(
                    raw_rgb=raw,
                    denoised_rgb=denoised,
                    macro_rgb=denoised.copy(),
                    upscale=1.0,
                )
            sr_4x = run_neural_sr_x4(denoised)
            macro_rgb = _resize_sr_to_target(sr_4x, ws, hs)
            return PreprocessResult(
                raw_rgb=raw,
                denoised_rgb=denoised,
                macro_rgb=macro_rgb,
                upscale=float(ws) / float(w),
            )

        # Classical edge-preserving bilateral filter: smooths 8x8 JPEG plateau noise
        # while keeping thin high-contrast features (stamens, twigs, petals) crisp.
        denoised = cv2.bilateralFilter(raw, d=5, sigmaColor=14.0, sigmaSpace=1.4)
        macro_rgb, actual_scale = _classical_upsample(denoised, upscale)
        return PreprocessResult(
            raw_rgb=raw,
            denoised_rgb=denoised,
            macro_rgb=macro_rgb,
            upscale=actual_scale,
        )
