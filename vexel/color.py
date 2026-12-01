"""Perceptual OKLab color space conversions and distance utilities."""

from __future__ import annotations

import numpy as np


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB array (..., 3) in uint8 [0..255] or float [0..1] to OKLab float32."""
    arr = np.asarray(rgb)
    if np.issubdtype(arr.dtype, np.integer):
        f = arr.astype(np.float32) / 255.0
    else:
        f = arr.astype(np.float32)

    lin = _srgb_to_linear(f)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = np.cbrt(np.maximum(l, 0.0))
    m_ = np.cbrt(np.maximum(m, 0.0))
    s_ = np.cbrt(np.maximum(s, 0.0))

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_out = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_

    return np.stack([L, a, b_out], axis=-1).astype(np.float32)


def oklab_to_srgb(oklab: np.ndarray, as_uint8: bool = False) -> np.ndarray:
    """Convert OKLab float array (..., 3) back to sRGB float32 [0..1] or uint8 [0..255]."""
    lab = np.asarray(oklab, dtype=np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_

    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_out = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    srgb = _linear_to_srgb(np.stack([r, g, b_out], axis=-1))
    if as_uint8:
        return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def oklab_distance(c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Euclidean distance in OKLab space."""
    diff = np.asarray(c1, dtype=np.float32) - np.asarray(c2, dtype=np.float32)
    return np.linalg.norm(diff, axis=-1)


def rgb_to_hex(rgb: np.ndarray | tuple[int, int, int]) -> str:
    """Format an RGB triplet [0..255] as #rrggbb."""
    r, g, b = (int(np.clip(round(float(v)), 0, 255)) for v in rgb[:3])
    return f"#{r:02x}{g:02x}{b:02x}"
