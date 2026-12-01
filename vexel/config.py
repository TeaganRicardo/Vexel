"""Configuration and presets for the Vexel vectorization pipeline."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(slots=True)
class VexelConfig:
    """Pipeline configuration parameters (geometric tolerances are in 1x input pixels)."""

    # Preprocessing
    upscale: float = 2.0
    denoise_mode: str = "classical"  # "classical" | "onnx_denoise" | "onnx_sr" | "onnx"

    # Macro palette & segmentation
    delta_e_macro: float = 0.065
    max_colors: int = 24
    monochrome: bool = False
    min_region_area: int = 14
    micro_feature_min_area: int = 4
    grad_interior_percentile: float = 45.0
    pinned_colors: tuple[tuple[int, int, int], ...] = ()
    color_merges: tuple[tuple[str, str], ...] = ()

    # Planar graph & subpixel relaxation
    subpixel_shift_max: float = 0.65
    taubin_iters: int = 8
    long_edge_len: float = 120.0
    long_edge_taubin_iters: int = 16
    long_edge_shift_max: float = 0.85

    # Corner detection & curve fitting
    corner_angle_deg: float = 44.0
    line_tol: float = 0.45
    curve_tol: float = 0.85
    small_curve_tol: float = 0.50
    circle_tol: float = 0.65

    # Subtle detail / watermark extraction & translucent shadows
    enable_detail_layer: bool = True
    detail_min_region_area: int = 4000
    enable_shadow_layer: bool = True

    # SVG output
    output_mode: str = "layered"  # "layered" | "planar"
    group_by: str = "layer"       # "layer" | "color"
    seam_stroke_width: float = 0.25

    def validate(self) -> None:
        """Validate configuration bounds."""
        if self.upscale < 1.0 or self.upscale > 4.0:
            raise ValueError(f"upscale must be in [1.0, 4.0], got {self.upscale}")
        if self.denoise_mode not in {"classical", "onnx", "onnx_denoise", "onnx_sr"}:
            raise ValueError(f"Unsupported denoise_mode: {self.denoise_mode}")
        if self.output_mode not in {"layered", "planar"}:
            raise ValueError(f"Unsupported output_mode: {self.output_mode}")
        if self.group_by not in {"layer", "color"}:
            raise ValueError(f"Unsupported group_by: {self.group_by}")
        if self.max_colors < 2:
            raise ValueError(f"max_colors must be >= 2, got {self.max_colors}")

    @classmethod
    def from_preset(cls, preset: str = "default", **overrides: object) -> "VexelConfig":
        """Create a config from a named preset with optional field overrides."""
        presets = {
            "default": cls(),
            "logo": cls(
                upscale=2.0,
                delta_e_macro=0.075,
                max_colors=16,
                min_region_area=18,
                corner_angle_deg=38.0,
                line_tol=0.35,
                curve_tol=0.65,
                small_curve_tol=0.40,
                enable_detail_layer=False,
            ),
            "illustration": cls(
                upscale=2.0,
                delta_e_macro=0.055,
                max_colors=32,
                min_region_area=10,
                micro_feature_min_area=3,
                corner_angle_deg=44.0,
                line_tol=0.45,
                curve_tol=0.80,
                small_curve_tol=0.45,
                enable_detail_layer=True,
            ),
            "bw": cls(
                upscale=2.0,
                delta_e_macro=0.18,
                max_colors=2,
                monochrome=True,
                min_region_area=12,
                micro_feature_min_area=4,
                corner_angle_deg=42.0,
                line_tol=0.40,
                curve_tol=0.70,
                small_curve_tol=0.42,
                enable_detail_layer=False,
                enable_shadow_layer=False,
                group_by="color",
            ),
        }
        if preset not in presets:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {sorted(presets)}")
        cfg = presets[preset]
        if overrides:
            cfg = replace(cfg, **overrides)
        cfg.validate()
        return cfg
