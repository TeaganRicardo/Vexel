"""Vexel: High-fidelity local raster-to-SVG vectorization engine."""

from vexel.config import VexelConfig
from vexel.pipeline import VectorizeResult, vectorize_file, vectorize_image

__all__ = ["VexelConfig", "VectorizeResult", "vectorize_image", "vectorize_file"]
__version__ = "0.4.0"
