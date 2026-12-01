# Vexel Architecture Specification

## 1. Problem Analysis & Golden Acceptance Target (`plum_seigaiha.jpg`)

Conventional vectorizers (Potrace stacking, naive K-means tracing, or thresholded edge tracers) fail systematically on real-world low-resolution or JPEG-compressed artwork such as `benchmarks/assets/plum_seigaiha.jpg` (`1024 x 576` RGB):

1. **Boundary Fringe & Jagged Transitions**:
   - The diagonal S-curve separating cream (`[253, 244, 235]`) and red (`[211, 48, 46]`) spans a 5–6 px transition zone caused by anti-aliasing plus JPEG 4:2:0 chroma subsampling and 8x8 DCT Gibbs ringing (e.g., light pink `[255, 222, 212]`, mid pink `[213, 122, 119]`, and dark-red undershoot `[172, 46, 47]`).
   - Naive clustering elevates those transitional colors into 1–2 px slivers ("杂边"), while tracing intersections between the S-curve and interior wave patterns fragments the smooth curve into dozens of noisy segments.
2. **Low-Contrast Subtle Patterns ("暗纹残缺")**:
   - Inside the red region, thin (`1.5–2 px`) Seigaiha concentric arcs are only `+10..17` RGB brighter than their local surround, while the red field itself has a subtle vignette (`[212, 49, 47]` near top-right down to `[206, 45, 45]` near bottom-right). Global color thresholding either drops the bottom-right arcs or breaks them into disconnected specks.
   - Masked Gaussian background subtraction (`L - Gaussian(L * M) / Gaussian(M)`) completely cancels the background vignette and exposes uniform ridge contrast across the entire red region.
3. **Tiny Intricate Foreground Elements ("花朵形态不拟合")**:
   - Plum blossoms are only ~`60 x 60 px` with warm-white shaded petals, ~1 px golden stamens, 2–3 px circular buds/pollen dots, 2 px brown twigs, and soft dark-red drop shadows. Global histogram clustering risks starving these tiny colors or deleting small buds as noise.

---

## 2. Six-Stage Vectorization Pipeline

```text
Input RGB (W x H)
  │
  ▼ [Stage 1] Preprocess (vexel/preprocess.py)
  │           • Mild edge-preserving bilateral denoise
  │           • Lanczos4 upscale (default 2x) + clamped edge sharpening -> macro_rgb
  │           • Keep native 1x raw_rgb for subpixel coverage & detail layer
  ▼ [Stage 2] Anti-Fringe Macro Segmentation (vexel/segment.py)
  │           • Low-gradient interior core sampling (global + 64x64 spatial tiles)
  │           • Weighted OKLab clustering -> candidate palette
  │           • Defense #1: Collinear transition-color pruning
  │           • Defense #2: Ringing-aware two-color RGB linear de-blending
  │           • CC cleanup with compact high-contrast micro-feature protection
  ▼ [Stage 3] Planar Shared-Boundary Graph (vexel/planar.py)
  │           • Exact pixel-crack half-edges -> junction vertices (deg != 2)
  │           • Single EdgeChain storage per undirected boundary + signed region rings
  │           • Hole & containment hierarchy tree
  │           • Subpixel coverage shifting (alpha=0.5) + displacement-clamped Taubin smoothing
  ▼ [Stage 4] Perceptual Corners, Primitives & G1 Bezier Fitting (vexel/curves.py)
  │           • Circle/ellipse snapping on junction-free closed loops
  │           • Adaptive chord-arm perceptual C0 corner detection
  │           • Schneider least-squares cubic Bezier + Newton-Raphson reparameterization
  │           • Shared tangent G1 continuity at splits + post-fit MDL segment merging
  ▼ [Stage 5] Subtle Low-Contrast Detail Extraction (vexel/detail.py)
  │           • Masked normalized Gaussian background removal (zero border bleed)
  │           • Multi-scale 2D Hessian tubular ridge response + coherence gate
  │           • Hysteresis reconstruction + Zhang-Suen thinning + collinear gap bridging
  │           • G1 Bezier stroke fitting bound to parent region <clipPath>
  ▼ [Stage 6] SVG Assembly & Export (vexel/svg_writer.py)
              • "layered" (topological containment order) or "planar" (zero-overlap cutout)
              • Compact path serialization + <clipPath> detail groups
```

---

## 3. Anti-Fringe Mathematical Guarantees

### 3.1 Collinear Transition Color Pruning
Given a small palette cluster $C_m$ (area $< 4\%$) whose pixels frequently sit adjacent to two larger palette regions $(C_A, C_B)$:
- Project $C_m$ onto the RGB segment $\overline{C_A C_B}$:
  $$\alpha = \frac{(C_m - C_B) \cdot (C_A - C_B)}{\|C_A - C_B\|^2}, \quad d_\perp = \|C_m - (\alpha C_A + (1 - \alpha) C_B)\|$$
- If $\alpha \in [0.05, 0.95]$ and $d_\perp$ is small while most pixels of $C_m$ sit in the high-gradient border band between $A$ and $B$, $C_m$ is proven to be an optical anti-aliasing blend and purged prior to final labeling.

### 3.2 Ringing-Aware Two-Color De-blending
Even after pruning blend colors, JPEG ringing undershoots/overshoots can push boundary pixels closer in OKLab to an unrelated dark/light palette color $C_S$ (e.g., shadow color from a distant flower). Any thin component (`max_dist_transform <= 2.2 * upscale`, `area_1x < 120`) trapped exclusively along the boundary between two larger components $A$ and $B$ is dissolved pixel-by-pixel strictly into $A$ or $B$ via clamped linear projection onto $\overline{C_A C_B}$.

### 3.3 Shared-Edge Planar Topology & Subpixel Relaxation
Every undirected edge chain $e_i$ between junction vertices $(u, v)$ is smoothed and fitted **once** in native 1x coordinates, while neighboring regions reference $+e_i$ and $-e_i$ (reversed). Junction endpoints are locked and every vertex displacement is clamped within a tight local envelope around its raster crack, guaranteeing zero boundary gaps and non-self-intersecting topology.

---

## 4. Future Roadmap: M3 Local Neural Models & M4 Rust Native Core

### M3: Built-in Local ONNX Neural Preprocessing
- **Runtime**: `onnxruntime` (`DirectMLExecutionProvider` / `CUDAExecutionProvider` on local GPU such as RTX 4070 Ti SUPER 16 GB, graceful CPU fallback).
- **Models**:
  1. **Vector-Domain Denoiser (`ConvNeXt-UNet` / `NAFNet-Lite`, ~15 MB ONNX)**: Trained on synthetic pairs rendered from clean SVG datasets (`SVG-Stack`, `MMSVG-2M`) degraded with JPEG Q50–Q90, 4:2:0 subsampling, and bicubic blur; removes DCT ringing while enforcing piecewise-flat plateaus and crisp corners.
  2. **De-aliasing 2x/4x Vector SR (`MambaIRv2` / `SPAN-Lite`)**: Restores sub-4px details (tiny flower petals, stamens, fine serifs) prior to Stage 2 macro segmentation.
- `vexel/preprocess.py` already separates preprocessing via `Preprocessor` and `config.denoise_mode` (`"classical"` vs `"onnx"`).

### M4: Rust Core (`crates/vexel-core`) & Tauri 2 Desktop App
- Port `color`, `segment`, `planar`, `curves`, `detail`, and `svg_writer` cleanly into Rust crates with `ort` (ONNX Runtime) bindings for single-binary CLI + WASM/Tauri 2 desktop GUI featuring interactive side-by-side zoom and Bézier anchor/handle overlay inspection.
