# Vexel

**Vexel** (**Ve**ctor + Pi**xel**) is a 100% local, offline raster-to-SVG vectorization engine and workstation GUI (**Vexel Studio**) designed for commercial-grade vectorization quality: smooth minimal-anchor $G^1$ cubic Bézier curves, zero anti-aliasing fringe ("无杂边"), intact low-contrast patterns, translucent drop shadows, and optional local GPU neural denoising & 4× super-resolution.

---

## Key Capabilities

1. **Zero Boundary Fringe ("无杂边")**
   - Perceptual **OKLab** palette clustering from low-gradient interior cores + tile-salient regions so tiny foreground motifs never get starved by large backgrounds.
   - Collinear transition-color pruning + multi-band seam-corridor linear RGB de-blending eliminate rainbow anti-aliasing and JPEG DCT ringing slivers.
2. **Exact Planar Topology & Minimal-Anchor $G^1$ Curves**
   - Pixel-crack half-edge DCEL graph (`EdgeChain` + containment tree) supporting both **layered** (gap-free occlusion) and **planar** (zero-overlap cutout) SVG output.
   - Circle/ellipse primitive snapping (`<circle>`, rotated `<ellipse>`), adaptive perceptual corner detection, Schneider cubic Bézier + Newton-Raphson fitting, strict $G^1$ tangent continuity, and MDL segment merging.
3. **Multi-Scale Steger Pattern & Circular-Arc Recovery**
   - Masked Gaussian background normalization + multi-scale Steger subpixel curvilinear ridges extract low-contrast patterns (e.g., Seigaiha waves, subtle watermarks) cleanly into SVG `<clipPath>` layers without breaking macro boundaries.
4. **Universal Translucent Drop-Shadow Layering**
   - Automatically identifies cast shadows via multiplicative color-ray physics ($C_S \approx (1 - \alpha) C_B$) and caster topology, emitting `<g data-role="shadow">` black alpha overlays while recovering continuous background fills and patterns underneath.
5. **2-Color / Pure B&W & Interactive Palette Editing**
   - Supports lowering the palette strictly down to `2` colors or a 1-click **Black & White (`bw`)** Otsu luminance preset, plus drag-to-merge, batch color merge, live recoloring, eyedropper color pinning, and 1-click background hiding.
6. **M3 Local GPU ONNX AI Enhancement (Optional)**
   - Offline DirectML (Windows NVIDIA/AMD/Intel) / CUDA / CPU preprocessing powered by:
     - `Logolabs/inkvec-denoiser-001` (`restorer.onnx`, Apache-2.0) for JPEG/WebP restoration.
     - `RealESRGAN_x4plus_anime_6B.onnx` (BSD-3-Clause) for crisp 4× flat-art super-resolution + thin-stroke fragment unification, while preserving unmodified native pixels for low-contrast pattern extraction.

---

## Quickstart

### 1. Windows Portable App（零 Python 免安装版）

1. Download `VexelStudio-v0.4.0-win64.zip` from [GitHub Releases](https://github.com/TeaganRicardo/Vexel/releases).
2. Unzip and double-click `VexelStudio.exe` (opens `http://127.0.0.1:8765/` in your browser).
3. Drag & drop or paste (`Ctrl+V`) any PNG / JPG / WebP image. Everything runs locally on your machine — no cloud uploads.

### 2. Python Package / From Source

```bash
git clone https://github.com/TeaganRicardo/Vexel.git
cd Vexel

# Core engine + Studio GUI (pure CPU classical pipeline)
pip install -e .

# Optional: Windows GPU acceleration (NVIDIA / AMD / Intel via DirectML) + local ONNX weights
pip install -e ".[gpu-win]"
python -m vexel download-models

# Optional: SVG raster metrics (PSNR / SSIM) for Studio & benchmarks
pip install -e ".[bench]"
```

Launch Vexel Studio:

```bash
python -m vexel studio
```

CLI Tracing:

```bash
# Default high-fidelity trace (layered + shadow + detail pattern)
python -m vexel trace input.jpg -o output.svg

# Pure 2-color Black & White vectorization
python -m vexel trace input.png -o bw.svg --preset bw

# M3 Local GPU ONNX 4x SR enhancement + 3x macro precision
python -m vexel trace blurry.jpg -o crisp.svg --enhance onnx_sr --upscale 3.0
```

CLI options:
- `--preset default|logo|illustration|bw`: Preset profile (`bw` outputs strict `#000000` / `#ffffff`).
- `--mode layered|planar`: Layered occlusion-safe output (default) or strict zero-overlap planar tessellation.
- `--enhance classical|onnx_denoise|onnx_sr|onnx`: Preprocessing enhancement backend.
- `--upscale 2.0`: Internal macro segmentation scale factor (SVG `viewBox` matches native input dimensions).
- `--no-detail` / `--no-shadow`: Disable low-contrast pattern extraction or translucent drop-shadow decomposition.

---

## Studio Shortcuts

- `1` / `2` / `3` / `4`: Split Swipe / Side-by-Side / Original / Vector view
- `Wheel` / `Drag`: Cursor-centered zoom (`10%–4000%`) / Pan
- `Ctrl+V` or Drop: Load clipboard / local image
- Hold `Space` or `\`: Peek original raster
- `H`: Pan tool | `I`: Eyedropper add-color | `A`: Bezier anchors & handles | `O`: Wireframe | `D`: Toggle detail layer | `S`: Toggle translucent shadow layer | `B`: Cycle canvas background

---

## Verification & Benchmarks

```bash
python -m unittest discover -s tests -v
python -m benchmarks.synthetic
python -m benchmarks.evaluate
```

Measured on RTX 4070 Ti SUPER (DirectML GPU) on the `1024×576` golden test image `benchmarks/assets/plum_seigaiha.jpg`:

| Mode | PSNR | SSIM | Edge IoU | Time | Macro | Detail | Shadow | Slivers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical (`2×`) | 35.16 dB | 0.9552 | 0.8492 | 5.11 s | 77 | 1103 | 17 | 0 |
| M3 AI SR (`onnx_sr`, `3×`) | 34.59 dB | 0.9561 | 0.8992 | 8.41 s | 83 | 1093 | 4 | 4 |

All 5 clean-GT synthetic cases (`scurve_jpeg75`, `star_circle_aa`, `star_circle_aliased`, `wave_panel_jpeg75`, `mini_flower_jpeg80`) achieve `0` boundary slivers.

---

## Roadmap

- **M0 (Done)**: Automated synthetic benchmark suite, SVG round-trip metrics (`PSNR`, `SSIM`, `Edge IoU`, sliver detector), visual inspection sheet.
- **M1–M2 (Done)**: Anti-fringe OKLab segmentation, planar DCEL shared boundaries, subpixel contour relaxation, circle/ellipse primitives, $G^1$ MDL Béziers, multi-scale Steger circular-arc pattern recovery, universal translucent drop shadows, B&W / 2-color mode, and **Vexel Studio** local UI.
- **M3 (Done)**: Built-in local ONNX Runtime GPU/CPU neural denoiser (`Logolabs/inkvec-denoiser-001`) + 4× SR (`RealESRGAN_x4plus_anime_6B`) + universal thin-stroke fragment unification.
- **M4 (Planned)**: Sub-region centerline/dot tracing for sub-1px strokes inside small foreground shapes, automatic linear/radial gradient detection, and optional Rust native core (`crates/vexel-core`).

---

## License & Acknowledgments

- Project code: **Apache License 2.0** ([LICENSE](LICENSE)).
- Bundled/optional neural preprocessing weights retain their original open licenses:
  - [`Logolabs/inkvec-denoiser-001`](https://huggingface.co/Logolabs/inkvec-denoiser-001): Apache-2.0.
  - `RealESRGAN_x4plus_anime_6B` (via [`deepghs/imgutils-models`](https://huggingface.co/deepghs/imgutils-models)): BSD-3-Clause.
