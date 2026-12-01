(() => {
  "use strict";

  const PRESETS = {
    default: {
      upscale: 2.0,
      denoise_mode: "classical",
      delta_e_macro: 0.065,
      max_colors: 24,
      monochrome: false,
      min_region_area: 14,
      corner_angle_deg: 44,
      curve_tol: 0.85,
      line_tol: 0.45,
      enable_detail_layer: true,
      enable_shadow_layer: true,
      output_mode: "layered",
      group_by: "layer",
      seam_stroke_width: 0.25,
    },
    logo: {
      upscale: 2.0,
      denoise_mode: "classical",
      delta_e_macro: 0.075,
      max_colors: 16,
      monochrome: false,
      min_region_area: 18,
      corner_angle_deg: 38,
      curve_tol: 0.65,
      line_tol: 0.35,
      enable_detail_layer: false,
      enable_shadow_layer: true,
      output_mode: "layered",
      group_by: "color",
      seam_stroke_width: 0.25,
    },
    illustration: {
      upscale: 2.0,
      denoise_mode: "classical",
      delta_e_macro: 0.055,
      max_colors: 32,
      monochrome: false,
      min_region_area: 10,
      corner_angle_deg: 44,
      curve_tol: 0.80,
      line_tol: 0.45,
      enable_detail_layer: true,
      enable_shadow_layer: true,
      output_mode: "layered",
      group_by: "layer",
      seam_stroke_width: 0.25,
    },
    bw: {
      upscale: 2.0,
      denoise_mode: "classical",
      delta_e_macro: 0.18,
      max_colors: 2,
      monochrome: true,
      min_region_area: 12,
      corner_angle_deg: 42,
      curve_tol: 0.70,
      line_tol: 0.40,
      enable_detail_layer: false,
      enable_shadow_layer: false,
      output_mode: "layered",
      group_by: "color",
      seam_stroke_width: 0.25,
    },
  };

  const BG_MODES = ["bg-dotgrid", "bg-checker", "bg-light", "bg-black"];

  const state = {
    sourceType: null,
    sampleId: null,
    imageBase64: null,
    filename: "vexel-output",
    imgWidth: 0,
    imgHeight: 0,
    svgText: "",
    overlay: null,
    palette: [],
    stats: null,
    timings: null,

    // Palette Editing State (Vectorizer.ai-style)
    pinnedColors: [],        // [[r, g, b], ...]
    colorMerges: [],         // [[srcHex, dstHex], ...]
    recolorMap: new Map(),   // origHex -> newHex
    hiddenHexes: new Set(),  // origHex hidden/removed
    selectedSwatches: new Set(),

    // View State
    viewMode: "split",
    splitPct: 50,
    scale: 1,
    tx: 0,
    ty: 0,
    showAnchors: false,
    wireframe: false,
    showDetail: true,
    showShadow: true,
    peekOriginal: false,
    eyedropperActive: false,
    bgIndex: 0,
    dirty: false,
    tracing: false,
    preset: "default",
    config: { ...PRESETS.default },
  };

  // Offscreen canvas for instant eyedropper pixel sampling
  const sampleCanvas = document.createElement("canvas");
  const sampleCtx = sampleCanvas.getContext("2d", { willReadFrequently: true });

  const $ = (id) => document.getElementById(id);
  const fileInput = $("file-input");
  const sampleSelect = $("sample-select");
  const viewportWrap = $("viewport-wrap");
  const emptyState = $("empty-state");
  const stageSingle = $("stage-single");
  const stageDual = $("stage-dual");
  const artSingle = $("artboard-single");
  const artLeft = $("artboard-left");
  const artRight = $("artboard-right");
  const rasterSingle = $("raster-single");
  const rasterDual = $("raster-dual");
  const vectorSingle = $("vector-single");
  const vectorDual = $("vector-dual");
  const overlaySingle = $("overlay-single");
  const overlayDual = $("overlay-dual");
  const splitLine = $("split-line");
  const badgeLeft = $("badge-left");
  const badgeRight = $("badge-right");
  const paneLeft = $("pane-left");
  const paneRight = $("pane-right");
  const crossLeft = $("crosshair-left");
  const crossRight = $("crosshair-right");
  const eyedropperBanner = $("eyedropper-banner");
  const statusPill = $("status-pill");
  const statusDims = $("status-dims");
  const statusCursor = $("status-cursor");
  const statusZoom = $("status-zoom");
  const zoomReadout = $("btn-zoom-readout");
  const progressOverlay = $("progress-overlay");
  const progressLabel = $("progress-label");
  const progressPct = $("progress-pct");
  const progressBar = $("progress-bar");
  const dropOverlay = $("drop-overlay");
  const btnRun = $("btn-run");
  const btnCode = $("btn-code");
  const btnExport = $("btn-export");
  const btnEyedropper = $("btn-eyedropper");
  const btnMergeSelected = $("btn-merge-selected");
  const btnToggleBw = $("btn-toggle-bw");
  const btnResetColors = $("btn-reset-colors");
  const chkAutoRun = $("chk-auto-run");
  const codeModal = $("code-modal");
  const codePre = $("code-pre");
  const codeMeta = $("code-meta");
  const toastEl = $("toast");

  let toastTimer = null;
  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 2300);
  }

  function clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
  }

  // Bidirectional mapping: intuitive product sliders <-> engine parameters
  function syncIntuitiveFromConfig() {
    const c = state.config;
    // Richness: 0 (deltaE=0.145, maxColors=2) .. 100 (deltaE=0.035, maxColors=36)
    const rich = c.monochrome
      ? 0
      : clamp(Math.round(((c.max_colors - 2) / 34.0) * 100), 0, 100);
    $("inp-richness").value = rich;
    if (c.monochrome) {
      $("val-richness").textContent = "纯黑白";
    } else if (c.max_colors <= 2) {
      $("val-richness").textContent = "2 色 (双色)";
    } else if (rich < 30) {
      $("val-richness").textContent = `极简 (${c.max_colors}色)`;
    } else if (rich > 70) {
      $("val-richness").textContent = `丰富 (${c.max_colors}色)`;
    } else {
      $("val-richness").textContent = `均衡 (${c.max_colors}色)`;
    }

    // Smoothness: 0 (curve_tol=0.35) .. 100 (curve_tol=1.35)
    const sm = clamp(Math.round(((c.curve_tol - 0.35) / (1.35 - 0.35)) * 100), 0, 100);
    $("inp-smoothness").value = sm;
    $("val-smoothness").textContent = sm < 30 ? "紧贴" : sm > 70 ? "极简" : "自然";

    document.querySelectorAll(".scale-pill").forEach((btn) => {
      btn.classList.toggle("active", Math.abs(parseFloat(btn.dataset.scale) - c.upscale) < 0.1);
    });
    document.querySelectorAll(".enhance-pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.enhance === (c.denoise_mode || "classical"));
    });
    document.querySelectorAll(".group-pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.group === c.group_by);
    });
    $("inp-gap_filler").checked = c.seam_stroke_width > 0.01;
  }

  function applyConfigToInputs() {
    const c = state.config;
    $("inp-delta_e_macro").value = c.delta_e_macro;
    $("val-delta_e_macro").textContent = Number(c.delta_e_macro).toFixed(3);
    $("inp-max_colors").value = c.max_colors;
    $("val-max_colors").textContent = String(c.max_colors);
    $("inp-min_region_area").value = c.min_region_area;
    $("val-min_region_area").textContent = String(c.min_region_area);
    $("inp-corner_angle_deg").value = c.corner_angle_deg;
    $("val-corner_angle_deg").textContent = `${c.corner_angle_deg}°`;
    $("inp-curve_tol").value = c.curve_tol;
    $("val-curve_tol").textContent = `${Number(c.curve_tol).toFixed(2)} px`;
    $("inp-line_tol").value = c.line_tol;
    $("val-line_tol").textContent = `${Number(c.line_tol).toFixed(2)} px`;
    $("inp-seam_stroke_width").value = c.seam_stroke_width;
    $("val-seam_stroke_width").textContent = `${Number(c.seam_stroke_width).toFixed(2)} px`;
    $("inp-enable_detail_layer").checked = !!c.enable_detail_layer;
    const shadowChk = $("inp-enable_shadow_layer");
    shadowChk.checked = !!c.enable_shadow_layer && c.output_mode === "layered";
    shadowChk.disabled = c.output_mode !== "layered";
    btnToggleBw.classList.toggle("active", !!c.monochrome);

    document.querySelectorAll(".mode-pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === c.output_mode);
    });
    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.preset === state.preset);
    });
    syncIntuitiveFromConfig();
  }

  function updateColorResetVisibility() {
    const hasEdits =
      state.pinnedColors.length > 0 ||
      state.colorMerges.length > 0 ||
      state.recolorMap.size > 0 ||
      state.hiddenHexes.size > 0;
    btnResetColors.classList.toggle("hidden", !hasEdits);
  }

  function updateMergeButton() {
    const cnt = state.selectedSwatches.size;
    btnMergeSelected.disabled = cnt < 2 || state.tracing;
    btnMergeSelected.querySelector("span").textContent = `合并选中 (${cnt})`;
  }

  function setDirty(isDirty) {
    state.dirty = isDirty;
    btnRun.classList.toggle("dirty", isDirty && !!state.sourceType);
  }

  function activeContainerRect() {
    return state.viewMode === "side" ? paneLeft.getBoundingClientRect() : viewportWrap.getBoundingClientRect();
  }

  function fitToViewport() {
    if (!state.imgWidth || !state.imgHeight) return;
    const rect = activeContainerRect();
    const pad = 48;
    const availW = Math.max(rect.width - pad, 100);
    const availH = Math.max(rect.height - pad, 100);
    const s = Math.min(availW / state.imgWidth, availH / state.imgHeight, 4.0);
    state.scale = Math.max(0.1, s);
    state.tx = (rect.width - state.imgWidth * state.scale) * 0.5;
    state.ty = (rect.height - state.imgHeight * state.scale) * 0.5;
    renderTransform();
  }

  function zoomTo(newScale, anchorClientX = null, anchorClientY = null) {
    if (!state.imgWidth) return;
    const clamped = clamp(newScale, 0.1, 40.0);
    const rect = activeContainerRect();
    let localX = rect.width * 0.5;
    let localY = rect.height * 0.5;
    if (anchorClientX !== null && anchorClientY !== null) {
      let refRect = rect;
      if (state.viewMode === "side") {
        const pr = paneRight.getBoundingClientRect();
        if (anchorClientX >= pr.left) refRect = pr;
      }
      localX = anchorClientX - refRect.left;
      localY = anchorClientY - refRect.top;
    }
    const worldX = (localX - state.tx) / state.scale;
    const worldY = (localY - state.ty) / state.scale;
    state.scale = clamped;
    state.tx = localX - worldX * clamped;
    state.ty = localY - worldY * clamped;
    renderTransform();
  }

  function renderTransform() {
    const t = `translate3d(${state.tx.toFixed(2)}px, ${state.ty.toFixed(2)}px, 0) scale(${state.scale})`;
    [artSingle, artLeft, artRight].forEach((el) => {
      el.style.width = `${state.imgWidth}px`;
      el.style.height = `${state.imgHeight}px`;
      el.style.transform = t;
    });

    const pix = state.scale >= 2.0;
    rasterSingle.classList.toggle("pixelated", pix);
    rasterDual.classList.toggle("pixelated", pix);

    const zStr = `${Math.round(state.scale * 100)}%`;
    zoomReadout.textContent = zStr;
    statusZoom.textContent = zStr;

    updateSplitLinePosition();
    updateOverlayGeometry();
  }

  function updateSplitLinePosition() {
    if (state.viewMode !== "split" || state.peekOriginal || !state.imgWidth) {
      splitLine.classList.add("hidden");
      return;
    }
    splitLine.classList.remove("hidden");
    const splitX = state.tx + (state.splitPct / 100) * state.imgWidth * state.scale;
    splitLine.style.left = `${splitX.toFixed(2)}px`;
    const pctStr = `${state.splitPct.toFixed(3)}%`;
    rasterSingle.style.clipPath = `inset(0 calc(100% - ${pctStr}) 0 0)`;
    vectorSingle.style.clipPath = `inset(0 0 0 ${pctStr})`;
    overlaySingle.style.clipPath = `inset(0 0 0 ${pctStr})`;
  }

  function updateViewVisibility() {
    const hasImg = state.imgWidth > 0;
    emptyState.classList.toggle("hidden", hasImg);
    statusPill.classList.toggle("hidden", !hasImg);
    if (!hasImg) {
      stageSingle.classList.add("hidden");
      stageDual.classList.add("hidden");
      return;
    }

    const isSide = state.viewMode === "side" && !state.peekOriginal;
    stageSingle.classList.toggle("hidden", isSide);
    stageDual.classList.toggle("hidden", !isSide);

    if (!isSide) {
      const showOrigOnly = state.peekOriginal || state.viewMode === "orig";
      const showVecOnly = !state.peekOriginal && state.viewMode === "vector";

      rasterSingle.classList.toggle("hidden", showVecOnly);
      vectorSingle.classList.toggle("hidden", showOrigOnly);
      overlaySingle.classList.toggle("hidden", showOrigOnly || !state.showAnchors || !state.overlay);

      if (showOrigOnly || showVecOnly) {
        rasterSingle.style.clipPath = "none";
        vectorSingle.style.clipPath = "none";
        overlaySingle.style.clipPath = "none";
      }

      badgeLeft.classList.toggle("hidden", showVecOnly);
      badgeRight.classList.toggle("hidden", showOrigOnly);
      badgeLeft.textContent = showOrigOnly ? "原图 Raster (透视)" : "原图 Raster";
      updateSplitLinePosition();
    } else {
      overlayDual.classList.toggle("hidden", !state.showAnchors || !state.overlay);
    }

    [vectorSingle, vectorDual].forEach((host) => {
      host.classList.toggle("wireframe-mode", state.wireframe);
      host.classList.toggle("hide-detail", !state.showDetail);
      host.classList.toggle("hide-shadow", !state.showShadow);
    });

    $("tool-anchors").classList.toggle("active", state.showAnchors);
    $("tool-wireframe").classList.toggle("active", state.wireframe);
    $("tool-detail").classList.toggle("active", state.showDetail);
    $("tool-shadow").classList.toggle("active", state.showShadow);
    $("tool-peek").classList.toggle("active", state.peekOriginal);
    $("tool-eyedropper").classList.toggle("active", state.eyedropperActive);
    $("tool-pan").classList.toggle("active", !state.eyedropperActive);
    btnEyedropper.classList.toggle("active", state.eyedropperActive);
    viewportWrap.classList.toggle("eyedropper-mode", state.eyedropperActive);
    eyedropperBanner.classList.toggle("hidden", !state.eyedropperActive);
  }

  function buildOverlaySvgContent(svgEl) {
    if (!state.overlay || !state.imgWidth) {
      svgEl.innerHTML = "";
      return;
    }
    svgEl.setAttribute("viewBox", `0 0 ${state.imgWidth} ${state.imgHeight}`);
    svgEl.innerHTML =
      '<path class="ov-hlines" fill="none" stroke="#22d3ee" stroke-opacity="0.9"/>' +
      '<path class="ov-hdots" fill="#22d3ee" stroke="#0b111e"/>' +
      '<path class="ov-smooth" fill="#f43f5e" stroke="#ffffff"/>' +
      '<path class="ov-corners" fill="#fbbf24" stroke="#0f172a"/>';
  }

  function updateOverlayGeometry() {
    if (!state.showAnchors || !state.overlay || !state.imgWidth) return;
    const effScale = Math.max(state.scale, 1.05);
    const inv = 1.0 / effScale;
    const swLine = (1.25 * inv).toFixed(4);
    const swDot = (0.85 * inv).toFixed(4);
    const rHandle = (2.1 * inv).toFixed(4);
    const rSmooth = (3.1 * inv).toFixed(4);
    const rCorner = (3.6 * inv).toFixed(4);

    let hLineD = "";
    let hDotD = "";
    const rh = Number(rHandle);
    const rh2 = (2 * rh).toFixed(4);
    for (const [ax, ay, hx, hy] of state.overlay.handles) {
      hLineD += `M${ax} ${ay}L${hx} ${hy}`;
      hDotD += `M${(hx - rh).toFixed(3)} ${hy}a${rHandle} ${rHandle} 0 1 0 ${rh2} 0a${rHandle} ${rHandle} 0 1 0 -${rh2} 0`;
    }

    let smoothD = "";
    let cornerD = "";
    const rs = Number(rSmooth);
    const rs2 = (2 * rs).toFixed(4);
    const rc = Number(rCorner);
    for (const [x, y, smooth] of state.overlay.anchors) {
      if (smooth > 0.5) {
        smoothD += `M${(x - rs).toFixed(3)} ${y}a${rSmooth} ${rSmooth} 0 1 0 ${rs2} 0a${rSmooth} ${rSmooth} 0 1 0 -${rs2} 0`;
      } else {
        cornerD += `M${x} ${(y - rc).toFixed(3)}L${(x + rc).toFixed(3)} ${y}L${x} ${(y + rc).toFixed(3)}L${(x - rc).toFixed(3)} ${y}Z`;
      }
    }

    [overlaySingle, overlayDual].forEach((svgEl) => {
      const pL = svgEl.querySelector(".ov-hlines");
      if (!pL) return;
      pL.setAttribute("d", hLineD);
      pL.setAttribute("stroke-width", swLine);
      const pD = svgEl.querySelector(".ov-hdots");
      pD.setAttribute("d", hDotD);
      pD.setAttribute("stroke-width", swDot);
      const pS = svgEl.querySelector(".ov-smooth");
      pS.setAttribute("d", smoothD);
      pS.setAttribute("stroke-width", swDot);
      const pC = svgEl.querySelector(".ov-corners");
      pC.setAttribute("d", cornerD);
      pC.setAttribute("stroke-width", swDot);
    });
  }

  function applyLiveColorEdits() {
    [vectorSingle, vectorDual].forEach((host) => {
      const svg = host.querySelector("svg");
      if (!svg) return;
      svg.querySelectorAll("[data-color]").forEach((el) => {
        if (el.tagName.toLowerCase() === "g") return;
        const orig = (el.getAttribute("data-color") || "").toLowerCase();
        const isHidden = state.hiddenHexes.has(orig);
        el.style.display = isHidden ? "none" : "";
        const targetColor = state.recolorMap.get(orig) || orig;
        el.setAttribute("fill", targetColor);
        if (el.hasAttribute("stroke") && el.getAttribute("stroke") !== "none") {
          el.setAttribute("stroke", targetColor);
        }
      });
    });
  }

  function buildExportSvgText() {
    const srcSvg = vectorSingle.querySelector("svg");
    if (!srcSvg) return state.svgText;
    const clone = srcSvg.cloneNode(true);
    clone.setAttribute("width", String(state.imgWidth));
    clone.setAttribute("height", String(state.imgHeight));

    // Remove hidden elements and bake live recolors cleanly
    clone.querySelectorAll("[data-color]").forEach((el) => {
      if (el.tagName.toLowerCase() === "g") return;
      const orig = (el.getAttribute("data-color") || "").toLowerCase();
      el.classList.remove("palette-dim", "palette-hi");
      el.style.removeProperty("display");
      if (state.hiddenHexes.has(orig)) {
        el.remove();
        return;
      }
      const targetColor = state.recolorMap.get(orig) || orig;
      el.setAttribute("fill", targetColor);
      if (el.hasAttribute("stroke") && el.getAttribute("stroke") !== "none") {
        el.setAttribute("stroke", targetColor);
      }
    });

    // Clean empty color groups, detail layer, and shadow layer if hidden
    if (!state.showDetail) {
      clone.querySelectorAll('g[data-role="detail"]').forEach((g) => g.remove());
    }
    if (!state.showShadow) {
      clone.querySelectorAll('g[data-role="shadow"]').forEach((g) => g.remove());
    }
    clone.querySelectorAll("g[data-color]").forEach((g) => {
      if (!g.children.length) g.remove();
    });

    return new XMLSerializer().serializeToString(clone) + "\n";
  }

  function injectSvg(svgText) {
    const parser = new DOMParser();
    const doc = parser.parseFromString(svgText, "image/svg+xml");
    const parsedSvg = doc.documentElement;
    if (!parsedSvg || parsedSvg.nodeName.toLowerCase() !== "svg") {
      throw new Error("生成的 SVG 解析失败");
    }
    parsedSvg.setAttribute("width", "100%");
    parsedSvg.setAttribute("height", "100%");

    vectorSingle.innerHTML = "";
    vectorDual.innerHTML = "";
    vectorSingle.appendChild(parsedSvg.cloneNode(true));
    vectorDual.appendChild(parsedSvg);

    applyLiveColorEdits();
    buildOverlaySvgContent(overlaySingle);
    buildOverlaySvgContent(overlayDual);
    updateOverlayGeometry();
    updateViewVisibility();
  }

  function renderMetrics(stats, timings) {
    $("m-psnr").textContent = stats.psnr !== null ? `${stats.psnr.toFixed(2)} dB` : "—";
    $("m-ssim").textContent = stats.ssim !== null ? stats.ssim.toFixed(4) : "—";
    $("m-size").textContent = `${stats.svg_kib.toFixed(1)} KiB`;

    const slvEl = $("m-slivers");
    slvEl.textContent = String(stats.sliver_count);
    slvEl.className = `m-val ${stats.sliver_count === 0 ? "good" : "warn"}`;

    $("m-macro").textContent = String(stats.macro_paths);
    $("m-detail").textContent = String(stats.detail_paths);
    $("m-anchors").textContent = String(stats.total_anchors);
    $("m-prims").textContent = `${stats.circle_count} / ${stats.ellipse_count}`;
    $("metric-time-badge").textContent = `${timings.total.toFixed(2)} s`;

    const tot = Math.max(timings.total, 0.001);
    const bar = $("timing-bar");
    bar.classList.remove("hidden");
    bar.querySelector(".tb-seg").style.width = `${(100 * timings.segment / tot).toFixed(1)}%`;
    bar.querySelector(".tb-planar").style.width = `${(100 * timings.planar / tot).toFixed(1)}%`;
    bar.querySelector(".tb-curves").style.width = `${(100 * timings.curves / tot).toFixed(1)}%`;
    bar.querySelector(".tb-detail").style.width = `${(100 * timings.detail / tot).toFixed(1)}%`;
    $("timing-legend").textContent =
      `分割 ${timings.segment.toFixed(2)}s · 拓扑 ${timings.planar.toFixed(2)}s · 曲线 ${timings.curves.toFixed(2)}s · 暗纹 ${timings.detail.toFixed(2)}s`;
  }

  function highlightPaletteHex(hexList) {
    [vectorSingle, vectorDual].forEach((host) => {
      const svg = host.querySelector("svg");
      if (!svg) return;
      const shapes = svg.querySelectorAll("path, circle, ellipse");
      if (!hexList || !hexList.length) {
        shapes.forEach((el) => el.classList.remove("palette-dim", "palette-hi"));
        return;
      }
      const targets = new Set(hexList.map((h) => h.toLowerCase()));
      shapes.forEach((el) => {
        const orig = (el.getAttribute("data-color") || "").toLowerCase();
        const cur = (el.getAttribute("fill") || "").toLowerCase();
        if (targets.has(orig) || targets.has(cur)) {
          el.classList.remove("palette-dim");
          el.classList.add("palette-hi");
        } else {
          el.classList.remove("palette-hi");
          el.classList.add("palette-dim");
        }
      });
    });
  }

  function mergeSwatchGroupInto(srcItem, dstItem) {
    if (!srcItem || !dstItem || srcItem.hex === dstItem.hex) return;
    const srcHexes = srcItem.hexes && srcItem.hexes.length ? srcItem.hexes : [srcItem.hex];
    for (const h of srcHexes) {
      state.colorMerges.push([h, dstItem.hex]);
    }
    state.selectedSwatches.clear();
    updateMergeButton();
    updateColorResetVisibility();
    showToast(`正在融合 ${srcItem.hex} → ${dstItem.hex}`);
    runTrace();
  }

  function renderPalette(palette) {
    const list = $("palette-list");
    $("palette-count").textContent = `${palette.length} 色`;
    list.innerHTML = "";
    state.selectedSwatches.clear();
    updateMergeButton();
    updateColorResetVisibility();

    if (!palette.length) {
      list.innerHTML = '<div class="palette-empty">无色块数据</div>';
      return;
    }

    let draggedIdx = null;
    palette.forEach((item, idx) => {
      const hexGroup = item.hexes && item.hexes.length ? item.hexes : [item.hex];
      const primaryHex = item.hex.toLowerCase();
      const displayHex = state.recolorMap.get(primaryHex) || primaryHex;
      const isHidden = hexGroup.every((h) => state.hiddenHexes.has(h.toLowerCase()));
      const isRecolored = displayHex !== primaryHex;

      const row = document.createElement("div");
      row.className = `swatch-item${isHidden ? " is-hidden" : ""}`;
      row.draggable = true;
      row.title = `拖拽到其他色块可融合边界 · 点击颜色方块实时换色`;

      const chk = document.createElement("input");
      chk.type = "checkbox";
      chk.className = "swatch-chk";
      chk.title = "勾选参与批量合并";
      chk.addEventListener("change", () => {
        if (chk.checked) state.selectedSwatches.add(idx);
        else state.selectedSwatches.delete(idx);
        updateMergeButton();
      });

      const picker = document.createElement("input");
      picker.type = "color";
      picker.className = "swatch-color-input";
      picker.value = displayHex;
      picker.title = "点击实时改色";
      picker.addEventListener("input", () => {
        const nextHex = picker.value.toLowerCase();
        for (const h of hexGroup) state.recolorMap.set(h.toLowerCase(), nextHex);
        hexLabel.textContent = nextHex;
        tagEl.textContent = nextHex !== primaryHex ? "已改色" : "";
        tagEl.classList.toggle("hidden", nextHex === primaryHex);
        applyLiveColorEdits();
        updateColorResetVisibility();
      });

      const info = document.createElement("div");
      info.className = "swatch-info";
      const top = document.createElement("div");
      top.className = "swatch-top";
      const hexLabel = document.createElement("span");
      hexLabel.className = "swatch-hex";
      hexLabel.textContent = displayHex;
      const tagEl = document.createElement("span");
      tagEl.className = `swatch-tag${isRecolored || isHidden ? "" : " hidden"}`;
      tagEl.textContent = isHidden ? "已隐藏" : isRecolored ? "已改色" : "";
      top.append(hexLabel, tagEl);

      const meta = document.createElement("span");
      meta.className = "swatch-meta";
      meta.textContent = `${item.area_pct.toFixed(1)}% · ${item.regions}块`;
      info.append(top, meta);

      const copyBtn = document.createElement("button");
      copyBtn.className = "swatch-act-btn";
      copyBtn.textContent = "⎘";
      copyBtn.title = `复制色值 ${displayHex}`;
      copyBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        try {
          await navigator.clipboard.writeText(displayHex);
          showToast(`已复制 ${displayHex}`);
        } catch {
          showToast(`色值: ${displayHex}`);
        }
      });

      const eyeBtn = document.createElement("button");
      eyeBtn.className = `swatch-act-btn${isHidden ? " eye-off" : ""}`;
      eyeBtn.textContent = isHidden ? "⊘" : "👁";
      eyeBtn.title = isHidden ? "显示该色块层" : "隐藏/抠除该色块层（可一键去背景）";
      eyeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const currentlyHidden = hexGroup.every((h) => state.hiddenHexes.has(h.toLowerCase()));
        for (const h of hexGroup) {
          if (currentlyHidden) state.hiddenHexes.delete(h.toLowerCase());
          else state.hiddenHexes.add(h.toLowerCase());
        }
        const nowHidden = !currentlyHidden;
        row.classList.toggle("is-hidden", nowHidden);
        eyeBtn.classList.toggle("eye-off", nowHidden);
        eyeBtn.textContent = nowHidden ? "⊘" : "👁";
        tagEl.textContent = nowHidden ? "已隐藏" : state.recolorMap.has(primaryHex) ? "已改色" : "";
        tagEl.classList.toggle("hidden", !nowHidden && !state.recolorMap.has(primaryHex));
        applyLiveColorEdits();
        updateColorResetVisibility();
      });

      row.addEventListener("mouseenter", () => highlightPaletteHex(hexGroup));
      row.addEventListener("mouseleave", () => highlightPaletteHex(null));

      // Drag & Drop to merge colors
      row.addEventListener("dragstart", (e) => {
        draggedIdx = idx;
        e.dataTransfer.effectAllowed = "move";
        e.dataTransfer.setData("text/plain", String(idx));
      });
      row.addEventListener("dragover", (e) => {
        if (draggedIdx !== null && draggedIdx !== idx) {
          e.preventDefault();
          row.classList.add("drag-over");
        }
      });
      row.addEventListener("dragleave", () => row.classList.remove("drag-over"));
      row.addEventListener("drop", (e) => {
        e.preventDefault();
        row.classList.remove("drag-over");
        if (draggedIdx !== null && draggedIdx !== idx) {
          mergeSwatchGroupInto(palette[draggedIdx], palette[idx]);
        }
        draggedIdx = null;
      });
      row.addEventListener("dragend", () => {
        draggedIdx = null;
        list.querySelectorAll(".drag-over").forEach((el) => el.classList.remove("drag-over"));
      });

      row.append(chk, picker, info, copyBtn, eyeBtn);
      list.appendChild(row);
    });
  }

  async function runTrace() {
    if (!state.sourceType || state.tracing) return;
    state.tracing = true;
    btnRun.disabled = true;
    updateMergeButton();
    const jobId = `job_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;

    progressOverlay.classList.remove("hidden");
    progressLabel.textContent = "准备矢量化…";
    progressPct.textContent = "2%";
    progressBar.style.width = "2%";

    const pollTimer = setInterval(async () => {
      try {
        const r = await fetch(`/api/progress/${jobId}`);
        if (r.ok) {
          const p = await r.json();
          const pct = Math.round((p.pct || 0) * 100);
          progressLabel.textContent = p.label || "处理中…";
          progressPct.textContent = `${pct}%`;
          progressBar.style.width = `${pct}%`;
        }
      } catch {
        // Ignore transient poll errors
      }
    }, 120);

    try {
      const body = {
        job_id: jobId,
        config: {
          preset: state.preset,
          ...state.config,
          pinned_colors: state.pinnedColors,
          color_merges: state.colorMerges,
        },
      };
      if (state.sourceType === "sample") body.sample_id = state.sampleId;
      else body.image_base64 = state.imageBase64;

      const resp = await fetch("/api/trace", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);

      state.svgText = data.svg;
      state.overlay = data.overlay;
      state.palette = data.palette;
      state.stats = data.stats;
      state.timings = data.timings;
      state.imgWidth = data.width;
      state.imgHeight = data.height;
      statusDims.textContent = `${data.width} × ${data.height}`;

      injectSvg(data.svg);
      renderMetrics(data.stats, data.timings);
      renderPalette(data.palette);
      setDirty(false);
      btnCode.disabled = false;
      btnExport.disabled = false;
    } catch (err) {
      showToast(`矢量化失败: ${err.message}`);
    } finally {
      clearInterval(pollTimer);
      progressOverlay.classList.add("hidden");
      state.tracing = false;
      btnRun.disabled = !state.sourceType;
      updateMergeButton();
    }
  }

  function loadImageUrlAndTrace(url, sourceType, extra, filename) {
    const img = new Image();
    img.onload = () => {
      const firstLoad = state.imgWidth === 0 || state.imgWidth !== img.naturalWidth || state.imgHeight !== img.naturalHeight;
      state.sourceType = sourceType;
      state.sampleId = extra.sampleId || null;
      state.imageBase64 = extra.imageBase64 || null;
      state.filename = filename || "vexel-output";
      state.imgWidth = img.naturalWidth;
      state.imgHeight = img.naturalHeight;
      state.svgText = "";
      state.overlay = null;
      state.pinnedColors = [];
      state.colorMerges = [];
      state.recolorMap.clear();
      state.hiddenHexes.clear();
      state.eyedropperActive = false;

      // Draw into offscreen sampling canvas for eyedropper
      sampleCanvas.width = img.naturalWidth;
      sampleCanvas.height = img.naturalHeight;
      sampleCtx.drawImage(img, 0, 0);

      rasterSingle.src = url;
      rasterDual.src = url;
      vectorSingle.innerHTML = "";
      vectorDual.innerHTML = "";
      statusDims.textContent = `${state.imgWidth} × ${state.imgHeight}`;
      btnRun.disabled = false;
      btnCode.disabled = true;
      btnExport.disabled = true;

      updateColorResetVisibility();
      updateViewVisibility();
      if (firstLoad) fitToViewport();
      else renderTransform();

      runTrace();
    };
    img.src = url;
  }

  function loadFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      showToast("请选择有效的图片文件");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result);
      const base = file.name.replace(/\.[^.]+$/, "");
      sampleSelect.value = "";
      loadImageUrlAndTrace(dataUrl, "base64", { imageBase64: dataUrl }, base);
    };
    reader.readAsDataURL(file);
  }

  function loadSample(sampleObj) {
    loadImageUrlAndTrace(
      sampleObj.url,
      "sample",
      { sampleId: sampleObj.id },
      sampleObj.filename.replace(/\.[^.]+$/, "")
    );
  }

  function downloadSvg() {
    const outSvg = buildExportSvgText();
    if (!outSvg) return;
    const blob = new Blob([outSvg], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${state.filename}.svg`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast(`已导出 ${state.filename}.svg`);
  }

  function openCodeModal() {
    const outSvg = buildExportSvgText();
    if (!outSvg) return;
    const lines = outSvg.split("\n").length;
    const kib = (new Blob([outSvg]).size / 1024).toFixed(1);
    codeMeta.textContent = `${lines} 行 · ${kib} KiB`;
    codePre.textContent = outSvg;
    codeModal.classList.remove("hidden");
  }

  // Event wiring
  $("btn-open").addEventListener("click", () => fileInput.click());
  $("btn-empty-open").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) loadFile(e.target.files[0]);
    fileInput.value = "";
  });

  sampleSelect.addEventListener("change", () => {
    const sid = sampleSelect.value;
    if (!sid || !window.__VEXEL_SAMPLES) return;
    const found = window.__VEXEL_SAMPLES.find((s) => s.id === sid);
    if (found) loadSample(found);
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const prevMode = state.viewMode;
      state.viewMode = btn.dataset.view;
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      updateViewVisibility();
      if ((prevMode === "side") !== (state.viewMode === "side")) fitToViewport();
      else renderTransform();
    });
  });

  $("btn-zoom-in").addEventListener("click", () => zoomTo(state.scale * 1.35));
  $("btn-zoom-out").addEventListener("click", () => zoomTo(state.scale / 1.35));
  $("btn-zoom-fit").addEventListener("click", fitToViewport);
  zoomReadout.addEventListener("click", fitToViewport);
  $("btn-zoom-100").addEventListener("click", () => {
    const rect = activeContainerRect();
    state.scale = 1.0;
    state.tx = (rect.width - state.imgWidth) * 0.5;
    state.ty = (rect.height - state.imgHeight) * 0.5;
    renderTransform();
  });
  $("btn-zoom-400").addEventListener("click", () => {
    const rect = activeContainerRect();
    state.scale = 4.0;
    state.tx = (rect.width - state.imgWidth * 4.0) * 0.5;
    state.ty = (rect.height - state.imgHeight * 4.0) * 0.5;
    renderTransform();
  });

  function toggleEyedropper(force = null) {
    if (!state.imgWidth) return;
    state.eyedropperActive = force !== null ? force : !state.eyedropperActive;
    updateViewVisibility();
  }

  $("tool-pan").addEventListener("click", () => toggleEyedropper(false));
  $("tool-eyedropper").addEventListener("click", () => toggleEyedropper());
  btnEyedropper.addEventListener("click", () => toggleEyedropper());

  btnMergeSelected.addEventListener("click", () => {
    const idxs = [...state.selectedSwatches].sort((a, b) => a - b);
    if (idxs.length < 2) return;
    const target = state.palette[idxs[0]];
    for (let i = 1; i < idxs.length; i++) {
      const src = state.palette[idxs[i]];
      const srcHexes = src.hexes && src.hexes.length ? src.hexes : [src.hex];
      for (const h of srcHexes) state.colorMerges.push([h, target.hex]);
    }
    state.selectedSwatches.clear();
    updateMergeButton();
    updateColorResetVisibility();
    showToast(`已将 ${idxs.length - 1} 个颜色融合到 ${target.hex}`);
    runTrace();
  });

  btnResetColors.addEventListener("click", () => {
    const needsRetrace = state.pinnedColors.length > 0 || state.colorMerges.length > 0;
    state.pinnedColors = [];
    state.colorMerges = [];
    state.recolorMap.clear();
    state.hiddenHexes.clear();
    updateColorResetVisibility();
    if (needsRetrace) runTrace();
    else {
      applyLiveColorEdits();
      renderPalette(state.palette);
    }
    showToast("已恢复原始提取色彩");
  });

  $("tool-anchors").addEventListener("click", () => {
    state.showAnchors = !state.showAnchors;
    updateViewVisibility();
    updateOverlayGeometry();
  });

  $("tool-wireframe").addEventListener("click", () => {
    state.wireframe = !state.wireframe;
    updateViewVisibility();
  });

  $("tool-detail").addEventListener("click", () => {
    state.showDetail = !state.showDetail;
    updateViewVisibility();
  });

  $("tool-shadow").addEventListener("click", () => {
    state.showShadow = !state.showShadow;
    updateViewVisibility();
  });

  btnToggleBw.addEventListener("click", () => {
    state.preset = state.config.monochrome ? "default" : "bw";
    state.config = { ...PRESETS[state.preset] };
    applyConfigToInputs();
    onParamChanged(true);
  });

  $("tool-bg").addEventListener("click", () => {
    viewportWrap.classList.remove(BG_MODES[state.bgIndex]);
    state.bgIndex = (state.bgIndex + 1) % BG_MODES.length;
    viewportWrap.classList.add(BG_MODES[state.bgIndex]);
  });

  $("tool-peek").addEventListener("mousedown", () => {
    state.peekOriginal = true;
    updateViewVisibility();
  });
  window.addEventListener("mouseup", () => {
    if (state.peekOriginal) {
      state.peekOriginal = false;
      updateViewVisibility();
    }
  });

  $("btn-export").addEventListener("click", downloadSvg);
  $("btn-download-modal").addEventListener("click", downloadSvg);
  $("btn-code").addEventListener("click", openCodeModal);
  $("btn-close-modal").addEventListener("click", () => codeModal.classList.add("hidden"));
  codeModal.addEventListener("click", (e) => {
    if (e.target === codeModal) codeModal.classList.add("hidden");
  });
  $("btn-copy-code").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(buildExportSvgText());
      showToast("已复制 SVG 源码");
    } catch {
      showToast("复制失败，请手动全选复制");
    }
  });

  let autoDebounce = null;
  function onParamChanged(immediate = false) {
    setDirty(true);
    if (chkAutoRun.checked && state.sourceType) {
      clearTimeout(autoDebounce);
      autoDebounce = setTimeout(runTrace, immediate ? 40 : 340);
    }
  }

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.preset = btn.dataset.preset;
      state.config = { ...PRESETS[state.preset] };
      applyConfigToInputs();
      onParamChanged(true);
    });
  });

  $("btn-reset").addEventListener("click", () => {
    state.config = { ...PRESETS[state.preset] };
    applyConfigToInputs();
    onParamChanged(true);
  });

  btnRun.addEventListener("click", runTrace);

  // Intuitive product sliders -> update underlying engine params
  $("inp-richness").addEventListener("input", (e) => {
    const r = parseInt(e.target.value, 10) / 100.0;
    state.config.monochrome = false;
    state.config.delta_e_macro = Number((0.145 - r * (0.145 - 0.035)).toFixed(3));
    state.config.max_colors = Math.round(2 + r * 34);
    applyConfigToInputs();
    onParamChanged();
  });

  $("inp-smoothness").addEventListener("input", (e) => {
    const s = parseInt(e.target.value, 10) / 100.0;
    state.config.curve_tol = Number((0.35 + s * (1.35 - 0.35)).toFixed(2));
    state.config.line_tol = Number((0.25 + s * (0.70 - 0.25)).toFixed(2));
    applyConfigToInputs();
    onParamChanged();
  });

  document.querySelectorAll(".scale-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.config.upscale = parseFloat(btn.dataset.scale);
      applyConfigToInputs();
      onParamChanged(true);
    });
  });

  document.querySelectorAll(".enhance-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      state.config.denoise_mode = btn.dataset.enhance;
      if (state.config.denoise_mode.startsWith("onnx") && state.config.denoise_mode !== "onnx_denoise" && state.config.upscale < 3.0) {
        state.config.upscale = 3.0;
      }
      applyConfigToInputs();
      onParamChanged(true);
    });
  });

  document.querySelectorAll(".group-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.config.group_by = btn.dataset.group;
      applyConfigToInputs();
      onParamChanged(true);
    });
  });

  $("inp-gap_filler").addEventListener("change", (e) => {
    state.config.seam_stroke_width = e.target.checked ? 0.25 : 0.0;
    applyConfigToInputs();
    onParamChanged(true);
  });

  const rangeBindings = [
    ["delta_e_macro", (v) => v.toFixed(3), parseFloat],
    ["max_colors", (v) => String(v), (s) => parseInt(s, 10)],
    ["min_region_area", (v) => String(v), (s) => parseInt(s, 10)],
    ["corner_angle_deg", (v) => `${v}°`, (s) => parseInt(s, 10)],
    ["curve_tol", (v) => `${v.toFixed(2)} px`, parseFloat],
    ["line_tol", (v) => `${v.toFixed(2)} px`, parseFloat],
    ["seam_stroke_width", (v) => `${v.toFixed(2)} px`, parseFloat],
  ];
  for (const [key, fmt, parseFn] of rangeBindings) {
    const inp = $(`inp-${key}`);
    const valEl = $(`val-${key}`);
    inp.addEventListener("input", () => {
      const val = parseFn(inp.value);
      if (key === "max_colors" && val > 2) state.config.monochrome = false;
      state.config[key] = val;
      valEl.textContent = fmt(val);
      btnToggleBw.classList.toggle("active", !!state.config.monochrome);
      syncIntuitiveFromConfig();
      onParamChanged();
    });
  }

  $("inp-enable_detail_layer").addEventListener("change", (e) => {
    state.config.enable_detail_layer = e.target.checked;
    onParamChanged(true);
  });

  $("inp-enable_shadow_layer").addEventListener("change", (e) => {
    state.config.enable_shadow_layer = e.target.checked;
    onParamChanged(true);
  });

  document.querySelectorAll(".mode-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.config.output_mode = btn.dataset.mode;
      applyConfigToInputs();
      onParamChanged(true);
    });
  });

  // Canvas Pan, Zoom, Split Drag & Eyedropper Sampling
  let dragMode = null;
  let panStartX = 0;
  let panStartY = 0;
  let panStartTx = 0;
  let panStartTy = 0;

  splitLine.addEventListener("mousedown", (e) => {
    e.stopPropagation();
    e.preventDefault();
    dragMode = "split";
  });

  function sampleColorAtClientXY(clientX, clientY) {
    let refRect = viewportWrap.getBoundingClientRect();
    if (state.viewMode === "side") {
      const lR = paneLeft.getBoundingClientRect();
      const rR = paneRight.getBoundingClientRect();
      refRect = clientX >= rR.left ? rR : lR;
    }
    const ax = Math.floor((clientX - refRect.left - state.tx) / state.scale);
    const ay = Math.floor((clientY - refRect.top - state.ty) / state.scale);
    if (ax < 0 || ax >= state.imgWidth || ay < 0 || ay >= state.imgHeight) return;
    const px = sampleCtx.getImageData(ax, ay, 1, 1).data;
    const rgb = [px[0], px[1], px[2]];
    const hex = `#${rgb.map((v) => v.toString(16).padStart(2, "0")).join("")}`;
    state.pinnedColors.push(rgb);
    state.eyedropperActive = false;
    updateColorResetVisibility();
    updateViewVisibility();
    showToast(`已拾取颜色 ${hex} 并加入调色板`);
    runTrace();
  }

  viewportWrap.addEventListener("mousedown", (e) => {
    if (e.button !== 0 || !state.imgWidth) return;
    if (e.target.closest("#status-pill") || e.target.closest("#progress-overlay")) return;
    if (state.eyedropperActive) {
      e.preventDefault();
      sampleColorAtClientXY(e.clientX, e.clientY);
      return;
    }
    dragMode = "pan";
    panStartX = e.clientX;
    panStartY = e.clientY;
    panStartTx = state.tx;
    panStartTy = state.ty;
    viewportWrap.classList.add("panning");
  });

  window.addEventListener("mousemove", (e) => {
    if (dragMode === "split") {
      const rect = viewportWrap.getBoundingClientRect();
      const relX = e.clientX - rect.left - state.tx;
      state.splitPct = clamp((relX / (state.imgWidth * state.scale)) * 100, 0, 100);
      updateSplitLinePosition();
      return;
    }
    if (dragMode === "pan") {
      state.tx = panStartTx + (e.clientX - panStartX);
      state.ty = panStartTy + (e.clientY - panStartY);
      renderTransform();
      return;
    }
    if (!state.imgWidth) return;
    if (state.viewMode === "side") {
      const lRect = paneLeft.getBoundingClientRect();
      const rRect = paneRight.getBoundingClientRect();
      let ref = null;
      if (e.clientX >= lRect.left && e.clientX <= lRect.right && e.clientY >= lRect.top && e.clientY <= lRect.bottom) ref = lRect;
      else if (e.clientX >= rRect.left && e.clientX <= rRect.right && e.clientY >= rRect.top && e.clientY <= rRect.bottom) ref = rRect;
      if (ref) {
        const ax = (e.clientX - ref.left - state.tx) / state.scale;
        const ay = (e.clientY - ref.top - state.ty) / state.scale;
        statusCursor.textContent = `X: ${Math.floor(ax)} Y: ${Math.floor(ay)}`;
        const px = state.tx + ax * state.scale;
        const py = state.ty + ay * state.scale;
        crossLeft.classList.remove("hidden");
        crossRight.classList.remove("hidden");
        crossLeft.style.left = `${px}px`;
        crossLeft.style.top = `${py}px`;
        crossRight.style.left = `${px}px`;
        crossRight.style.top = `${py}px`;
      } else {
        crossLeft.classList.add("hidden");
        crossRight.classList.add("hidden");
      }
    } else {
      crossLeft.classList.add("hidden");
      crossRight.classList.add("hidden");
      const rect = viewportWrap.getBoundingClientRect();
      if (e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom) {
        const ax = Math.floor((e.clientX - rect.left - state.tx) / state.scale);
        const ay = Math.floor((e.clientY - rect.top - state.ty) / state.scale);
        statusCursor.textContent = `X: ${ax} Y: ${ay}`;
      }
    }
  });

  window.addEventListener("mouseup", () => {
    dragMode = null;
    viewportWrap.classList.remove("panning");
  });

  viewportWrap.addEventListener(
    "wheel",
    (e) => {
      if (!state.imgWidth) return;
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.16 : 1.0 / 1.16;
      zoomTo(state.scale * factor, e.clientX, e.clientY);
    },
    { passive: false }
  );

  // Drag & Drop File + Clipboard Paste
  let dragDepth = 0;
  window.addEventListener("dragenter", (e) => {
    if (e.dataTransfer?.types && !Array.from(e.dataTransfer.types).includes("Files")) return;
    e.preventDefault();
    dragDepth += 1;
    dropOverlay.classList.remove("hidden");
  });
  window.addEventListener("dragleave", (e) => {
    if (e.dataTransfer?.types && !Array.from(e.dataTransfer.types).includes("Files")) return;
    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropOverlay.classList.add("hidden");
  });
  window.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types && Array.from(e.dataTransfer.types).includes("Files")) e.preventDefault();
  });
  window.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.length) {
      e.preventDefault();
      dragDepth = 0;
      dropOverlay.classList.add("hidden");
      loadFile(e.dataTransfer.files[0]);
    }
  });

  window.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) loadFile(file);
        break;
      }
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!codeModal.classList.contains("hidden")) codeModal.classList.add("hidden");
      else if (state.eyedropperActive) toggleEyedropper(false);
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runTrace();
      return;
    }
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

    const k = e.key.toLowerCase();
    if (k === "h") toggleEyedropper(false);
    else if (k === "i") toggleEyedropper();
    else if (k === "a") $("tool-anchors").click();
    else if (k === "o") $("tool-wireframe").click();
    else if (k === "d") $("tool-detail").click();
    else if (k === "s") $("tool-shadow").click();
    else if (k === "b") $("tool-bg").click();
    else if (k === "0") fitToViewport();
    else if (k === "=" || k === "+") zoomTo(state.scale * 1.3);
    else if (k === "-") zoomTo(state.scale / 1.3);
    else if (k === "1") document.querySelector('[data-view="split"]').click();
    else if (k === "2") document.querySelector('[data-view="side"]').click();
    else if (k === "3") document.querySelector('[data-view="orig"]').click();
    else if (k === "4") document.querySelector('[data-view="vector"]').click();
    else if ((e.code === "Space" || e.key === "\\") && !e.repeat) {
      e.preventDefault();
      state.peekOriginal = true;
      updateViewVisibility();
    }
  });

  window.addEventListener("keyup", (e) => {
    if ((e.code === "Space" || e.key === "\\") && state.peekOriginal) {
      state.peekOriginal = false;
      updateViewVisibility();
    }
  });

  window.addEventListener("resize", () => {
    if (state.imgWidth) renderTransform();
  });

  async function fetchNeuralStatus() {
    const hwBadge = $("ai-hw-badge");
    const brandBadge = $("brand-badge");
    try {
      const res = await fetch("/api/models");
      if (!res.ok) return;
      const st = await res.json();
      const hasDen = !!(st.ort_available && st.models?.denoiser);
      const hasSr = !!(st.ort_available && st.models?.sr);
      document.querySelectorAll(".enhance-pill").forEach((btn) => {
        const m = btn.dataset.enhance;
        if (m === "onnx_denoise" && !hasDen) {
          btn.disabled = true;
          btn.title = "缺少 restorer.onnx 或 onnxruntime";
        } else if (m === "onnx_sr" && !hasSr) {
          btn.disabled = true;
          btn.title = "缺少 RealESRGAN_x4plus_anime_6B.onnx 或 onnxruntime";
        } else if (m === "onnx" && !(hasDen && hasSr)) {
          btn.disabled = true;
          btn.title = "需要同时安装去噪与超分 ONNX 模型";
        }
      });
      if (hasDen || hasSr) {
        hwBadge.textContent = st.gpu_accelerated ? `${st.provider_label} 就绪` : "CPU 就绪";
        if (brandBadge) brandBadge.textContent = st.gpu_accelerated ? `v0.4 · ${st.provider_label}` : "v0.4 · Local";
      } else {
        hwBadge.textContent = "未安装模型";
      }
    } catch {
      if (hwBadge) hwBadge.textContent = "离线";
    }
  }

  async function init() {
    applyConfigToInputs();
    fetchNeuralStatus();
    try {
      const res = await fetch("/api/samples");
      if (!res.ok) return;
      const data = await res.json();
      const samples = data.samples || [];
      window.__VEXEL_SAMPLES = samples;
      for (const s of samples) {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = `${s.name} (${s.width}×${s.height})`;
        sampleSelect.appendChild(opt);
      }
      if (samples.length > 0) {
        sampleSelect.value = samples[0].id;
        loadSample(samples[0]);
      }
    } catch {
      // Ignore offline fetch failure
    }
  }

  init();
})();
