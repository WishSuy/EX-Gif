const PRESET_META = {
  wechat_emoji: { short: "微信/QQ 表情包", sub: "<5MB GIF · 60fps WebP" },
  full_60fps: { short: "60fps 极致全套", sub: "MP4 · WebP · GIF 全导出" },
  triple_smooth: { short: "3× 保留原节奏", sub: "按原帧延迟 3 等分插帧" },
  sr_only: { short: "仅超分去网点", sub: "2× 锐化 · 不插帧" },
};

const state = {
  view: "anim", // anim | gallery | settings
  stageMode: "split", // split | side | single
  selectedVariant: "webp",
  bootstrap: null,
  queue: [],
  activeIndex: -1,
  resultsByInput: {},
  gallery: [],
  busy: false,
  downloading: {}, // model_id -> {percent, source}
  downloadingTools: {}, // tool_id -> {percent, source}
  probeResults: null,
  setupModalOpen: false,
  setupItems: [],
  setupDownloadingAll: false,
  setupErrors: {},
  options: {
    preset: "full_60fps",
    upscale_model_id: "realesrgan_anime_6b",
    rife_model_id: "rife_v4_26",
    device: "cuda:0",
    precision: "fp32",
    use_tensor_core: false,
    download_mirror: "auto",
    custom_gh_proxy: "",
    target_fps: 60,
    multiplier: 3,
    scale: 2,
    loop_mode: "auto",
    scene_cut_protect: true,
    preserve_alpha: true,
    use_gifsicle: true,
    formats: new Set(["mp4", "webp", "emoji_gif"]),
    emoji_max_mb: 4.8,
    copy_to_desktop: false,
  },
};

let bridge = null;
let bridgeReadyPromise = null;

function ensureBridge() {
  if (bridge) return Promise.resolve(bridge);
  if (bridgeReadyPromise) return bridgeReadyPromise;
  if (typeof QWebChannel !== "undefined" && window.qt && window.qt.webChannelTransport) {
    bridgeReadyPromise = new Promise((resolve) => {
      new QWebChannel(window.qt.webChannelTransport, (channel) => {
        bridge = channel.objects.exBridge || null;
        resolve(bridge);
      });
    });
    return bridgeReadyPromise;
  }
  return Promise.resolve(null);
}
ensureBridge();

const $ = (id) => document.getElementById(id);

function formatDlBadge(info) {
  if (!info) return "连接中...";
  const doneMb = ((info.done || 0) / (1024 * 1024)).toFixed(1);
  if (!info.done && info.source) return info.source;
  if (info.total > 0) return `${info.percent}% · ${doneMb}MB`;
  if (info.done > 0) return `${doneMb}MB`;
  return info.source || "连接中...";
}

function fmtBytes(bytes) {
  if (!bytes) return "-";
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function toast(msg, kind = "info") {
  const stack = $("toastStack");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  stack.appendChild(el);
  setTimeout(() => {
    el.remove();
  }, 3400);
}

async function apiGet(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function createMediaEl(entry) {
  if (!entry) return null;
  if (entry.format === "MP4") {
    const v = document.createElement("video");
    v.src = entry.url;
    v.autoplay = true;
    v.loop = true;
    v.muted = true;
    v.playsInline = true;
    return v;
  }
  const img = document.createElement("img");
  img.src = entry.url;
  img.alt = entry.name || "";
  return img;
}

function formatMeta(entry) {
  if (!entry) return "-";
  const dims = entry.width && entry.height ? `${entry.width}×${entry.height}` : "-";
  const fpsPart = entry.frames > 1 && entry.fps ? `${entry.frames} 帧 · ${entry.fps} fps` : "静态";
  const alphaPart = entry.has_alpha ? " · 透明底" : "";
  return `${dims} · ${fpsPart}${alphaPart} · ${fmtBytes(entry.file_size)}`;
}

function getActiveItem() {
  if (state.activeIndex < 0 || state.activeIndex >= state.queue.length) return null;
  return state.queue[state.activeIndex];
}

function getActiveResult() {
  const item = getActiveItem();
  if (!item) return null;
  if (state.resultsByInput[item.path]) return state.resultsByInput[item.path];

  const stem = item.name.replace(/\.[^.]+$/, "");
  const match = state.gallery.find((g) => g.stem === stem);
  if (!match) return null;
  const outputs = {};
  for (const [k, v] of Object.entries(match.variants)) {
    if (["mp4", "webp", "apng", "hd_gif", "emoji_gif"].includes(k)) outputs[k] = v;
  }
  return {
    input_path: item.path,
    outputs,
    compare: match.variants.compare || null,
  };
}

function getVariantEntry(result, key) {
  if (!result) return null;
  if (key === "compare") return result.compare;
  return result.outputs ? result.outputs[key] : null;
}

function renderNav() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === state.view);
  });
  $("studioView").classList.toggle("active", state.view === "anim");
  $("galleryView").classList.toggle("active", state.view === "gallery");
  $("settingsView").classList.toggle("active", state.view === "settings");
}

function renderFilmstrip() {
  const host = $("filmstripList");
  host.innerHTML = "";
  state.queue.forEach((item, idx) => {
    const card = document.createElement("div");
    card.className = `film-item${idx === state.activeIndex ? " active" : ""}`;
    card.addEventListener("click", () => {
      state.activeIndex = idx;
      renderFilmstrip();
      renderStage();
    });

    const thumb = document.createElement("img");
    thumb.className = "film-thumb";
    thumb.src = item.url;
    card.appendChild(thumb);

    const info = document.createElement("div");
    info.className = "film-info";
    const name = document.createElement("div");
    name.className = "film-name";
    name.textContent = item.name;
    const sub = document.createElement("div");
    sub.className = "film-sub";
    const done = Boolean(state.resultsByInput[item.path]);
    sub.textContent = done
      ? `已完成 · ${item.width}×${item.height}`
      : `${item.width}×${item.height} · ${item.frames}f${item.has_alpha ? " · RGBA" : ""}`;
    info.appendChild(name);
    info.appendChild(sub);
    card.appendChild(info);

    const del = document.createElement("button");
    del.className = "film-del";
    del.type = "button";
    del.textContent = "×";
    del.addEventListener("click", (e) => {
      e.stopPropagation();
      state.queue.splice(idx, 1);
      if (state.activeIndex >= state.queue.length) {
        state.activeIndex = state.queue.length - 1;
      }
      renderFilmstrip();
      renderStage();
    });
    card.appendChild(del);
    host.appendChild(card);
  });
}

function renderStage() {
  const item = getActiveItem();
  const result = getActiveResult();

  const variantKeys = ["webp", "mp4", "emoji_gif", "hd_gif", "apng", "compare"];
  let available = variantKeys.filter((k) => Boolean(getVariantEntry(result, k)));
  if (available.length && !available.includes(state.selectedVariant)) {
    state.selectedVariant = available[0];
  }

  document.querySelectorAll("#variantPills .pill-btn").forEach((btn) => {
    const k = btn.dataset.variant;
    btn.disabled = !available.includes(k);
    btn.classList.toggle("active", available.includes(k) && state.selectedVariant === k);
  });

  const activeOut = getVariantEntry(result, state.selectedVariant);
  $("copyCurBtn").disabled = !activeOut;
  $("openExtBtn").disabled = !activeOut;

  $("emptyDropzone").classList.toggle("hidden", Boolean(item));
  $("splitViewer").classList.add("hidden");
  $("sideViewer").classList.add("hidden");
  $("singleViewer").classList.add("hidden");

  if (!item) return;

  let effectiveMode = state.stageMode;
  if (!activeOut && effectiveMode === "split") {
    effectiveMode = "single";
  }

  if (effectiveMode === "split" && activeOut) {
    $("splitViewer").classList.remove("hidden");
    const frame = $("splitFrame");
    const ratio = (item.width || 1) / (item.height || 1);
    const canvas = $("stageCanvas");
    const maxW = Math.max(260, canvas.clientWidth - 48);
    const maxH = Math.max(220, canvas.clientHeight - 48);
    let fw = maxW;
    let fh = fw / ratio;
    if (fh > maxH) {
      fh = maxH;
      fw = fh * ratio;
    }
    frame.style.width = `${Math.round(fw)}px`;
    frame.style.height = `${Math.round(fh)}px`;

    const beforeHost = $("splitBeforeHost");
    const afterHost = $("splitAfterHost");
    beforeHost.innerHTML = "";
    afterHost.innerHTML = "";
    beforeHost.appendChild(createMediaEl(item));
    afterHost.appendChild(createMediaEl(activeOut));
    $("beforeMetaPill").textContent = `原图 · ${formatMeta(item)}`;
    $("afterMetaPill").textContent = `成品 · ${formatMeta(activeOut)}`;
  } else if (effectiveMode === "side") {
    $("sideViewer").classList.remove("hidden");
    $("sideBeforeHost").innerHTML = "";
    $("sideBeforeHost").appendChild(createMediaEl(item));
    $("sideBeforeMeta").textContent = formatMeta(item);

    $("sideAfterHost").innerHTML = "";
    if (activeOut) {
      $("sideAfterHost").appendChild(createMediaEl(activeOut));
      $("sideAfterMeta").textContent = formatMeta(activeOut);
    } else {
      const hint = document.createElement("div");
      hint.className = "muted";
      hint.textContent = "点击右下角「开始增强处理」生成成品";
      $("sideAfterHost").appendChild(hint);
      $("sideAfterMeta").textContent = "等待处理";
    }
  } else {
    $("singleViewer").classList.remove("hidden");
    const target = activeOut || item;
    $("singleHost").innerHTML = "";
    $("singleHost").appendChild(createMediaEl(target));
    $("singleMetaPill").textContent = (activeOut ? "成品 · " : "原图 · ") + formatMeta(target);
  }
}

function renderPresets() {
  const grid = $("presetGrid");
  grid.innerHTML = "";
  const presets = state.bootstrap ? state.bootstrap.presets : [];
  presets.forEach((p) => {
    const meta = PRESET_META[p.key] || { short: p.label, sub: p.description };
    const card = document.createElement("button");
    card.type = "button";
    card.className = `preset-card${state.options.preset === p.key ? " active" : ""}`;
    card.innerHTML = `<div class="preset-title">${meta.short}</div><div class="preset-desc">${meta.sub}</div>`;
    card.addEventListener("click", () => applyPreset(p));
    grid.appendChild(card);
  });
}

function renderModelsUI() {
  if (!state.bootstrap) return;
  const { upscale, rife } = state.bootstrap.models;

  // Upscale dropdown (uninstalled models are grayed out / disabled)
  const sel = $("upscaleModelSelect");
  sel.innerHTML = "";
  let selectedSpec = upscale.find((m) => m.id === state.options.upscale_model_id);
  if (!selectedSpec || !selectedSpec.installed) {
    selectedSpec = upscale.find((m) => m.installed) || upscale[0];
    state.options.upscale_model_id = selectedSpec.id;
  }

  upscale.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.disabled = !m.installed;
    const tag = m.installed ? `[${m.badge}]` : "[未下载]";
    opt.textContent = `${m.name}  ${tag}`;
    if (m.id === state.options.upscale_model_id) opt.selected = true;
    sel.appendChild(opt);
  });

  $("upscaleInfoCard").innerHTML = `
    <div class="info-line"><span class="info-k">适用</span><span>${selectedSpec.suitable}</span></div>
    <div class="info-line"><span class="info-k good">优点</span><span>${selectedSpec.pros}</span></div>
    <div class="info-line"><span class="info-k warn">缺点</span><span>${selectedSpec.cons}</span></div>
  `;

  // RIFE segmented pills (uninstalled disabled)
  const rifeHost = $("rifeModelPills");
  rifeHost.innerHTML = "";
  let activeRife = rife.find((m) => m.id === state.options.rife_model_id);
  if (!activeRife || !activeRife.installed) {
    activeRife = rife.find((m) => m.installed) || rife[0];
    state.options.rife_model_id = activeRife.id;
  }
  rife.forEach((m) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `seg-btn${m.id === state.options.rife_model_id ? " active" : ""}`;
    btn.disabled = !m.installed;
    btn.title = m.installed ? m.suitable : "模型未下载，请点击「下载/管理模型」一键获取";
    btn.textContent = m.installed ? m.name.replace("RIFE ", "") : `${m.name.replace("RIFE ", "")} (未下载)`;
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      state.options.rife_model_id = m.id;
      renderModelsUI();
    });
    rifeHost.appendChild(btn);
  });

  $("rifeInfoCard").innerHTML = `
    <div class="info-line"><span class="info-k good">优点</span><span>${activeRife.pros}</span></div>
    <div class="info-line"><span class="info-k warn">缺点</span><span>${activeRife.cons}</span></div>
  `;
  updateRailEnvBar();
}

function updateRailEnvBar() {
  if (!state.bootstrap) return;
  const ex = state.bootstrap.config.exists || {};
  const allM = [...state.bootstrap.models.upscale, ...state.bootstrap.models.rife].filter(
    (m) => m.arch !== "none"
  );
  const readyM = allM.filter((m) => m.installed).length;
  $("envDotFfmpeg").className = `env-dot ${ex.ffmpeg_path ? "ok" : "miss"}`;
  $("envDotGifsicle").className = `env-dot ${ex.gifsicle_path ? "ok" : "warn"}`;
  $("envDotModels").className = `env-dot ${readyM >= 2 ? "ok" : "warn"}`;
  $("envModelsText").textContent = `模型 ${readyM}/${allM.length}`;
}

function getSelectedGpu(hw) {
  const gpus = hw.gpus || [];
  if (!hw.has_cuda || !gpus.length) return null;
  const req = String(state.options.device || "").toLowerCase();
  if (req.startsWith("cuda:")) {
    const match = gpus.find((g) => String(g.device_id).toLowerCase() === req);
    if (match) return match;
  }
  return gpus[0];
}

function enforceAndRenderHardwareGating() {
  if (!state.bootstrap) return;
  const hw = state.bootstrap.hardware;
  const gpus = hw.gpus || [];

  const wantCpu = String(state.options.device || "").toLowerCase() === "cpu";
  const useGpu = Boolean(hw.has_cuda && gpus.length && !wantCpu);

  // Level 1: NVIDIA GPU | CPU Mode
  document.querySelectorAll("#hwModePills .seg-btn").forEach((btn) => {
    const mode = btn.dataset.hwMode;
    if (mode === "gpu") {
      btn.disabled = !hw.has_cuda;
      btn.title = hw.devices.cuda ? hw.devices.cuda.reason : "";
      btn.classList.toggle("active", useGpu);
    } else {
      btn.disabled = false;
      btn.title = hw.devices.cpu ? hw.devices.cpu.reason : "";
      btn.classList.toggle("active", !useGpu);
    }
  });

  $("gpuHardwarePanel").classList.toggle("hidden", !useGpu);
  $("cpuHardwarePanel").classList.toggle("hidden", useGpu);

  if (!useGpu) {
    state.options.device = "cpu";
    state.options.precision = "fp32";
    state.options.use_tensor_core = false;
    if (state.view === "settings") renderSettings();
    return;
  }

  // Level 2: Specific NVIDIA GPU + CUDA Capabilities
  const gpu = getSelectedGpu(hw);
  state.options.device = gpu.device_id;

  const gpuSel = $("gpuSelect");
  gpuSel.innerHTML = "";
  gpus.forEach((g) => {
    const opt = document.createElement("option");
    opt.value = g.device_id;
    const vramGb = g.vram_mb ? `${(g.vram_mb / 1024).toFixed(0)}GB` : "-";
    opt.textContent = `GPU ${g.index} · ${g.short_name} (${vramGb})`;
    if (g.device_id === gpu.device_id) opt.selected = true;
    gpuSel.appendChild(opt);
  });

  const vramGb = gpu.vram_mb ? `${(gpu.vram_mb / 1024).toFixed(1)} GB 显存` : "NVIDIA 独显";
  $("gpuBackendChip").textContent = `CUDA 算力 ${gpu.compute_cap_str} · ${vramGb}`;

  const precAvail = {
    fp16: Boolean(gpu.fp16_available),
    bf16: Boolean(gpu.bf16_available),
    fp32: true,
  };
  if (!precAvail[state.options.precision]) {
    state.options.precision = gpu.recommended_precision || "fp32";
  }
  const prec = state.options.precision;

  const tcAllowed = Boolean(gpu.tensor_core);
  if (!tcAllowed) {
    state.options.use_tensor_core = false;
  }

  // Render precision pills
  const reasonMap = {
    fp16: gpu.fp16_reason,
    bf16: gpu.bf16_reason,
    fp32: "",
  };
  document.querySelectorAll("#precisionPills .seg-btn").forEach((btn) => {
    const p = btn.dataset.precision;
    const pinfo = hw.precisions[p];
    const ok = Boolean(precAvail[p]);
    btn.disabled = !ok;
    btn.title = ok ? pinfo.suitable : (reasonMap[p] || "当前显卡不支持");
    btn.classList.toggle("active", ok && p === prec);
  });

  const activeP = hw.precisions[prec];
  const warnText = prec === "fp16" ? gpu.fp16_warn : "";
  const disabledNotes = [];
  ["fp16", "bf16"].forEach((k) => {
    if (!precAvail[k] && reasonMap[k]) {
      disabledNotes.push(`${k.toUpperCase()} 不可用: ${reasonMap[k]}`);
    }
  });

  $("precisionInfoCard").innerHTML = `
    <div class="info-line"><span class="info-k good">优点</span><span>${activeP.pros}</span></div>
    ${warnText ? `<div class="info-warn-banner">${warnText}</div>` : ""}
    ${disabledNotes.length ? `<div class="info-warn-banner">${disabledNotes[0]}</div>` : ""}
  `;
  $("precisionInfoCard").title = `适用: ${activeP.suitable}\n缺点: ${activeP.cons}`;

  // Render Tensor Core gated switch
  const tcRow = $("tensorCoreRow");
  const tcToggle = $("tensorCoreToggle");
  const tcPill = $("tcStatusPill");
  tcToggle.disabled = !tcAllowed;
  tcToggle.checked = Boolean(tcAllowed && state.options.use_tensor_core);
  tcRow.classList.toggle("is-disabled", !tcAllowed);

  if (tcAllowed) {
    tcPill.textContent = gpu.tf32_available ? "支持 FP16/TF32" : "支持 FP16";
    tcPill.className = "tc-pill ok";
    $("tcReasonText").textContent = `${gpu.tc_reason} · ${hw.tensor_core.pros}`;
  } else {
    tcPill.textContent = "不支持";
    tcPill.className = "tc-pill no";
    $("tcReasonText").textContent = gpu.tc_reason;
  }

  if (state.view === "settings") renderSettings();
}

function applyPreset(preset) {
  state.options.preset = preset.key;
  state.options.target_fps = preset.target_fps;
  state.options.multiplier = preset.multiplier;
  state.options.scale = preset.scale;
  state.options.formats = new Set(preset.formats);
  syncControlsFromState();
}

function syncControlsFromState() {
  renderPresets();
  document.querySelectorAll("#fpsPills .seg-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.fps) === state.options.target_fps);
  });
  $("multiplierRow").classList.toggle("hidden", state.options.target_fps !== 0);
  document.querySelectorAll("#multPills .seg-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.mult) === state.options.multiplier);
  });
  document.querySelectorAll("#scalePills .seg-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.scale) === state.options.scale);
  });
  document.querySelectorAll("#loopPills .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.loop === state.options.loop_mode);
  });
  document.querySelectorAll("#formatChips .chip").forEach((c) => {
    c.classList.toggle("active", state.options.formats.has(c.dataset.fmt));
  });

  $("chipSceneCut").classList.toggle("active", state.options.scene_cut_protect);
  $("chipAlpha").classList.toggle("active", state.options.preserve_alpha);

  const gifOk = Boolean(state.bootstrap && state.bootstrap.gifsicle_available);
  $("chipGifsicle").disabled = !gifOk;
  $("chipGifsicle").classList.toggle("active", gifOk && state.options.use_gifsicle);
  if (!gifOk) {
    $("chipGifsicle").title = "未找到 gifsicle 可执行文件，已禁用";
  }

  $("emojiMaxSlider").value = String(state.options.emoji_max_mb);
  $("emojiMaxVal").textContent = `${state.options.emoji_max_mb.toFixed(1)} MB`;
  $("copyDesktopToggle").checked = state.options.copy_to_desktop;
  enforceAndRenderHardwareGating();
  renderModelsUI();
}

function renderGallery() {
  const grid = $("galleryGrid");
  $("galleryCount").textContent = String(state.gallery.length);
  grid.innerHTML = "";
  if (!state.gallery.length) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.textContent = "输出目录暂无成品，增强后的表情包会自动出现在这里。";
    grid.appendChild(empty);
    return;
  }

  state.gallery.forEach((grp) => {
    const primary = grp.primary;
    const card = document.createElement("div");
    card.className = "gallery-card";

    const media = document.createElement("div");
    media.className = "gallery-media";
    media.appendChild(createMediaEl(primary));
    card.appendChild(media);

    const body = document.createElement("div");
    body.className = "gallery-body";
    const title = document.createElement("div");
    title.className = "gallery-title";
    title.textContent = grp.stem;
    const meta = document.createElement("div");
    meta.className = "gallery-meta";
    meta.textContent = formatMeta(primary);
    body.appendChild(title);
    body.appendChild(meta);

    const tags = document.createElement("div");
    tags.className = "gallery-tags";
    const labels = {
      webp: "60fps WebP",
      mp4: "60fps MP4",
      apng: "透明 APNG",
      emoji_gif: "表情包 GIF",
      hd_gif: "高清 GIF",
      compare: "对比图",
    };
    Object.keys(grp.variants).forEach((k) => {
      if (!labels[k]) return;
      const t = document.createElement("span");
      t.className = "gtag";
      t.textContent = labels[k];
      tags.appendChild(t);
    });
    body.appendChild(tags);

    const btns = document.createElement("div");
    btns.className = "gallery-btns";
    const viewBtn = document.createElement("button");
    viewBtn.className = "btn-mini";
    viewBtn.textContent = "画布查看";
    viewBtn.addEventListener("click", () => openGalleryItemInStage(grp));
    const copyBtn = document.createElement("button");
    copyBtn.className = "btn-mini";
    copyBtn.textContent = "复制桌面";
    copyBtn.addEventListener("click", async () => {
      await apiPost("/api/action/copy-desktop", { path: primary.path });
      toast(`已复制到桌面: ${primary.name}`, "success");
    });
    const locBtn = document.createElement("button");
    locBtn.className = "btn-mini";
    locBtn.textContent = "定位";
    locBtn.addEventListener("click", () => {
      apiPost("/api/action/open-folder", { path: primary.path });
    });
    btns.appendChild(viewBtn);
    btns.appendChild(copyBtn);
    btns.appendChild(locBtn);
    body.appendChild(btns);
    card.appendChild(body);
    grid.appendChild(card);
  });
}

function openGalleryItemInStage(grp) {
  const primary = grp.primary;
  const existing = state.queue.findIndex((q) => q.name.replace(/\.[^.]+$/, "") === grp.stem);
  if (existing >= 0) {
    state.activeIndex = existing;
  } else {
    state.queue.push(primary);
    state.activeIndex = state.queue.length - 1;
    state.stageMode = "single";
  }
  const outputs = {};
  for (const [k, v] of Object.entries(grp.variants)) {
    if (["mp4", "webp", "apng", "hd_gif", "emoji_gif"].includes(k)) outputs[k] = v;
  }
  state.resultsByInput[state.queue[state.activeIndex].path] = {
    input_path: state.queue[state.activeIndex].path,
    outputs,
    compare: grp.variants.compare || null,
  };
  state.view = "anim";
  renderNav();
  document.querySelectorAll("#viewModeSwitch .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.stageMode === state.stageMode);
  });
  renderFilmstrip();
  renderStage();
}

function renderSettings() {
  if (!state.bootstrap) return;
  const cfg = state.bootstrap.config;
  const hw = state.bootstrap.hardware;

  $("cfgModelsDir").value = cfg.models_dir;
  $("cfgOutdir").value = cfg.output_dir;
  $("cfgFfmpeg").value = cfg.ffmpeg_path;
  $("cfgGifsicle").value = cfg.gifsicle_path;

  const setStatus = (id, ok) => {
    const el = $(id);
    el.textContent = ok ? "已就绪" : "未找到";
    el.className = `status-pill ${ok ? "ok" : "miss"}`;
  };
  setStatus("statusModelsDir", cfg.exists.models_dir);
  setStatus("statusOutdir", cfg.exists.output_dir);
  setStatus("statusFfmpeg", cfg.exists.ffmpeg_path);
  setStatus("statusGifsicle", cfg.exists.gifsicle_path);
  updateRailEnvBar();

  // Mirror acceleration UI
  document.querySelectorAll("#mirrorModePills .seg-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mirror === state.options.download_mirror);
  });
  $("customProxyRow").classList.toggle("hidden", state.options.download_mirror !== "custom");
  $("cfgCustomProxy").value = state.options.custom_gh_proxy || "";

  const probeHost = $("mirrorProbeResults");
  if (state.probeResults && state.probeResults.length) {
    probeHost.classList.remove("hidden");
    probeHost.innerHTML = "";
    state.probeResults.forEach((r) => {
      const span = document.createElement("span");
      span.className = `probe-pill ${r.ok ? "ok" : "miss"}`;
      span.textContent = r.ok ? `${r.name} · ${r.latency_ms}ms` : `${r.name} · ${r.detail}`;
      probeHost.appendChild(span);
    });
  } else {
    probeHost.classList.add("hidden");
  }

  // Tool one-click download buttons
  const updateToolBtn = (btnId, toolId, sizeLabel, isReady) => {
    const btn = $(btnId);
    const prog = state.downloadingTools[toolId];
    if (prog !== undefined) {
      btn.disabled = true;
      btn.textContent = formatDlBadge(prog);
    } else {
      btn.disabled = false;
      btn.textContent = isReady ? "重新下载/更新" : `一键下载 (${sizeLabel})`;
    }
  };
  updateToolBtn("dlFfmpegBtn", "ffmpeg", "~197 MB", cfg.exists.ffmpeg_path);
  updateToolBtn("dlGifsicleBtn", "gifsicle", "~0.2 MB", cfg.exists.gifsicle_path);

  // Hardware matrix (for active/primary NVIDIA GPU or CPU-only fallback)
  const gpu = getSelectedGpu(hw);
  if (gpu) {
    const vramStr = gpu.vram_mb ? `${gpu.vram_mb} MiB 显存` : "NVIDIA 独立显存";
    const recStr = `CUDA / ${String(gpu.recommended_precision || "fp32").toUpperCase()}` +
      (gpu.recommended_tensor_core ? " + Tensor Core" : "");
    $("hwReportSubtitle").textContent =
      `GPU ${gpu.index}: ${gpu.name} · ${vramStr} · CUDA ${gpu.compute_cap_str} · 推荐配置: ${recStr}`;
  } else {
    $("hwReportSubtitle").textContent = "未检测到 NVIDIA 独立显卡 · 推荐配置: CPU / FP32 兼容模式";
  }

  const cells = [
    {
      name: "NVIDIA CUDA",
      ok: Boolean(gpu),
      desc: gpu ? `已就绪: ${gpu.name}` : hw.devices.cuda.reason,
    },
    {
      name: "Tensor Core",
      ok: Boolean(gpu && gpu.tensor_core),
      desc: gpu ? gpu.tc_reason : hw.tensor_core.reason,
    },
    {
      name: "FP16 半精度",
      ok: Boolean(gpu && gpu.fp16_available),
      desc: gpu ? (gpu.fp16_warn || hw.precisions.fp16.pros) : hw.precisions.fp16.reason_cpu,
    },
    {
      name: "BF16 脑浮点",
      ok: Boolean(gpu && gpu.bf16_available),
      desc: gpu
        ? (gpu.bf16_available ? hw.precisions.bf16.pros : gpu.bf16_reason)
        : hw.precisions.bf16.reason_cpu,
    },
  ];
  const mat = $("hwMatrix");
  mat.innerHTML = "";
  cells.forEach((c) => {
    const div = document.createElement("div");
    div.className = `hw-cell${c.ok ? "" : " unsupported"}`;
    div.innerHTML = `
      <div class="hw-cell-top">
        <span>${c.name}</span>
        <span class="status-pill ${c.ok ? "ok" : "muted-pill"}">${c.ok ? "支持" : "不支持"}</span>
      </div>
      <div class="hw-cell-desc">${c.desc}</div>
    `;
    mat.appendChild(div);
  });

  // Model catalog cards
  const catHost = $("modelCatalogGrid");
  catHost.innerHTML = "";
  const allModels = [...state.bootstrap.models.upscale, ...state.bootstrap.models.rife].filter(
    (m) => m.arch !== "none"
  );
  allModels.forEach((m) => {
    const card = document.createElement("div");
    card.className = "model-card";
    const dlInfo = state.downloading[m.id];
    let actionHtml = "";
    if (m.installed) {
      actionHtml = `<span class="status-pill ok">已安装</span>`;
    } else if (dlInfo !== undefined) {
      actionHtml = `<button class="btn-mini" disabled>${formatDlBadge(dlInfo)}</button>`;
    } else {
      actionHtml = `<button class="btn-primary" data-dl-id="${m.id}" type="button">一键下载 (${m.size_mb} MB)</button>`;
    }

    card.innerHTML = `
      <div class="model-card-top">
        <span class="model-card-name">${m.name}</span>
        <span class="gtag">${m.kind === "upscale" ? "超分" : "插帧"} · ${m.badge}</span>
      </div>
      <div class="model-card-meta">体积: ${m.size_mb} MB · 显存需求: ${m.vram_hint}</div>
      <div class="model-card-lines">
        <div><strong class="muted">适用：</strong>${m.suitable}</div>
        <div><strong style="color:var(--success)">优点：</strong>${m.pros}</div>
        <div><strong style="color:var(--warn)">缺点：</strong>${m.cons}</div>
      </div>
      <div class="model-card-foot">
        <span class="model-card-meta">${m.filename}</span>
        ${actionHtml}
      </div>
    `;
    const dlBtn = card.querySelector("[data-dl-id]");
    if (dlBtn) {
      dlBtn.addEventListener("click", async () => {
        try {
          state.downloading[m.id] = { percent: 0, source: "" };
          renderSettings();
          await apiPost("/api/models/download", { id: m.id });
          toast(`开始后台下载 ${m.name}`, "info");
        } catch (err) {
          delete state.downloading[m.id];
          renderSettings();
          toast(`下载失败: ${err.message}`, "error");
        }
      });
    }
    catHost.appendChild(card);
  });
}

async function addLocalPaths(paths) {
  if (!paths || !paths.length) return;
  try {
    const data = await apiPost("/api/files/add", { paths });
    let added = 0;
    data.files.forEach((entry) => {
      if (!state.queue.some((q) => q.path === entry.path)) {
        state.queue.push(entry);
        added += 1;
      }
      state.activeIndex = state.queue.findIndex((q) => q.path === entry.path);
    });
    renderFilmstrip();
    renderStage();
    if (added > 0) toast(`已添加 ${added} 个文件`, "success");
  } catch (err) {
    toast(`加载文件失败: ${err.message}`, "error");
  }
}

async function pickFiles() {
  const b = await ensureBridge();
  if (b && b.pickFiles) {
    b.pickFiles((paths) => {
      if (paths && paths.length) addLocalPaths(paths);
    });
  } else {
    toast("请在桌面客户端窗口中拖拽或点击选择文件", "info");
  }
}

function setBusy(busy) {
  state.busy = busy;
  const btn = $("startBtn");
  btn.classList.toggle("busy", busy);
  btn.textContent = busy ? "取消处理" : "开始增强处理";
}

function appendLog(line) {
  const el = $("logBody");
  el.textContent += (el.textContent ? "\n" : "") + line;
  el.scrollTop = el.scrollHeight;
}

async function startOrCancel() {
  if (state.busy) {
    await apiPost("/api/jobs/cancel", {});
    return;
  }
  if (!state.queue.length) {
    toast("请先添加或拖入至少一个文件", "error");
    return;
  }
  if (!state.options.formats.size) {
    toast("请至少选择一种导出格式", "error");
    return;
  }

  $("logBody").textContent = "";
  $("progressFill").style.width = "0%";
  $("percentText").textContent = "0%";
  $("stageText").textContent = "正在初始化任务...";
  setBusy(true);

  try {
    await apiPost("/api/jobs/start", {
      files: state.queue.map((q) => q.path),
      options: {
        upscale_model_id: state.options.upscale_model_id,
        rife_model_id: state.options.rife_model_id,
        device: state.options.device,
        precision: state.options.precision,
        use_tensor_core: state.options.use_tensor_core,
        target_fps: state.options.target_fps,
        multiplier: state.options.multiplier,
        scale: state.options.scale,
        loop_mode: state.options.loop_mode,
        scene_cut_protect: state.options.scene_cut_protect,
        preserve_alpha: state.options.preserve_alpha,
        use_gifsicle: state.options.use_gifsicle,
        formats: Array.from(state.options.formats),
        emoji_max_mb: state.options.emoji_max_mb,
        copy_to_desktop: state.options.copy_to_desktop,
      },
    });
  } catch (err) {
    setBusy(false);
    toast(err.message, "error");
  }
}

function connectSSE() {
  const es = new EventSource("/api/jobs/events");
  es.addEventListener("progress", (ev) => {
    const d = JSON.parse(ev.data);
    $("progressFill").style.width = `${d.percent}%`;
    $("percentText").textContent = `${d.percent}%`;
    $("stageText").textContent = d.stage;
  });
  es.addEventListener("log", (ev) => {
    const d = JSON.parse(ev.data);
    appendLog(d.message);
  });
  es.addEventListener("item_done", (ev) => {
    const d = JSON.parse(ev.data);
    const res = d.result;
    state.resultsByInput[res.input_path] = res;
    const idx = state.queue.findIndex((q) => q.path === res.input_path);
    if (idx >= 0) state.activeIndex = idx;
    if (res.outputs && res.outputs.webp) state.selectedVariant = "webp";
    else if (res.outputs && res.outputs.emoji_gif) state.selectedVariant = "emoji_gif";
    renderFilmstrip();
    renderStage();
  });
  es.addEventListener("all_done", (ev) => {
    const d = JSON.parse(ev.data);
    setBusy(false);
    $("progressFill").style.width = "100%";
    $("percentText").textContent = "100%";
    $("stageText").textContent = "全部处理完成";
    if (d.gallery) {
      state.gallery = d.gallery;
      renderGallery();
    }
    toast("处理完成！可在画布中拉杆对比原图与成品", "success");
  });
  es.addEventListener("error", (ev) => {
    if (!ev.data) return;
    const d = JSON.parse(ev.data);
    setBusy(false);
    $("stageText").textContent = d.cancelled ? "已取消" : "处理出错";
    appendLog(`中断: ${d.message}`);
    toast(d.message, d.cancelled ? "info" : "error");
  });
  es.addEventListener("model_progress", (ev) => {
    const d = JSON.parse(ev.data);
    state.downloading[d.id] = {
      percent: d.percent,
      done: d.done || 0,
      total: d.total || 0,
      source: d.source || "",
    };
    if (state.view === "settings") renderSettings();
    if (state.setupModalOpen) renderSetupModal();
  });
  es.addEventListener("model_done", (ev) => {
    const d = JSON.parse(ev.data);
    delete state.downloading[d.id];
    delete state.setupErrors[`model:${d.id}`];
    if (state.bootstrap && d.models) state.bootstrap.models = d.models;
    renderModelsUI();
    if (state.view === "settings") renderSettings();
    if (state.setupModalOpen) renderSetupModal();
    const via = d.source ? `（${d.source}）` : "";
    toast(`模型下载完成: ${d.name}${via}`, "success");
  });
  es.addEventListener("model_error", (ev) => {
    const d = JSON.parse(ev.data);
    delete state.downloading[d.id];
    state.setupErrors[`model:${d.id}`] = d.error || "下载失败";
    if (state.view === "settings") renderSettings();
    if (state.setupModalOpen) renderSetupModal();
    toast(`模型下载失败: ${d.error}`, "error");
  });
  es.addEventListener("tool_progress", (ev) => {
    const d = JSON.parse(ev.data);
    state.downloadingTools[d.id] = {
      percent: d.percent,
      done: d.done || 0,
      total: d.total || 0,
      source: d.source || "",
    };
    if (state.view === "settings") renderSettings();
    if (state.setupModalOpen) renderSetupModal();
  });
  es.addEventListener("tool_done", (ev) => {
    const d = JSON.parse(ev.data);
    delete state.downloadingTools[d.id];
    delete state.setupErrors[`tool:${d.id}`];
    if (d.bootstrap) state.bootstrap = d.bootstrap;
    syncControlsFromState();
    if (state.view === "settings") renderSettings();
    if (state.setupModalOpen) renderSetupModal();
    const via = d.source ? `（${d.source}）` : "";
    toast(`工具安装就绪: ${d.name}${via}`, "success");
  });
  es.addEventListener("tool_error", (ev) => {
    const d = JSON.parse(ev.data);
    delete state.downloadingTools[d.id];
    state.setupErrors[`tool:${d.id}`] = d.error || "下载失败";
    if (state.view === "settings") renderSettings();
    if (state.setupModalOpen) renderSetupModal();
    toast(`工具下载失败: ${d.error}`, "error");
  });
  es.addEventListener("setup_all_done", (ev) => {
    const d = JSON.parse(ev.data);
    state.setupDownloadingAll = false;
    if (d.bootstrap) state.bootstrap = d.bootstrap;
    syncControlsFromState();
    if (state.view === "settings") renderSettings();
    if (state.setupModalOpen) renderSetupModal();
    if (d.fail_count > 0) {
      toast(`批量下载完成（成功 ${d.ok_count} 项，失败 ${d.fail_count} 项），可在设置中单独重试`, "error");
    } else {
      toast(`所有缺失组件已下载就绪（共 ${d.ok_count} 项）`, "success");
    }
  });
}

function computeMissingSetupItems(boot) {
  const items = [];
  const tools = boot.tools || {};
  ["ffmpeg", "gifsicle"].forEach((tid) => {
    const t = tools[tid];
    if (t && !t.installed) {
      items.push({
        key: `tool:${tid}`,
        kind: "tool",
        id: tid,
        name: t.name,
        tag: tid === "ffmpeg" ? "必选工具" : "可选工具",
        size_mb: t.size_mb,
        desc: t.description,
      });
    }
  });

  const models = [...(boot.models?.upscale || []), ...(boot.models?.rife || [])];
  models.forEach((m) => {
    if (m.arch !== "none" && !m.installed) {
      items.push({
        key: `model:${m.id}`,
        kind: "model",
        id: m.id,
        name: m.name,
        tag: `${m.kind === "upscale" ? "超分模型" : "插帧模型"} · ${m.badge}`,
        size_mb: m.size_mb,
        desc: `适用: ${m.suitable}`,
      });
    }
  });
  return items;
}

function isSetupItemInstalled(item) {
  if (!state.bootstrap) return false;
  if (item.kind === "tool") {
    return Boolean(state.bootstrap.tools?.[item.id]?.installed);
  }
  const allM = [...(state.bootstrap.models?.upscale || []), ...(state.bootstrap.models?.rife || [])];
  const found = allM.find((m) => m.id === item.id);
  return Boolean(found && found.installed);
}

function renderSetupModal() {
  const modal = $("setupModal");
  modal.classList.toggle("hidden", !state.setupModalOpen);
  if (!state.setupModalOpen || !state.bootstrap) return;

  const totalItems = state.setupItems.length;
  const remaining = state.setupItems.filter((it) => !isSetupItemInstalled(it));
  const remMb = remaining.reduce((acc, it) => acc + Number(it.size_mb || 0), 0);
  const mirrorLabel =
    state.options.download_mirror === "direct"
      ? "官方直连"
      : state.options.download_mirror === "custom"
      ? "自定义代理"
      : "gh-proxy + HF-Mirror 自动加速";

  $("setupModalSubtitle").textContent = remaining.length
    ? `当前有 ${remaining.length} 项模型或工具尚未安装，可一键补齐或稍后按需单独下载`
    : "所有缺失模型与工具已全部下载安装完成！";

  $("setupSummaryRow").innerHTML = `
    <span class="gtag">待补齐: ${remaining.length} / ${totalItems} 项</span>
    <span class="gtag">预计下载: 约 ${remMb.toFixed(1)} MB</span>
    <span class="gtag">当前源: ${mirrorLabel}</span>
  `;

  const host = $("setupMissingList");
  host.innerHTML = "";
  state.setupItems.forEach((item) => {
    const ok = isSetupItemInstalled(item);
    const dl =
      item.kind === "tool" ? state.downloadingTools[item.id] : state.downloading[item.id];
    const err = state.setupErrors[item.key];

    let pillHtml = `<span class="status-pill muted-pill">待下载 · ${item.size_mb} MB</span>`;
    if (ok) {
      pillHtml = `<span class="status-pill ok">已完成</span>`;
    } else if (dl !== undefined) {
      pillHtml = `<span class="status-pill" style="background:rgba(91,140,255,0.16);color:var(--accent-2);border:1px solid rgba(91,140,255,0.35);">${formatDlBadge(dl)}</span>`;
    } else if (err) {
      pillHtml = `<span class="status-pill miss" title="${err}">下载失败</span>`;
    }

    const row = document.createElement("div");
    row.className = "setup-item";
    row.innerHTML = `
      <div class="setup-item-main">
        <div class="setup-item-title">
          <span>${item.name}</span>
          <span class="gtag">${item.tag}</span>
        </div>
        <div class="setup-item-sub" title="${item.desc}">${item.desc}</div>
      </div>
      ${pillHtml}
    `;
    host.appendChild(row);
  });

  const dlAllBtn = $("setupDownloadAllBtn");
  const skipBtn = $("setupSkipBtn");
  const manualBtn = $("setupManualBtn");
  manualBtn.disabled = false;
  if (!remaining.length) {
    dlAllBtn.disabled = false;
    dlAllBtn.textContent = "全部就绪，开始使用";
    skipBtn.disabled = false;
  } else if (state.setupDownloadingAll) {
    dlAllBtn.disabled = true;
    dlAllBtn.textContent = "后台批量下载中...";
    skipBtn.disabled = false;
  } else {
    dlAllBtn.disabled = false;
    dlAllBtn.textContent = `一键全部下载 (约 ${remMb.toFixed(1)} MB)`;
    skipBtn.disabled = false;
  }
}

async function dismissSetupModal(goSettings = false) {
  state.setupModalOpen = false;
  renderSetupModal();
  if (goSettings) {
    state.view = "settings";
    renderNav();
    renderSettings();
  }
  try {
    state.bootstrap = await apiPost("/api/config", { setup_prompt_dismissed: true });
  } catch (_) {}
}

function maybeOpenFirstLaunchModal(boot) {
  if (!boot || !boot.config || boot.config.setup_prompt_dismissed) return;
  const missing = computeMissingSetupItems(boot);
  if (!missing.length) return;
  state.setupItems = missing;
  state.setupModalOpen = true;
  renderSetupModal();
}

function initSplitSlider() {
  const frame = $("splitFrame");
  const divider = $("splitDivider");
  const viewer = $("splitViewer");
  let dragging = false;

  const updateAtClientX = (clientX) => {
    const rect = frame.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.max(2, Math.min(98, ((clientX - rect.left) / rect.width) * 100));
    viewer.style.setProperty("--split", `${pct.toFixed(2)}%`);
  };

  divider.addEventListener("pointerdown", (e) => {
    dragging = true;
    divider.setPointerCapture(e.pointerId);
    updateAtClientX(e.clientX);
  });
  window.addEventListener("pointermove", (e) => {
    if (dragging) updateAtClientX(e.clientX);
  });
  window.addEventListener("pointerup", () => {
    dragging = false;
  });
}

window.exOnNativeDrop = (paths) => addLocalPaths(paths);
window.exSetDragOverlay = (active) => {
  $("dragOverlay").classList.toggle("hidden", !active);
};

async function init() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.view = btn.dataset.view;
      renderNav();
      if (state.view === "gallery") renderGallery();
      if (state.view === "settings") renderSettings();
    });
  });

  $("gotoModelsBtn").addEventListener("click", () => {
    state.view = "settings";
    renderNav();
    renderSettings();
  });
  $("gotoHardwareBtn").addEventListener("click", () => {
    state.view = "settings";
    renderNav();
    renderSettings();
  });
  $("railEnvBar").addEventListener("click", () => {
    state.view = "settings";
    renderNav();
    renderSettings();
  });

  document.querySelectorAll("#mirrorModePills .seg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.options.download_mirror = btn.dataset.mirror;
      renderSettings();
      try {
        state.bootstrap = await apiPost("/api/config", {
          download_mirror: state.options.download_mirror,
          custom_gh_proxy: $("cfgCustomProxy").value.trim(),
        });
        toast(`下载通道已切换为: ${btn.textContent}`, "success");
      } catch (err) {
        toast(`切换下载源失败: ${err.message}`, "error");
      }
    });
  });

  $("probeMirrorsBtn").addEventListener("click", async () => {
    const btn = $("probeMirrorsBtn");
    btn.disabled = true;
    btn.textContent = "测速中...";
    try {
      const data = await apiPost("/api/mirrors/probe", {
        custom_gh_proxy: $("cfgCustomProxy").value.trim(),
      });
      state.probeResults = data.results || [];
      renderSettings();
      toast("已完成当前网络各镜像源连通性探测", "success");
    } catch (err) {
      toast(`测速失败: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "测试各源连通性";
    }
  });

  const triggerToolDl = async (toolId) => {
    try {
      state.downloadingTools[toolId] = { percent: 0, source: "" };
      renderSettings();
      await apiPost("/api/tools/download", { id: toolId });
      toast(`开始后台下载 ${toolId}`, "info");
    } catch (err) {
      delete state.downloadingTools[toolId];
      renderSettings();
      toast(`下载失败: ${err.message}`, "error");
    }
  };
  $("dlFfmpegBtn").addEventListener("click", () => triggerToolDl("ffmpeg"));
  $("dlGifsicleBtn").addEventListener("click", () => triggerToolDl("gifsicle"));

  document.querySelectorAll("#viewModeSwitch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.stageMode = btn.dataset.stageMode;
      document.querySelectorAll("#viewModeSwitch .seg-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      renderStage();
    });
  });

  document.querySelectorAll("#variantPills .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      state.selectedVariant = btn.dataset.variant;
      renderStage();
    });
  });

  $("upscaleModelSelect").addEventListener("change", (e) => {
    state.options.upscale_model_id = e.target.value;
    renderModelsUI();
  });

  document.querySelectorAll("#hwModePills .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      const mode = btn.dataset.hwMode;
      const hw = state.bootstrap.hardware;
      if (mode === "cpu") {
        state.options.device = "cpu";
      } else if (hw.has_cuda && hw.gpus && hw.gpus.length) {
        const g = hw.gpus[0];
        state.options.device = g.device_id;
        state.options.precision = g.recommended_precision || "fp32";
        state.options.use_tensor_core = Boolean(g.recommended_tensor_core);
      }
      enforceAndRenderHardwareGating();
    });
  });
  $("gpuSelect").addEventListener("change", (e) => {
    const hw = state.bootstrap.hardware;
    const g = (hw.gpus || []).find((x) => x.device_id === e.target.value);
    state.options.device = e.target.value;
    if (g) {
      state.options.precision = g.recommended_precision || "fp32";
      state.options.use_tensor_core = Boolean(g.recommended_tensor_core);
    }
    enforceAndRenderHardwareGating();
  });
  document.querySelectorAll("#precisionPills .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      state.options.precision = btn.dataset.precision;
      enforceAndRenderHardwareGating();
    });
  });
  $("tensorCoreToggle").addEventListener("change", (e) => {
    if (e.target.disabled) return;
    state.options.use_tensor_core = e.target.checked;
    enforceAndRenderHardwareGating();
  });

  document.querySelectorAll("#fpsPills .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.options.target_fps = Number(btn.dataset.fps);
      state.options.preset = "";
      syncControlsFromState();
    });
  });
  document.querySelectorAll("#multPills .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.options.multiplier = Number(btn.dataset.mult);
      state.options.preset = "";
      syncControlsFromState();
    });
  });
  document.querySelectorAll("#scalePills .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.options.scale = Number(btn.dataset.scale);
      state.options.preset = "";
      syncControlsFromState();
    });
  });
  document.querySelectorAll("#loopPills .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.options.loop_mode = btn.dataset.loop;
      syncControlsFromState();
    });
  });

  $("chipSceneCut").addEventListener("click", () => {
    state.options.scene_cut_protect = !state.options.scene_cut_protect;
    syncControlsFromState();
  });
  $("chipAlpha").addEventListener("click", () => {
    state.options.preserve_alpha = !state.options.preserve_alpha;
    syncControlsFromState();
  });
  $("chipGifsicle").addEventListener("click", () => {
    if ($("chipGifsicle").disabled) return;
    state.options.use_gifsicle = !state.options.use_gifsicle;
    syncControlsFromState();
  });

  document.querySelectorAll("#formatChips .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const f = chip.dataset.fmt;
      if (state.options.formats.has(f)) state.options.formats.delete(f);
      else state.options.formats.add(f);
      state.options.preset = "";
      syncControlsFromState();
    });
  });

  $("emojiMaxSlider").addEventListener("input", (e) => {
    state.options.emoji_max_mb = Number(e.target.value);
    $("emojiMaxVal").textContent = `${state.options.emoji_max_mb.toFixed(1)} MB`;
  });
  $("copyDesktopToggle").addEventListener("change", (e) => {
    state.options.copy_to_desktop = e.target.checked;
  });

  $("logToggleBtn").addEventListener("click", () => {
    const body = $("logBody");
    const open = body.classList.toggle("hidden");
    $("logArrow").textContent = open ? "▾" : "▴";
  });

  $("emptyDropzone").addEventListener("click", (e) => {
    if (e.target.closest("#emptyGalleryBtn") || e.target.closest("#emptyAddBtn")) return;
    pickFiles();
  });
  $("emptyAddBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    pickFiles();
  });
  $("filmstripAddBtn").addEventListener("click", pickFiles);
  $("emptyGalleryBtn").addEventListener("click", () => {
    state.view = "gallery";
    renderNav();
    renderGallery();
  });
  $("startBtn").addEventListener("click", startOrCancel);
  $("openOutBtn").addEventListener("click", () => apiPost("/api/action/open-folder", {}));
  $("galleryOpenFolderBtn").addEventListener("click", () => apiPost("/api/action/open-folder", {}));

  $("copyCurBtn").addEventListener("click", async () => {
    const out = getVariantEntry(getActiveResult(), state.selectedVariant);
    if (!out) return;
    await apiPost("/api/action/copy-desktop", { path: out.path });
    toast(`已复制到桌面: ${out.name}`, "success");
  });
  $("openExtBtn").addEventListener("click", async () => {
    const out = getVariantEntry(getActiveResult(), state.selectedVariant);
    if (!out) return;
    await apiPost("/api/action/open-external", { path: out.path });
  });

  $("refreshGalleryBtn").addEventListener("click", async () => {
    const g = await apiGet("/api/gallery");
    state.gallery = g.items || [];
    renderGallery();
    toast("画廊已刷新", "success");
  });

  $("pickOutdirBtn").addEventListener("click", async () => {
    const b = await ensureBridge();
    if (b && b.pickFolder) {
      b.pickFolder($("cfgOutdir").value, (folder) => {
        if (folder) $("cfgOutdir").value = folder;
      });
    }
  });
  $("pickModelsDirBtn").addEventListener("click", async () => {
    const b = await ensureBridge();
    if (b && b.pickFolder) {
      b.pickFolder($("cfgModelsDir").value, (folder) => {
        if (folder) $("cfgModelsDir").value = folder;
      });
    }
  });

  $("refreshHwBtn").addEventListener("click", async () => {
    const boot = await apiPost("/api/hardware/refresh", { apply_recommended: true });
    state.bootstrap = boot;
    state.options.device = boot.config.device;
    state.options.precision = boot.config.precision;
    state.options.use_tensor_core = boot.config.use_tensor_core;
    syncControlsFromState();
    renderSettings();
    toast("已重新检测硬件并应用推荐配置", "success");
  });

  $("saveSettingsBtn").addEventListener("click", async () => {
    try {
      state.bootstrap = await apiPost("/api/config", {
        models_dir: $("cfgModelsDir").value.trim(),
        output_dir: $("cfgOutdir").value.trim(),
        ffmpeg_path: $("cfgFfmpeg").value.trim(),
        gifsicle_path: $("cfgGifsicle").value.trim(),
        device: state.options.device,
        precision: state.options.precision,
        use_tensor_core: state.options.use_tensor_core,
        upscale_model_id: state.options.upscale_model_id,
        rife_model_id: state.options.rife_model_id,
        download_mirror: state.options.download_mirror,
        custom_gh_proxy: $("cfgCustomProxy").value.trim(),
      });
      state.options.custom_gh_proxy = state.bootstrap.config.custom_gh_proxy || "";
      state.gallery = state.bootstrap.gallery || [];
      syncControlsFromState();
      renderSettings();
      renderGallery();
      toast("配置已保存", "success");
    } catch (err) {
      toast(`保存失败: ${err.message}`, "error");
    }
  });

  window.addEventListener("resize", () => renderStage());
  initSplitSlider();

  const boot = await apiGet("/api/bootstrap");
  state.bootstrap = boot;
  state.gallery = boot.gallery || [];
  state.options.device = boot.config.device;
  state.options.precision = boot.config.precision;
  state.options.use_tensor_core = boot.config.use_tensor_core;
  state.options.upscale_model_id = boot.config.upscale_model_id;
  state.options.rife_model_id = boot.config.rife_model_id;
  state.options.scene_cut_protect = boot.config.scene_cut_protect;
  state.options.preserve_alpha = boot.config.preserve_alpha;
  state.options.use_gifsicle = boot.config.use_gifsicle;
  state.options.emoji_max_mb = boot.config.emoji_max_mb;
  state.options.copy_to_desktop = boot.config.copy_to_desktop;
  state.options.download_mirror = boot.config.download_mirror || "auto";
  state.options.custom_gh_proxy = boot.config.custom_gh_proxy || "";

  const defPreset = (boot.presets || []).find((p) => p.key === boot.config.default_preset);
  if (defPreset) applyPreset(defPreset);
  else syncControlsFromState();

  renderNav();
  renderGallery();
  renderSettings();
  connectSSE();

  $("setupCloseBtn").addEventListener("click", () => dismissSetupModal(false));
  $("setupSkipBtn").addEventListener("click", () => dismissSetupModal(false));
  $("setupManualBtn").addEventListener("click", () => dismissSetupModal(true));
  $("setupDownloadAllBtn").addEventListener("click", async () => {
    const remaining = state.setupItems.filter((it) => !isSetupItemInstalled(it));
    if (!remaining.length) {
      dismissSetupModal(false);
      return;
    }
    state.setupDownloadingAll = true;
    state.setupErrors = {};
    renderSetupModal();
    try {
      await apiPost("/api/setup/download-all", {});
      toast("已启动一键全部下载，请稍候...", "info");
    } catch (err) {
      state.setupDownloadingAll = false;
      renderSetupModal();
      toast(`启动批量下载失败: ${err.message}`, "error");
    }
  });

  maybeOpenFirstLaunchModal(boot);
}

init().catch((err) => {
  console.error(err);
  toast(`初始化失败: ${err.message}`, "error");
});
