/* Indoor Spatial Vision — Real-Time Bounding Box Detector & Collaborative Labelling Studio */
(() => {
  "use strict";

  // =========================================================================
  // Global State
  // =========================================================================
  const state = {
    token: localStorage.getItem("indoor_access_token") || "",
    activeTab: "live",
    categories: [],
    activeCategoryId: null,

    // Live Detector State
    ws: null,
    liveRunning: false,
    liveSourceType: null, // "camera" | "video" | "image" | "demo"
    facingMode: "environment",
    mediaStream: null,
    staticLiveImage: null,
    demoFrameIdx: 0,
    demoTotalFrames: 2213,
    demoCurrentImg: null,
    wsBusy: false,
    latestDetections: [],
    lastFrameTimes: [],
    captureCanvas: document.createElement("canvas"),

    // Labelling Studio State
    images: [],
    statusFilter: "all",
    currentImage: null, // metadata + annotations
    loadedImgEl: null,
    boxes: [],
    selectedBoxIdx: -1,
    undoStack: [],
    tool: "draw", // "draw" | "select"
    zoom: 1.0,
    dirty: false,
    dragAction: null, // { mode: "create"|"move"|"resize", handle?, startX, startY, origBox }
    cursorImgPos: null,
  };

  // =========================================================================
  // DOM Helpers & Authenticated Fetch
  // =========================================================================
  const $ = (id) => document.getElementById(id);

  function showToast(msg, duration = 2600) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.classList.add("hidden"), duration);
  }

  async function apiFetch(url, options = {}) {
    const headers = new Headers(options.headers || {});
    if (state.token) {
      headers.set("X-Access-Token", state.token);
    }
    if (options.json !== undefined) {
      headers.set("Content-Type", "application/json");
      options.body = JSON.stringify(options.json);
      delete options.json;
    }
    options.headers = headers;
    const res = await fetch(url, options);
    if (res.status === 401) {
      $("authModal").classList.remove("hidden");
      throw new Error("Unauthorized");
    }
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const err = await res.json();
        detail = err.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      return res.json();
    }
    return res;
  }

  function authUrl(path) {
    if (!state.token) return path;
    const sep = path.includes("?") ? "&" : "?";
    return `${path}${sep}token=${encodeURIComponent(state.token)}`;
  }

  // =========================================================================
  // Bootstrap & Topbar
  // =========================================================================
  async function bootstrap() {
    try {
      const health = await fetch("/api/health").then((r) => r.json());
      if (health.auth_required && !state.token) {
        $("authModal").classList.remove("hidden");
        return;
      }
      await loadWorkspaceState();
      $("authModal").classList.add("hidden");
    } catch (err) {
      console.error("Bootstrap error:", err);
    }
  }

  async function loadWorkspaceState() {
    const data = await apiFetch("/api/state");
    state.categories = data.categories || [];
    if (state.categories.length > 0 && !state.categories.some((c) => c.id === state.activeCategoryId)) {
      state.activeCategoryId = state.categories[0].id;
    }
    state.demoTotalFrames = data.demo_frames_count || 2213;
    populateModelSelect(data.detector);
    renderCategories();
    await refreshImageQueue();
  }

  function populateModelSelect(detStatus) {
    const sel = $("modelSelect");
    sel.innerHTML = "";
    for (const m of detStatus.available_models || []) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.label;
      if (m.id === detStatus.active_model) opt.selected = true;
      sel.appendChild(opt);
    }
  }

  $("modelSelect").addEventListener("change", async (e) => {
    const modelId = e.target.value;
    showToast(`Loading model ${modelId}...`);
    try {
      const st = await apiFetch("/api/models/select", {
        method: "POST",
        json: { model_id: modelId },
      });
      populateModelSelect(st);
      showToast(`Active model switched to ${st.active_model} (${st.device})`);
      if (state.liveSourceType === "image" && state.staticLiveImage) {
        runSingleStaticLiveInference();
      }
    } catch (err) {
      showToast(`Model load error: ${err.message}`, 4000);
    }
  });

  $("authForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    state.token = $("authTokenInput").value.trim();
    localStorage.setItem("indoor_access_token", state.token);
    try {
      await loadWorkspaceState();
      $("authError").classList.add("hidden");
      $("authModal").classList.add("hidden");
      showToast("Workspace unlocked!");
    } catch (_) {
      $("authError").classList.remove("hidden");
    }
  });

  // Tab Switching
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
    $("tab-live").classList.toggle("active", tabName === "live");
    $("tab-label").classList.toggle("active", tabName === "label");
    if (tabName === "label") {
      requestAnimationFrame(renderEditorCanvas);
    }
  }

  // =========================================================================
  // TAB 1: REAL-TIME BOUNDING BOX DETECTOR (WebSocket + Canvas)
  // =========================================================================
  const liveVideo = $("liveVideo");
  const liveCanvas = $("liveCanvas");
  const liveCtx = liveCanvas.getContext("2d");

  function setWsBadge(online, text) {
    const b = $("wsBadge");
    b.textContent = text;
    b.className = `status-badge ${online ? "online" : "offline"}`;
  }

  function getLiveConfig() {
    return {
      type: "config",
      conf: parseFloat($("liveConf").value),
      iou: parseFloat($("liveIou").value),
      imgsz: parseInt($("liveImgsz").value, 10),
      mode: $("liveProjMode").value,
    };
  }

  function sendLiveConfig() {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify(getLiveConfig()));
    }
    if (state.liveSourceType === "image" && state.staticLiveImage) {
      runSingleStaticLiveInference();
    }
  }

  $("liveConf").addEventListener("input", (e) => {
    $("liveConfVal").textContent = parseFloat(e.target.value).toFixed(2);
    sendLiveConfig();
  });
  $("liveIou").addEventListener("input", (e) => {
    $("liveIouVal").textContent = parseFloat(e.target.value).toFixed(2);
    sendLiveConfig();
  });
  $("liveImgsz").addEventListener("change", sendLiveConfig);
  $("liveProjMode").addEventListener("change", sendLiveConfig);

  function ensureWebSocket() {
    return new Promise((resolve, reject) => {
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        sendLiveConfig();
        return resolve(state.ws);
      }
      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = authUrl(`${proto}//${location.host}/ws/detect`);
      const ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";

      ws.onopen = () => {
        state.ws = ws;
        state.wsBusy = false;
        setWsBadge(true, "Live WS");
        ws.send(JSON.stringify(getLiveConfig()));
        resolve(ws);
      };

      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "detections") {
            state.wsBusy = false;
            state.latestDetections = msg.detections || [];
            updateLiveTelemetry(msg);
            if (state.liveSourceType === "image" || state.liveSourceType === "demo") {
              drawLiveOverlay();
            }
          }
        } catch (err) {
          state.wsBusy = false;
          console.error("WS parse error:", err);
        }
      };

      ws.onclose = () => {
        state.ws = null;
        state.wsBusy = false;
        setWsBadge(false, "Idle");
      };

      ws.onerror = (err) => {
        state.wsBusy = false;
        reject(err);
      };
    });
  }

  function updateLiveTelemetry(msg) {
    const now = performance.now();
    state.lastFrameTimes.push(now);
    while (state.lastFrameTimes.length > 0 && now - state.lastFrameTimes[0] > 2000) {
      state.lastFrameTimes.shift();
    }
    const fps =
      state.lastFrameTimes.length > 1
        ? ((state.lastFrameTimes.length - 1) * 1000) / (now - state.lastFrameTimes[0])
        : 0.0;

    $("metricFps").textContent = fps.toFixed(1);
    $("metricMs").textContent = `${msg.inference_ms} ms`;
    $("metricCount").textContent = String(msg.count);
    $("metricRes").textContent = `${msg.width}×${msg.height}`;

    // Per-class tally chips
    const counts = {};
    const colors = {};
    for (const d of state.latestDetections) {
      counts[d.label] = (counts[d.label] || 0) + 1;
      colors[d.label] = d.color;
    }
    const summaryEl = $("liveClassSummary");
    const entries = Object.entries(counts);
    if (entries.length === 0) {
      summaryEl.innerHTML = '<span class="muted-sm">No objects above threshold.</span>';
    } else {
      summaryEl.innerHTML = entries
        .map(
          ([lbl, c]) =>
            `<span class="class-chip" style="border-left-color:${colors[lbl]}">${lbl}: <strong>${c}</strong></span>`
        )
        .join("");
    }

    const listEl = $("liveDetList");
    listEl.innerHTML = state.latestDetections
      .slice(0, 30)
      .map(
        (d) => `
        <div class="det-item">
          <div class="row-gap" style="align-items:center">
            <span class="swatch" style="background:${d.color}"></span>
            <strong>${d.label}</strong>
          </div>
          <span class="muted-sm">${(d.confidence * 100).toFixed(0)}%</span>
        </div>`
      )
      .join("");
  }

  function stopLiveStream() {
    state.liveRunning = false;
    state.liveSourceType = null;
    state.latestDetections = [];
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => t.stop());
      state.mediaStream = null;
    }
    liveVideo.pause();
    liveVideo.removeAttribute("src");
    liveVideo.srcObject = null;
    if (state.ws) {
      state.ws.close();
      state.ws = null;
    }
    $("btnStopLive").disabled = true;
    $("btnCaptureToLabeller").disabled = true;
    $("btnFlipCam").classList.add("hidden");
    setWsBadge(false, "Idle");
  }

  $("btnStopLive").addEventListener("click", () => {
    stopLiveStream();
    $("livePlaceholder").classList.remove("hidden");
  });

  // 1) Start Webcam / Smartphone Camera
  async function startCamera() {
    stopLiveStream();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showToast("Camera API requires localhost or HTTPS (Cloudflare Tunnel provides HTTPS automatically).", 4500);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: state.facingMode }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      await ensureWebSocket();
      state.mediaStream = stream;
      liveVideo.srcObject = stream;
      await liveVideo.play();
      state.liveRunning = true;
      state.liveSourceType = "camera";
      $("livePlaceholder").classList.add("hidden");
      $("btnStopLive").disabled = false;
      $("btnCaptureToLabeller").disabled = false;
      $("btnFlipCam").classList.remove("hidden");
      requestAnimationFrame(liveRenderLoop);
    } catch (err) {
      showToast(`Camera access failed: ${err.message}`, 4000);
    }
  }

  $("btnStartCam").addEventListener("click", startCamera);
  $("btnFlipCam").addEventListener("click", () => {
    state.facingMode = state.facingMode === "environment" ? "user" : "environment";
    startCamera();
  });

  // 2) Load Walkthrough Video File or Static 360° / Photo Image
  $("liveMediaInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    stopLiveStream();
    await ensureWebSocket();

    const objUrl = URL.createObjectURL(file);
    if (file.type.startsWith("video/")) {
      liveVideo.src = objUrl;
      liveVideo.loop = true;
      await liveVideo.play();
      state.liveRunning = true;
      state.liveSourceType = "video";
      $("livePlaceholder").classList.add("hidden");
      $("btnStopLive").disabled = false;
      $("btnCaptureToLabeller").disabled = false;
      requestAnimationFrame(liveRenderLoop);
    } else {
      const img = new Image();
      img.onload = () => {
        state.staticLiveImage = img;
        state.liveRunning = true;
        state.liveSourceType = "image";
        // Auto-suggest 360_tiles if 2:1 equirectangular aspect ratio detected
        if (Math.abs(img.width / img.height - 2.0) < 0.12 && img.width >= 1600) {
          $("liveProjMode").value = "360_tiles";
          sendLiveConfig();
          showToast("Detected 2:1 panorama — enabled 360° Multi-Tile projection mode!");
        }
        $("livePlaceholder").classList.add("hidden");
        $("btnStopLive").disabled = false;
        $("btnCaptureToLabeller").disabled = false;
        runSingleStaticLiveInference();
      };
      img.src = objUrl;
    }
    e.target.value = "";
  });

  function runSingleStaticLiveInference() {
    if (!state.staticLiveImage || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    const img = state.staticLiveImage;
    liveCanvas.width = img.width;
    liveCanvas.height = img.height;
    liveCtx.drawImage(img, 0, 0);

    state.captureCanvas.width = img.width;
    state.captureCanvas.height = img.height;
    state.captureCanvas.getContext("2d").drawImage(img, 0, 0);
    state.captureCanvas.toBlob(
      (blob) => {
        if (blob && state.ws && state.ws.readyState === WebSocket.OPEN) {
          blob.arrayBuffer().then((buf) => state.ws.send(buf));
        }
      },
      "image/jpeg",
      0.88
    );
  }

  // 3) Stream Local TUT Indoor Walkthrough Sequence Live
  $("btnDemoWalk").addEventListener("click", async () => {
    stopLiveStream();
    try {
      await ensureWebSocket();
      state.liveRunning = true;
      state.liveSourceType = "demo";
      $("livePlaceholder").classList.add("hidden");
      $("btnStopLive").disabled = false;
      $("btnCaptureToLabeller").disabled = false;
      pumpNextDemoFrame();
    } catch (err) {
      showToast(`Could not start walkthrough stream: ${err.message}`, 3500);
    }
  });

  function pumpNextDemoFrame() {
    if (!state.liveRunning || state.liveSourceType !== "demo") return;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (!state.liveRunning || state.liveSourceType !== "demo") return;
      state.demoCurrentImg = img;
      drawLiveOverlay();

      // Scale down capture payload to 640w before sending over WS for high FPS
      const scale = Math.min(1.0, 640 / img.width);
      const cw = Math.round(img.width * scale);
      const ch = Math.round(img.height * scale);
      state.captureCanvas.width = cw;
      state.captureCanvas.height = ch;
      state.captureCanvas.getContext("2d").drawImage(img, 0, 0, cw, ch);
      state.captureCanvas.toBlob(
        (blob) => {
          if (blob && state.ws && state.ws.readyState === WebSocket.OPEN) {
            state.wsBusy = true;
            blob.arrayBuffer().then((buf) => state.ws.send(buf));
          }
          state.demoFrameIdx = (state.demoFrameIdx + 1) % Math.max(1, state.demoTotalFrames);
          setTimeout(pumpNextDemoFrame, 120);
        },
        "image/jpeg",
        0.82
      );
    };
    img.onerror = () => {
      showToast("Local TUT Indoor frames not available on server.", 3500);
      stopLiveStream();
    };
    img.src = authUrl(`/api/demo-frame/${state.demoFrameIdx}`);
  }

  function liveRenderLoop() {
    if (!state.liveRunning || (state.liveSourceType !== "camera" && state.liveSourceType !== "video")) {
      return;
    }
    if (liveVideo.readyState >= 2 && liveVideo.videoWidth > 0) {
      drawLiveOverlay();
      if (!state.wsBusy && state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.wsBusy = true;
        const maxSendW = parseInt($("liveImgsz").value, 10) <= 480 ? 640 : 960;
        const scale = Math.min(1.0, maxSendW / liveVideo.videoWidth);
        const cw = Math.round(liveVideo.videoWidth * scale);
        const ch = Math.round(liveVideo.videoHeight * scale);
        state.captureCanvas.width = cw;
        state.captureCanvas.height = ch;
        state.captureCanvas.getContext("2d").drawImage(liveVideo, 0, 0, cw, ch);
        state.captureCanvas.toBlob(
          (blob) => {
            if (blob && state.ws && state.ws.readyState === WebSocket.OPEN) {
              blob.arrayBuffer().then((buf) => state.ws.send(buf));
            } else {
              state.wsBusy = false;
            }
          },
          "image/jpeg",
          0.78
        );
      }
    }
    requestAnimationFrame(liveRenderLoop);
  }

  function drawLiveOverlay() {
    let srcEl = null;
    let w = 0;
    let h = 0;
    if (state.liveSourceType === "camera" || state.liveSourceType === "video") {
      srcEl = liveVideo;
      w = liveVideo.videoWidth;
      h = liveVideo.videoHeight;
    } else if (state.liveSourceType === "image" && state.staticLiveImage) {
      srcEl = state.staticLiveImage;
      w = srcEl.width;
      h = srcEl.height;
    } else if (state.liveSourceType === "demo" && state.demoCurrentImg) {
      srcEl = state.demoCurrentImg;
      w = srcEl.width;
      h = srcEl.height;
    }
    if (!srcEl || !w || !h) return;

    if (liveCanvas.width !== w || liveCanvas.height !== h) {
      liveCanvas.width = w;
      liveCanvas.height = h;
    }
    liveCtx.drawImage(srcEl, 0, 0, w, h);

    // Render crisp real-time bounding boxes using normalized coordinates [nx1, ny1, nx2, ny2]
    const lineW = Math.max(2, Math.round(w / 420));
    const fontPx = Math.max(12, Math.round(w / 72));
    liveCtx.font = `700 ${fontPx}px Inter, system-ui, sans-serif`;

    for (const d of state.latestDetections) {
      const x1 = d.nx1 * w;
      const y1 = d.ny1 * h;
      const bw = (d.nx2 - d.nx1) * w;
      const bh = (d.ny2 - d.ny1) * h;

      liveCtx.strokeStyle = d.color || "#3b82f6";
      liveCtx.lineWidth = lineW;
      liveCtx.fillStyle = hexToRgba(d.color || "#3b82f6", 0.14);
      liveCtx.fillRect(x1, y1, bw, bh);
      liveCtx.strokeRect(x1, y1, bw, bh);

      const label = `${d.label} ${(d.confidence * 100).toFixed(0)}%`;
      const tw = liveCtx.measureText(label).width + 12;
      const th = fontPx + 8;
      const ly = y1 > th + 2 ? y1 - th : y1;

      liveCtx.fillStyle = d.color || "#3b82f6";
      liveCtx.fillRect(x1, ly, tw, th);
      liveCtx.fillStyle = "#ffffff";
      liveCtx.fillText(label, x1 + 6, ly + fontPx + 1);
    }
  }

  // Capture Live Frame + AI Boxes Directly into Labelling Studio
  $("btnCaptureToLabeller").addEventListener("click", () => {
    if (!liveCanvas.width || !liveCanvas.height) return;
    // Snapshot clean frame without drawn overlay labels
    const snap = document.createElement("canvas");
    let srcEl =
      state.liveSourceType === "image"
        ? state.staticLiveImage
        : state.liveSourceType === "demo"
        ? state.demoCurrentImg
        : liveVideo;
    if (!srcEl) return;

    const w = liveCanvas.width;
    const h = liveCanvas.height;
    snap.width = w;
    snap.height = h;
    snap.getContext("2d").drawImage(srcEl, 0, 0, w, h);

    const scaledDets = state.latestDetections.map((d) => ({
      label: d.label,
      confidence: d.confidence,
      x1: d.nx1 * w,
      y1: d.ny1 * h,
      x2: d.nx2 * w,
      y2: d.ny2 * h,
    }));

    snap.toBlob(
      async (blob) => {
        if (!blob) return;
        const fd = new FormData();
        fd.append("file", blob, `capture_${Date.now()}.jpg`);
        fd.append("detections_json", JSON.stringify(scaledDets));
        fd.append("auto_create_categories", "true");
        try {
          const saved = await apiFetch("/api/images/capture", { method: "POST", body: fd });
          await loadWorkspaceState();
          showToast(`Captured frame (${saved.annotations.length} AI boxes) -> Labelling Studio!`);
          switchTab("label");
          await selectImageForEditing(saved.id);
        } catch (err) {
          showToast(`Capture failed: ${err.message}`, 3500);
        }
      },
      "image/jpeg",
      0.93
    );
  });

  // =========================================================================
  // TAB 2: COLLABORATIVE WEB LABELLING STUDIO
  // =========================================================================
  const editorCanvas = $("editorCanvas");
  const editorCtx = editorCanvas.getContext("2d");

  function hexToRgba(hex, alpha) {
    const clean = hex.replace("#", "");
    const num = parseInt(clean.length === 3 ? clean.replace(/(.)/g, "$1$1") : clean, 16);
    const r = (num >> 16) & 255;
    const g = (num >> 8) & 255;
    const b = num & 255;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  function categoryById(cid) {
    return state.categories.find((c) => c.id === cid) || { id: cid, name: `class_${cid}`, color: "#3b82f6" };
  }

  // --- Dynamic Category Management ---
  function renderCategories() {
    const list = $("categoryList");
    list.innerHTML = "";
    state.categories.forEach((cat, idx) => {
      const row = document.createElement("div");
      row.className = `cat-item ${cat.id === state.activeCategoryId ? "active" : ""}`;
      const hotkey = idx < 9 ? `<span class="hotkey">${idx + 1}</span>` : "";
      row.innerHTML = `
        <div class="row-gap" style="align-items:center; min-width:0; flex:1">
          <span class="swatch" style="background:${cat.color}"></span>
          ${hotkey}
          <span class="img-name" title="${cat.name}">${cat.name}</span>
        </div>
        <div class="row-gap" style="align-items:center">
          <span class="muted-sm">${cat.annotation_count ?? 0}</span>
          <button class="icon-btn" data-del-cat="${cat.id}" title="Delete category">✕</button>
        </div>
      `;
      row.addEventListener("click", (ev) => {
        if (ev.target.dataset.delCat) return;
        selectActiveCategory(cat.id);
      });
      row.querySelector("[data-del-cat]").addEventListener("click", async (ev) => {
        ev.stopPropagation();
        if (!confirm(`Delete category "${cat.name}" and any boxes assigned to it?`)) return;
        try {
          await apiFetch(`/api/categories/${cat.id}`, { method: "DELETE" });
          state.boxes = state.boxes.filter((b) => b.category_id !== cat.id);
          await loadWorkspaceState();
          renderFrameBoxesList();
          renderEditorCanvas();
          showToast(`Deleted category "${cat.name}"`);
        } catch (err) {
          showToast(`Delete failed: ${err.message}`, 3500);
        }
      });
      list.appendChild(row);
    });
  }

  function selectActiveCategory(catId) {
    state.activeCategoryId = catId;
    if (state.selectedBoxIdx >= 0 && state.boxes[state.selectedBoxIdx]) {
      pushUndo();
      state.boxes[state.selectedBoxIdx].category_id = catId;
      markDirty();
      renderFrameBoxesList();
      renderEditorCanvas();
    }
    renderCategories();
  }

  $("addCategoryForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = $("newCatName").value.trim();
    const color = $("newCatColor").value;
    if (!name) return;
    try {
      const created = await apiFetch("/api/categories", {
        method: "POST",
        json: { name, color },
      });
      $("newCatName").value = "";
      state.categories.push(created);
      state.activeCategoryId = created.id;
      renderCategories();
      showToast(`Added category "${created.name}"`);
    } catch (err) {
      showToast(err.message, 3500);
    }
  });

  // --- Image Queue & Uploads ---
  async function refreshImageQueue() {
    const imgs = await apiFetch(`/api/images?status=${encodeURIComponent(state.statusFilter)}`);
    state.images = imgs;
    $("queueStats").textContent = `${imgs.length} imgs`;
    $("navImgCount").textContent = String(imgs.length);

    const list = $("imageQueueList");
    if (imgs.length === 0) {
      list.innerHTML = '<div class="muted-sm" style="padding:10px">No images match filter. Upload images or import TUT frames above.</div>';
      return;
    }
    list.innerHTML = "";
    for (const img of imgs) {
      const row = document.createElement("div");
      row.className = `image-item ${state.currentImage && state.currentImage.id === img.id ? "active" : ""}`;
      row.innerHTML = `
        <span class="status-dot ${img.status}" title="Status: ${img.status}"></span>
        <span class="img-name" title="${img.filename}">${img.filename}</span>
        <span class="pill">${img.box_count}</span>
        <button class="icon-btn" data-del-img="${img.id}" title="Delete image">✕</button>
      `;
      row.addEventListener("click", (ev) => {
        if (ev.target.dataset.delImg) return;
        selectImageForEditing(img.id);
      });
      row.querySelector("[data-del-img]").addEventListener("click", async (ev) => {
        ev.stopPropagation();
        if (!confirm(`Delete "${img.filename}" from labelling workspace?`)) return;
        await apiFetch(`/api/images/${img.id}`, { method: "DELETE" });
        if (state.currentImage && state.currentImage.id === img.id) {
          state.currentImage = null;
          state.loadedImgEl = null;
          state.boxes = [];
          $("editorPlaceholder").classList.remove("hidden");
        }
        await refreshImageQueue();
      });
      list.appendChild(row);
    }
  }

  $("statusFilterPills").querySelectorAll(".pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.statusFilter = btn.dataset.status;
      $("statusFilterPills").querySelectorAll(".pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
      refreshImageQueue();
    });
  });

  $("uploadImagesInput").addEventListener("change", async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    showToast(`Uploading ${files.length} image(s)...`);
    try {
      const res = await apiFetch("/api/images/upload", { method: "POST", body: fd });
      await refreshImageQueue();
      showToast(`Uploaded ${res.uploaded} image(s)!`);
      if (res.images && res.images.length > 0) {
        await selectImageForEditing(res.images[0].id);
      }
    } catch (err) {
      showToast(`Upload failed: ${err.message}`, 4000);
    }
    e.target.value = "";
  });

  $("btnImportTut").addEventListener("click", async () => {
    showToast("Importing 24 stratified frames from local TUT Indoor Dataset...");
    try {
      const res = await apiFetch("/api/images/import-tut", {
        method: "POST",
        json: { limit: 24, include_ground_truth: true },
      });
      await loadWorkspaceState();
      showToast(`Imported ${res.imported} TUT Indoor frames!`);
      if (!state.currentImage && state.images.length > 0) {
        await selectImageForEditing(state.images[0].id);
      }
    } catch (err) {
      showToast(`Import failed: ${err.message}`, 4000);
    }
  });

  async function selectImageForEditing(imageId) {
    if (state.dirty && state.currentImage) {
      await saveCurrentAnnotations();
    }
    const detail = await apiFetch(`/api/images/${imageId}`);
    const imgEl = new Image();
    imgEl.onload = () => {
      state.currentImage = detail;
      state.loadedImgEl = imgEl;
      state.boxes = (detail.annotations || []).map((a) => ({
        id: a.id,
        category_id: a.category_id,
        x1: a.x1,
        y1: a.y1,
        x2: a.x2,
        y2: a.y2,
        source: a.source || "manual",
        confidence: a.confidence,
      }));
      state.selectedBoxIdx = -1;
      state.undoStack = [];
      state.dirty = false;
      state.zoom = 1.0;
      $("editorPlaceholder").classList.add("hidden");
      $("editorFileInfo").textContent = `${detail.filename} (${detail.width}×${detail.height}) · Status: ${detail.status.toUpperCase()}`;
      $("editorSaveState").textContent = "Saved";
      refreshImageQueue();
      renderFrameBoxesList();
      renderEditorCanvas();
    };
    imgEl.src = authUrl(`/api/images/${imageId}/file?t=${detail.updated_at}`);
  }

  // --- Undo, Save, Auto-Label & Export ---
  function pushUndo() {
    state.undoStack.push(JSON.stringify(state.boxes));
    if (state.undoStack.length > 40) state.undoStack.shift();
  }

  function undoEdit() {
    if (!state.undoStack.length) return;
    state.boxes = JSON.parse(state.undoStack.pop());
    state.selectedBoxIdx = -1;
    markDirty();
    renderFrameBoxesList();
    renderEditorCanvas();
  }

  function markDirty() {
    state.dirty = true;
    $("editorSaveState").textContent = "Unsaved changes *";
  }

  async function saveCurrentAnnotations(explicitStatus = null) {
    if (!state.currentImage) return;
    const updated = await apiFetch(`/api/images/${state.currentImage.id}/annotations`, {
      method: "PUT",
      json: {
        boxes: state.boxes,
        status: explicitStatus,
      },
    });
    state.currentImage = updated;
    state.dirty = false;
    $("editorFileInfo").textContent = `${updated.filename} (${updated.width}×${updated.height}) · Status: ${updated.status.toUpperCase()}`;
    $("editorSaveState").textContent = "All changes saved ✓";
    await loadWorkspaceState();
  }

  $("btnSaveDraft").addEventListener("click", async () => {
    await saveCurrentAnnotations("draft");
    showToast("Saved draft annotations");
  });

  $("btnVerifyNext").addEventListener("click", verifyAndAdvance);

  async function verifyAndAdvance() {
    if (!state.currentImage) return;
    const curId = state.currentImage.id;
    const idx = state.images.findIndex((i) => i.id === curId);
    await saveCurrentAnnotations("verified");
    showToast("Marked image Verified ✓");
    if (idx >= 0 && idx + 1 < state.images.length) {
      await selectImageForEditing(state.images[idx + 1].id);
    }
  }

  $("btnAutoLabel").addEventListener("click", async () => {
    if (!state.currentImage) return;
    showToast("Running AI Stage-2 proposal generator...");
    try {
      const updated = await apiFetch(`/api/images/${state.currentImage.id}/auto-label`, {
        method: "POST",
        json: {
          conf: 0.25,
          iou: 0.55,
          imgsz: 640,
          mode: "rectilinear",
          replace_existing: state.boxes.length === 0,
          auto_create_categories: $("chkAutoCreateCats").checked,
        },
      });
      await loadWorkspaceState();
      await selectImageForEditing(updated.id);
      showToast(`Added ${updated.proposals_added} AI proposal boxes (${updated.inference_ms} ms)`);
    } catch (err) {
      showToast(`Auto-label failed: ${err.message}`, 4000);
    }
  });

  $("btnClearBoxes").addEventListener("click", () => {
    if (!state.currentImage || !state.boxes.length) return;
    pushUndo();
    state.boxes = [];
    state.selectedBoxIdx = -1;
    markDirty();
    renderFrameBoxesList();
    renderEditorCanvas();
  });

  $("btnUndo").addEventListener("click", undoEdit);
  $("btnZoomFit").addEventListener("click", () => {
    state.zoom = 1.0;
    renderEditorCanvas();
  });

  function setTool(toolName) {
    state.tool = toolName;
    $("toolDrawBtn").classList.toggle("active", toolName === "draw");
    $("toolSelectBtn").classList.toggle("active", toolName === "select");
    editorCanvas.style.cursor = toolName === "draw" ? "crosshair" : "default";
  }
  $("toolDrawBtn").addEventListener("click", () => setTool("draw"));
  $("toolSelectBtn").addEventListener("click", () => setTool("select"));

  $("btnExportYolo").addEventListener("click", () => {
    const vOnly = $("chkExportVerifiedOnly").checked;
    window.location.href = authUrl(`/api/export/yolo.zip?only_verified=${vOnly}`);
  });
  $("btnExportCoco").addEventListener("click", () => {
    const vOnly = $("chkExportVerifiedOnly").checked;
    window.location.href = authUrl(`/api/export/coco.json?only_verified=${vOnly}`);
  });

  // --- Frame Boxes Inspector List ---
  function renderFrameBoxesList() {
    $("frameBoxCount").textContent = String(state.boxes.length);
    const list = $("frameBoxesList");
    if (!state.boxes.length) {
      list.innerHTML = '<div class="muted-sm">No bounding boxes drawn yet.</div>';
      return;
    }
    list.innerHTML = "";
    state.boxes.forEach((b, idx) => {
      const cat = categoryById(b.category_id);
      const row = document.createElement("div");
      row.className = `box-item ${idx === state.selectedBoxIdx ? "selected" : ""}`;
      const badge = b.source && b.source.startsWith("ai") ? ` <span class="muted-sm">[AI]</span>` : "";
      row.innerHTML = `
        <div class="row-gap" style="align-items:center; min-width:0">
          <span class="swatch" style="background:${cat.color}"></span>
          <span class="img-name">${cat.name}${badge}</span>
        </div>
        <button class="icon-btn" title="Delete box">✕</button>
      `;
      row.addEventListener("click", () => {
        state.selectedBoxIdx = idx;
        renderFrameBoxesList();
        renderEditorCanvas();
      });
      row.querySelector("button").addEventListener("click", (ev) => {
        ev.stopPropagation();
        pushUndo();
        state.boxes.splice(idx, 1);
        state.selectedBoxIdx = -1;
        markDirty();
        renderFrameBoxesList();
        renderEditorCanvas();
      });
      list.appendChild(row);
    });
  }

  // --- Interactive Canvas Rendering & Pointer Geometry ---
  const HANDLE_R = 6;

  function getCanvasDisplayScale() {
    if (!state.loadedImgEl) return 1;
    const rect = editorCanvas.getBoundingClientRect();
    return rect.width / editorCanvas.width;
  }

  function clientToImageCoords(clientX, clientY) {
    const rect = editorCanvas.getBoundingClientRect();
    const sx = editorCanvas.width / Math.max(rect.width, 1);
    const sy = editorCanvas.height / Math.max(rect.height, 1);
    return {
      x: Math.min(Math.max((clientX - rect.left) * sx, 0), editorCanvas.width),
      y: Math.min(Math.max((clientY - rect.top) * sy, 0), editorCanvas.height),
    };
  }

  function getBoxHandles(b) {
    const mx = (b.x1 + b.x2) / 2;
    const my = (b.y1 + b.y2) / 2;
    return [
      { name: "nw", x: b.x1, y: b.y1 },
      { name: "n", x: mx, y: b.y1 },
      { name: "ne", x: b.x2, y: b.y1 },
      { name: "e", x: b.x2, y: my },
      { name: "se", x: b.x2, y: b.y2 },
      { name: "s", x: mx, y: b.y2 },
      { name: "sw", x: b.x1, y: b.y2 },
      { name: "w", x: b.x1, y: my },
    ];
  }

  function hitTestHandle(b, pt, tol) {
    for (const h of getBoxHandles(b)) {
      if (Math.abs(pt.x - h.x) <= tol && Math.abs(pt.y - h.y) <= tol) {
        return h.name;
      }
    }
    return null;
  }

  function hitTestBox(pt) {
    for (let i = state.boxes.length - 1; i >= 0; i--) {
      const b = state.boxes[i];
      if (pt.x >= b.x1 && pt.x <= b.x2 && pt.y >= b.y1 && pt.y <= b.y2) {
        return i;
      }
    }
    return -1;
  }

  function renderEditorCanvas() {
    const img = state.loadedImgEl;
    if (!img) return;
    if (editorCanvas.width !== img.width || editorCanvas.height !== img.height) {
      editorCanvas.width = img.width;
      editorCanvas.height = img.height;
    }

    editorCtx.clearRect(0, 0, img.width, img.height);
    editorCtx.drawImage(img, 0, 0);

    const dispScale = getCanvasDisplayScale() || 1;
    const strokeW = Math.max(2, 2.2 / dispScale);
    const fontPx = Math.max(12, Math.round(13 / dispScale));
    editorCtx.font = `700 ${fontPx}px Inter, system-ui, sans-serif`;

    state.boxes.forEach((b, idx) => {
      const cat = categoryById(b.category_id);
      const isSel = idx === state.selectedBoxIdx;
      const bw = b.x2 - b.x1;
      const bh = b.y2 - b.y1;

      editorCtx.fillStyle = hexToRgba(cat.color, isSel ? 0.26 : 0.14);
      editorCtx.fillRect(b.x1, b.y1, bw, bh);

      editorCtx.strokeStyle = isSel ? "#facc15" : cat.color;
      editorCtx.lineWidth = isSel ? strokeW * 1.35 : strokeW;
      editorCtx.strokeRect(b.x1, b.y1, bw, bh);

      const confTag = b.confidence && b.source !== "manual" && b.source !== "tut_gt" ? ` ${(b.confidence * 100).toFixed(0)}%` : "";
      const lbl = `${cat.name}${confTag}`;
      const tw = editorCtx.measureText(lbl).width + 10;
      const th = fontPx + 6;
      const ly = b.y1 > th ? b.y1 - th : b.y1;

      editorCtx.fillStyle = isSel ? "#eab308" : cat.color;
      editorCtx.fillRect(b.x1, ly, tw, th);
      editorCtx.fillStyle = isSel ? "#000000" : "#ffffff";
      editorCtx.fillText(lbl, b.x1 + 5, ly + fontPx);

      if (isSel) {
        const hr = Math.max(4, HANDLE_R / dispScale);
        for (const h of getBoxHandles(b)) {
          editorCtx.fillStyle = "#facc15";
          editorCtx.strokeStyle = "#000";
          editorCtx.lineWidth = Math.max(1, 1 / dispScale);
          editorCtx.fillRect(h.x - hr, h.y - hr, hr * 2, hr * 2);
          editorCtx.strokeRect(h.x - hr, h.y - hr, hr * 2, hr * 2);
        }
      }
    });

    // Crosshair guides in draw mode
    if (state.tool === "draw" && state.cursorImgPos && !state.dragAction) {
      editorCtx.save();
      editorCtx.strokeStyle = "rgba(255, 255, 255, 0.45)";
      editorCtx.lineWidth = Math.max(1, 1 / dispScale);
      editorCtx.setLineDash([5 / dispScale, 5 / dispScale]);
      editorCtx.beginPath();
      editorCtx.moveTo(state.cursorImgPos.x, 0);
      editorCtx.lineTo(state.cursorImgPos.x, img.height);
      editorCtx.moveTo(0, state.cursorImgPos.y);
      editorCtx.lineTo(img.width, state.cursorImgPos.y);
      editorCtx.stroke();
      editorCtx.restore();
    }
  }

  editorCanvas.addEventListener("pointerdown", (e) => {
    if (!state.loadedImgEl) return;
    editorCanvas.setPointerCapture(e.pointerId);
    const pt = clientToImageCoords(e.clientX, e.clientY);
    const tol = Math.max(8, 10 / (getCanvasDisplayScale() || 1));

    // Check resize handle on selected box first (works in both Draw and Select tools!)
    if (state.selectedBoxIdx >= 0 && state.boxes[state.selectedBoxIdx]) {
      const hName = hitTestHandle(state.boxes[state.selectedBoxIdx], pt, tol);
      if (hName) {
        pushUndo();
        state.dragAction = {
          mode: "resize",
          handle: hName,
          startX: pt.x,
          startY: pt.y,
          orig: { ...state.boxes[state.selectedBoxIdx] },
        };
        return;
      }
    }

    if (state.tool === "select") {
      const hitIdx = hitTestBox(pt);
      state.selectedBoxIdx = hitIdx;
      renderFrameBoxesList();
      renderEditorCanvas();
      if (hitIdx >= 0) {
        pushUndo();
        state.dragAction = {
          mode: "move",
          startX: pt.x,
          startY: pt.y,
          orig: { ...state.boxes[hitIdx] },
        };
      }
      return;
    }

    // Draw Mode: create new box with activeCategoryId
    if (!state.activeCategoryId && state.categories.length > 0) {
      state.activeCategoryId = state.categories[0].id;
    }
    if (!state.activeCategoryId) {
      showToast("Add a category on the right before drawing boxes.");
      return;
    }
    pushUndo();
    const newBox = {
      category_id: state.activeCategoryId,
      x1: pt.x,
      y1: pt.y,
      x2: pt.x,
      y2: pt.y,
      source: "manual",
      confidence: null,
    };
    state.boxes.push(newBox);
    state.selectedBoxIdx = state.boxes.length - 1;
    state.dragAction = { mode: "create", startX: pt.x, startY: pt.y };
    renderFrameBoxesList();
    renderEditorCanvas();
  });

  editorCanvas.addEventListener("pointermove", (e) => {
    if (!state.loadedImgEl) return;
    const pt = clientToImageCoords(e.clientX, e.clientY);
    state.cursorImgPos = pt;

    if (!state.dragAction) {
      if (state.tool === "draw") renderEditorCanvas();
      return;
    }

    const act = state.dragAction;
    const b = state.boxes[state.selectedBoxIdx];
    if (!b) return;

    if (act.mode === "create") {
      b.x1 = Math.min(act.startX, pt.x);
      b.y1 = Math.min(act.startY, pt.y);
      b.x2 = Math.max(act.startX, pt.x);
      b.y2 = Math.max(act.startY, pt.y);
    } else if (act.mode === "move") {
      const dx = pt.x - act.startX;
      const dy = pt.y - act.startY;
      const bw = act.orig.x2 - act.orig.x1;
      const bh = act.orig.y2 - act.orig.y1;
      b.x1 = Math.min(Math.max(act.orig.x1 + dx, 0), editorCanvas.width - bw);
      b.y1 = Math.min(Math.max(act.orig.y1 + dy, 0), editorCanvas.height - bh);
      b.x2 = b.x1 + bw;
      b.y2 = b.y1 + bh;
    } else if (act.mode === "resize") {
      let { x1, y1, x2, y2 } = act.orig;
      if (act.handle.includes("w")) x1 = pt.x;
      if (act.handle.includes("e")) x2 = pt.x;
      if (act.handle.includes("n")) y1 = pt.y;
      if (act.handle.includes("s")) y2 = pt.y;
      b.x1 = Math.min(x1, x2);
      b.x2 = Math.max(x1, x2);
      b.y1 = Math.min(y1, y2);
      b.y2 = Math.max(y1, y2);
    }
    markDirty();
    renderEditorCanvas();
  });

  editorCanvas.addEventListener("pointerup", () => {
    if (!state.dragAction) return;
    const b = state.boxes[state.selectedBoxIdx];
    if (b && (b.x2 - b.x1 < 5 || b.y2 - b.y1 < 5)) {
      // Discard accidental tiny click
      state.boxes.splice(state.selectedBoxIdx, 1);
      state.selectedBoxIdx = hitTestBox(state.cursorImgPos || { x: -1, y: -1 });
    }
    state.dragAction = null;
    renderFrameBoxesList();
    renderEditorCanvas();
  });

  editorCanvas.addEventListener("pointerleave", () => {
    state.cursorImgPos = null;
    if (!state.dragAction) renderEditorCanvas();
  });

  // Keyboard Shortcuts for Rapid Annotation
  window.addEventListener("keydown", (e) => {
    if (state.activeTab !== "label") return;
    const tag = (document.activeElement && document.activeElement.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      undoEdit();
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      saveCurrentAnnotations("draft").then(() => showToast("Saved draft ✓"));
    } else if (e.key.toLowerCase() === "w") {
      setTool("draw");
    } else if (e.key.toLowerCase() === "v") {
      setTool("select");
    } else if ((e.key === "Delete" || e.key === "Backspace") && state.selectedBoxIdx >= 0) {
      e.preventDefault();
      pushUndo();
      state.boxes.splice(state.selectedBoxIdx, 1);
      state.selectedBoxIdx = -1;
      markDirty();
      renderFrameBoxesList();
      renderEditorCanvas();
    } else if (e.key === "Enter") {
      e.preventDefault();
      verifyAndAdvance();
    } else if (/^[1-9]$/.test(e.key)) {
      const idx = parseInt(e.key, 10) - 1;
      if (state.categories[idx]) {
        selectActiveCategory(state.categories[idx].id);
      }
    }
  });

  bootstrap();
})();
