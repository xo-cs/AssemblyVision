() => {
  // keep the page light even when the browser prefers dark mode
  document.body.classList.remove("dark");
  // Open buttons in HTML tables (Runs page): hand the run ID to the hidden
  // textbox #av-open-run, whose input event opens the run on the Results page
  document.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-open-run]");
    if (!btn) return;
    const box = document.querySelector("#av-open-run textarea, #av-open-run input");
    if (!box) return;
    box.value = btn.dataset.openRun + "|" + Date.now();
    box.dispatchEvent(new Event("input", { bubbles: true }));
  });

  // Ratings page: a "Range n" button jumps the clip player above it to that range and plays it
  document.addEventListener("click", (ev) => {
    const b = ev.target.closest("[data-seek]");
    if (!b) return;
    const v = b.closest(".av-rate")?.querySelector("video");
    if (!v) return;
    v.currentTime = parseFloat(b.dataset.seek);
    v.play().catch(() => {});
  });

  // --- Live camera ------------------------------------------------------------------
  // Gradio 5.50 webcam (#lv-camera): a "grant webcam access" element first, then one
  // record button whose icon title is "start recording", "spinner" (waiting) or
  // "stop recording". Start live and Stop drive these, so one click does it all.
  const cam = () => document.getElementById("lv-camera");
  const recButton = () => cam()?.querySelector(".button-wrap button");
  const state = () => {
    const b = recButton();
    if (!b) return "no-access";
    if (b.querySelector('[title="stop recording"]')) return "open";
    if (b.querySelector('[title="spinner"]')) return "waiting";
    return "closed";
  };
  const liveRunning = () => !!document.querySelector('[data-live-status="running"]');
  // No camera at all: the page is not a secure context (HTTPS or localhost) or the browser has no mediaDevices.
  // Then Gradio's webcam can only raise image.no_webcam_support, so it is never clicked: the Camera source box shows
  // one grey notice instead of the widget, and Start live is disabled. Checked again as the Live page is rendered.
  const camBlocked = () => !window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia;
  const markBlocked = () => {
    if (!camBlocked()) return;
    const c = cam();
    const note = document.querySelector(".lv-cam .lv-cam-blocked");
    if (note) note.hidden = false;
    if (c) c.style.display = "none";
    const b = document.querySelector("#lv-start");
    const btn = b && (b.tagName === "BUTTON" ? b : b.querySelector("button"));
    if (btn && !btn.disabled) { btn.disabled = true; btn.title = "No camera available in this browser"; }
  };
  markBlocked();
  setInterval(markBlocked, 1000);
  // A refused camera (permission denied, no camera, camera used by another program): the request's error is kept, the
  // watcher below then shows one message in the Camera preview box and stops the session, instead of asking again.
  const CAM_ERRORS = {
    NotAllowedError: "The browser did not allow the camera. Allow it for this page (camera icon in the address bar), then press Start live again.",
    NotFoundError: "No camera was found. Connect a camera, then press Start live again.",
    NotReadableError: "The camera is used by another program (for example a video call). Close it, then press Start live again.",
    OverconstrainedError: "The camera does not offer a usable picture size. Choose another camera, then press Start live again.",
  };
  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia && !navigator.mediaDevices._avWrapped) {
    const gum = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = (c) => gum(c).then((s) => { window.avCamErr = null; return s; },
                                                         (e) => { window.avCamErr = e && e.name || "Error"; throw e; });
    navigator.mediaDevices._avWrapped = true;
  }
  const camFailed = () => {
    const note = document.querySelector(".lv-cam .lv-cam-blocked");
    if (note) { note.textContent = CAM_ERRORS[window.avCamErr] || ("The camera could not start (" + window.avCamErr + "). Press Start live again."); note.hidden = false; }
    const stopBtn = Array.from(document.querySelectorAll("#lv-stop, #lv-stop button")).find((b) => b.tagName === "BUTTON");
    if (stopBtn) stopBtn.click();
  };
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  window.avCam = {
    // ask for the camera at once on the Start click (the browser may show its permission prompt)
    access() {
      if (camBlocked()) return;
      const grant = cam()?.querySelector('[title="grant webcam access"]');
      if (grant) (grant.firstElementChild || grant).click();
    },
    // After the session started on the server: open the camera and start the frame stream, then keep watching while
    // the session runs. Gradio's webcam can show "recording" with no stream behind it (its record state survives a
    // closed camera, or a stream ends early); then nothing reaches the server (frames 0). So every 2 s: if no stream
    // frame went out (window.avStreamSent, set by the frame rate hook below), the recording is started, or toggled
    // off and on when it claims to run. One watcher per session (a newer Start replaces it).
    async recordIfLive() {
      if (camBlocked()) return;
      const me = (this._watch = (this._watch || 0) + 1);
      for (let i = 0; i < 300 && !document.querySelector("[data-live-status]"); i++) await sleep(100);
      let checked = performance.now();
      window.avCamErr = null;
      const note = document.querySelector(".lv-cam .lv-cam-blocked");
      if (note && !camBlocked()) note.hidden = true;
      while (this._watch === me) {
        if (!liveRunning()) { if (performance.now() - checked > 8000) return; await sleep(200); continue; }
        if (window.avCamErr) { camFailed(); return; }
        if (state() === "no-access") this.access();
        const v = cam()?.querySelector("video");
        const ready = v && v.videoWidth > 0;
        if (state() === "closed" && ready) recButton().click();
        await sleep(2000);
        if (this._watch !== me || !liveRunning()) continue;
        checked = performance.now();
        const flowing = (window.avStreamSent || 0) > checked - 2000;
        if (!flowing && state() === "open") { recButton().click(); await sleep(500); }    // stale: off, then on above
      }
    },
    stop() {
      this._watch = (this._watch || 0) + 1;                   // ends the watcher of the session
      if (state() === "open" || state() === "waiting") recButton().click();
    },
  };

  // --- filter tables (tool use, metrics): search box and selects above a scroll box ----------------------------
  const runFilter = (box) => {
    const qEl = box.querySelector("[data-f='q']");
    const q = qEl ? qEl.value.trim().toLowerCase() : "";
    const sels = Array.from(box.querySelectorAll("select[data-f]"));
    let shown = 0, total = 0;
    box.querySelectorAll("tbody tr").forEach((tr) => {
      total++;
      let ok = !q || tr.textContent.toLowerCase().includes(q);
      for (const s of sels) if (ok && s.value && tr.dataset[s.dataset.f] !== s.value) ok = false;
      tr.style.display = ok ? "" : "none";
      if (ok) shown++;
    });
    const c = box.querySelector(".av-filter-count");
    if (c) c.textContent = shown + " of " + total + " " + (box.dataset.noun || "rows");
  };
  for (const kind of ["input", "change"]) {
    document.addEventListener(kind, (ev) => {
      const box = ev.target.closest && ev.target.closest(".av-filter");
      if (box && ev.target.matches("[data-f]")) runFilter(box);
    });
  }

  // --- light and night mode (sidebar foot); the choice is kept per browser when storage is allowed ----------
  const setTheme = (t) => document.documentElement.classList.toggle("av-dark", t === "dark");
  try { setTheme(localStorage.getItem("av-theme") || "light"); } catch (e) { setTheme("light"); }
  document.addEventListener("click", (ev) => {
    if (!ev.target.closest || !ev.target.closest("[data-theme-toggle]")) return;
    const t = document.documentElement.classList.contains("av-dark") ? "light" : "dark";
    setTheme(t);
    try { localStorage.setItem("av-theme", t); } catch (e) { /* private window or blocked storage: this page only */ }
  });

  // --- comparison mode (Results, Overlay video card) ------------------------------------
  // Raw footage (the run's constant frame rate video, a fast start copy when there is one) left and the overlay right,
  // fullscreen, one control bar. Both players are made only when the mode opens. While playing, the overlay follows the
  // raw video by its playback rate for a drift under 1 s and seeks only above that, at most about 3 times a second
  // (avSyncAction, checked 4 times a second); paused, it is put on the exact time.
  // The normal player and its own fullscreen button are not touched.
  /*COMPARE_SYNC*/
  const openCompare = (rawSrc, offset) => {
    const normal = document.querySelector("#av-overlay video");
    if (!normal || document.getElementById("av-compare")) return;
    const t0 = normal.currentTime || 0;
    normal.pause();
    const box = document.createElement("div");
    box.id = "av-compare";
    box.innerHTML =
      '<button class="av-cmp-close" type="button" title="Close (Esc)" aria-label="Close comparison">&#x2715;</button>' +
      '<div class="av-cmp-panes">' +
      '<figure><figcaption>Raw footage</figcaption><video class="av-cmp-lead" preload="auto" playsinline muted></video></figure>' +
      '<figure><figcaption>AssemblyVision analysis</figcaption><video class="av-cmp-follow" preload="auto" playsinline muted></video></figure>' +
      "</div>" +
      '<div class="av-cmp-bar"><button class="av-cmp-play" type="button">Play</button>' +
      '<input class="av-cmp-seek" type="range" min="0" max="0" step="0.01" value="0" aria-label="Seek">' +
      '<span class="av-cmp-time">0:00 / 0:00</span></div>';
    document.body.appendChild(box);
    const lead = box.querySelector(".av-cmp-lead"), follow = box.querySelector(".av-cmp-follow");
    const play = box.querySelector(".av-cmp-play"), seek = box.querySelector(".av-cmp-seek");
    const clock = box.querySelector(".av-cmp-time");
    let raf = 0, timer = 0, dragging = false, lastSeek = -1e9;
    const sync = () => {
      if (follow.seeking || !follow.readyState) return;
      const a = avSyncAction(lead.currentTime, follow.currentTime, offset, !lead.paused, performance.now() - lastSeek);
      if (a.seek !== null) { follow.currentTime = a.seek; lastSeek = performance.now(); }
      if (follow.playbackRate !== a.rate) follow.playbackRate = a.rate;
    };
    const show = () => {
      const t = Math.max(0, lead.currentTime - offset), d = follow.duration || 0;
      if (!dragging) seek.value = t;
      clock.textContent = avClock(t) + " / " + avClock(d);
      play.textContent = lead.paused ? "Play" : "Pause";
    };
    const loop = () => { show(); raf = lead.paused ? 0 : requestAnimationFrame(loop); };
    lead.addEventListener("play", () => {
      sync(); follow.play().catch(() => {});
      if (!raf) raf = requestAnimationFrame(loop);
      if (!timer) timer = setInterval(sync, 250);
      show();
    });
    lead.addEventListener("pause", () => {
      if (timer) { clearInterval(timer); timer = 0; }
      follow.pause(); sync(); show();
    });
    lead.addEventListener("seeked", () => { sync(); show(); });
    lead.addEventListener("timeupdate", show);
    follow.addEventListener("loadedmetadata", () => { seek.max = follow.duration || 0; show(); });
    play.addEventListener("click", () => { if (lead.paused) lead.play().catch(() => {}); else lead.pause(); });
    seek.addEventListener("input", () => { dragging = true; lead.currentTime = parseFloat(seek.value) + offset; });
    seek.addEventListener("change", () => { dragging = false; sync(); });
  const close = () => {
      document.removeEventListener("fullscreenchange", onFs);
      document.removeEventListener("keydown", onKey, true);
      if (raf) cancelAnimationFrame(raf);
      if (timer) clearInterval(timer);
      for (const v of [lead, follow]) { v.pause(); v.removeAttribute("src"); v.load(); }
      if (document.fullscreenElement === box) document.exitFullscreen().catch(() => {});
      box.remove();
    };
    const onFs = () => { if (document.fullscreenElement !== box) close(); };
    const onKey = (e) => { if (e.key === "Escape") close(); };
    box.querySelector(".av-cmp-close").addEventListener("click", close);
    document.addEventListener("keydown", onKey, true);
    lead.src = rawSrc;
    follow.src = normal.currentSrc || normal.src;
    lead.currentTime = t0 + offset;
    follow.currentTime = t0;
    if (box.requestFullscreen) {
      box.requestFullscreen().then(() => document.addEventListener("fullscreenchange", onFs)).catch(() => {});
    }
  };
  document.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-compare-raw]");
    if (btn) openCompare(btn.dataset.compareRaw, parseFloat(btn.dataset.compareOffset || "0") || 0);
  });

  // --- frame rate -----------------------------------------------------------------------
  // The webcam offers a frame every stream_every (0.04 s); only as many as the
  // session accepts (data-live-rate in the live panel, stepped down by the server)
  // are sent over the stream websocket, so the SSH tunnel carries no unused frames.
  const send = WebSocket.prototype.send;
  WebSocket.prototype.send = function (data) {
    if (this.url && this.url.includes("/stream/")) {
      window.avStreamSent = performance.now();
      const el = document.querySelector("[data-live-rate]");
      const fps = el ? parseFloat(el.dataset.liveRate) : 0;
      const now = performance.now();
      if (fps > 0 && this._avLast && now - this._avLast < 900 / fps) return;
      this._avLast = now;
    }
    return send.call(this, data);
  };
  // webcam frames are JPEG data URLs at the browser default quality (about 0.92):
  // 0.75 keeps them sharp enough for pose and makes them much smaller
  const toDataURL = HTMLCanvasElement.prototype.toDataURL;
  HTMLCanvasElement.prototype.toDataURL = function (type, quality) {
    if (type === "image/jpeg" && quality === undefined) return toDataURL.call(this, type, 0.75);
    return toDataURL.call(this, type, quality);
  };

  // --- 3D and 4D player of the Heatmap page (static/player.js, three.js) -------------------------------
  // The page renders <div class="av-player" data-module=URL data-cfg=JSON>; this mounts the player on it.
  const mountPlayers = () => document.querySelectorAll(".av-player:not([data-started])").forEach((e) => {
    e.dataset.started = "1";
    import(e.dataset.module).then((m) => m.mount(e)).catch((err) => { e.textContent = "The player could not start: " + err; });
  });
  new MutationObserver(mountPlayers).observe(document.body, { childList: true, subtree: true });
  mountPlayers();
}
