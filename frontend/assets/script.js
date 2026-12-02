/* ==========================================================
   Weapon Detector - dashboard script

   1. Small helpers and shared settings
   2. Tabs
   3. Threshold (one value shared by every tab)
   4. Drawing the score charts
   5. Live stream
   6. Alerts
   7. Image check
   8. Video check
   ========================================================== */

(() => {
"use strict";

// ----------------------------------------------------------
// 1. Helpers and shared settings
// ----------------------------------------------------------

const $ = (id) => document.getElementById(id);

const HISTORY_LENGTH = 120;      // same as the server: about 30 seconds of live scores

const state = {
    threshold: 0.80,
    confirmHits: 3,
    confirmWindow: 5,

    liveRunning: false,
    hasFrame: false,
    history: [],
    alertsVersion: -1,
    pollTimer: null,

    imageScore: null,
    video: null,                 // result of the last video analysis
    videoHover: null,

    browserStream: null,
    browserVideo: null,
    browserCanvas: null,
    browserTimer: null,
    browserSending: false,
};

function store(key, value) {
    try { localStorage.setItem("wd." + key, value); } catch (e) { /* storage may be blocked */ }
}

function recall(key) {
    try { return localStorage.getItem("wd." + key); } catch (e) { return null; }
}

function clamp(value, low, high) {
    return Math.min(high, Math.max(low, value));
}

function formatTime(seconds) {
    const whole = Math.max(0, Math.round(seconds));
    return Math.floor(whole / 60) + ":" + String(whole % 60).padStart(2, "0");
}

function percent(p) {
    return Math.round(p * 100) + "%";
}

// Set the deployed Flask API URL in assets/config.js.
const API_BASE = (window.WEAPON_API_URL || "http://127.0.0.1:3000").replace(/\/$/, "");
function backendUrl(path) {
    return API_BASE + (path.startsWith("/") ? path : "/" + path);
}

async function api(url, options) {
    const response = await fetch(backendUrl(url), options);
    let data = {};

    try { data = await response.json(); } catch (e) { /* not JSON */ }

    if (!response.ok) {
        throw new Error(data.error || "Something went wrong. Please try again.");
    }

    return data;
}

function postJson(url, body) {
    return api(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
}

function showError(id, message) {
    const box = $(id);
    box.textContent = message || "";
    box.classList.toggle("hidden", !message);
}

/* Colours come from the stylesheet so charts always match the page. */
function cssColor(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/*
   Confirmation rule, identical to the server's:
   a spot is "confirmed" when at least `hits` of the last `window` scores
   reached the threshold.
*/
function confirmedFlags(probabilities, threshold, hits, window) {
    const isHit = probabilities.map((p) => p >= threshold);

    return isHit.map((_, i) => {
        const recent = isHit.slice(Math.max(0, i - window + 1), i + 1);
        return recent.filter(Boolean).length >= hits;
    });
}

/* Fill in a verdict strip: data-state drives its colour. */
function setVerdict(root, name, title, sub, iconId) {
    root.dataset.state = name;
    root.querySelector(".verdict-title").textContent = title;
    root.querySelector(".verdict-sub").textContent = sub;
    root.querySelector(".verdict-icon use").setAttribute("href", iconId);
}

const ICONS = { idle: "#i-idle", clear: "#i-clear", suspect: "#i-check", alert: "#i-alert" };


// ----------------------------------------------------------
// 2. Tabs (the address bar hash keeps the tab on refresh)
// ----------------------------------------------------------

const VIEWS = ["live", "image", "video"];

function showView(name) {

    if (!VIEWS.includes(name)) name = "live";

    VIEWS.forEach((view) => $("view-" + view).classList.toggle("hidden", view !== name));

    document.querySelectorAll(".tab").forEach((tab) => {
        tab.setAttribute("aria-selected", String(tab.dataset.view === name));
    });

    // charts cannot be measured while hidden, so draw them again now
    drawTrace();
    drawTimeline();
}

window.addEventListener("hashchange", () => showView(location.hash.slice(1)));


// ----------------------------------------------------------
// 3. Threshold, shared by all tabs
// ----------------------------------------------------------

let settingsTimer = null;

function setThreshold(value, fromUser) {

    state.threshold = clamp(Number(value), 0.05, 0.99);

    document.querySelectorAll(".js-threshold").forEach((slider) => {
        slider.value = state.threshold;
    });

    document.querySelectorAll(".js-threshold-value").forEach((out) => {
        out.textContent = state.threshold.toFixed(2);
    });

    store("threshold", state.threshold);

    renderImage();
    renderVideo();
    drawTrace();

    if (fromUser) pushSettings();
}

function setConfirm(value) {

    const [hits, window_] = value.split(",").map(Number);

    state.confirmHits = hits;
    state.confirmWindow = window_;

    $("confirmSelect").value = value;
    store("confirm", value);

    renderVideo();
}

/* Send the settings to the server a moment after the last change. */
function pushSettings() {

    clearTimeout(settingsTimer);

    settingsTimer = setTimeout(() => {
        postJson("/api/live/settings", {
            threshold: state.threshold,
            confirm_hits: state.confirmHits,
            confirm_window: state.confirmWindow,
        }).catch(() => { /* the next start will send them again */ });
    }, 250);
}

document.querySelectorAll(".js-threshold").forEach((slider) => {
    slider.addEventListener("input", () => setThreshold(slider.value, true));
});

$("confirmSelect").addEventListener("change", (event) => {
    setConfirm(event.target.value);
    pushSettings();
});


// ----------------------------------------------------------
// 4. Drawing the charts
// ----------------------------------------------------------

const PLOT = { left: 34, right: 68, top: 10, bottom: 22 };   // right margin holds the threshold label

/* Match the canvas to its on-screen size (sharp on high-density phones). */
function prepareCanvas(canvas) {

    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;

    if (!width) return null;

    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);

    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = "11px 'IBM Plex Sans', system-ui, sans-serif";

    return {
        ctx, width, height,
        plotW: width - PLOT.left - PLOT.right,
        plotH: height - PLOT.top - PLOT.bottom,
    };
}

function scoreToY(g, score) {
    return PLOT.top + (1 - score) * g.plotH;
}

/* Grid, threshold line and the axis labels, shared by both charts. */
function drawFrame(g, leftLabel, rightLabel) {

    const { ctx } = g;
    const line = cssColor("--line");
    const slate = cssColor("--slate");
    const alert = cssColor("--alert");

    ctx.lineWidth = 1;
    ctx.fillStyle = slate;
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";

    [0, 0.5, 1].forEach((score) => {
        const y = Math.round(scoreToY(g, score)) + 0.5;
        ctx.strokeStyle = line;
        ctx.beginPath();
        ctx.moveTo(PLOT.left, y);
        ctx.lineTo(PLOT.left + g.plotW, y);
        ctx.stroke();
        ctx.fillText(score.toFixed(1), PLOT.left - 8, y);
    });

    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    ctx.fillText(leftLabel, PLOT.left, g.height - 5);
    ctx.textAlign = "right";
    ctx.fillText(rightLabel, PLOT.left + g.plotW, g.height - 5);

    // threshold: the line that decides what counts as a hit
    const y = Math.round(scoreToY(g, state.threshold)) + 0.5;
    ctx.strokeStyle = alert;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(PLOT.left, y);
    ctx.lineTo(PLOT.left + g.plotW, y);
    ctx.stroke();
    ctx.setLineDash([]);

    // the label lives in the right margin so it never covers the score line
    const labelY = clamp(y, PLOT.top + 14, PLOT.top + g.plotH - 14);
    ctx.fillStyle = alert;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.font = "500 11px 'IBM Plex Sans', system-ui, sans-serif";
    ctx.fillText("Threshold", PLOT.left + g.plotW + 8, labelY - 7);
    ctx.fillText(state.threshold.toFixed(2), PLOT.left + g.plotW + 8, labelY + 7);
    ctx.font = "11px 'IBM Plex Sans', system-ui, sans-serif";
}

/* Draw the line through the points; the parts above the threshold are red. */
function drawLine(g, points) {

    const { ctx } = g;
    const brand = cssColor("--brand");
    const alert = cssColor("--alert");

    if (points.length < 2) return;

    // soft fill under the line
    ctx.beginPath();
    ctx.moveTo(points[0].x, scoreToY(g, 0));
    points.forEach((p) => ctx.lineTo(p.x, p.y));
    ctx.lineTo(points[points.length - 1].x, scoreToY(g, 0));
    ctx.closePath();
    ctx.fillStyle = brand + "22";
    ctx.fill();

    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";

    for (let i = 1; i < points.length; i++) {
        const hot = points[i].score >= state.threshold && points[i - 1].score >= state.threshold;
        ctx.strokeStyle = hot ? alert : brand;
        ctx.beginPath();
        ctx.moveTo(points[i - 1].x, points[i - 1].y);
        ctx.lineTo(points[i].x, points[i].y);
        ctx.stroke();
    }
}

function drawPlaceholder(g, text) {

    const x = PLOT.left + g.plotW / 2;
    const y = PLOT.top + g.plotH / 2;
    const width = g.ctx.measureText(text).width;

    // a white patch keeps the grid line from striking through the words
    g.ctx.fillStyle = cssColor("--surface");
    g.ctx.fillRect(x - width / 2 - 8, y - 11, width + 16, 22);

    g.ctx.fillStyle = cssColor("--slate");
    g.ctx.textAlign = "center";
    g.ctx.textBaseline = "middle";
    g.ctx.fillText(text, x, y);
}

/* Live chart: the newest score is on the right edge. */
function drawTrace() {

    const g = prepareCanvas($("trace"));
    if (!g) return;

    drawFrame(g, "30 s ago", "now");

    const values = state.history;

    if (!values.length) {
        drawPlaceholder(g, state.liveRunning ? "Waiting for the first score" : "Scores appear here once screening starts");
        return;
    }

    const step = g.plotW / (HISTORY_LENGTH - 1);

    const points = values.map((score, i) => ({
        score,
        x: PLOT.left + g.plotW - (values.length - 1 - i) * step,
        y: scoreToY(g, score),
    }));

    drawLine(g, points);
}

/* Video chart: x is the position in the video. */
function drawTimeline() {

    const g = prepareCanvas($("timeline"));
    if (!g) return;

    const video = state.video;

    drawFrame(g, "0:00", video ? formatTime(video.duration) : "end");

    if (!video) {
        drawPlaceholder(g, "Choose a video to see its timeline");
        return;
    }

    const xFor = (t) => PLOT.left + (t / video.duration) * g.plotW;

    const points = video.times.map((t, i) => ({
        score: video.probabilities[i],
        x: xFor(t),
        y: scoreToY(g, video.probabilities[i]),
    }));

    drawLine(g, points);

    // confirmed moments get a red marker on the axis
    const confirmed = confirmedFlags(video.probabilities, state.threshold, state.confirmHits, state.confirmWindow);

    g.ctx.fillStyle = cssColor("--alert");
    confirmed.forEach((flag, i) => {
        if (flag) g.ctx.fillRect(points[i].x - 1.5, PLOT.top + g.plotH - 5, 3, 5);
    });

    // where the player is now
    const player = $("videoPlayer");

    if (player.readyState > 0 && isFinite(player.currentTime)) {
        const x = xFor(player.currentTime);
        g.ctx.strokeStyle = cssColor("--ink");
        g.ctx.lineWidth = 2;
        g.ctx.beginPath();
        g.ctx.moveTo(x, PLOT.top);
        g.ctx.lineTo(x, PLOT.top + g.plotH);
        g.ctx.stroke();
    }

    // value under the pointer
    if (state.videoHover !== null) {
        const i = state.videoHover;
        g.ctx.fillStyle = cssColor("--ink");
        g.ctx.beginPath();
        g.ctx.arc(points[i].x, points[i].y, 4, 0, Math.PI * 2);
        g.ctx.fill();
    }
}

window.addEventListener("resize", () => { drawTrace(); drawTimeline(); });


// ----------------------------------------------------------
// 5. Live stream
// ----------------------------------------------------------

const liveForm = $("liveForm");
const sourceInput = $("sourceInput");

document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
        sourceInput.value = chip.dataset.fill;
        sourceInput.focus();
    });
});


liveForm.addEventListener("submit", async (event) => {

    event.preventDefault();
    showError("liveError", "");

    const source = sourceInput.value.trim();

    if (!source) {
        showError(
            "liveError",
            "Enter 'browser' for your browser webcam, or enter an RTSP stream URL."
        );
        sourceInput.focus();
        return;
    }

    $("startBtn").disabled = true;

    try {
        await postJson("/api/live/settings", {
            threshold: state.threshold,
            confirm_hits: state.confirmHits,
            confirm_window: state.confirmWindow,
        });

        if (source.toLowerCase() === "browser") {
            await startBrowserCamera();
            store("source", "browser");
            return;
        }

        await postJson("/api/live/start", { source });

        store("source", source);
        beginLive();

    } catch (error) {
        stopBrowserCamera();
        showError("liveError", error.message);
        $("startBtn").disabled = false;
    }
});

$("stopBtn").addEventListener("click", async () => {

    try { await postJson("/api/live/stop", {}); } catch (e) { /* already stopped */ }

    endLive();
});

function beginLive() {

    state.liveRunning = true;
    state.hasFrame = false;
    state.history = [];

    $("startBtn").disabled = true;
    $("stopBtn").disabled = false;
    sourceInput.disabled = true;

    // the browser keeps this request open and shows each new frame
    $("liveImg").src = backendUrl("/live.mjpg") + "?t=" + Date.now();

    renderLiveIdle("connecting");

    clearInterval(state.pollTimer);
    state.pollTimer = setInterval(pollStatus, 500);
    pollStatus();
}


async function startBrowserCamera() {

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error(
            "Your browser does not support camera access. Use HTTPS and a supported browser."
        );
    }

    // Ask the user for permission to access their webcam.
    state.browserStream = await navigator.mediaDevices.getUserMedia({
        video: {
            width: { ideal: 640 },
            height: { ideal: 480 },
            facingMode: "user"
        },
        audio: false
    });

    const video = document.createElement("video");

    video.autoplay = true;
    video.muted = true;
    video.playsInline = true;

    video.style.width = "100%";
    video.style.height = "100%";
    video.style.objectFit = "contain";

    video.srcObject = state.browserStream;

    // Place the camera preview next to the existing MJPEG image.
    const liveImg = $("liveImg");
    liveImg.parentNode.insertBefore(video, liveImg);

    state.browserVideo = video;
    state.browserCanvas = document.createElement("canvas");

    await video.play();

    await postJson("/api/live/browser/start", {});

    state.liveRunning = true;
    state.hasFrame = false;
    state.history = [];

    sourceInput.disabled = true;
    $("startBtn").disabled = true;
    $("stopBtn").disabled = false;

    liveImg.classList.add("hidden");
    video.classList.remove("hidden");

    renderLiveIdle("connecting", "Browser camera connected. Waiting for prediction.");

    clearInterval(state.pollTimer);
    state.pollTimer = setInterval(pollStatus, 1000);

    clearInterval(state.browserTimer);

    // Send one camera frame approximately every 600 milliseconds.
    state.browserTimer = setInterval(sendBrowserFrame, 600);
}


async function sendBrowserFrame() {

    const video = state.browserVideo;
    const canvas = state.browserCanvas;

    if (
        !state.browserStream ||
        !video ||
        !canvas ||
        video.readyState < 2 ||
        state.browserSending
    ) {
        return;
    }

    state.browserSending = true;

    try {
        const originalWidth = video.videoWidth;
        const originalHeight = video.videoHeight;

        if (!originalWidth || !originalHeight) return;

        const scale = Math.min(1, 640 / originalWidth);

        canvas.width = Math.round(originalWidth * scale);
        canvas.height = Math.round(originalHeight * scale);

        const context = canvas.getContext("2d");

        context.drawImage(
            video,
            0,
            0,
            canvas.width,
            canvas.height
        );

        const blob = await new Promise((resolve) => {
            canvas.toBlob(resolve, "image/jpeg", 0.75);
        });

        if (!blob) {
            throw new Error("Could not capture a camera frame.");
        }

        const body = new FormData();
        body.append("frame", blob, "camera.jpg");

        const result = await api("/api/live/frame", {
            method: "POST",
            body
        });

        applyStatus(result);

    } catch (error) {
        showError("liveError", error.message);

    } finally {
        state.browserSending = false;
    }
}


function stopBrowserCamera() {

    clearInterval(state.browserTimer);
    state.browserTimer = null;

    if (state.browserStream) {
        state.browserStream.getTracks().forEach((track) => track.stop());
        state.browserStream = null;
    }

    if (state.browserVideo) {
        state.browserVideo.pause();
        state.browserVideo.srcObject = null;
        state.browserVideo.remove();
        state.browserVideo = null;
    }

    state.browserCanvas = null;
    state.browserSending = false;
}


function endLive() {

    stopBrowserCamera();

    state.liveRunning = false;
    state.hasFrame = false;
    state.history = [];

    clearInterval(state.pollTimer);

    const img = $("liveImg");
    img.removeAttribute("src");
    img.classList.add("hidden");

    $("startBtn").disabled = false;
    $("stopBtn").disabled = true;
    sourceInput.disabled = false;

    renderLiveIdle("stopped");
    drawTrace();
}

/* What the stage shows before the first frame arrives and after stopping. */
function renderLiveIdle(mode, message) {

    const connecting = mode === "connecting";

    $("stageEmpty").classList.remove("hidden");
    $("stageBadges").classList.add("hidden");
    $("liveImg").classList.add("hidden");

    $("stageEmptyTitle").innerHTML = connecting
        ? "<strong>Connecting to the camera</strong>"
        : "<strong>No camera connected</strong>";

    $("stageEmptyText").textContent = connecting
        ? (message || "This can take a few seconds.")
        : "Enter a stream address and select Start screening.";

    $("stageCard").dataset.verdict = "idle";

    setVerdict(
        $("verdict"), "idle",
        connecting ? "Connecting" : "Not monitoring",
        connecting ? "Waiting for the first frame." : "Connect a camera to begin.",
        ICONS.idle
    );

    $("scoreValue").textContent = "--";
    $("traceLegend").textContent = "";
}

async function pollStatus() {

    let data;

    try {
        data = await api("/api/live/status");
    } catch (error) {
        return;     // a missed poll is fine, the next one will catch up
    }

    applyStatus(data);
}

function applyStatus(data) {

    // the server was restarted or the stream was stopped elsewhere
    if (!data.running) {
        if (state.liveRunning) endLive();
        return;
    }

    if (!state.liveRunning) beginLive();     // page was reloaded while a stream was running

    // adopt the server's settings if they differ (for example after a reload)
    if (!document.activeElement || !document.activeElement.classList.contains("js-threshold")) {
        if (Math.abs(data.settings.threshold - state.threshold) > 0.001) setThreshold(data.settings.threshold, false);
    }

    const confirm = data.settings.confirm_hits + "," + data.settings.confirm_window;
    if (confirm !== state.confirmHits + "," + state.confirmWindow) setConfirm(confirm);

    state.history = data.history || [];

    if (data.state === "live" && data.probability !== null) {
        state.hasFrame = true;
    }

    if (!state.hasFrame) {
        renderLiveIdle("connecting", data.message);
        return;
    }

    // frames are arriving: show the video and the verdict
    if (state.browserVideo) {
          state.browserVideo.classList.remove("hidden");
          $("liveImg").classList.add("hidden");
   } else {
          $("liveImg").classList.remove("hidden");
   }
      
   $("stageEmpty").classList.add("hidden");
    $("stageBadges").classList.remove("hidden");

    const badge = $("stateBadge");
    badge.dataset.state = data.state;
    badge.textContent = { live: "Live", reconnecting: "Reconnecting" }[data.state] || "Connecting";

    $("statsBadge").textContent =
        data.resolution.replace("x", " × ") + " at " + Math.round(data.fps) + " fps";

    const verdict = data.verdict;
    const hits = data.settings.confirm_hits;
    const window_ = data.settings.confirm_window;

    const copy = {
        idle:    ["Starting", "Waiting for the first score."],
        clear:   ["No weapon detected", "No recent check reached the alert threshold."],
        suspect: ["Possible weapon", "A recent check reached the threshold. Waiting for confirmation."],
        alert:   ["Weapon detected", "Confirmed in at least " + hits + " of the last " + window_ + " checks."],
    }[verdict] || ["No weapon detected", ""];

    let sub = copy[1];
    if (data.state === "reconnecting") sub = data.message || "The stream was interrupted. Reconnecting.";

    setVerdict($("verdict"), verdict, copy[0], sub, ICONS[verdict] || ICONS.idle);
    $("stageCard").dataset.verdict = verdict;

    $("scoreValue").textContent = data.probability === null ? "--" : percent(data.probability);
    $("traceLegend").textContent = "Scored in " + data.inference_ms + " ms";

    drawTrace();

    if (data.alerts_version !== state.alertsVersion) loadAlerts();
}


// ----------------------------------------------------------
// 6. Alerts
// ----------------------------------------------------------

async function loadAlerts() {

    let data;

    try { data = await api("/api/alerts"); } catch (e) { return; }

    state.alertsVersion = data.version;

    const list = $("alertList");
    list.replaceChildren();

    data.alerts.forEach((alert) => {

        const item = document.createElement("li");

        const link = document.createElement("a");
        link.className = "alert-item";
        link.href = backendUrl(alert.image);
        link.target = "_blank";
        link.rel = "noopener";
        link.style.color = "inherit";
        link.style.textDecoration = "none";

        const img = document.createElement("img");
        img.src = backendUrl(alert.image);
        img.alt = "Snapshot taken at " + alert.time;
        img.loading = "lazy";

        const text = document.createElement("div");

        const time = document.createElement("strong");
        time.textContent = alert.time;

        const detail = document.createElement("span");
        detail.append("Weapon probability ");

        const score = document.createElement("b");
        score.className = "score";
        score.textContent = percent(alert.probability);
        detail.append(score);

        text.append(time, detail);
        link.append(img, text);
        item.append(link);
        list.append(item);
    });

    const count = data.alerts.length;

    $("alertCount").textContent = count;
    $("alertCount").classList.toggle("has-alerts", count > 0);
    $("alertEmpty").classList.toggle("hidden", count > 0);
    $("clearAlerts").disabled = count === 0;
}

$("clearAlerts").addEventListener("click", async () => {

    try {
        await postJson("/api/alerts/clear", {});
        loadAlerts();
    } catch (error) {
        showError("liveError", error.message);
    }
});


// ----------------------------------------------------------
// Shared by the image and video tabs: drag and drop
// ----------------------------------------------------------

function wireDropzone(zone, handler) {

    ["dragenter", "dragover"].forEach((name) => {
        zone.addEventListener(name, (event) => {
            event.preventDefault();
            zone.classList.add("dragging");
        });
    });

    ["dragleave", "drop"].forEach((name) => {
        zone.addEventListener(name, () => zone.classList.remove("dragging"));
    });

    zone.addEventListener("drop", (event) => {
        event.preventDefault();
        const file = event.dataTransfer.files[0];
        if (file) handler(file);
    });
}


// ----------------------------------------------------------
// 7. Image check
// ----------------------------------------------------------

function renderImage() {

    const card = $("imageResult");
    const verdict = $("imageVerdict");
    const fill = $("imageMeterFill");

    $("imageMeterTick").style.left = (state.threshold * 100) + "%";

    if (state.imageScore === null) {
        card.dataset.state = "idle";
        fill.style.width = "0";
        return;
    }

    const score = state.imageScore;
    const flagged = score >= state.threshold;
    const name = flagged ? "alert" : "clear";

    card.dataset.state = name;
    fill.style.width = (score * 100) + "%";
    $("imageScore").textContent = percent(score);

    setVerdict(
        verdict, name,
        flagged ? "Weapon detected" : "No weapon detected",
        flagged
            ? "Classified as a weapon at the " + state.threshold.toFixed(2) + " threshold."
            : "No weapon detected; probability is below the " + state.threshold.toFixed(2) + " threshold.",
        ICONS[name]
    );
}

async function checkImage(file) {

    showError("imageError", "");

    if (!/\.(jpe?g|png|bmp|webp)$/i.test(file.name)) {
        showError("imageError", "Use a JPG, PNG, BMP or WebP image.");
        return;
    }

    const preview = $("imagePreview");
    preview.src = URL.createObjectURL(file);
    preview.classList.remove("hidden");
    $("imageHint").classList.add("hidden");
    $("imageDrop").classList.add("filled");

    state.imageScore = null;
    $("imageFacts").classList.add("hidden");
    $("imageScore").textContent = "--";
    $("imageMeterFill").style.width = "0";
    setVerdict($("imageVerdict"), "idle", "Checking the image", "This takes a moment.", ICONS.idle);

    const body = new FormData();
    body.append("file", file);

    try {
        const data = await api("/api/image", { method: "POST", body });

        state.imageScore = data.probability;

        $("imageSize").textContent = data.width + " × " + data.height;
        $("imageTime").textContent = data.inference_ms + " ms";
        $("imageFacts").classList.remove("hidden");

        renderImage();

    } catch (error) {
        setVerdict($("imageVerdict"), "idle", "Waiting for an image", "The result appears here.", ICONS.idle);
        showError("imageError", error.message);
    }
}

$("imageFile").addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (file) checkImage(file);
    event.target.value = "";      // lets the same file be chosen again
});

wireDropzone($("imageDrop"), checkImage);


// ----------------------------------------------------------
// 8. Video check
// ----------------------------------------------------------

function renderVideo() {

    const card = $("videoResult");
    const video = state.video;

    drawTimeline();

    if (!video) {
        card.dataset.state = "idle";
        return;
    }

    const probabilities = video.probabilities;
    const flagged = probabilities.filter((p) => p >= state.threshold).length;
    const confirmed = confirmedFlags(probabilities, state.threshold, state.confirmHits, state.confirmWindow).some(Boolean);
    const peak = Math.max(...probabilities);

    let name = "clear";
    let title = "No weapon detected";
    let sub = "No sampled frame reached the " + state.threshold.toFixed(2) + " threshold.";

    if (confirmed) {
        name = "alert";
        title = "Weapon detected";
        sub = flagged + " of " + probabilities.length + " checked frames scored above the threshold, confirmed in " +
              "at least " + state.confirmHits + " of the last " + state.confirmWindow + " checks.";
    } else if (flagged > 0) {
        name = "suspect";
        title = "Possible weapon";
        sub = flagged + " sampled frame" + (flagged === 1 ? "" : "s") + " reached the threshold, but the result was not " +
              "confirmed in " + state.confirmHits + " of the last " + state.confirmWindow + " checks.";
    }

    card.dataset.state = name;
    setVerdict($("videoVerdict"), name, title, sub, ICONS[name]);

    $("videoPeak").textContent = percent(peak);
    $("videoLength").textContent = formatTime(video.duration);
    $("videoChecked").textContent = probabilities.length;
    $("videoFlagged").textContent = flagged;
    $("videoFacts").classList.remove("hidden");

    renderMoments();
}

function renderMoments() {

    const video = state.video;
    const list = $("momentList");

    list.replaceChildren();

    // most suspicious first
    [...video.top_frames].sort((a, b) => b.p - a.p).forEach((moment) => {

        const flagged = moment.p >= state.threshold;

        const item = document.createElement("li");
        const button = document.createElement("button");
        button.type = "button";
        button.className = "moment";
        button.dataset.flagged = String(flagged);

        const img = document.createElement("img");
        img.src = moment.image;
        img.alt = "Frame at " + formatTime(moment.t);

        const body = document.createElement("div");
        body.className = "moment-body";

        const time = document.createElement("strong");
        time.textContent = formatTime(moment.t);

        const score = document.createElement("span");
        score.textContent = percent(moment.p) + (flagged ? " above threshold" : " below threshold");

        body.append(time, score);
        button.append(img, body);
        item.append(button);
        list.append(item);

        button.addEventListener("click", () => seekVideo(moment.t));
    });

    $("flaggedNote").textContent =
        "The highest-scoring frame from each 2-second stretch, most suspicious first. Select one to jump to it in the video.";
}

function seekVideo(seconds) {

    const player = $("videoPlayer");

    if (player.readyState > 0) {
        player.currentTime = seconds;
        player.scrollIntoView({ behavior: "smooth", block: "center" });
    }
}

async function checkVideo(file) {

    showError("videoError", "");
    $("videoPlayNote").classList.add("hidden");

    if (!/\.(mp4|avi|mov|mkv|webm)$/i.test(file.name)) {
        showError("videoError", "Use an MP4, AVI, MOV, MKV or WebM video.");
        return;
    }

    const player = $("videoPlayer");

    state.video = null;
    $("videoFacts").classList.add("hidden");
    $("flaggedCard").classList.add("hidden");
    $("videoPeak").textContent = "--";
    setVerdict($("videoVerdict"), "idle", "Analysing the video", "Checking about four frames per second.", ICONS.idle);
    drawTimeline();

    // show the busy state while the server works
    player.classList.add("hidden");
    $("videoHint").classList.add("hidden");
    $("videoBusy").classList.remove("hidden");
    $("videoDrop").classList.remove("filled");

    const body = new FormData();
    body.append("file", file);

    try {
        const data = await api("/api/video", { method: "POST", body });

        state.video = data;

        player.src = URL.createObjectURL(file);
        player.classList.remove("hidden");
        $("videoDrop").classList.add("filled");
        $("flaggedCard").classList.remove("hidden");

        renderVideo();

    } catch (error) {
        $("videoHint").classList.remove("hidden");
        setVerdict($("videoVerdict"), "idle", "Waiting for a video", "The timeline appears here.", ICONS.idle);
        showError("videoError", error.message);

    } finally {
        $("videoBusy").classList.add("hidden");
    }
}

$("videoFile").addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (file) checkVideo(file);
    event.target.value = "";
});

wireDropzone($("videoDrop"), checkVideo);

$("videoPlayer").addEventListener("error", () => $("videoPlayNote").classList.remove("hidden"));
$("videoPlayer").addEventListener("timeupdate", drawTimeline);
$("videoPlayer").addEventListener("seeked", drawTimeline);

/* The timeline: hover shows a value, click jumps the video there. */
function sampleIndexAt(event) {

    const video = state.video;
    if (!video) return null;

    const canvas = $("timeline");
    const rect = canvas.getBoundingClientRect();
    const plotW = rect.width - PLOT.left - PLOT.right;
    const t = clamp(((event.clientX - rect.left - PLOT.left) / plotW) * video.duration, 0, video.duration);

    let best = 0;
    video.times.forEach((time, i) => {
        if (Math.abs(time - t) < Math.abs(video.times[best] - t)) best = i;
    });

    return best;
}

$("timeline").addEventListener("mousemove", (event) => {

    const i = sampleIndexAt(event);
    if (i === null) return;

    state.videoHover = i;
    $("timelineHint").textContent =
        formatTime(state.video.times[i]) + ", score " + percent(state.video.probabilities[i]);
    drawTimeline();
});

$("timeline").addEventListener("mouseleave", () => {
    state.videoHover = null;
    $("timelineHint").textContent = "Select a point to jump there";
    drawTimeline();
});

$("timeline").addEventListener("click", (event) => {

    const i = sampleIndexAt(event);
    if (i !== null) seekVideo(state.video.times[i]);
});


// ----------------------------------------------------------
// Start up
// ----------------------------------------------------------

async function init() {

    // restore what the person chose last time
    const savedSource = recall("source");
    if (savedSource) sourceInput.value = savedSource;

    const savedConfirm = recall("confirm");
    if (savedConfirm && /^\d,\d+$/.test(savedConfirm)) setConfirm(savedConfirm);

    try {
        const info = await api("/api/info");

        const chip = $("modelChip");

        if (info.model_ready) {
            chip.dataset.state = "ready";
            $("modelChipText").textContent = "Model ready";
        } else {
            chip.dataset.state = "missing";
            $("modelChipText").textContent = "Model not loaded";

            const banner = $("modelBanner");
            banner.textContent = info.model_error;
            banner.classList.remove("hidden");
        }

        $("networkUrl").textContent = info.network_url;

        const saved = recall("threshold");
        setThreshold(saved !== null ? Number(saved) : info.default_threshold, false);

    } catch (error) {
        $("modelChip").dataset.state = "missing";
        $("modelChipText").textContent = "Server not reachable";
        setThreshold(recall("threshold") !== null ? Number(recall("threshold")) : 0.8, false);
    }

    showView(location.hash.slice(1));
    loadAlerts();
    pollStatus();       // picks up a stream that is already running
}

init();

})();
