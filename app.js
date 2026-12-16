import {
  FilesetResolver,
  HandLandmarker,
} from "./vendor/vision_bundle.js";

const MODEL_URL = "./vendor/models/hand_landmarker.task";
const WASM_URL = "./vendor/wasm";

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
const stage = $("stage");

// ---------------------------------------------------------------- settings
const S = {
  facing: "user",
  resW: 640,
  resH: 480,
  delegate: "GPU",
  deviceMode: "single", // "single" | "phone" (send) | "pc" (receive + local) | "send" (send via relay)
  inferFpsCap: 30, // 0 = every frame, otherwise max inferences per second
  numHands: 1,
  minDet: 0.5,
  minPres: 0.5,
  minTrack: 0.5,
  smoothing: 0.35,
  prediction: 0.85,
  holdMs: 350,
  mirror: true,
  renderMode: "model", // "model" = filled white hand, "skeleton" = lines+points
  lines: true,
  points: true,
  labels: true,
};

function bindRange(id, valueId, fmt, apply) {
  const el = $(id);
  const label = $(valueId);
  const update = () => {
    const v = parseFloat(el.value);
    label.textContent = fmt(v);
    apply(v);
  };
  el.addEventListener("input", update);
  update();
}
bindRange("rgSmooth", "vSmooth", (v) => `${Math.round(v * 100)}%`, (v) => (S.smoothing = v));
bindRange("rgPred", "vPred", (v) => `${Math.round(v * 100)}%`, (v) => (S.prediction = v));

function readResInputs() {
  const clampEven = (v, lo, hi) =>
    Math.min(hi, Math.max(lo, Math.round(v / 2) * 2));
  const w = clampEven(parseInt($("numW").value, 10) || 640, 320, 1920);
  const h = clampEven(parseInt($("numH").value, 10) || 480, 240, 1920);
  return [w, h];
}

// ---------------------------------------------------------------- One Euro
class OneEuroFilter {
  constructor(minCutoff = 1.0, beta = 0.12, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.reset();
  }
  reset() {
    this.initialized = false;
    this.last = 0;
    this.prevRaw = 0;
    this.lastDeriv = 0;
    this.lastTs = 0;
  }
  alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }
  filter(x, t) {
    if (!this.initialized) {
      this.initialized = true;
      this.last = x;
      this.prevRaw = x;
      this.lastTs = t;
      return x;
    }
    let dt = t - this.lastTs;
    if (dt <= 0) dt = 1e-3;
    this.lastTs = t;
    const dx = (x - this.prevRaw) / dt;
    const aD = this.alpha(this.dCutoff, dt);
    this.lastDeriv = aD * dx + (1 - aD) * this.lastDeriv;
    const cutoff = this.minCutoff + this.beta * Math.abs(this.lastDeriv);
    const aX = this.alpha(cutoff, dt);
    this.last = aX * x + (1 - aX) * this.last;
    this.prevRaw = x;
    return this.last;
  }
}

class HandSmoother {
  constructor() {
    this.filters = Array.from({ length: 63 }, () => new OneEuroFilter());
    this.vel = Array.from({ length: 21 }, () => ({ x: 0, y: 0 }));
    this.prev = null;
    this.lastTs = 0;
    this.minCutoff = 1.0;
  }
  reset() {
    this.filters.forEach((f) => f.reset());
    this.vel = Array.from({ length: 21 }, () => ({ x: 0, y: 0 }));
    this.prev = null;
    this.lastTs = 0;
  }
  // points: [{x,y,z}...] normalized image coords. Returns smoothed copy.
  apply(points, tsSec) {
    // Map the UI smoothing amount (0..0.95) to the filter min cutoff.
    // A 1.8 Hz cutoff (old mapping) alone trails a moving hand by ~90 ms;
    // keep the range responsive: 10 Hz (raw) .. 2 Hz (heavy smoothing).
    this.minCutoff = 10.0 - Math.min(1, S.smoothing / 0.95) * 8.0;
    const dt = this.prev ? Math.max(1e-3, tsSec - this.lastTs) : 1e-3;
    const out = points.map((p, i) => {
      const fx = this.filters[i * 3];
      const fy = this.filters[i * 3 + 1];
      const fz = this.filters[i * 3 + 2];
      fx.minCutoff = fy.minCutoff = fz.minCutoff = this.minCutoff;
      const nx = fx.filter(p.x, tsSec);
      const ny = fy.filter(p.y, tsSec);
      const nz = fz.filter(p.z ?? 0, tsSec);
      if (this.prev) {
        const vx = (nx - this.prev[i].x) / dt;
        const vy = (ny - this.prev[i].y) / dt;
        this.vel[i].x = this.vel[i].x * 0.65 + vx * 0.35;
        this.vel[i].y = this.vel[i].y * 0.65 + vy * 0.35;
      }
      return { x: nx, y: ny, z: nz };
    });
    this.prev = out;
    this.lastTs = tsSec;
    return out;
  }
}

const smoothers = [new HandSmoother(), new HandSmoother()];

// Handedness label stabilizer. The raw per-frame classification flickers
// Left<->Right for a frame or two while the hand moves/rotates; only accept
// a flip after several consecutive confident opposite frames.
const handedState = [
  { label: "", candidate: "", count: 0 },
  { label: "", candidate: "", count: 0 },
];
function resetHandedness() {
  handedState.forEach((s) => { s.label = ""; s.candidate = ""; s.count = 0; });
}
function stabilizeHandedness(slot, rawLabel, rawScore) {
  const st = handedState[slot];
  if (!rawLabel) return st.label;
  if (!st.label) { st.label = rawLabel; return st.label; }
  if (rawLabel === st.label) { st.candidate = ""; st.count = 0; return st.label; }
  if (rawScore >= 0.55) {
    if (st.candidate === rawLabel) st.count++;
    else { st.candidate = rawLabel; st.count = 1; }
    if (st.count >= 6) { st.label = rawLabel; st.candidate = ""; st.count = 0; }
  }
  return st.label;
}

let currentHands = []; // [{points, label}]
let lastResultAt = 0;
let mergedCount = 0; // local + remote hands after dedup (for HUD)

// ---- dual-camera relay (phone -> PC over the same origin) ----
let relayActive = false;
let pushSeq = 0;
let remoteState = { seq: -1, hands: [], cam: null, inferMs: 0, receivedAt: 0 };
let remoteVel = [
  { pts: null, vel: null, ts: 0 },
  { pts: null, vel: null, ts: 0 },
];

function pushRelay() {
  if ((S.deviceMode !== "phone" && S.deviceMode !== "send") || !running) return;
  const payload = {
    seq: ++pushSeq,
    inferMs: lastInferMs,
    cam: { w: video.videoWidth, h: video.videoHeight, facing: S.facing, mirror: S.mirror },
    hands: currentHands.map((h) => ({ label: h.label, points: h.points })),
  };
  fetch("/relay/push?id=phone", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).catch(() => {});
}

function updateRemoteVel() {
  const now = performance.now();
  (remoteState.hands || []).forEach((h, idx) => {
    const st = remoteVel[idx];
    if (!st || !h.points) return;
    if (st.pts && st.vel) {
      const dt = Math.max(1, now - st.ts) / 1000;
      st.vel = h.points.map((p, i) => {
        const pv = st.vel[i] || { x: 0, y: 0 };
        const pp = st.pts[i] || p;
        return {
          x: pv.x * 0.65 + ((p.x - pp.x) / dt) * 0.35,
          y: pv.y * 0.65 + ((p.y - pp.y) / dt) * 0.35,
        };
      });
    }
    st.pts = h.points;
    st.ts = now;
  });
}

async function relayPollLoop() {
  while (relayActive) {
    try {
      const r = await fetch(
        `/relay/poll?id=phone&after=${remoteState.seq}&timeout=20`
      );
      if (r.status === 200) {
        const data = await r.json();
        if (data.seq > remoteState.seq) {
          remoteState = {
            seq: data.seq,
            hands: data.hands || [],
            cam: data.cam || null,
            inferMs: data.inferMs || 0,
            receivedAt: performance.now(),
          };
          updateRemoteVel();
        }
      }
    } catch (_) {
      await new Promise((res) => setTimeout(res, 800));
    }
  }
}

function startRelayPoll() {
  if (relayActive) return;
  relayActive = true;
  relayPollLoop();
}

// Merge local + phone hands for drawing: dedup by handedness label,
// the larger apparent palm (closer/frontal view) wins its label slot.
function buildDisplayHands(now) {
  const local = currentHands.map((h) => ({
    points: h.points,
    vel: h.vel,
    label: h.label,
    vw: video.videoWidth || 1280,
    vh: video.videoHeight || 720,
    mirror: S.mirror && S.facing === "user",
    lastAt: lastResultAt,
    latency: inferLatencyEma,
  }));
  let remote = [];
  if (
    S.deviceMode === "pc" &&
    remoteState.hands.length &&
    now - remoteState.receivedAt <= S.holdMs
  ) {
    remote = remoteState.hands.map((h, idx) => ({
      points: h.points,
      vel: remoteVel[idx]?.vel,
      label: h.label,
      vw: remoteState.cam?.w || 1280,
      vh: remoteState.cam?.h || 720,
      mirror: !!(remoteState.cam?.mirror && remoteState.cam?.facing === "user"),
      lastAt: remoteState.receivedAt,
      latency: remoteState.inferMs || 0,
    }));
  }
  const palmSize = (pts) =>
    pts?.[5] && pts?.[17] ? Math.hypot(pts[5].x - pts[17].x, pts[5].y - pts[17].y) : 0;
  const candidates = [...local, ...remote].sort(
    (a, b) => palmSize(b.points) - palmSize(a.points)
  );
  const seen = new Set();
  const merged = [];
  for (const c of candidates) {
    if (c.label && seen.has(c.label)) continue;
    if (c.label) seen.add(c.label);
    merged.push(c);
    if (merged.length >= 2) break;
  }
  return merged;
}

// ---------------------------------------------------------------- state
let vision = null;
let landmarker = null;
let landmarkerSettingsKey = "";
let running = false;
let busy = false;
let lastVideoTime = -1;
let lastTs = 0;
let renderFrames = 0;
let inferFrames = 0;
let lastInferMs = 0;
let lastInferStart = 0;
let inferLatencyEma = 0; // ms, used to predict ahead by the inference delay
let stream = null;
let recording = false;
let recorder = null;
let recordedChunks = [];
let recCanvas = null;
let recCtx = null;
let recTimer = null;
let recStart = 0;
let currentFacing = null;
let currentRes = null;

function setStatus(text) {
  const msg = $("stageMsg");
  msg.textContent = text;
  msg.style.display = text ? "block" : "none";
}

async function createLandmarker() {
  const key = [S.delegate, S.numHands, S.minDet, S.minPres, S.minTrack].join("|");
  if (landmarker && landmarkerSettingsKey === key) return;
  if (landmarker) {
    try { landmarker.close(); } catch (_) {}
    landmarker = null;
    landmarkerSettingsKey = "";
  }
  if (!vision) {
    setStatus("Загрузка MediaPipe…", "warn");
    vision = await FilesetResolver.forVisionTasks(WASM_URL);
  }
  const make = (delegate) =>
    HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: MODEL_URL, delegate },
      // NOTE: the JS binding exposes no detectAsync (verified in bundles
      // 0.10.14..1.4.0: "landmarker.detectAsync is not a function"), so the
      // web path is VIDEO + detectForVideo. Lag is instead compensated by
      // the One Euro cutoff, latency-aware prediction below, and by only
      // ever processing the latest video frame (no queued stale frames).
      runningMode: "VIDEO",
      numHands: S.numHands,
      minHandDetectionConfidence: S.minDet,
      minHandPresenceConfidence: S.minPres,
      minTrackingConfidence: S.minTrack,
    });
  try {
    landmarker = await make(S.delegate);
  } catch (e) {
    console.error("landmarker create failed, retrying CPU", e);
    if (S.delegate === "GPU") {
      setStatus("GPU недоступен — фолбэк на CPU", "warn");
      landmarker = await make("CPU");
    } else {
      throw e;
    }
  }
  landmarkerSettingsKey = key;
  smoothers.forEach((s) => s.reset());
  resetHandedness();
  currentHands = [];
}

function resizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = stage.clientWidth;
  const h = stage.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
new ResizeObserver(resizeCanvas).observe(stage);

async function startCamera() {
  const res = readResInputs();
  const facing = $("selFacing").value;
  S.inferFpsCap = parseInt($("selFps").value, 10) || 0;
  S.facing = facing;
  S.resW = res[0];
  S.resH = res[1];
  currentFacing = facing;
  currentRes = `${res[0]}x${res[1]}`;
  try {
    await createLandmarker();
  } catch (e) {
    console.error(e);
    setStatus("Ошибка MediaPipe: " + e.message, "err");
    return;
  }
  try {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: S.resW },
        height: { ideal: S.resH },
        facingMode: { ideal: facing },
        // Ask the sensor for a sane mode instead of its slowest 720p60
        // pipeline: 60 only when the user explicitly caps inference at 60.
        frameRate: { ideal: S.inferFpsCap === 60 ? 60 : 30 },
      },
      audio: false,
    });
  } catch (e) {
    console.error(e);
    setStatus("Камера недоступна: " + e.message, "err");
    return;
  }
  video.srcObject = stream;
  try {
    await video.play();
  } catch (_) {}
  resetHandedness();
  resizeCanvas();
  applyMirrorClass();
  running = true;
  lastVideoTime = -1;
  $("btnStartCenter").style.display = "none";
  $("btnStop").hidden = false;
  $("btnSnap").disabled = false;
  $("btnRec").disabled = false;
  setStatus("Трекинг работает");
  if (S.deviceMode === "pc") startRelayPoll();
  try { stage.requestFullscreen?.().catch(() => {}); } catch (_) {}
  scheduleNextFrame();
}

function stopCamera() {
  if (recording) stopRecording(); // saves the file even when stopping via camera
  running = false;
  relayActive = false;
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  video.srcObject = null;
  currentHands = [];
  drawOverlay(performance.now(), true);
  $("btnStartCenter").style.display = "";
  $("btnStop").hidden = true;
  $("btnSnap").disabled = true;
  $("btnRec").disabled = true;
  if (document.fullscreenElement) document.exitFullscreen?.().catch(() => {});
  setStatus("");
  $("stageMsg").textContent = "Нажми «Камера» и покажи руку в кадр";
}

function applyMirrorClass() {
  const mirrored = S.mirror && S.facing === "user";
  video.style.transform = mirrored ? "scaleX(-1)" : "";
}

// ---------------------------------------------------------------- inference
function handleResult(result, tsMs) {
  const rawHands = result.landmarks || [];
  if (rawHands.length === 0) return; // keep last pose inside the hold window
  const handed = result.handednesses || [];
  currentHands = rawHands.slice(0, 2).map((lm, i) => {
    const cat = handed[i]?.[0];
    const rawLabel = cat?.categoryName ?? "";
    const rawScore = typeof cat?.score === "number" ? cat.score : 0.8;
    const label = stabilizeHandedness(i, rawLabel, rawScore);
    return {
      points: smoothers[i].apply(lm, tsMs / 1000),
      vel: smoothers[i].vel,
      label,
    };
  });
  lastResultAt = tsMs;
}

const hasRVFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;

function scheduleNextFrame() {
  if (!running) return;
  if (hasRVFC) {
    // Fires as soon as a new camera frame is presented — up to a frame
    // earlier than rAF polling of video.currentTime (less capture delay).
    video.requestVideoFrameCallback((now) => frameStep(now));
  } else {
    requestAnimationFrame((now) => frameStep(now));
  }
}

function frameStep(now) {
  if (!running) return;
  scheduleNextFrame();
  renderFrames++;

  const isNewFrame = hasRVFC || video.currentTime !== lastVideoTime;
  if (video.readyState >= 2 && isNewFrame) {
    lastVideoTime = video.currentTime;
    // SEARCH (no hand locked yet) runs the expensive palm detector in the
    // graph: throttle it to ~10 FPS so the preview stays fluid; once the
    // hand is tracked, run at the configured inference rate.
    const baseInterval = S.inferFpsCap === 0 ? 0 : 1000 / S.inferFpsCap;
    const interval = currentHands.length === 0 ? Math.max(baseInterval, 100) : baseInterval;
    const fpsOk = interval === 0 || now - lastInferStart >= interval;
    if (!busy && landmarker && fpsOk) {
      busy = true;
      lastInferStart = now;
      const t0 = performance.now();
      try {
        const ts = Math.max(Math.round(t0), lastTs + 1);
        lastTs = ts;
        const result = landmarker.detectForVideo(video, ts);
        lastInferMs = performance.now() - t0;
        inferLatencyEma = inferLatencyEma * 0.8 + lastInferMs * 0.2;
        inferFrames++;
        handleResult(result, ts);
        pushRelay();
      } catch (e) {
        console.error("detectForVideo failed", e);
        setStatus("Ошибка инференса: " + e.message, "err");
      }
      busy = false;
    }
  }
  drawOverlay(now, false);
  compositeRecordFrame();

  // Drop stale smoothed state once the hold window has expired.
  if (currentHands.length > 0 && now - lastResultAt > S.holdMs) {
    currentHands = [];
    smoothers.forEach((s) => s.reset());
    resetHandedness();
  }
}

// ---------------------------------------------------------------- drawing
const CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];
const TIPS = new Set([4, 8, 12, 16, 20]);

function coverTransformFor(vw, vh) {
  vw = vw || 1280;
  vh = vh || 720;
  const cw = stage.clientWidth;
  const ch = stage.clientHeight;
  const scale = Math.max(cw / vw, ch / vh);
  return {
    dw: vw * scale,
    dh: vh * scale,
    ox: (cw - vw * scale) / 2,
    oy: (ch - vh * scale) / 2,
  };
}

function coverTransform() {
  return coverTransformFor(video.videoWidth, video.videoHeight);
}

// Filled 2D hand model: palm polygon + tapered finger capsules, all white.
// px: screen-space points [[x,y] x21] (already predicted/mirrored/mapped).
const FINGER_CAPSULES = [
  // [from, to, width as fraction of palm width (dist 5..17)]
  [0, 1, 0.30], [1, 2, 0.26], [2, 3, 0.22], [3, 4, 0.17],       // thumb
  [5, 6, 0.21], [6, 7, 0.18], [7, 8, 0.15],                      // index
  [9, 10, 0.21], [10, 11, 0.18], [11, 12, 0.15],                 // middle
  [13, 14, 0.20], [14, 15, 0.17], [15, 16, 0.14],                // ring
  [17, 18, 0.18], [18, 19, 0.15], [19, 20, 0.12],                // pinky
  [0, 5, 0.26], [0, 17, 0.26],                                   // palm sides
];
function drawFilledHand(px) {
  const palmW = Math.hypot(px[5][0] - px[17][0], px[5][1] - px[17][1]) || 80;
  ctx.fillStyle = "#ffffff";
  ctx.strokeStyle = "#ffffff";
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  // Palm: wrist -> thumb base -> knuckles -> wrist.
  ctx.beginPath();
  const palmPoly = [0, 1, 2, 5, 9, 13, 17];
  ctx.moveTo(px[palmPoly[0]][0], px[palmPoly[0]][1]);
  for (let i = 1; i < palmPoly.length; i++) {
    ctx.lineTo(px[palmPoly[i]][0], px[palmPoly[i]][1]);
  }
  ctx.closePath();
  ctx.fill();
  // Fingers/thumb as tapered capsules; round caps give rounded fingertips
  // and merge seamlessly into the palm polygon.
  for (const [a, b, f] of FINGER_CAPSULES) {
    ctx.lineWidth = Math.max(4, palmW * f);
    ctx.beginPath();
    ctx.moveTo(px[a][0], px[a][1]);
    ctx.lineTo(px[b][0], px[b][1]);
    ctx.stroke();
  }
}

function drawOverlay(now, forceClear) {
  const cw = stage.clientWidth;
  const ch = stage.clientHeight;
  ctx.clearRect(0, 0, cw, ch);
  const displayHands = buildDisplayHands(now);
  mergedCount = displayHands.length;
  if (forceClear || displayHands.length === 0) return;

  for (const hand of displayHands) {
    const age = now - hand.lastAt;
    if (age > S.holdMs) continue;
    const fade =
      age <= 80
        ? 1
        : Math.max(0.35, 1 - ((age - 80) / Math.max(1, S.holdMs - 80)) * 0.55);
    // Predict ahead by (time since that camera's frame + its inference
    // latency), scaled by the prediction setting.
    const elapsedSec =
      (Math.max(0, age) + hand.latency) / 1000 * S.prediction;
    const { dw, dh, ox, oy } = coverTransformFor(hand.vw, hand.vh);
    const mirror = hand.mirror;
    const px = hand.points.map((p, i) => {
      let dx = (hand.vel?.[i]?.x ?? 0) * elapsedSec;
      let dy = (hand.vel?.[i]?.y ?? 0) * elapsedSec;
      const mag = Math.hypot(dx, dy);
      const cap = 0.15; // normalized units; prevents prediction overshoot
      if (mag > cap) { dx *= cap / mag; dy *= cap / mag; }
      let x = p.x + dx;
      let y = p.y + dy;
      if (mirror) x = 1 - x;
      return [ox + x * dw, oy + y * dh];
    });

    ctx.globalAlpha = fade;
    if (S.renderMode === "model") {
      drawFilledHand(px);
    } else {
      if (S.lines) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = Math.max(3, dw * 0.005);
        ctx.lineCap = "round";
        ctx.beginPath();
        for (const [a, b] of CONNECTIONS) {
          ctx.moveTo(px[a][0], px[a][1]);
          ctx.lineTo(px[b][0], px[b][1]);
        }
        ctx.stroke();
      }
      if (S.points) {
        for (let i = 0; i < px.length; i++) {
          const tip = TIPS.has(i);
          ctx.fillStyle = "#ffffff";
          ctx.beginPath();
          ctx.arc(px[i][0], px[i][1], tip ? 7 : 5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    if (S.labels && hand.label && px[0]) {
      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 20px system-ui, sans-serif";
      ctx.shadowColor = "rgba(0,0,0,0.8)";
      ctx.shadowBlur = 6;
      ctx.fillText(hand.label, px[0][0] + 10, px[0][1] - 12);
      ctx.shadowBlur = 0;
    }
    ctx.globalAlpha = 1;
  }
}

// ---------------------------------------------------------------- recording
// Records a composite stream (camera video + drawn hand model/skeleton)
// via canvas.captureStream + MediaRecorder, then downloads the file.
function compositeRecordFrame() {
  if (!recording || !recCtx || video.readyState < 2) return;
  const cw = stage.clientWidth;
  const ch = stage.clientHeight;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const { dw, dh, ox, oy } = coverTransform();
  recCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  recCtx.clearRect(0, 0, cw, ch);
  recCtx.save();
  if (S.mirror && S.facing === "user") {
    recCtx.translate(cw, 0);
    recCtx.scale(-1, 1);
  }
  recCtx.drawImage(video, ox, oy, dw, dh);
  recCtx.restore();
  recCtx.drawImage(canvas, 0, 0, cw, ch);
}

function startRecording() {
  if (!running || recording) return;
  if (!window.MediaRecorder) {
    setStatus("Запись не поддерживается этим браузером");
    return;
  }
  recCanvas = document.createElement("canvas");
  recCanvas.width = canvas.width;
  recCanvas.height = canvas.height;
  recCtx = recCanvas.getContext("2d");
  compositeRecordFrame(); // ensure the first captured frame has content
  const mime = [
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
    "video/mp4",
  ].find((m) => MediaRecorder.isTypeSupported(m));
  if (!mime) {
    setStatus("Нет поддерживаемого формата записи");
    return;
  }
  recordedChunks = [];
  recorder = new MediaRecorder(recCanvas.captureStream(30), {
    mimeType: mime,
    videoBitsPerSecond: 8_000_000,
  });
  recorder.ondataavailable = (e) => {
    if (e.data && e.data.size) recordedChunks.push(e.data);
  };
  recorder.onstop = saveRecording;
  recorder.start(250);
  recording = true;
  recStart = performance.now();
  const btn = $("btnRec");
  btn.classList.add("recording");
  const tick = () => {
    const s = Math.floor((performance.now() - recStart) / 1000);
    btn.textContent = `● ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  };
  tick();
  recTimer = setInterval(tick, 250);
  setStatus("Идёт запись “●”…");
}

function stopRecording() {
  if (!recording || !recorder) return;
  recording = false;
  clearInterval(recTimer);
  const btn = $("btnRec");
  btn.classList.remove("recording");
  btn.textContent = "●";
  try { recorder.stop(); } catch (_) {}
}

function saveRecording() {
  if (!recordedChunks.length) return;
  const type = recorder?.mimeType || "video/webm";
  const blob = new Blob(recordedChunks, { type });
  recordedChunks = [];
  const ext = type.includes("mp4") ? "mp4" : "webm";
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `hand-tracking-${stamp}.${ext}`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  setStatus(`Запись сохранена: ${(blob.size / 1e6).toFixed(1)} МБ`);
}

// ---------------------------------------------------------------- HUD
setInterval(() => {
  if (!running) return;
  const snapshotRender = renderFrames;
  const snapshotInfer = inferFrames;
  setTimeout(() => {
    const rFps = (renderFrames - snapshotRender) * 4; // 250 ms window
    const iFps = (inferFrames - snapshotInfer) * 4;
    const tracking = mergedCount > 0;
    $("hudLine").textContent =
      `${rFps} FPS • ${lastInferMs.toFixed(1)} мс • infer ${iFps}/s • рук ${mergedCount}`;
    $("stageMsg").textContent = tracking
      ? `${S.delegate} • ${currentRes} • ${S.facing === "user" ? "фронтальная" : "основная"}`
      : "Рука не видна — покажи руку в кадр";
  }, 250);
}, 250);

// ---------------------------------------------------------------- controls
$("btnStartCenter").addEventListener("click", startCamera);
$("btnFs").addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await stage.requestFullscreen();
  } catch (_) {}
});
function setDrawer(open) {
  $("drawer").classList.toggle("open", open);
  $("drawer").setAttribute("aria-hidden", String(!open));
  $("scrim").hidden = !open;
}
$("btnSettings").addEventListener("click", () => setDrawer(true));
$("btnCloseDrawer").addEventListener("click", () => setDrawer(false));
$("scrim").addEventListener("click", () => setDrawer(false));
document.querySelectorAll(".res-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("numW").value = chip.dataset.w;
    $("numH").value = chip.dataset.h;
  });
});
$("btnStop").addEventListener("click", stopCamera);
$("btnFlip").addEventListener("click", () => {
  const sel = $("selFacing");
  sel.value = sel.value === "user" ? "environment" : "user";
  if (running) startCamera();
});
$("btnRec").addEventListener("click", () => {
  if (recording) stopRecording();
  else startRecording();
});
$("btnSnap").addEventListener("click", () => {
  const out = document.createElement("canvas");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = stage.clientWidth;
  const ch = stage.clientHeight;
  out.width = Math.round(cw * dpr);
  out.height = Math.round(ch * dpr);
  const octx = out.getContext("2d");
  // Draw the video with the same cover math as the DOM <video object-fit:cover>.
  const { dw, dh, ox, oy } = coverTransform();
  octx.save();
  octx.scale(dpr, dpr);
  if (S.mirror && S.facing === "user") {
    octx.translate(cw, 0);
    octx.scale(-1, 1);
  }
  octx.drawImage(video, ox, oy, dw, dh);
  octx.restore();
  octx.save();
  octx.scale(dpr, dpr);
  // Overlay canvas already holds CSS-pixel coordinates; redraw a copy scaled.
  octx.drawImage(canvas, 0, 0, cw, ch);
  octx.restore();
  out.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `hand-tracking-${Date.now()}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }, "image/png");
});
$("btnApply").addEventListener("click", async () => {
  S.delegate = $("selDelegate").value;
  S.deviceMode = $("selMode").value;
  S.numHands = parseInt($("selHands").value, 10);
  S.inferFpsCap = parseInt($("selFps").value, 10) || 0;
  S.renderMode = $("selRenderMode").value;
  const facing = $("selFacing").value;
  const [w, h] = readResInputs();
  const res = `${w}x${h}`;
  applyMirrorClass();
  if (S.deviceMode === "pc") startRelayPoll();
  else relayActive = false;
  setDrawer(false);
  if (!running) {
    setStatus("Настройки сохранены — нажми «Камера»");
    return;
  }
  try {
    await createLandmarker();
  } catch (e) {
    setStatus("Ошибка модели: " + e.message);
    return;
  }
  if (facing !== currentFacing || res !== currentRes) {
    await startCamera();
  } else {
    setStatus("Настройки применены");
  }
});
$("selRenderMode").addEventListener("change", (e) => (S.renderMode = e.target.value));

resizeCanvas();
