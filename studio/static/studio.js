const el = (id) => document.getElementById(id);
const audio = el("audio");
const wave = el("wave");
const trace = el("trace");
const names = {
  matched: "Matched interval", missed: "Edit without markers", "false-alarm": "Control with markers",
  "wrong-direction": "Direction comparison", clean: "Control without markers", reference: "Reference pair",
};
const colors = {
  inset: "#1b1a26", line: "#3a384d", wave: "#aaa0dc", ink: "#f3effc",
  dim: "#938ba7", late: "#ffb28f", early: "#88d9cc", truth: "#d8e995",
};
let catalog = {model: false, cases: [], benchmark: null};
let clip = null;
let currentSource = "mix";
let selection = null;
let looping = false;
let beatsVisible = false;
let truth = null;
let loading = false;
let activeRequest = 0;
let playFrame = 0;
let url = null;
let resume = null;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function notice(message, error = false) {
  el("notice").textContent = message;
  el("notice").classList.toggle("error", error);
}

async function json(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.error || `Unable to complete this request (${response.status}).`);
  }
  return response.json();
}

function clock(seconds, precision = 2) {
  const scale = 10 ** precision;
  const whole = Math.floor(Math.max(seconds, 0) * scale + 0.00001);
  const mins = Math.floor(whole / (60 * scale));
  const rest = (whole / scale - mins * 60).toFixed(precision);
  return `${mins}:${rest.padStart(precision ? precision + 3 : 2, "0")}`;
}

const signed = (offset) => `${offset < 0 ? "−" : "+"}${Math.abs(offset).toFixed(1)} ms`;
const cap = (value) => value[0].toUpperCase() + value.slice(1);
const timeRange = (start, end) => `${clock(start)}–${clock(end)}`;

function panelView(name, scroll = true) {
  for (const view of ["analyzer", "benchmark"]) {
    const isActive = name === view;
    el(view).hidden = !isActive;
    if (isActive) el(`${view}-tab`).setAttribute("aria-current", "page");
    else el(`${view}-tab`).removeAttribute("aria-current");
  }
  if (name === "analyzer") draw();
  if (scroll) window.scrollTo(0, 0);
}

function canvasContext(canvas) {
  const {width, height} = canvas.getBoundingClientRect();
  if (width < 1 || height < 1) return null;
  const ratio = window.devicePixelRatio || 1;
  const w = Math.round(width * ratio), h = Math.round(height * ratio);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return {ctx, width, height};
}

function grid(ctx, width, height, duration, step, margin, withLabels) {
  ctx.textBaseline = "top";
  ctx.font = "11px ui-monospace, monospace";
  for (let time = 0; time < duration + 0.001; time += step) {
    const x = margin + time / duration * (width - margin * 2);
    ctx.fillStyle = colors.line;
    ctx.fillRect(x, 14, 1, height - 39);
    if (withLabels) {
      ctx.fillStyle = colors.dim;
      ctx.textAlign = time === 0 ? "left" : time > duration * .94 ? "right" : "center";
      ctx.fillText(clock(time, time % 1 ? 1 : 0), x, height - 18);
    }
  }
}

function waveDraw() {
  const surface = canvasContext(wave);
  if (!surface) return;
  const {ctx, width, height} = surface;
  ctx.fillStyle = colors.inset;
  ctx.fillRect(0, 0, width, height);
  if (!clip) return;
  const {duration, events, insufficient} = clip.prediction;
  const margin = 18, inside = width - margin * 2, base = (height - 21) / 2;
  const xpos = (seconds) => margin + seconds / duration * inside;
  const step = (duration > 60 ? 15 : duration > 24 ? 5 : width < 430 ? 4 : 2);
  grid(ctx, width, height, duration, step, margin, true);
  if (beatsVisible && clip.prediction.beat_grid) {
    ctx.fillStyle = "#88d9cc70";
    for (const beat of clip.prediction.beat_grid.times) ctx.fillRect(xpos(beat), 14, 1, height - 40);
  }
  ctx.fillStyle = "#625b762e";
  for (const [start, end] of insufficient) ctx.fillRect(xpos(start), 15, xpos(end) - xpos(start), height - 41);
  events.forEach((event, index) => {
    const color = colors[event.direction];
    const left = xpos(event.start), span = xpos(event.end) - left;
    ctx.fillStyle = color + (index === selection ? "43" : "28");
    ctx.fillRect(left, 15, span, height - 41);
    ctx.fillStyle = color;
    ctx.fillRect(left, 15, span, 2);
    if (span > 76) {
      ctx.font = "600 11px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText(signed(event.offset_ms), left + 7, 22);
    }
  });
  if (truth?.region) {
    const [start, end] = truth.region;
    ctx.strokeStyle = colors.truth;
    ctx.setLineDash([4, 4]);
    ctx.strokeRect(xpos(start), 20, xpos(end) - xpos(start), height - 51);
    ctx.setLineDash([]);
  }
  ctx.beginPath();
  const samples = currentSource === "control" ? clip.control_waveform : clip.prediction.waveform;
  const scale = (height - 75) * 0.46;
  ctx.strokeStyle = colors.wave;
  ctx.lineWidth = Math.max(0.8, inside / samples.length * .75);
  samples.forEach(([low, high], index) => {
    const x = margin + index / Math.max(1, samples.length - 1) * inside;
    ctx.moveTo(x, base - high * scale);
    ctx.lineTo(x, base - low * scale + .4);
  });
  ctx.stroke();
  const cursor = xpos(Math.min(duration, audio.currentTime || 0));
  ctx.fillStyle = "#f3effccc";
  ctx.fillRect(cursor, 15, 1, height - 41);
}

function traceDraw() {
  const surface = canvasContext(trace);
  if (!surface) return;
  const {ctx, width, height} = surface;
  ctx.fillStyle = colors.inset;
  ctx.fillRect(0, 0, width, height);
  if (!clip) return;
  const {duration, trace: frames, trace_step: step, thresholds} = clip.prediction;
  const pad = 42, baseline = height / 2;
  const plotting = width - pad * 2;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.font = "10px ui-monospace, monospace";
  for (const offset of [100, 0, -100]) {
    const y = baseline - offset / 180 * (baseline - 10);
    ctx.fillStyle = colors.line;
    ctx.fillRect(pad, y, plotting, 1);
    ctx.fillStyle = colors.dim;
    ctx.fillText(offset > 0 ? "+100" : String(offset), 7, y);
  }
  frames.forEach((item, index) => {
    if (!index) return;
    const [, offset, evidence] = item;
    const prev = frames[index - 1][1];
    ctx.strokeStyle = evidence < thresholds.evidence_threshold ? colors.dim + "70" : colors[offset >= 0 ? "late" : "early"];
    ctx.beginPath();
    ctx.lineWidth = 1.6;
    ctx.moveTo(pad + (index - 1) * step / duration * plotting, baseline - prev / 180 * (baseline - 10));
    ctx.lineTo(pad + index * step / duration * plotting, baseline - offset / 180 * (baseline - 10));
    ctx.stroke();
  });
}

function draw() {
  waveDraw();
  traceDraw();
}

function timeDisplay() {
  const duration = clip?.prediction.duration || 0;
  el("time").value = `${clock(audio.currentTime || 0)} / ${clock(duration)}`;
  wave.setAttribute("aria-valuenow", String(Math.round((audio.currentTime || 0) * 100) / 100));
}

function playback() {
  cancelAnimationFrame(playFrame);
  if (!audio.paused && looping && clip && selection !== null) {
    const event = clip.prediction.events[selection];
    if (audio.currentTime >= event.end || audio.currentTime < event.start - 0.08) audio.currentTime = event.start;
  }
  timeDisplay();
  waveDraw();
  if (!audio.paused) playFrame = requestAnimationFrame(playback);
}

function transport() {
  el("play").textContent = audio.paused ? "Play" : "Pause";
  el("loop").setAttribute("aria-pressed", String(looping));
  audio.loop = looping && selection === null;
  playback();
}

function play() {
  if (loading) return;
  return audio.play().catch((error) => {
    if (error.name === "AbortError") return;
    if (error.name === "NotAllowedError") notice("Press Play to start playback.", true);
    else notice("Playback failed. Try opening the clip again.", true);
  });
}

function seek(seconds) {
  if (!clip) return;
  const end = clip.prediction.duration;
  audio.currentTime = Math.max(0, Math.min(end, seconds));
  playback();
}

function useSource(source, keepPosition = false) {
  if (!clip) return;
  resume = keepPosition ? {time: audio.currentTime || 0, play: !audio.paused} : null;
  audio.pause();
  currentSource = source;
  audio.src = clip[source];
  el("original").setAttribute("aria-pressed", String(source === "control"));
  el("edited").setAttribute("aria-pressed", String(source === "mix"));
  el("active-view").textContent = clip.caseID ? (source === "control" ? "A · Control audio" : "B · Edited audio") : "Mixed audio";
  draw();
  timeDisplay();
}

function renderEvents() {
  const panel = el("events");
  panel.replaceChildren();
  const {events, insufficient, duration} = clip.prediction;
  if (!events.length) {
    panel.append(element("p", insufficient.some(([a, b]) => b - a > duration * .75)
      ? "Too little rhythmic evidence to estimate a shift."
      : "No timing shifts flagged in this clip.", "empty"));
  }
  events.forEach((event, index) => {
    const button = element("button", undefined, "event");
    button.type = "button";
    button.setAttribute("aria-pressed", String(index === selection));
    button.append(
      element("span", timeRange(event.start, event.end), "event-time"),
      element("span", signed(event.offset_ms), `event-offset ${event.direction}`),
      element("span", `${cap(event.direction)} ${event.trend === "drift" ? "drift" : "shift"}`, "event-sub"),
      element("span", `${Math.round(event.evidence * 100)}% evidence`, "event-sub"),
    );
    button.addEventListener("click", () => {
      if (loading) return;
      selection = index;
      looping = true;
      panel.querySelectorAll(".event").forEach((item, i) => item.setAttribute("aria-pressed", String(index === i)));
      seek(event.start);
      transport();
      play();
    });
    panel.append(button);
  });
  el("event-count").textContent = String(events.length);
  const dimmed = insufficient.reduce((total, [a, b]) => total + b - a, 0);
  el("evidence").textContent = dimmed > 0 ? `Timing evidence across ${Math.max(0, duration - dimmed).toFixed(1)} s of this clip.`
    : "Select a detected passage to play it on loop.";
  el("markers").disabled = !events.length;
}

function setClip(next) {
  clip = next;
  selection = null;
  looping = false;
  beatsVisible = false;
  truth = null;
  el("clip-title").textContent = next.title;
  const methodLabel = {separation: "Separation detector", rhythm: "Rhythm detector", fusion: "Hybrid detector", cnn: "Timing CNN", onset: "Onset baseline"}[next.prediction.method];
  el("clip-info").textContent = `${cap(next.prediction.target)} against drums · ${next.prediction.duration.toFixed(1)} s · ${methodLabel}`;
  el("compare").hidden = !next.caseID;
  el("truth-box").hidden = !next.caseID;
  el("reveal").hidden = false;
  el("reveal").disabled = false;
  el("truth-info").hidden = true;
  el("truth-info").replaceChildren();
  el("wave-empty").hidden = true;
  el("play").disabled = false;
  el("loop").disabled = false;
  el("beat-grid").hidden = !next.prediction.beat_grid;
  el("beat-grid").setAttribute("aria-pressed", "false");
  if (next.prediction.beat_grid) {
    el("beat-grid").title = `Approximate beat grid, ${next.prediction.beat_grid.bpm} BPM`;
  }
  el("target").value = next.prediction.target;
  el("method").value = next.prediction.method;
  syncMethods();
  wave.setAttribute("aria-valuemax", String(next.prediction.duration));
  renderEvents();
  useSource("mix");
  transport();
}

function busy(isBusy) {
  loading = isBusy;
  el("analyzer").setAttribute("aria-busy", String(isBusy));
  for (const id of ["target", "method"]) el(id).disabled = isBusy;
  for (const id of ["play", "loop", "original", "edited", "reveal", "beat-grid"]) {
    el(id).disabled = isBusy || !clip;
  }
  el("markers").disabled = isBusy || !clip?.prediction.events.length;
  el("events").querySelectorAll("button").forEach((item) => { item.disabled = isBusy; });
}

async function loadCase(row) {
  panelView("analyzer");
  const request = ++activeRequest;
  notice("Loading listening case…");
  busy(true);
  try {
    const detail = await json(`/api/case/${encodeURIComponent(row.id)}`);
    if (request !== activeRequest) return;
    if (url) URL.revokeObjectURL(url);
    url = null;
    setClip({...detail, title: row.id === "verified-pair" ? "Reference pair" : row.track, caseID: row.id});
    notice("");
  } catch (error) {
    if (request === activeRequest) notice(error.message, true);
  } finally {
    if (request === activeRequest) busy(false);
  }
}

async function runAnalysis(file) {
  if (!file && !clip) return;
  const request = ++activeRequest;
  const existing = clip;
  if (file) el("method").value = defaultMethod(el("target").value);
  const target = el("target").value, method = el("method").value;
  notice("Analyzing timing…");
  busy(true);
  try {
    let source = file || existing?.file;
    if (!source) {
      const response = await fetch(existing.mix);
      if (!response.ok) throw new Error("Could not load the example audio.");
      source = await response.blob();
    }
    const body = new FormData();
    body.append("audio", source, file?.name || existing?.file?.name || "clip.wav");
    body.append("target", target);
    body.append("method", method);
    const prediction = await json("/api/analyze", {method: "POST", body});
    if (request !== activeRequest) return;
    if (file) {
      if (url) URL.revokeObjectURL(url);
      url = URL.createObjectURL(file);
      setClip({prediction, title: file.name, file, mix: url});
    } else setClip({...existing, prediction});
    notice("");
  } catch (error) {
    if (request === activeRequest) {
      notice(error.message, true);
      if (existing) {
        el("target").value = existing.prediction.target;
        el("method").value = existing.prediction.method;
      }
    }
  } finally {
    if (request === activeRequest) busy(false);
  }
}

const fmt = (value, suffix = "") => value == null ? "—" : `${value}${suffix}`;
function appendRow(body, columns) {
  const row = element("tr");
  columns.forEach((value, index) => row.append(element("td", value, index ? "stat-value" : "")));
  body.append(row);
}

function benchmarkView() {
  const report = catalog.benchmark;
  const cohort = report?.[el("cohort").value];
  el("scorecard").hidden = !cohort;
  el("breakdown").hidden = !cohort;
  el("benchmark-empty").textContent = cohort ? ""
    : !report ? "A training and benchmark run will populate the results here."
    : "Import aligned stems to evaluate your recordings.";
  el("benchmark-empty").hidden = Boolean(cohort);
  el("benchmark-info").textContent = report
    ? `${report.train_songs} train songs · ${report.validation_songs} validation songs · Interval match at ${Math.round(report.interval_iou * 100)}% overlap (IoU)`
    : "Original timing studies and A/B listening cases.";
  if (cohort) {
    el("test-count").textContent = `${cohort.songs} songs · ${cohort.clips} variants`;
    const methods = el("method-rows"), groups = el("group-rows");
    methods.replaceChildren();
    groups.replaceChildren();
    for (const row of cohort.methods) appendRow(methods, [
      row.label, row.clips, row.f1.toFixed(3), row.precision.toFixed(3), row.recall.toFixed(3),
      fmt(row.offset_mae_ms, " ms"),
    ]);
    for (const row of cohort.breakdown[el("axis").value]) appendRow(groups, [
      row.label, row.clips, row.f1.toFixed(3), row.matched, fmt(row.offset_mae_ms, " ms"),
    ]);
  }
  const library = el("library-rows");
  const picks = catalog.cases.filter((row) => {
    const origin = row.origin === "recorded" ? "recorded" : row.origin === "midi" ? "midi" : "controlled";
    const outcome = el("outcome").value;
    return (origin === el("cohort").value || row.outcome === "reference") && (outcome === "all" || outcome === row.outcome);
  });
  library.replaceChildren();
  if (!picks.length) library.append(element("p", "No listening cases for this filter.", "empty"));
  for (const row of picks) {
    const button = element("button");
    button.type = "button";
    const title = row.id === "verified-pair" ? "Reference pair" : row.track;
    button.setAttribute("aria-label", `Open ${title}, ${row.target}, ${names[row.outcome]}`);
    button.append(element("span", title), element("span", cap(row.target)),
      element("span", names[row.outcome]), element("span", clock(row.duration, 0)));
    button.addEventListener("click", () => loadCase(row));
    library.append(button);
  }
}

el("analyzer-tab").addEventListener("click", () => panelView("analyzer"));
el("benchmark-tab").addEventListener("click", () => panelView("benchmark"));
el("examples").addEventListener("click", () => {
  panelView("benchmark", false);
  el("case-library").scrollIntoView({block: "start"});
});
["cohort", "outcome", "axis"].forEach((id) => el(id).addEventListener("change", benchmarkView));
el("upload-label").addEventListener("keydown", (event) => {
  if (["Enter", " "].includes(event.key)) {
    event.preventDefault();
    el("upload").click();
  }
});
el("upload").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) runAnalysis(file);
});
const drop = el("dropzone");
["dragover", "dragleave", "drop"].forEach((type) => drop.addEventListener(type, (event) => {
  event.preventDefault();
  drop.classList.toggle("dragging", type === "dragover");
  if (type === "drop" && event.dataTransfer.files[0]) runAnalysis(event.dataTransfer.files[0]);
}));
// Bass defaults to separation; guitar defaults to the hybrid detector (see docs/EXPERIMENTS.md).
function defaultMethod(target) {
  if (target === "bass" && catalog?.separation) return "separation";
  if (target === "guitar" && catalog?.model) return "fusion";
  return "rhythm";
}
function syncMethods() {
  el("method").querySelector('option[value="separation"]').disabled = !catalog?.separation || el("target").value !== "bass";
}
el("target").addEventListener("change", () => {
  syncMethods();
  el("method").value = defaultMethod(el("target").value);
  runAnalysis();
});
el("method").addEventListener("change", () => runAnalysis());
el("original").addEventListener("click", () => currentSource !== "control" && useSource("control", true));
el("edited").addEventListener("click", () => currentSource !== "mix" && useSource("mix", true));
el("play").addEventListener("click", () => audio.paused ? play() : audio.pause());
el("loop").addEventListener("click", () => {
  looping = !looping;
  if (looping && selection !== null) seek(clip.prediction.events[selection].start);
  transport();
});
el("beat-grid").addEventListener("click", () => {
  beatsVisible = !beatsVisible;
  el("beat-grid").setAttribute("aria-pressed", String(beatsVisible));
  waveDraw();
});
audio.addEventListener("loadedmetadata", () => {
  if (resume) {
    const saved = resume;
    resume = null;
    seek(saved.time);
    if (saved.play) play();
  }
  transport();
});
["play", "pause", "ended"].forEach((event) => audio.addEventListener(event, transport));
wave.addEventListener("click", (event) => {
  if (!clip || loading) return;
  const {left, width} = wave.getBoundingClientRect();
  looping = false;
  seek((event.clientX - left - 18) / (width - 36) * clip.prediction.duration);
  transport();
});
wave.addEventListener("keydown", (event) => {
  if (!clip || loading) return;
  const change = {ArrowLeft: -.25, ArrowRight: .25, Home: -clip.prediction.duration, End: clip.prediction.duration};
  if (event.key in change) {
    event.preventDefault();
    looping = false;
    seek(audio.currentTime + change[event.key]);
    transport();
  }
});
el("reveal").addEventListener("click", async () => {
  const selected = clip?.caseID, button = el("reveal");
  if (!selected) return;
  button.disabled = true;
  try {
    const detail = await json(`/api/case/${encodeURIComponent(selected)}/truth`);
    if (clip?.caseID !== selected) return;
    truth = detail;
    const box = el("truth-info");
    const text = truth.region
      ? `${timeRange(...truth.region)} · ${signed(truth.offset_ms)} ${truth.kind === "drift" ? "by the end" : "on the " + truth.target}`
      : truth.kind === "sham" ? "Boundary-only edit. The labeled region has no timing shift."
      : "Control clip. No timing shift was applied.";
    box.replaceChildren(element("strong", "Ground truth"), element("p", text));
    box.hidden = false;
    button.hidden = true;
    draw();
  } catch (error) {
    notice(error.message, true);
  } finally {
    button.disabled = false;
  }
});

el("markers").addEventListener("click", async () => {
  if (!clip || loading) return;
  const format = el("marker-format").value;
  const filenames = {csv: "timing-markers.csv", labels: "timing-labels.txt", ffmetadata: "timing-chapters.ffmeta"};
  try {
    const response = await fetch(`/api/markers/${format}`, {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({target: clip.prediction.target, events: clip.prediction.events}),
    });
    if (!response.ok) {
      const message = await response.json().catch(() => ({}));
      throw new Error(message.error || "Marker export failed.");
    }
    const object = URL.createObjectURL(await response.blob());
    const link = element("a");
    link.href = object;
    link.download = filenames[format];
    link.click();
    setTimeout(() => URL.revokeObjectURL(object), 2000);
  } catch (error) {
    notice(error.message, true);
  }
});

new ResizeObserver(draw).observe(wave);
new ResizeObserver(draw).observe(trace);
try {
  catalog = await json("/api/status");
  el("method").querySelector('option[value="cnn"]').disabled = !catalog.model;
  el("method").querySelector('option[value="fusion"]').disabled = !catalog.model;
  syncMethods();
  benchmarkView();
  const initial = catalog.cases[0];
  if (initial) await loadCase(initial);
} catch (error) {
  notice(error.message, true);
}
