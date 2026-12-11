// ------------------------------------------------------------------ helpers
const $ = (id) => document.getElementById(id);
const pct = (p) => (p * 100).toFixed(1) + "%";

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function fact(value, label) {
  const f = el("div", "fact");
  f.append(el("b", "", String(value)), el("span", "", label));
  return f;
}

function verdictBlock(verdict, probFake, labels) {
  const wrap = el("div");
  const v = el("div", "verdict " + (verdict === "fake" ? "fake" : "real"), labels[verdict]);
  wrap.append(v);
  const meter = el("div", "meter");
  const marker = el("i");
  marker.style.left = (probFake * 100).toFixed(1) + "%";
  meter.append(marker);
  const lab = el("div", "meter-labels");
  lab.append(el("span", "", "0% fake"), el("span", "", "P(fake) = " + pct(probFake)), el("span", "", "100% fake"));
  wrap.append(meter, lab);
  return wrap;
}

function barChart(values, thr, titleFn) {
  const bars = el("div", "bars");
  values.forEach((p, i) => {
    const b = el("div", "bar" + (p >= thr ? " fake" : ""));
    b.style.height = Math.max(3, p * 100) + "%";
    b.title = titleFn(p, i);
    bars.append(b);
  });
  const t = el("div", "thr");
  t.style.bottom = thr * 100 + "%";
  bars.append(t);
  return bars;
}

function showLoading(box, text) {
  box.hidden = false;
  box.replaceChildren();
  const d = el("div");
  d.append(el("span", "spin"), document.createTextNode(text));
  box.append(d);
}

function showError(box, msg) {
  box.hidden = false;
  box.replaceChildren(el("div", "err", msg));
}

async function post(url, form) {
  let res;
  try {
    res = await fetch(url, { method: "POST", body: form });
  } catch (e) {
    throw new Error("Could not reach the server. Is it still running?");
  }
  let data = null;
  try { data = await res.json(); } catch (_) {}
  if (!res.ok) {
    let d = data && (data.detail || data.message);
    if (Array.isArray(d)) d = d.map((x) => x.msg || JSON.stringify(x)).join("; ");
    throw new Error(d || "Server error " + res.status);
  }
  return data;
}

// -------------------------------------------------------------------- tabs
document.querySelectorAll(".tab").forEach((t) =>
  t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "panel-" + t.dataset.tab));
  })
);

// ---------------------------------------------------------- status pills
async function loadStatus() {
  try {
    const h = await (await fetch("/api/health")).json();
    const set = (id, name, m) => {
      const p = $(id);
      p.textContent = name + ": " + (m.ready ? "ready" : "not loaded");
      p.className = "pill " + (m.ready ? "ok" : "bad");
      p.title = m.ready ? (m.path || "") : (m.error || "");
    };
    set("pill-image", "Image model", h.image_model);
    set("pill-audio", "Audio model", h.audio_model);
    if (h.video_frames_default) $("frames-video").value = h.video_frames_default;
  } catch (_) {
    $("pill-image").textContent = "Server unreachable";
    $("pill-image").className = "pill bad";
    $("pill-audio").textContent = "";
  }
}

// ----------------------------------------------------- upload widget setup
function setupUpload(kind, previewTag) {
  const input = $("file-" + kind), drop = $("drop-" + kind), preview = $("preview-" + kind), go = $("go-" + kind);
  let file = null;
  const choose = (f) => {
    if (!f) return;
    file = f;
    if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
    preview.src = URL.createObjectURL(f);
    preview.hidden = false;
    drop.querySelector(".drop-text").innerHTML = "";
    drop.querySelector(".drop-text").append(el("strong", "", f.name), el("br"),
      el("small", "", (f.size / 1048576).toFixed(2) + " MB - click to change"));
    go.disabled = false;
    $("result-" + kind).hidden = true;
  };
  input.addEventListener("change", () => choose(input.files[0]));
  ["dragover", "dragenter"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => choose(e.dataTransfer.files[0]));
  return { get file() { return file; }, go };
}

const imageUp = setupUpload("image");
const videoUp = setupUpload("video");
const audioUp = setupUpload("audio");

// ------------------------------------------------------------------ IMAGE
imageUp.go.addEventListener("click", async () => {
  const box = $("result-image");
  showLoading(box, "Analysing image…");
  imageUp.go.disabled = true;
  try {
    const form = new FormData();
    form.append("file", imageUp.file);
    form.append("crop_face", $("crop-image").checked);
    const r = await post("/api/predict/image", form);
    box.replaceChildren(verdictBlock(r.verdict, r.prob_fake, { real: "REAL", fake: "AI-GENERATED" }));
    const facts = el("div", "facts");
    facts.append(fact(pct(r.prob_fake), "probability AI-generated"), fact(pct(1 - r.prob_fake), "probability real"),
      fact(r.threshold, "decision threshold"));
    box.append(facts);
    if (r.face_cropped === false)
      box.append(el("p", "note", "No face was detected, so the whole image was analysed."));
  } catch (e) { showError(box, e.message); }
  imageUp.go.disabled = false;
});

// ------------------------------------------------------------------ VIDEO
videoUp.go.addEventListener("click", async () => {
  const box = $("result-video");
  showLoading(box, "Extracting frames and analysing… (this can take a little while on CPU)");
  videoUp.go.disabled = true;
  try {
    const form = new FormData();
    form.append("file", videoUp.file);
    form.append("n_frames", $("frames-video").value || 16);
    form.append("crop_face", $("crop-video").checked);
    const r = await post("/api/predict/video", form);

    box.replaceChildren(verdictBlock(r.verdict, r.prob_fake, { real: "LIKELY REAL", fake: "LIKELY DEEPFAKE / AI-GENERATED" }));
    const facts = el("div", "facts");
    facts.append(
      fact(pct(r.fake_frame_ratio), "frames flagged fake"),
      fact(pct(r.max_prob_fake), "highest frame score"),
      fact(r.frames_analysed + (r.total_frames ? " / " + r.total_frames : ""), "frames analysed / total"));
    if (r.frames_with_face !== null) facts.append(fact(r.frames_with_face + " / " + r.frames_analysed, "frames with a face"));
    box.append(facts);

    box.append(el("div", "sub", "P(fake) per sampled frame (dashed line = threshold)"));
    box.append(barChart(r.frames.map((f) => f.prob_fake), r.threshold,
      (p, i) => "Frame " + r.frames[i].frame + ": " + pct(p)));

    box.append(el("div", "sub", "Analysed frames"));
    const grid = el("div", "frames");
    r.frames.forEach((f) => {
      const card = el("div", "frame " + f.verdict);
      const img = el("img"); img.src = f.thumb; img.alt = "frame " + f.frame;
      const info = el("div");
      info.append(el("span", "", f.time_sec !== null ? f.time_sec + "s" : "#" + f.frame), el("b", "", pct(f.prob_fake)));
      card.append(img, info);
      grid.append(card);
    });
    box.append(grid);
    if (r.face_crop && r.frames_with_face === 0)
      box.append(el("p", "note", "No faces were detected in any sampled frame, so full frames were used. Scores may be unreliable."));
  } catch (e) { showError(box, e.message); }
  videoUp.go.disabled = false;
});

// ------------------------------------------------------------------ AUDIO
audioUp.go.addEventListener("click", async () => {
  const box = $("result-audio");
  showLoading(box, "Analysing audio…");
  audioUp.go.disabled = true;
  try {
    const form = new FormData();
    form.append("file", audioUp.file);
    const r = await post("/api/predict/audio", form);

    if (r.verdict === "no_speech_detected") {
      box.replaceChildren(el("div", "verdict warn", "NO SPEECH DETECTED"), el("p", "note", r.message + " (" + r.reason + ")"));
    } else {
      box.replaceChildren(verdictBlock(r.verdict, r.prob_fake, { real: "REAL HUMAN VOICE", fake: "AI-CLONED VOICE" }));
      const facts = el("div", "facts");
      facts.append(fact(pct(r.prob_fake), "probability AI-generated"), fact(r.speech_seconds + " s", "speech analysed"),
        fact(r.per_window.length, r.window_seconds + "-second windows"));
      box.append(facts);
      if (r.per_window.length > 1) {
        box.append(el("div", "sub", "P(fake) per window"));
        box.append(barChart(r.per_window, r.threshold, (p, i) => "Window " + (i + 1) + ": " + pct(p)));
      }
      if (r.analysed_seconds >= 179)
        box.append(el("p", "note", "Only the first 3 minutes of the file were analysed."));
    }
  } catch (e) { showError(box, e.message); }
  audioUp.go.disabled = false;
});

loadStatus();
