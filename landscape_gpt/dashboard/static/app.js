"use strict";

const byId = (id) => document.getElementById(id);
const formatNumber = new Intl.NumberFormat("en-US");
const enabledStates = new Set(["running", "stopping"]);
const state = {
  ready: false, sample: false, source: null, previewUrl: null, generating: false, reportHtml: null, resultKey: null,
  submitting: false, datasets: [], checkpoints: [], runs: [], sourceFolders: [], resolutions: [], presets: {},
  pendingRun: "", job: { status: "idle" }, inferenceActive: false, restoredSettings: false,
  history: { resumable: false, tokenizerReady: false, metrics: [] }, historyKey: "", historyVersion: 0, checkingRun: false,
};

function message(id, text = "", error = false) {
  const field = byId(id);
  field.textContent = text;
  field.hidden = !text;
  field.classList.toggle("error", Boolean(text && error));
}

async function request(path, data) {
  const options = data === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  };
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "The local request failed.");
  return payload;
}

function revealActivity() {
  const activity = byId("training-activity");
  activity.scrollIntoView({ block: "start" });
  activity.focus({ preventScroll: true });
}

function switchView() {
  const activity = location.hash === "#training-activity";
  const view = location.hash === "#train" || activity ? "train" : "complete";
  for (const tab of document.querySelectorAll("[data-view]")) {
    const active = tab.dataset.view === view;
    byId(tab.dataset.view).hidden = !active;
    if (active) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  window.requestAnimationFrame(() => {
    if (activity) revealActivity();
    else window.scrollTo(0, 0);
    if (view === "train") renderActivity();
  });
}

byId("rail-training-status").addEventListener("click", () => {
  if (location.hash === "#training-activity") revealActivity();
});

function options(id, items, label, preferFirst = false) {
  const select = byId(id);
  const selected = select.value;
  // Avoid rebuilding an open dropdown during polling when its contents match.
  const signature = JSON.stringify([label, items]);
  if (select.dataset.options !== signature) {
    const entries = items.map((item) => {
      const option = new Option(item.label, item.id);
      option.disabled = Boolean(item.disabled);
      return option;
    });
    select.replaceChildren(new Option(label, ""), ...entries);
    select.dataset.options = signature;
    if (items.some((item) => item.id === selected && !item.disabled)) select.value = selected;
    else if (preferFirst) select.value = items.find((item) => !item.disabled)?.id ?? "";
  }
}

function setSource(source, url, title) {
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = source instanceof File ? url : null;
  state.source = source;
  byId("image-preview").src = url;
  byId("image-preview").hidden = false;
  byId("preview-hint").hidden = false;
  byId("preview-placeholder").hidden = true;
  byId("mask-label").hidden = false;
  byId("preview").classList.add("has-image");
  byId("image-name").textContent = title;
  byId("image-name").title = title;
  state.reportHtml = null;
  state.resultKey = null;
  byId("results-section").hidden = true;
  byId("results").replaceChildren();
  message("complete-message");
  renderControls();
}

function chooseSample() {
  byId("image-file").value = "";
  setSource("sample", "/sample.png", "Sample · procedural mountains");
}

byId("image-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!file) return;
  if (file.size > 8 * 1024 * 1024) {
    event.target.value = "";
    message("complete-message", "Choose an image up to 8 MB.", true);
    return;
  }
  setSource(file, URL.createObjectURL(file), file.name);
});
byId("use-sample").addEventListener("click", chooseSample);

function fileBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",", 2)[1]);
    reader.onerror = () => reject(new Error("Could not read the selected image."));
    reader.readAsDataURL(file);
  });
}

function make(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function imageTile(source, label) {
  const tile = make("figure");
  const photo = make("img");
  photo.src = source;
  photo.alt = label;
  tile.append(photo, make("figcaption", label));
  return tile;
}

function completionKey() {
  return JSON.stringify(["checkpoint", "comparison", "temperature", "top-k", "seed"].map((id) => byId(id).value));
}

function showResults(response, key) {
  const output = byId("results");
  output.replaceChildren();
  for (const run of response.results) {
    const card = make("section", "", "card result");
    const header = make("div", "", "result-head");
    const right = run.direction === "right";
    const generatedHalf = right ? "Right half" : "Bottom half";
    header.append(make("h3", run.label), make("p", `${generatedHalf} generated · ${run.size} × ${run.size} · Validation loss ${run.loss.toFixed(3)}`, "hint"));
    const gallery = make("div", "", "gallery");
    gallery.append(imageTile(run.preview, right ? "Visible left half" : "Visible top half"));
    run.images.forEach((photo, index) => gallery.append(imageTile(photo, `Completion ${index + 1}`)));
    const original = make("details");
    original.append(make("summary", "Reveal original"), imageTile(run.original, "Original image"));
    card.append(header, gallery, original);
    output.append(card);
  }
  state.reportHtml = response.reportHtml;
  state.resultKey = key;
  byId("result-settings").textContent = `Seed ${response.seed} · Temperature ${response.temperature} · Top-k ${response.topK}`;
  byId("results-section").hidden = false;
  if (!byId("complete").hidden) {
    byId("results-section").scrollIntoView({ block: "start" });
    byId("results-title").focus({ preventScroll: true });
  }
}

byId("download-report").addEventListener("click", () => {
  if (!state.reportHtml) return;
  // Use the report from this generation so the download matches the screen.
  const blob = new Blob([state.reportHtml], { type: "text/html;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = make("a");
  link.href = url;
  link.download = "landscape-gpt-report.html";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
});

function readNumber(id) {
  const raw = byId(id).value;
  return raw === "" ? undefined : Number(raw);
}

byId("complete-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const checkpoint = byId("checkpoint").value;
  const comparison = byId("comparison").value;
  if (state.generating || !checkpoint || !state.source) return;
  if (comparison && checkpoint === comparison) {
    message("complete-message", "Choose a different model version to compare.", true);
    return;
  }
  state.generating = true;
  const source = state.source;
  const key = completionKey();
  renderControls();
  message("complete-message", "Generating three completions per model version…");
  byId("complete-output").setAttribute("aria-busy", "true");
  try {
    const sample = source === "sample";
    const response = await request("/api/generate", {
      checkpoints: [checkpoint, ...(comparison ? [comparison] : [])],
      sample, image: sample ? undefined : await fileBase64(source),
      seed: readNumber("seed"), temperature: readNumber("temperature"), topK: readNumber("top-k"),
    });
    if (source !== state.source) return;
    showResults(response, key);
    message("complete-message");
  } catch (error) {
    message("complete-message", error.message, true);
  } finally {
    state.generating = false;
    byId("complete-output").setAttribute("aria-busy", "false");
    renderControls();
  }
});

function suggestDatasetName() {
  const source = byId("source-folder").value;
  const input = byId("dataset-name");
  if (!source || (input.value && input.value !== input.dataset.suggestion)) return;
  const size = readNumber("resolution");
  if (!size) return;
  const slug = source.split("/").at(-1).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  const ending = `-dataset-${size}`;
  const stem = (slug || "photos").slice(0, 48 - ending.length);
  const names = new Set(state.sourceFolders.map((item) => item.id.toLowerCase()));
  let name = stem + ending;
  for (let copy = 2; names.has(name); copy += 1) {
    const qualifier = `-${copy}`;
    name = stem.slice(0, 48 - ending.length - qualifier.length) + qualifier + ending;
  }
  input.value = name;
  input.dataset.suggestion = name;
}

function showPreparation(settings) {
  byId("source-folder").value = settings.source ?? "";
  byId("resolution").value = String(settings.size);
  const name = byId("dataset-name");
  name.value = settings.dataset;
  name.dataset.suggestion = settings.dataset;
}

function showTrainingOverrides(settings) {
  byId("steps").value = settings?.steps ?? "";
  byId("device").value = settings?.device ?? "auto";
  byId("batch-size").value = settings?.batchSize ?? "";
  byId("accumulation").value = settings?.accumulation ?? "";
  byId("eval-every").value = settings?.evalEvery ?? "";
}

function showTraining(settings) {
  byId("run").value = settings.run;
  byId("stage").value = settings.stage;
  byId("preset").value = settings.preset;
  byId("dataset").value = settings.dataset;
  byId("direction").value = settings.direction ?? "right";
  showTrainingOverrides(settings);
  showPreparation(settings);
}

function restoreJobSettings() {
  const job = state.job;
  if (enabledStates.has(job.status) && job.settings) {
    if (job.stage === "prepare") showPreparation(job.settings);
    else showTraining(job.settings);
  } else if (!state.restoredSettings) {
    const training = job.stage !== "prepare" && job.status !== "failed" ? job.settings : null;
    if (training || state.latestTraining) showTraining(training || state.latestTraining);
    if (job.stage === "prepare" && job.settings && job.status !== "failed") showPreparation(job.settings);
  }
  state.restoredSettings = true;
}

async function refreshHistory(force = false) {
  const run = byId("run").value;
  const stage = byId("stage").value;
  const exists = Boolean(run && state.runs.some((item) => item.id === run && item.trainable));
  const key = exists ? `${run}/${stage}` : "";
  if (key === state.historyKey && !force) return;
  state.historyKey = key;
  const version = ++state.historyVersion;
  state.checkingRun = exists;
  if (!force || !exists) {
    state.history = { resumable: false, tokenizerReady: false, metrics: [] };
    renderActivity();
  }
  renderControls();
  if (!exists) return;
  try {
    const query = new URLSearchParams({ run, stage });
    const history = await request(`/api/history?${query}`);
    if (version === state.historyVersion) {
      state.history = history;
      if (history.settings && !enabledStates.has(state.job.status)) showTraining(history.settings);
    }
  } catch (error) {
    if (version === state.historyVersion) message("train-message", error.message, true);
  } finally {
    if (version === state.historyVersion) state.checkingRun = false;
  }
  renderActivity();
  renderControls();
}

function renderControls() {
  const busy = enabledStates.has(state.job.status);
  const locked = !state.ready || busy || state.generating || state.inferenceActive || state.submitting;
  for (const id of ["complete-form", "prepare-form", "train-form"]) {
    for (const control of byId(id).elements) {
      control.disabled = locked || (id === "train-form" && state.checkingRun);
    }
  }
  const hasCheckpoint = Boolean(byId("checkpoint").value);
  const model = state.checkpoints.find((item) => item.id === byId("checkpoint").value);
  const comparison = state.checkpoints.find((item) => item.id === byId("comparison").value);
  const direction = model?.direction ?? "right";
  const visibleHalf = direction === "right" ? "left" : "top";
  const generatedHalf = direction === "right" ? "right" : "bottom";
  byId("preview").dataset.direction = direction;
  byId("image-preview").alt = `Visible ${visibleHalf} half of the selected image`;
  byId("mask-label").textContent = direction === "right" ? "Generate right" : "Generate bottom";
  message("model-hint", model ? `Generates the ${generatedHalf} half.` :
    state.ready && !state.checkpoints.length ? "Train a GPT in the Train tab to make a model available." : "");
  const compareHint = comparison && comparison.direction !== direction
    ? ` Comparison uses the ${comparison.direction === "right" ? "left" : "top"} half.` : "";
  byId("preview-hint").textContent = `Model sees the ${visibleHalf} half.${compareHint}`;
  byId("generate").disabled = locked || !state.source || !hasCheckpoint;
  byId("generate").firstChild.textContent = state.generating ? "Generating… " : "Generate completions ";
  byId("download-report").disabled = locked || !state.reportHtml;
  byId("result-freshness").hidden = !state.resultKey || state.resultKey === completionKey();
  const target = byId("steps");
  const preset = state.presets[byId("preset").value];
  const stage = byId("stage").value;
  const isNewTokenizerRun = !byId("run").value && stage === "tokenizer";
  const directionControl = byId("direction");
  const trainingDirection = busy && state.job.stage !== "prepare"
    ? state.job.settings?.direction
    : byId("run").value
      ? state.history.direction
      : directionControl.value || "right";
  if (!isNewTokenizerRun && trainingDirection) {
    directionControl.value = trainingDirection;
  }
  directionControl.disabled = locked || state.checkingRun || !isNewTokenizerRun;
  byId("training-direction").textContent = trainingDirection === "bottom"
    ? "Top half visible · bottom half generated" : "Left half visible · right half generated";
  const metrics = state.history.metrics;
  const finishedStep = state.history.resumable && metrics.length ? metrics.at(-1).step : 0;
  const defaultSteps = preset?.[stage];
  target.placeholder = defaultSteps === undefined ? "" : `Preset: ${defaultSteps}`;
  const needsTokenizer = stage === "gpt" && !state.history.tokenizerReady;
  const start = byId("start");
  start.disabled = locked || needsTokenizer || state.checkingRun || !byId("dataset").value;
  start.firstChild.textContent = state.history.resumable ? "Resume training " : "Start training ";
  byId("prepare-button").disabled = locked || !byId("source-folder").value || !byId("resolution").value;
  byId("stage-hint").textContent = needsTokenizer ? "Choose a run with a trained tokenizer before training GPT." :
    finishedStep ? `Checkpoint at step ${formatNumber.format(finishedStep)}. Set a higher total step target to continue.` :
    stage === "gpt" ? "GPT uses the saved image tokenizer from this run." :
    byId("run").value ? "Train the tokenizer first. GPT uses its image codes." : "A new run is named after the prepared dataset.";
  byId("prepare-hint").textContent = state.sourceFolders.some((item) => item.hasImages)
    ? "Photos are cropped to squares at this resolution."
    : "Put JPG, PNG, WebP or BMP images in a folder under data/.";
}

function syncDatasets() {
  const label = state.datasets.length ? "Select a dataset" : "Prepare a dataset first";
  options("dataset", state.datasets.map((item) => ({
    id: item.id, label: `${item.id} · ${item.size}×${item.size} · ${item.train + item.validation} images`,
  })), label, true);
}

function syncFolders() {
  const sources = state.sourceFolders.map((item) => ({
    id: item.id, label: `data/${item.id}${item.hasImages ? "" : " · no source images"}`, disabled: !item.hasImages,
  }));
  options("source-folder", sources, "Choose a folder under data/");
  const runs = state.runs.map((item) => ({
    id: item.id, label: item.trainable ? item.id : `${item.id} · completion only`, disabled: !item.trainable,
  }));
  const active = enabledStates.has(state.job.status) && state.job.stage !== "prepare" ? state.job.run : "";
  if (active && !runs.some((item) => item.id === active)) {
    runs.push({ id: active, label: active });
  }
  options("run", runs, "Create new run");
  const pending = state.pendingRun;
  if (pending) {
    byId("run").value = runs.some((item) => item.id === pending) ? pending : "";
    if (state.runs.some((item) => item.id === pending) || !enabledStates.has(state.job.status)) state.pendingRun = "";
  }
}

byId("preset").addEventListener("change", renderControls);
byId("run").addEventListener("change", () => {
  state.pendingRun = "";
  showTrainingOverrides(null);
  message("train-message");
  refreshHistory();
});
byId("stage").addEventListener("change", () => {
  showTrainingOverrides(null);
  message("train-message");
  refreshHistory();
});
byId("dataset").addEventListener("change", renderControls);
byId("complete-form").addEventListener("input", renderControls);
byId("source-folder").addEventListener("change", () => {
  suggestDatasetName();
  renderControls();
});
byId("resolution").addEventListener("change", () => {
  suggestDatasetName();
  renderControls();
});

async function submitJob(path, data, messageId) {
  if (state.submitting) return;
  state.submitting = true;
  renderControls();
  message(messageId);
  try {
    state.job = await request(path, data);
    if (path === "/api/train" && !data.run) {
      state.pendingRun = state.job.run;
      syncFolders();
    }
    restoreJobSettings();
    renderActivity();
    if (path === "/api/train" && !byId("train").hidden) revealActivity();
  } catch (error) {
    message(messageId, error.message, true);
  } finally {
    state.submitting = false;
    renderControls();
  }
}

byId("prepare-form").addEventListener("submit", (event) => {
  event.preventDefault();
  submitJob("/api/prepare", {
    name: byId("dataset-name").value, size: readNumber("resolution"),
    source: byId("source-folder").value,
  }, "prepare-message");
});
byId("train-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const steps = readNumber("steps");
  const stage = byId("stage").value;
  const target = steps ?? state.presets[byId("preset").value][stage];
  const latest = state.history.metrics.at(-1);
  if (state.history.resumable && latest && target <= latest.step) {
    byId("train-form").querySelector("details").open = true;
    byId("steps").focus();
    message("train-message", `Enter a total above ${formatNumber.format(latest.step)} to resume.`, true);
    return;
  }
  submitJob("/api/train", {
    preset: byId("preset").value, dataset: byId("dataset").value, run: byId("run").value,
    stage, direction: byId("direction").value, steps, resume: state.history.resumable, device: byId("device").value,
    batchSize: readNumber("batch-size"), accumulation: readNumber("accumulation"), evalEvery: readNumber("eval-every"),
  }, "train-message");
});
byId("stop").addEventListener("click", async () => {
  byId("stop").disabled = true;
  message("stop-message");
  try {
    state.job = await request("/api/stop", {});
    renderActivity();
  } catch (error) {
    message("stop-message", error.message, true);
  } finally {
    byId("stop").disabled = false;
  }
});

function svg(tag, attributes = {}, text = "") {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
  if (text) node.textContent = text;
  return node;
}

function showMetrics(metrics) {
  const chart = byId("chart");
  const width = Math.max(240, chart.clientWidth || 640);
  const series = `${width}:${JSON.stringify(metrics)}`;
  if (chart.dataset.series === series) return;
  chart.dataset.series = series;
  const summary = byId("metrics");
  chart.replaceChildren();
  summary.replaceChildren();
  summary.hidden = !metrics.length;
  if (!metrics.length) {
    chart.append(make("p", "Loss is measured at each validation checkpoint."));
    return;
  }
  const latest = metrics.at(-1);
  const losses = metrics.map((metric) => metric.val_loss);
  const min = Math.min(...losses);
  const max = Math.max(...losses);
  const pad = Math.max((max - min) * .10, max * .025, 0.0001);
  const first = metrics[0].step;
  const left = 51;
  const right = width - 18;
  const view = svg("svg", { viewBox: `0 0 ${width} 178`, role: "img", "aria-label": "Validation loss by optimizer step" });
  const x = (step) => first === latest.step ? (left + right) / 2 : left + (step - first) * (right - left) / (latest.step - first);
  const y = (loss) => 16 + (max + pad - loss) * 124 / (max - min + 2 * pad);
  for (let i = 0; i < 3; i += 1) {
    const position = 16 + i * 62;
    const value = max + pad - i * (max - min + 2 * pad) / 2;
    view.append(svg("line", { x1: left, x2: right, y1: position, y2: position, class: "grid-line" }));
    view.append(svg("text", { x: 45, y: position + 5, "text-anchor": "end" }, value.toFixed(value < 1 ? 3 : 2)));
  }
  view.append(svg("polyline", { points: metrics.map((item) => `${x(item.step)},${y(item.val_loss)}`).join(" "), class: "loss-line" }));
  view.append(svg("circle", { cx: x(latest.step), cy: y(latest.val_loss), r: 4, class: "loss-dot" }));
  view.append(svg("text", { x: x(first), y: 163, "text-anchor": first === latest.step ? "middle" : "start" }, `Step ${formatNumber.format(first)}`));
  if (latest.step > first) {
    view.append(svg("text", { x: right, y: 163, "text-anchor": "end" }, `Step ${formatNumber.format(latest.step)}`));
  }
  chart.append(view);
  const values = [["Latest", latest.val_loss.toFixed(4)], ["Best", min.toFixed(4)]];
  if (latest.token_accuracy !== undefined) values.push(["Token accuracy", `${(100 * latest.token_accuracy).toFixed(1)}%`]);
  if (latest.psnr_db !== undefined) values.push(["PSNR", `${latest.psnr_db.toFixed(1)} dB`], ["Codes used", formatNumber.format(latest.codes_used)]);
  if (latest.peak_gpu_mib !== undefined) values.push(["Peak GPU memory", `${formatNumber.format(Math.round(latest.peak_gpu_mib))} MiB`]);
  for (const [label, value] of values) {
    const item = make("div");
    item.append(make("dt", label), make("dd", value));
    summary.append(item);
  }
}

const statusNames = { idle: "Idle", running: "Running", stopping: "Saving", finished: "Completed", stopped: "Stopped", failed: "Failed" };

function renderActivity() {
  const job = state.job;
  const railStatus = byId("rail-training-status");
  const training = enabledStates.has(job.status) && job.stage !== "prepare";
  const railText = training ? (job.status === "stopping" ? "Saving checkpoint…" : "Training in progress") : "";
  railStatus.hidden = !training;
  if (railStatus.textContent !== railText) railStatus.textContent = railText;
  const savedStep = job.status === "idle" ? state.history.metrics.at(-1)?.step : undefined;
  const displayState = savedStep ? "saved" : job.status;
  const status = byId("job-status");
  if (status.dataset.state !== displayState) {
    status.dataset.state = displayState;
    status.textContent = savedStep ? "Saved run" : statusNames[job.status];
    if (job.status === "failed") byId("logs-panel").open = true;
  }
  byId("job-caption").textContent = savedStep ? `Checkpoint at step ${formatNumber.format(savedStep)}` :
    job.status === "idle" ? "Training progress will appear here." :
    job.stage === "prepare" ? job.label : `${job.label} · ${job.run}`;
  byId("progress-box").hidden = !job.target;
  if (job.target) {
    byId("job-progress").max = job.target;
    byId("job-progress").value = job.step;
    byId("step-label").textContent = `Step ${formatNumber.format(job.step)} of ${formatNumber.format(job.target)}`;
  }
  byId("stop").hidden = !job.canStop;
  byId("logs").textContent = job.logs?.join("\n") || "No activity yet.";
  const sameStage = job.stage === byId("stage").value && job.run === byId("run").value;
  const metrics = sameStage && job.metrics?.length ? job.metrics : state.history.metrics;
  const context = byId("metrics-context");
  context.hidden = !metrics.length;
  context.textContent = metrics.length ? `${byId("stage").selectedOptions[0].textContent} · ${byId("run").value}` : "";
  showMetrics(metrics);
}

async function sync() {
  try {
    const payload = await request("/api/state");
    const finished = enabledStates.has(state.job.status) && !enabledStates.has(payload.job.status);
    Object.assign(state, payload, { ready: true });
    message("connection");
    const cpu = state.cpu?.replace(/^(?:\d+(?:st|nd|rd|th) Gen )/i, "").replace(/\(R\)|\(TM\)/gi, "");
    const gpu = state.gpu?.replace(/^NVIDIA GeForce /, "").replace(/ Laptop GPU$/, "");
    byId("cpu-name").textContent = cpu || "Not detected";
    byId("cpu-name").title = state.cpu || "CPU model unavailable";
    byId("gpu-name").textContent = gpu || "No CUDA GPU";
    byId("gpu-name").title = state.gpu || "No CUDA GPU detected by PyTorch";
    byId("use-sample").hidden = !state.sample;
    if (state.sample && !state.source) chooseSample();
    const models = state.checkpoints.toSorted((a, b) => Number(b.direction === "right") - Number(a.direction === "right"));
    options("checkpoint", models, models.length ? "Select a model version" : "Train GPT to create a model version", true);
    options("comparison", models, "No comparison");
    options("resolution", state.resolutions.map((size) => ({
      id: String(size), label: `${size} × ${size}`,
    })), "Choose a resolution");
    if (!byId("resolution").value && state.resolutions.includes(96)) byId("resolution").value = "96";
    syncDatasets();
    syncFolders();
    restoreJobSettings();
    await refreshHistory(finished);
    renderActivity();
    renderControls();
  } catch (error) {
    state.ready = false;
    message("connection", `Local server unavailable. ${error.message}`, true);
    renderControls();
  } finally {
    window.setTimeout(sync, 1150);
  }
}

window.addEventListener("hashchange", switchView);
window.addEventListener("resize", renderActivity);
switchView();
renderControls();
sync();
