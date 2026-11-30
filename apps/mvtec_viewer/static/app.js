"use strict";
const $ = id => document.getElementById(id);
const state = { index: 0, info: null, sample: null, controller: null, generation: 0 };
function parameters() {
  const params = new URLSearchParams();
  for (const key of ["mode", "category", "reference_seed", "view"]) params.set(key, $(key).value);
  $("query_type").disabled = $("mode").value !== "test";
  params.set("query_type", $("mode").value === "test" ? $("query_type").value : "all");
  return params;
}
async function request(path, signal) {
  const response = await fetch(path, { signal });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "请求失败");
  return result;
}
function categoryIndex() {
  let result = 0;
  const starts = state.info?.category_starts || [];
  for (let i = 1; i < starts.length && starts[i] <= state.index; i++) result = i;
  return result;
}
function buttons() {
  const total = state.info?.total || 0;
  $("prev").disabled = !total || state.index <= 0;
  $("next").disabled = !total || state.index >= total - 1;
  $("prev-category").disabled = !total || categoryIndex() <= 0;
  $("next-category").disabled = !total || categoryIndex() >= (state.info?.category_starts.length || 0) - 1;
}
function renderImages() {
  const sample = state.sample;
  if (!sample) return;
  for (const key of ["reference", "query", "label"]) {
    const image = $(key), download = $("download-" + key);
    const source = sample.images[key];
    image.hidden = !source;
    download.hidden = !source;
    if (source) {
      image.src = key === "query" && $("overlay").checked && sample.has_labels ? sample.images.overlay : source;
      download.href = source;
      download.download = sample.filename.replace(/\//g, "_").replace(/\.[^.]+$/, "." + key + ".preview.png");
    } else {
      image.removeAttribute("src");
      download.removeAttribute("href");
    }
  }
  $("hidden-label").hidden = sample.has_labels;
  $("overlay").disabled = !sample.has_labels;
}
function render(sample) {
  state.sample = sample;
  state.index = sample.index;
  $("filename").textContent = sample.filename;
  $("position").textContent = `${sample.index + 1} / ${sample.total}`;
  const kind = {bad: "含变化 / 异常", good: "正常 / 无变化", unknown: "标签未知"};
  $("kind").textContent = `${sample.category} / ${kind[sample.query_kind]}`;
  $("size").textContent = sample.source_size.join(" × ");
  $("ratio").textContent = sample.has_labels ? (sample.changed_ratio * 100).toFixed(3) + "%" : "未公开";
  $("detail").textContent = sample.has_labels ? `${sample.changed_pixels.toLocaleString()} / ${sample.pixels.toLocaleString()} 异常像素 · Seed ${sample.reference_seed}` : `隐藏标签 · 无法计算异常占比 · Seed ${sample.reference_seed}`;
  for (const key of ["reference", "query", "mask"]) $(key + "-file").textContent = sample[key + "_file"] || (sample.has_labels ? "正常样本 · 全零标签" : "Private · 未提供 mask");
  $("protocol").textContent = `原图 ${sample.original_size.join("×")} → ${sample.view === "raw" ? "原始坐标" : "模型输入坐标"} ${sample.source_size.join("×")}；传输预览 ${sample.display_size.join("×")}（下载为预览尺寸）。异常占比在缩略前统计，标签不是模型预测。`;
  $("index").value = $("scrubber").value = sample.index;
  renderImages();
  $("triptych").hidden = false;
  buttons();
}
async function load(reset = false) {
  state.controller?.abort();
  const controller = new AbortController();
  state.controller = controller;
  const generation = ++state.generation;
  const params = parameters();
  state.sample = null;
  $("triptych").hidden = true;
  $("triptych").setAttribute("aria-busy", "true");
  $("error").hidden = true;
  $("status").textContent = "加载中…";
  try {
    if (reset || !state.info) {
      const info = await request("/api/info?" + params, controller.signal);
      if (generation !== state.generation) return;
      state.info = info;
      state.index = 0;
      const selected = params.get("category");
      $("category").replaceChildren(new Option("全部类别", "all"), ...info.categories.map(name => new Option(name, name)));
      $("category").value = selected;
      $("total").textContent = info.total.toLocaleString();
      $("root").textContent = info.root;
      $("index").max = $("scrubber").max = info.total - 1;
    }
    state.index = Math.max(0, Math.min(state.info.total - 1, state.index));
    params.set("index", state.index);
    const sample = await request("/api/sample?" + params, controller.signal);
    if (generation !== state.generation) return;
    render(sample);
    $("status").textContent = "已同步 · 本地只读";
  } catch (error) {
    if (generation !== state.generation || error.name === "AbortError") return;
    state.info = null;
    $("error").textContent = "无法加载：" + error.message;
    $("error").hidden = false;
    $("status").textContent = "加载失败";
  } finally {
    if (generation === state.generation) {
      $("triptych").setAttribute("aria-busy", "false");
      buttons();
    }
  }
}
function move(delta) {
  if (!state.info) return;
  state.index += delta;
  load();
}
function moveCategory(delta) {
  if (!state.info) return;
  const target = categoryIndex() + delta;
  if (target < 0 || target >= state.info.category_starts.length) return;
  state.index = state.info.category_starts[target];
  load();
}
for (const key of ["mode", "category", "reference_seed", "view", "query_type"]) $(key).addEventListener("change", () => {
  state.info = null;
  load(true);
});
$("prev").addEventListener("click", () => move(-1));
$("next").addEventListener("click", () => move(1));
$("prev-category").addEventListener("click", () => moveCategory(-1));
$("next-category").addEventListener("click", () => moveCategory(1));
$("jump").addEventListener("submit", event => { event.preventDefault(); state.index = Number($("index").value); load(); });
$("scrubber").addEventListener("change", () => { state.index = Number($("scrubber").value); load(); });
$("overlay").addEventListener("change", renderImages);
$("pixelated").addEventListener("change", () => $("triptych").classList.toggle("pixelated", $("pixelated").checked));
document.addEventListener("keydown", event => {
  if (["INPUT", "SELECT", "TEXTAREA", "BUTTON", "A"].includes(event.target.tagName) || event.ctrlKey || event.metaKey || event.altKey) return;
  if (["ArrowLeft", "ArrowRight", "a", "d"].includes(event.key)) {
    event.preventDefault();
    if (event.key === "a" || event.key === "d") moveCategory(event.key === "a" ? -1 : 1);
    else move(event.key === "ArrowLeft" ? -1 : 1);
  }
});
buttons();
load(true);
