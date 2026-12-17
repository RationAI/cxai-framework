"use strict";
const $ = (id) => document.getElementById(id);
const data = JSON.parse($("data").textContent);
$("data").remove();
const versions = ["Original", "Extended"];
const fields = {
  phi: ["Attribution", "attribution_maps"],
  c: ["Presence", "concept_maps"],
  r: ["Relevance", "relevance_maps"],
  r_dec: ["Attribution-based relevance", "relevance_maps"],
  native_scores: ["Native activation", "native_maps"],
  native_relevance: ["Native relevance"],
  original_relevance: ["Original relevance"],
  C: ["Representation"],
};
const maps = {
  concept_maps: "Concept map",
  native_maps: "Native concept map",
  attribution_maps: "Attribution map",
  relevance_maps: "Relevance map",
};
const slots = {
  h: "Latent extractor",
  g: "Prediction head",
  pi: "Probe",
  sigma: "Activation",
  E: "Encoder",
  D: "Decoder",
  r: "Relevance",
  r_native: "Native relevance",
  r_dec: "Attribution-based relevance",
  phi: "Attribution",
  rho: "Recovery",
  tau: "Relevance readout",
  ell: "Concept map",
  alpha: "Map readout",
  ell_attr: "Attribution map",
  alpha_attr: "Attribution map readout",
  ell_rel: "Relevance map",
  alpha_rel: "Relevance map readout",
};
const imageNames = {
  x1: "Bicycle",
  x2: "Bicycle with helmet",
  x3: "Bicycle with basket",
  x4: "Motorcycle",
  china: "Building photograph",
  flower: "Flower photograph",
  k1: "Kandinsky · Neither",
  k2: "Kandinsky · Blue square",
  k3: "Kandinsky · Red triangle",
  k4: "Kandinsky · Both",
};
const text = (s) =>
  String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const fmt = (x) =>
  x == null ? "—" : Math.abs(x) < 1e-12 ? "0" : String(+x.toPrecision(4)).replace("-", "−");
const option = (v, label, active) =>
  `<option value="${text(v)}" ${active === v ? "selected" : ""}>${text(label)}</option>`;
const cases = new Map(data.cases.map(item => [item.id, item]));
let dataset, model, selected, samples, input, version, metric;
let showComponents = false, request = 0;
let direction = false;
function currentSample() {
  const base = samples[input];
  return direction && base.direction ? base.direction : base;
}
let nodes = [1, 2];
const lastInput = new Map();
$("help").onclick = () => $("guide").showModal();

function inspection(id, title, subtitle, content, open=false) {
  return `<details id="${id}" class="card inspection" ${open?"open":""}>
    <summary>${text(title)}<span>${text(subtitle)}</span></summary>
    <div class="inspection-body">${content}</div>
  </details>`;
}

function downloadJSON(name, value) {
  const blob = new Blob([JSON.stringify(value)], {type:"application/json"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// Older recordings keep the original model wording in the call transcript.
const conceptLabel = label => text(label.replace(/\bBlock(s?)\b/g, "Concept$1").replace(/\bblock(s?)\b/g, "concept$1"));
const signedTerm = n => (n>1e-12?"+":"") + fmt(n);
function conceptComparison(concepts, words, scores, recovered) {
  const gap = scores[0]-scores[1], explained = recovered[0]-recovered[1];
  const winner = n => text(words[n>0?0:1]);
  const equal = n => Math.abs(n)<1e-9;
  const lines = concepts.filter(c=>c.values.some(v=>!equal(v))).map(c=>{
    const [a,b]=c.values;
    const effect = equal(a-b) ? `${signedTerm(a)} to both` :
      `${signedTerm(a)} to ${text(words[0])}, ${signedTerm(b)} to ${text(words[1])}`;
    return `<div><b>${text(c.name)}</b><span>“${text(c.token)}”</span><strong>${effect}</strong></div>`;
  }).join("");
  const message = equal(explained)
    ? equal(gap) ? "The model and the concepts both give a tie."
      : `The concepts give a tie at <b>${fmt(recovered[0])}–${fmt(recovered[1])}</b>. They miss the model’s ${fmt(Math.abs(gap))}-point preference for <b>${winner(gap)}</b>.`
    : `Direction gives <b>${winner(explained)}</b> a ${fmt(Math.abs(explained))}-point lead. ${equal(gap-explained)?"This matches the model’s preference.":"The model’s preference differs."}`;
  return `<p class="comparison-message">${message}</p><div class="term-list">${lines || "No concept contributes to either word."}</div>`;
}

// Curated observations stay in the browser. The agents never receive the lesson,
// the scene labels, a prediction, or the choice of another method.
const walkthroughs = [
  ["The missing basket", "vehicles", "ice", "x3", "provided", "Bicycle",
    "The wheels explain three points. Where did the other two go?"],
  ["Recover the basket", "vehicles", "mcd", "x3", "provided", "Bicycle",
    "Same input, same classifier. MCD keeps the basket in its residual and recovers all five points."],
  ["A faithful mistake", "vehicles", "mcd", "x2", "provided", "Motorcycle",
    "The helmet pushes the motorcycle score above the bicycle score. MCD reproduces this mistake exactly."],
  ["Naming a small part", "vehicles", "mcd", "x3", "context", "Bicycle",
    "The wider view identifies the pedal. Switch from MCD to ICE and the same part gets named “shoe”."],
  ["Six crops agree", "triangles", "craft", "t123", "presence", null,
    "All six crops for concept 3 show red triangles. Yet the green triangle concept also scores here, on a green circle."],
  ["A reversed decision", "triangles", "ice", "t70", "presence", null,
    "Only one triangle. The CNN says no, but ICE’s recovered score crosses zero."],
  ["Exact score, unclear names", "triangles", "mcd", "t70", "presence", null,
    "MCD restores the CNN score on the same image. The reference crops disagree on every concept."],
  ["A misleading shortcut", "triangles", "mcd", "t102", "presence", null,
    "Try switching only the diamond to purple. The CNN changes its answer even though the count stays at one."],
  ["The writer changes a sign", "triangles", "craft", "t101", "presence", null,
    "In the full replay, the writer lists blue shapes as negative and then counts them as positive."],
  ["An invented color", "triangles", "mcd", "t185", "attribution", null,
    "The older strip prompt names a pink triangle. Inspect its crops, then switch to Presence for six independent readings."],
  ["Two photos disagree", "photos", "ice", "china", "presence", "palace",
    "A slash separates two crop descriptions. Compare the tower and the flower before trusting the proposed name."],
];
const examplePicker = $("example");
examplePicker.innerHTML = '<option value="" disabled>Explore examples…</option>' +
  walkthroughs.map(([title],i)=>option(String(i), (i+1)+" · "+title, "")).join("");
function visitExample(i) {
  const [,dataset,method,input,route,target] = walkthroughs[i];
  location.hash = new URLSearchParams({dataset,method,input,route,coverage:100,...(target?{target}:{})});
}
examplePicker.onchange = () => visitExample(Number(examplePicker.value));
$("next-example").onclick = () => visitExample(examplePicker.selectedIndex % walkthroughs.length);
function showWalkthrough(target, mode, focus) {
  const idx = version && !direction ? walkthroughs.findIndex(([,d,m,k,r,t]) =>
    dataset.id===d && selected.id===m && input===k && namingRoute===r && (!t || t===target)) : -1;
  examplePicker.value = idx<0 ? "" : String(idx);
  const agentCase = idx>=0 && walkthroughs[idx][3]==="t101";
  $("example-note").textContent = idx<0
    ? "Choose an example to compare the prediction, the method and the agent."
    : agentCase && (mode!=="recorded" || focus?.bound!==0)
      ? "Select the recorded agent and 100% coverage to see the writer’s original mistake."
      : walkthroughs[idx][6];
  $("next-example").textContent = idx<0 ? "Start tour →" : idx===walkthroughs.length-1 ? "First example ↺" : "Next example →";
}

function setupChoices() {
  $("dataset").innerHTML = data.datasets.map(d =>
    option(d.id, d.name + " · " + d.modality, dataset.id)).join("");
  $("model").innerHTML = dataset.models.map(m => {
    const suffix = m.methods.length === 1 ? cases.get(m.methods[0]).name : m.methods.length + " methods";
    return option(m.id, m.name + " · " + suffix, model.id);
  }).join("");
  $("method").innerHTML = model.methods.map(id =>
    option(id, cases.get(id).name, selected.id)).join("");
  $("model").disabled = dataset.models.length === 1;
  $("method").disabled = model.methods.length === 1;
  $("model").title = model.name;
  $("method").title = model.methods.map(id => cases.get(id).name).join(", ");
}

$("setup").onchange = e => {
  const d = data.datasets.find(d => d.id === $("dataset").value);
  const m = e.target.id === "dataset" ? d.models[0] : d.models.find(m => m.id === $("model").value);
  const args = new URLSearchParams({
    dataset: d.id, model: m.id,
    method: e.target.id === "method" ? $("method").value : m.methods.includes(selected.id) ? selected.id : m.methods[0],
    input: lastInput.get(d.id) ?? d.default,
    version: versions[version], coverage: coveragePercent,
  });
  if (d === dataset) {
    if (m === model) args.set("target", $("target").value);
    if (direction) args.set("direction","1");
    args.set("route", namingRoute);
  }
  if (m === model && metric) args.set("metric", metric);
  location.hash = args;
};

async function navigate() {
  const req = ++request;
  const args = new URLSearchParams(location.hash.slice(1));
  const lab = args.get("view") === "states";
  $("walkthrough").hidden = lab;
  $("setup").hidden = lab;
  $("lab-link").hidden = lab;
  if (lab) {
    document.title = "Eight language cases · CXAI explorer";
    renderStates(args);
    return;
  }
  const method = args.get("method"), key = args.get("input");
  // Old links identify the dataset by method and input, including all three ICE runs.
  const supports = m => m.methods.includes(method);
  const d = data.datasets.find(d => d.id === args.get("dataset"))
    ?? data.datasets.find(d => d.inputs.includes(key) && (!method || d.models.some(supports)))
    ?? data.datasets.find(d => d.models.some(supports)) ?? data.datasets[0];
  const m = d.models.find(m => m.id === args.get("model")) ?? d.models.find(supports) ?? d.models[0];
  const next = cases.get(supports(m) ? method : m.methods[0]);
  try {
    if (next !== selected || d !== dataset) {
      const bytes = Uint8Array.from(atob(next.samples), a => a.charCodeAt(0));
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
      const unpacked = await new Response(stream).json();
      if (req !== request) return;
      samples = Object.fromEntries(d.inputs.map(k => [k, unpacked[k]]));
      dataset = d;
      model = m;
      selected = next;
      showComponents = false;
    }
    const contrast = next.id === "crp" && d.stats?.mcd.contrast;
    input = d.inputs.includes(key) ? key : (contrast || d.stats?.[next.id]?.examples?.wrongFlip || d.default);
    direction = next.id === "axbench" && args.get("direction") === "1";
    version = args.get("version") === "Original" ? 0 : 1;
    const defaultRoute = d.id === "vehicles" ? "provided" :
      d.id === "triangles" || next.id === "mcd" ? "attribution" : "presence";
    const routes = ["provided","presence","attribution"];
    if (samples[input]?.naming?.context) routes.push("context");
    namingRoute = routes.includes(args.get("route"))
      ? args.get("route") : defaultRoute;
    const requested = Number(args.get("coverage"));
    coveragePercent = Number.isInteger(requested) && requested >= 1 && requested <= 100
      ? requested : contrast ? 50 : d.id === "triangles" ? 100 : Math.round(data.coverage * 100);
    metric = args.get("metric");
    nodes = [1, 2];
    document.title = d.name + " · " + next.name + " · CXAI explorer";
    setupChoices();
    render(false, args.get("target") ?? (next.domain === "vehicles" ? imagePrediction(currentSample()).target : null), true);
    window.scrollTo(0, 0);
  } catch (error) {
    $("content").textContent =
      "Unable to load the example. Open this file in a current browser with gzip decompression support. " +
      error;
    console.error(error);
  }
}
window.addEventListener("hashchange", navigate);

function datasetContext() {
  const {label, facts} = dataset.references[input];
  return `<section class="dataset-context" aria-label="Dataset and task">
    <div><h2 class="eyebrow">Dataset and task</h2>
      <p>${text(dataset.description)} ${text(model.task || dataset.task)}</p>
    </div>
    <div><h2 class="eyebrow">Ground truth</h2>
      <p><strong>${label ? text(label) : "No target label supplied"}</strong><br>${text(facts)}</p>
    </div>
  </section>`;
}

function guidance(m) {
  if (samples[input].objects && m.id === "ace")
    return "ACE clusters isolated image regions. Its probes measure sensitivity. The extension fits a decoder to whole-image features and uses integrated gradients to assign signed contributions.";
  if (samples[input].objects && m.id === "craft")
    return "CRAFT learns four directions from crops. Its Sobol indices measure sensitivity. The extension uses integrated gradients to split the induced logit into signed contributions.";
  if (samples[input].twin && m.id === "crp")
    return "CRP keeps all 24 final channels. Each channel’s signed pixel map sums to its attribution. Adding the classifier bias recovers the CNN logit. Several channels can respond to the same shape.";
  if (samples[input].twin)
    return m.id === "ice"
      ? "ICE compresses 24 channels into three concept directions. The attributions plus the bias recover the induced score, which can differ from the CNN logit."
      : "MCD retains three learned subspaces and their residual. Together they recover the CNN logit, even when the CNN miscounts.";
  if (samples[input].objects && m.id === "mcd")
    return "Each logit tests for a different shape. Four learned subspaces and the residual in concept 5 reconstruct the CNN features. Opposing attributions can cancel.";
  if (samples[input].objects)
    return "ICE uses five learned directions to reconstruct the CNN features. Compare its induced scores with the original logits.";
  if (samples[input].image)
    return "ICE learns four patterns from both photos. Presence is the fraction of marked pixels. These are in-sample explanations.";
  if (m.id === "ice" && input === "x3")
    return "The basket adds two points to the bicycle logit. ICE keeps wheels, pedals and helmet, so its attributions recover 3 of the original 5 points.";
  if (m.id === "ice")
    return "ICE reconstructs the model’s features from three concept maps. Select the bicycle with a basket to see where the recovered score differs.";
  if (m.id === "tcav")
    return "The pedals can be present without increasing either logit. Compare concept detection with the direction in which each score changes.";
  if (m.id === "cbm-logits")
    return "The classifier reads four concept logits directly. The extension adds localizations and a decomposition of each class score.";
  if (m.id === "crp")
    return "Compare the four channels, including the basket, with the three concepts in ICE on the same image.";
  if (m.id === "mcd")
    return input === "x3"
      ? "MCD keeps the same three directions as ICE and the residual. Here the residual isolates the basket. Its 2 points plus 3 from the wheels recover all 5 bicycle points."
      : "MCD uses the same three directions as ICE. Its fourth concept captures the basket when present. Try the bicycle with a basket.";
  if (model.id === "context")
    return "This classifier reads the final token state and the mean of all token states. The three methods explain the same class scores at different parts of the computation.";
  if (m.id === "cbllm-gen")
    return "The predictor scores cup and pot as the next token. Compare AxBench on the same prefix to see how its concept detectors differ.";
  if (m.id === "axbench")
    return "Compare where each detector responds with where it contributes to the next-token score.";
  if (m.id === "gcexplainer")
    return "The dot marks an input feature. Compare the outlined nodes, their cluster assignments and the predictions recovered from those assignments.";
  if (m.id === "hu-mcd")
    return "This example explains a masked input. The left half of the image is the selected segment.";
  if (["mlp-sae", "pcbm-h"].includes(m.id))
    return "The extension fixes auxiliary information at a reference value. Compare its recovered score with the original prediction.";
  if (m.id === "conceptshap")
    return "The grid shows concept coefficients at the model’s feature locations. The extension adds scores and maps on the input image.";
  if (m.id === "face")
    return "FACE predicts class probabilities. The extension attributes one probability at a time using the dictionary before pooling.";
  if (m.id === "dcr")
    return "The weakest satisfied literal determines the rule score. Compare the original relevance with the extension’s minimum indicator.";
  return "Switch between the original and extended versions to see which quantities each one provides.";
}
function inventory(rows) {
  const n = rows.filter((r) => r[1]).length;
  const added = rows.filter((r) => !r[1]).length;
  const changed = rows.filter((r) => r[1] && r[3]).length;
  return `<details class="card" ${showComponents ? "open" : ""}><summary>Framework components<span>${n} original · ${added} added${changed ? " · " + changed + " changed" : ""}</span></summary>
  <table class="inventory"><thead><tr><th>Component</th><th>Original</th><th>Extended</th></tr></thead><tbody>${rows
    .map(
      ([key, a, b, changed]) =>
        `<tr><th>${slots[key] || text(key)}</th><td>${text(a || "—")}</td><td class="${changed ? "change" : ""}">${text(b || "—")}</td></tr>`,
    )
    .join("")}</tbody></table></details>`;
}

function tint(v, peak, base = [245, 245, 245]) {
  const ink = v < 0 ? [200, 0, 35] : [40, 105, 235];
  const a = (0.78 * Math.abs(v)) / (peak || 1);
  return ink.map((x, j) => Math.round(base[j] * (1 - a) + x * a));
}
function tokens(words, values, peak) {
  return words
    .map((w, i) => {
      const rgb = tint(values?.[i] || 0, peak);
      const color = rgb[0] * 0.299 + rgb[1] * 0.587 + rgb[2] * 0.114 < 146 ? "white" : "#18202a";
      return `<span class="token" style="background:rgb(${rgb});color:${color}">${text(w)}${values ? "<small>" + fmt(values[i]) + "</small>" : ""}</span>`;
    })
    .join(" ");
}
function graph(node, values, peak) {
  const markers = data.graphs[input],
    width = 50 * markers.length;
  const order = markers.map((_, i) => i).filter((i) => i !== node);
  if (node != null) order.push(node);
  const horizontal = `<svg viewBox="0 0 ${width} ${values ? 79 : 55}" class="graph" role="img" aria-label="Path graph">
   <path d="M25 29H${width - 25}" stroke="#858aa0" stroke-width="2"/>${markers
     .map((mark, i) => {
       const v = values?.[order.indexOf(i)],
         rgb = tint(v || 0, peak);
       return `<g transform="translate(${25 + 50 * i},29)" text-anchor="middle" font-size="13">
       <circle r="16" stroke="#424863" stroke-width="${node === i ? 4 : 1}" fill="rgb(${rgb})"/>
       <text y="4" fill="${rgb[1] < 150 ? "white" : "#151b2a"}">${i}</text>
       ${mark ? '<circle r="3" cy="-23" fill="#424863"/>' : ""}
       ${values ? `<text y="38" font-size="11">${fmt(v)}</text>` : ""}</g>`;
     })
     .join("")}</svg>`;
  if (!values) return horizontal;
  // A vertical path keeps node labels and values legible in narrow cells.
  return (
    horizontal +
    `<svg class="vertical" viewBox="0 0 100 ${width}" role="img" aria-label="Path graph">
    <path d="M25 25V${width - 25}" stroke="#858aa0" stroke-width="2"/>${markers
      .map((mark, i) => {
        const v = values[order.indexOf(i)],
          rgb = tint(v, peak);
        return `<g transform="translate(25,${25 + 50 * i})" font-size="13">
        <circle r="16" stroke="#424863" stroke-width="${node === i ? 4 : 1}" fill="rgb(${rgb})"/>
        <text y="4" text-anchor="middle" fill="${rgb[1] < 150 ? "white" : "#151b2a"}">${i}</text>
        ${mark ? '<circle r="3" cx="-22" fill="#424863"/>' : ""}
        <text x="22" y="4" font-size="12">${fmt(v)}</text></g>`;
      })
      .join("")}</svg>`
  );
}
function recoveryLabel(id) {
  return id === "ace" || id === "craft" ? id.toUpperCase() + " + IG" : id.toUpperCase();
}

// Decode dense pixel maps only for the selected scene, keeping the other
// scenes compact. The exported channel values are float32, as in PyTorch.
function unpackMaps(sample) {
  for (const row of Object.values(sample.targets).flat()) {
    for (const key of Object.keys(maps)) {
      const field = row[key];
      if (!field?.float32) continue;
      const [h, w, k] = field.shape;
      const raw = atob(field.float32);
      const bytes = new Uint8Array(raw.length);
      for (let i=0; i<raw.length; i++) bytes[i] = raw.charCodeAt(i);
      const values = new Float32Array(bytes.buffer);
      row[key] = Array.from({length: h}, (_, y) => Array.from({length: w}, (_, x) => {
        const first = (y*w+x)*k;
        return Array.from(values.subarray(first, first+k));
      }));
    }
  }
}

function countComparison(sample) {
  const {test} = dataset.stats;
  const {examples, counts} = dataset.stats[selected.id];
  // Compare full recoveries even when the Original tab has no attribution rule.
  const [original, {f, phi}] = Object.values(sample.targets)[0];
  const twin = Object.values(samples[sample.twin].targets)[0][1];
  const yes = score => score > 0;
  const correct = yes(f) === (sample.count >= 2);
  const scores = data.triangleRecovery[input];
  const agrees = yes(f) === yes(scores[selected.id]);
  const label = score => yes(score) ? "Yes" : "No";
  const method = recoveryLabel(selected.id);
  const residual = data.triangleResidual[input];
  const subtotal = scores.mcd - residual;
  const contrast = dataset.stats.mcd.contrast;
  const residualDetail = `<div class="residual-detail">
    <strong>MCD</strong> · Three subspaces + bias <b>${fmt(subtotal)}</b>
    + residual <b>(${fmt(residual)})</b> = <b>${fmt(scores.mcd)}</b>.
    ${yes(subtotal) !== yes(scores.mcd) ? "It changes the answer from " + label(subtotal) + " to " + label(scores.mcd) + "." : "The answer stays " + label(scores.mcd) + "."}
    <small>The residual collects everything outside the three learned subspaces. CRP splits the same score by CNN channel.</small>
  </div>`;
  const cell = key => {
    const id = examples[key];
    return id ? `<button data-input="${id}" aria-pressed="${input === id}"
      aria-label="Show one of ${counts[key]} scenes, CNN ${key.startsWith("right") ? "correct" : "wrong"}, ${method} ${key.endsWith("Same") ? "agrees" : "disagrees"}">
      <img alt="" src="${samples[id].image}">${counts[key]}</button>` : '<span class="empty-cell">0</span>';
  };
  const recovered = id => {
    const error = Math.abs(scores[id] - f);
    return `<button data-method="${id}" aria-pressed="${selected.id === id}"><span>${recoveryLabel(id)}</span>
      <b>${label(scores[id])} · ${fmt(scores[id])}</b>
      <small>Error ${error < 0.0001 ? "&lt; 0.0001" : fmt(error)}</small></button>`;
  };
  const delta = twin.phi.map((v, i) => v - phi[i]);
  const top = delta.reduce((best, v, i) => Math.abs(v) > Math.abs(delta[best]) ? i : best, 0);
  const verdict = correct
    ? agrees ? `The CNN is right and ${method} keeps its decision.` : `The CNN is right, but ${method} reverses its decision.`
    : agrees ? `${method} reproduces the CNN’s wrong decision.` : `${method} gets the label right by contradicting the CNN.`;
  return `<details class="card compare-scenes"><summary>Compare methods and test scenes<span>${verdict}</span></summary><section class="trial" aria-label="Decision and recovery">
    <div class="trial-picker">
      <b>${method} · Choose an example</b>
      <div class="matrix">
        <span>${test} tests</span><span>Agrees</span><span>Flips</span>
        <span>CNN right</span>${cell("rightSame")}${cell("rightFlip")}
        <span>CNN wrong</span>${cell("wrongSame")}${cell("wrongFlip")}
      </div>
      ${contrast ? `<button class="contrast" data-input="${contrast}" aria-pressed="${input === contrast}">CNN right · ICE flips · MCD recovers</button>` : ""}
    </div>
    <div class="trial-outcome">
      <b>CNN · ${label(f)} (${fmt(f)}) &nbsp; / &nbsp; Recovered logits</b>
      <div class="decisions">${model.methods.map(recovered).join("")}</div>
      <strong>${verdict}</strong>
      <details class="count-more"><summary>Compare the diamond and MCD residual</summary>
      ${residualDetail}
      <p>Changing only the diamond ${yes(f) === yes(twin.f) ? "keeps the CNN’s answer" : "flips the CNN’s answer"} (${fmt(f)} → ${fmt(twin.f)}). The largest ${method} change is in concept ${top+1} (${fmt(phi[top])} → ${fmt(twin.phi[top])}).</p>
      <small>Positive means yes. Error is the absolute gap from the CNN logit. + IG uses the integrated gradients extension.${!version && !original.phi ? " The original method below has no signed decomposition." : ""}</small></details>
    </div>
  </section></details>`;
}

function countResults() {
  const s = dataset.stats;
  const ablation = s.mcd.withoutResidual;
  const row = id => {
    const {counts, rmse} = s[id];
    return `<tr><th>${recoveryLabel(id)}</th><td>${counts.rightSame + counts.wrongSame}/${s.test}</td>
      <td>${counts.wrongSame}/${s.test - s.correct}</td><td>${fmt(rmse)}</td></tr>`;
  };
  return `<details class="card patterns"><summary>Held-out results · CNN correct on ${s.correct}/${s.test} scenes · Color changed ${s.switches}/${s.test / 2} decisions</summary>
    <p>The CNN trained on 640 scenes, with auxiliary tasks detecting triangles by color. ICE, MCD, ACE and CRAFT used the same 64 positive training images. CRP uses the CNN channels directly. Visual naming uses 48 separate scenes. Test layouts appear twice with opposite diamond colors.</p>
    <table><thead><tr><th>Method</th><th>Matches CNN</th><th>Repeats CNN errors</th><th>Logit RMSE</th></tr></thead>
    <tbody>${model.methods.map(row).join("")}</tbody></table>
    <p>Omitting the MCD residual while keeping the bias and learned subspaces fixed changes ${s.test - ablation.matches} answers, including ${ablation.changedCorrect} correct CNN decisions. The logit RMSE rises to ${fmt(ablation.rmse)}.</p>
    <p>Each thumbnail represents one group of test scenes. Agreement examples use common scenes where possible. Each reversal comes from the selected method. Scores use all signed terms plus the reference. ACE also needs the fitted decoder. The color switch shows the paired scene. Agreement checks the sign, while root mean squared error (RMSE) measures score fidelity. Neither evaluates the concept names or prose.</p></details>`;
}

// The image header always describes f, independent of the selected explanation.
function imagePrediction(sample) {
  const values = Object.entries(sample.targets).map(([name, rows], i) => {
    const score = rows[0].f;
    return {name, value: Array.isArray(score) ? score[i] : score};
  });
  const independent = !!sample.objects;
  const best = Math.max(...values.map(t => t.value));
  const winners = values.filter(t => t.value === best);
  const detected = values.filter(t => t.value > 0);
  const decision = independent
    ? sample.twin ? (detected.length ? "Yes" : "No")
      : detected.length ? detected.map(t=>t.name).join(" and ") : "Neither shape detected"
    : winners.length === 1 ? winners[0].name : "Tie";
  return {values, decision, independent, target: independent
    ? (detected[0] || values[0]).name : winners[0].name};
}

function imagePanel(prediction) {
  const {values, decision, independent} = prediction;
  const {label, facts} = dataset.references[input];
  const photo = dataset.id === "photos";
  const sample = samples[input];
  const source = k => samples[k].image || data.vehicles[k];
  const name = k => imageNames[k] || k + " · " + dataset.references[k].facts;
  const thumbnails = dataset.inputs.map(k=>`
    <button data-input="${k}" title="${text(name(k))}" aria-pressed="${input===k}" aria-label="Show ${text(name(k))}">
      <img alt="" src="${source(k)}">
    </button>`).join("");
  const numbers = values.map(({name,value})=>
    `<span>${text(name)} ${independent ? (value>0?"· Yes":"· No") : ""} <b>${fmt(value)}</b></span>`).join("");
  const task = sample.twin ? dataset.description : dataset.task;
  return `<section class="card image-panel${photo?" photographs":""}" aria-label="Input and model prediction">
    <div class="main-image${selected.id==="hu-mcd"?" masked":""}">
      <img id="photo" src="${source(input)}" alt="${text(name(input))}">
    </div>
    <div class="image-decision">
      <div class="eyebrow">Model prediction · ${text(selected.score)}</div>
      <h2>${text(decision)}</h2>
      <div class="model-values" aria-label="${text(selected.score)}">${numbers}</div>
      <p>${label ? `Ground truth · <b>${text(label)}</b>` : text(facts)}</p>
      ${selected.id==="hu-mcd" ? "<p>The model sees only the left half.</p>" : ""}
    </div>
    <div class="image-choices">
      <div class="eyebrow">Choose an image <span>${dataset.inputs.indexOf(input)+1} / ${dataset.inputs.length}</span></div>
      <div class="image-strip${sample.twin?" many":""}" role="group" aria-label="Available images">${thumbnails}</div>
      ${sample.twin ? `<div class="pair"><div class="switch" aria-label="Diamond color">${["Purple", "Orange"].map(color => {
        const on = sample.objects.includes(color.toLowerCase() + " diamond");
        return `<button data-input="${on ? input : sample.twin}" aria-pressed="${on}">${color}</button>`;
      }).join("")}</div></div>` : `<small>${text(name(input))}</small>`}
    </div>
    <details class="image-task"><summary>About the task <span>${text(task)}</span></summary>
      <p>${text(sample.twin ? dataset.task : dataset.description)} ${label ? text(facts) : ""}</p>
    </details>
  </section>`;
}

function inputPicker(domain) {
  const isText = domain === "text";
  return `<div class="selection"><label class="eyebrow" for="sample">${isText ? "Prefix" : "Input graph"}</label>
    <select id="sample">${Object.keys(samples)
      .map((key) => option(key, isText ? data.text[key].join(" ") : key, input))
      .join("")}</select>
    ${isText ? "<div>" + tokens(data.text[input]) + "</div>" : graph(null)}</div>`;
}
function patternResults(sample) {
  if (sample.twin) return countResults();
  if (!sample.objects) return "";
  const methods = model.methods.map(id => cases.get(id));
  const targets = Object.keys(sample.targets);
  const row = (label, m, value) => `<tr><th>${text(label)}</th>${targets.map(t =>
    `<td>${value(m.patterns[t])}</td>`).join("")}</tr>`;
  return `<details class="card patterns"><summary>Scene contains ${text(sample.objects.join(", "))} · Test results</summary>
    <p>The CNN trained on 768 scenes. All four methods used the same 64 training images to fit their concepts. The naming examples come from 48 separate scenes. The explorer shows the first four test scenes.</p>
    <table class="scores"><thead><tr><th>Test results</th>${targets.map(t => `<th>${text(t)}</th>`).join("")}</tr></thead>
    <tbody>
      ${row("CNN correct", methods[0], r => r.correct + "/" + r.test)}
      ${methods.map(m => row(m.name + " correct", m, r => r.induced_correct + "/" + r.test)).join("")}
      ${methods.map(m => row(m.name + " logit RMSE", m, r => fmt(r.fidelity_rmse))).join("")}
    </tbody></table>
    <p>ACE uses our fitted decoder. Correct counts compare each decision with the shape label. RMSE measures the difference between original and induced logits. Retaining the residual lets MCD recover the original score up to rounding. These results do not assess the suggested names.</p>
    </details>`;
}
function scores(targets) {
  const labels = [
    ["f", selected.score],
    ["f_A", "Induced"],
    ["recovered", "Recovered"],
  ];
  return `<table class="scores"><thead><tr><th>Prediction</th>${targets
    .map((label, i) => {
      if (selected.id !== "gcexplainer") return "<th>" + text(label) + "</th>";
      return `<th><select data-node="${i}" aria-label="Node ${i + 1}">${data.graphs[input].map((_, j) => option(j, "Node " + j, nodes[i])).join("")}</select></th>`;
    })
    .join("")}</tr></thead><tbody>${labels
    .map(
      ([key, title]) =>
        `<tr><th>${title}</th>${targets
          .map((name, j) => {
            const v = currentSample().targets[name][version][key];
            return "<td>" + fmt(Array.isArray(v) ? v[j] : v) + "</td>";
          })
          .join("")}</tr>`,
    )
    .join("")}</tbody></table>`;
}
function conceptTable(sample, targets) {
  const rows = targets.map((name) => sample.targets[name][version]);
  const route = sample.naming && version ? namingRoute : "provided";
  const titles = (j, i) =>
    route === "provided" ? sample.concepts[i] : rows[j].language[route].names[i];
  const all = Object.values(sample.targets).flat();
  const available = (key) => rows.some((row) => row[key] != null || row.undefined[key]);
  const scalar = rows.every(
    (row) =>
      Array.isArray(row.C) && row.C.length === sample.concepts.length && row.C.every(Number.isFinite),
  );
  const grid =
    selected.domain === "vehicles" &&
    rows.every(
      (row) =>
        Array.isArray(row.C?.[0]?.[0]) &&
        row.C[0][0].length === sample.concepts.length &&
        row.C[0][0].every(Number.isFinite),
    );
  const choices = Object.keys(fields).filter((key) => available(key) && (key !== "C" || scalar || grid));
  const preferred = choices.includes("phi") ? "phi" : choices[0];
  const mapOf = (key) => {
    // Two hybrid examples localize direct relevance, other examples localize
    // attribution-based relevance when both readings are available.
    const direct = ["cbllm-gen", "pcbm-h"].includes(selected.id);
    if (key === "r" && available("r_dec") && !direct) return null;
    if (key === "r_dec" && direct) return null;
    if (key === "C" && grid) return "C";
    return fields[key] ? (fields[key][1] ?? null) : key;
  };
  Object.keys(maps)
    .filter((key) => available(key) && !choices.some((k) => mapOf(k) === key))
    .forEach((k) => choices.push(k));
  if (!choices.includes(metric)) metric = preferred || choices[0];
  const title = (k) => fields[k]?.[0] || maps[k];
  const mapKey = mapOf(metric);
  const peak = (key) =>
    all.reduce((high, row) => {
      if (row[key] == null) return high;
      for (const n of row[key].flat(Infinity)) high = Math.max(high, Math.abs(n));
      return high;
    }, 0);
  const scale = peak(metric),
    mapScale = peak(mapKey);
  const signed = all.some((row) => row[metric]?.flat(Infinity).some((x) => x < -1e-12));
  const canvases = [];
  function cell(row, j, i) {
    const vector = row[metric],
      field = row[mapKey];
    let num = "",
      local = "";
    if (fields[metric] && vector && mapKey !== "C") {
      if (Array.isArray(vector[0])) {
        num = `<span>Response ${fmt(vector[0][i])}</span><span>Weight ${fmt(vector[1][i])}</span>`;
      } else {
        const v = vector[i],
          width = ((signed ? 50 : 100) * Math.abs(v)) / (scale || 1);
        const left = signed ? (v < 0 ? 50 - width : 50) : 0;
        num = `<div class="numeric ${Math.abs(v) < 1e-12 ? "" : v < 0 ? "negative" : "positive"}"><strong>${fmt(v)}</strong>
          <div class="track ${signed ? "signed" : ""}"><i style="left:${left}%;width:${width}%"></i></div></div>`;
      }
    }
    if (field) {
      const kind = mapKey === "C" ? "Latent grid" : maps[mapKey];
      const label = text(titles(j, i) + " · " + targets[j] + " · " + kind);
      if (mapKey === "C") {
        const squares = field
          .flat()
          .map(
            (cell) =>
              `<i style="background:rgb(${tint(cell[i], mapScale)})" title="${fmt(cell[i])}"></i>`,
          )
          .join("");
        local = `<div class="latent-grid" role="img" aria-label="${label}" style="grid-template-columns:repeat(${field[0].length},1fr)">${squares}</div>`;
      } else if (selected.domain === "vehicles") {
        canvases.push(field.flat().map((cell) => Number(cell[i])));
        local = `<canvas width="${field[0].length}" height="${field.length}" role="img" aria-label="${label}"></canvas>`;
      } else {
        const values = field.map((cell) => cell[i]);
        local =
          selected.domain === "text"
            ? "<div>" + tokens(data.text[input], values, mapScale) + "</div>"
            : graph(selected.id === "gcexplainer" ? nodes[j] : null, values, mapScale);
      }
    } else if (row.undefined[mapKey]) local = "<small>" + text(row.undefined[mapKey]) + "</small>";
    return `<td>${route === "attribution" ? `<b class="target-name">${conceptLabel(titles(j, i))}</b>` : ""}<div class="cell ${selected.domain === "vehicles" ? "" : "stack"}">${num}${local || (!num ? "—" : "")}</div></td>`;
  }
  const menu = `<select id="metric" aria-label="Quantity shown">${choices.map((k) => option(k, title(k), metric)).join("")}</select>`;
  const mapName = mapKey === "C" ? "Latent grid" : maps[mapKey];
  const legend = available(mapKey) ? `<span>${mapName} · peak |value| ${fmt(mapScale)}</span>` : "";
  const html = `<div class="toolbar"><h2>Concept explanations</h2>${menu}</div>
    <div class="legend"><span><i></i>Positive</span><span><i></i>Negative</span>${legend}<span>Shared scale across targets and versions</span></div>
    <div class="card"><table class="concepts"><thead><tr><th>Concept</th>${targets.map((t) => "<th>" + text(t) + "</th>").join("")}</tr></thead>
    <tbody>${sample.concepts
      .map((name, i) => {
        const stats = [
          ["c", "Presence"],
          ["native_scores", "Native score"],
        ].filter(
          ([key]) =>
            key !== metric && rows[0][key] && rows.every((r) => r[key]?.[i] === rows[0][key][i]),
        );
        return `<tr><th><div class="cell"><div><b>${route === "attribution" ? "Concept " + (i + 1) : conceptLabel(titles(0, i))}</b>${stats.map(([k, label]) => `<small>${label} ${fmt(rows[0][k][i])}</small>`).join("")}</div></div></th>${rows.map((r, j) => cell(r, j, i)).join("")}</tr>`;
      })
      .join("")}</tbody></table></div>`;
  return { html, canvases, mapScale };
}

async function paint({ canvases, mapScale }) {
  if (!canvases.length) return;
  const image = $("photo"),
    plots = document.querySelectorAll("canvas");
  await image.decode();
  if (!image.isConnected) return;
  const masked = selected.id === "hu-mcd";
  plots.forEach((canvas, i) => {
    const ctx = canvas.getContext("2d");
    ctx.drawImage(image, 0, 0);
    const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height);
    canvases[i].forEach((value, j) => {
      const base = pixels.data.slice(4 * j, 4 * j + 3);
      if (masked && j % canvas.width >= canvas.width / 2)
        for (let k = 0; k < 3; k++) base[k] = 0.2 * base[k] + 204;
      pixels.data.set(tint(value, mapScale, base), 4 * j);
    });
    ctx.putImageData(pixels, 0, 0);
  });
}
function render(keepLanguage = false, requestedTarget = null, resetEngine = false) {
  const m = selected,
    sample = currentSample();
  lastInput.set(dataset.id, input);
  const targets = m.id === "gcexplainer" ? nodes.map((n) => "Node " + n) : Object.keys(sample.targets);
  const [supervision, stage] = m.family.split("-");
  unpackMaps(sample);
  const table = conceptTable(sample, targets);
  const active = document.activeElement?.id;
  const prediction = m.domain === "vehicles" ? imagePrediction(sample) : null;
  const requested = requestedTarget ?? $("target")?.value;
  const priorTarget = targets.includes(requested) || (sample.comparison && version && requested === "compare")
    ? requested : prediction?.target;
  const priorEngine = resetEngine ? null : $("engine")?.value;
  const outputOpen = $("full-output")?.open;
  const evidenceOpen = $("naming")?.open;
  const compareOpen = document.querySelector(".compare-scenes")?.open;
  const taskOpen = document.querySelector(".image-task")?.open;
  const previous = keepLanguage ? $("language") : null;
  $("content").innerHTML = `
    ${prediction ? imagePanel(prediction) : datasetContext()}
    <div class="title"><h1>${text(m.name)}</h1>
      <span class="tag">${supervision === "supervised" ? "Supervised" : "Unsupervised"}</span>
      <span class="tag">${stage === "post" ? "Post-hoc" : "Ante-hoc"}</span>
      <a href="${text(m.paper)}" target="_blank" rel="noopener">Paper ↗</a>
      <div class="switch" aria-label="Method version">${versions.map((v, i) => `<button data-version="${i}" aria-pressed="${version === i}">${v}</button>`).join("")}</div>
    </div>
    ${sample.twin ? countComparison(sample) : ""}
    ${sample.comparison ? wordControls(sample) : ""}
    <section id="language"></section>
    ${inspection("full-output","Full CXAI output","Predictions, concept values and maps",`
    <div class="toolbar"><h2>Prediction comparison</h2></div>
    <p class="takeaway">${guidance(m)}</p>
    <div class="card">${scores(targets)}</div>
    ${patternResults(sample)}
    ${inventory(sample.components)}
    ${table.html}
    <div class="actions"><span>${sample.objects ? "Kandinsky-style patterns · Trained CNN" : sample.image ? "ResNet-50 · See reading guide for image credits" : "Illustrative inputs and fixed parameters"} · Values rounded for display</span>
      <button id="save">Download example ↓</button></div>`,outputOpen)}`;
  if (compareOpen && sample.twin) document.querySelector(".compare-scenes").open = true;
  if (taskOpen && prediction) document.querySelector(".image-task").open = true;
  if (sample.comparison && version && priorTarget === "compare") showWalkthrough("compare");
  if (previous) $("language").replaceWith(previous);
  else if (sample.comparison && version && (!priorTarget || priorTarget === "compare"))
    comparePanel(sample, priorEngine, evidenceOpen);
  else languagePanel(sample, targets, priorTarget, priorEngine, evidenceOpen);
  $("content").querySelector(".inventory").closest("details").ontoggle = (e) => {
    if (e.target.isConnected) showComponents = e.target.open;
  };
  $("save").onclick = () => downloadJSON(m.id + "-" + input + ".json", {
    dataset: dataset.id, model: model.id, method: m.name, input, description: dataset.description,
    task: model.task || dataset.task, reference: dataset.references[input], versions, example: sample,
  });
  if (prediction) {
    const strip = document.querySelector(".image-strip");
    const thumb = strip.querySelector('[aria-pressed="true"]');
    strip.scrollLeft = thumb.offsetLeft - (strip.clientWidth - thumb.offsetWidth) / 2;
  }
  if (active === "metric" || active === "sample") $(active)?.focus({ preventScroll: true });
  history.replaceState(
    null,
    "",
    "#" + new URLSearchParams({ dataset: dataset.id, model: model.id, method: m.id, input, version: versions[version], metric, ...(direction ? {direction:1} : {}), route: namingRoute, coverage: coveragePercent, target: $("target").value }),
  );
  return paint(table);
}
$("content").onclick = (e) => {
  const toggle = e.target.closest("[data-direction]");
  if (toggle) {
    direction = toggle.dataset.direction === "1";
    render(false, "compare");
    return;
  }
  const card = e.target.closest("[data-method]");
  if (card) {
    $("method").value = card.dataset.method;
    $("method").dispatchEvent(new Event("change", {bubbles: true}));
    return;
  }
  const button = e.target.closest("[data-input],[data-version]");
  if (!button) return;
  const attribute = button.hasAttribute("data-input") ? "data-input" : "data-version";
  const value = button.getAttribute(attribute);
  if (attribute === "data-input") input = value;
  else version = Number(value);
  const newImage = attribute === "data-input" && selected.domain === "vehicles" && button.getAttribute("aria-pressed") !== "true";
  render(false, newImage ? imagePrediction(currentSample()).target : null);
  const scope = button.closest(".pair") ? ".pair " : button.closest(".matrix") ? ".matrix " : "";
  document.querySelector(`${scope}[${attribute}="${value}"]`)?.focus({ preventScroll: true });
};
$("content").onchange = (e) => {
  if (e.target.closest("#case-lab")) return;
  if (e.target.id === "metric") metric = e.target.value;
  if (e.target.id === "target" && currentSample().comparison && version) {
    if (e.target.value === "compare" || $("word-summary")) render(false,e.target.value);
    return;
  }
  if (["engine", "target", "coverage"].includes(e.target.id)) return;
  if (e.target.id === "sample") {
    input = e.target.value;
    nodes = [1, 2];
  }
  if (e.target.hasAttribute("data-node")) {
    const idx = Number(e.target.dataset.node),
      next = Number(e.target.value);
    if (nodes[1 - idx] === next) nodes[1 - idx] = nodes[idx];
    nodes[idx] = next;
  }
  render(e.target.id === "metric");
};
navigate();
