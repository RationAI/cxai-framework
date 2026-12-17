let namingRoute = "presence";
let coveragePercent;
const percent = share => Number((100 * share).toFixed(2)) + "%";

// Each distinct prefix was selected in Python. Use the same cutoff for saved
// language calls and the rule baseline, including tiny terms at 100%.
function atCoverage(traces) {
  const cutoff = (coveragePercent / 100) * (1 - 2 * Number.EPSILON);
  return traces.find(({focus}) =>
    focus.retained == null || focus.bound === 0 ||
    (coveragePercent < 100 && focus.retained >= cutoff)
  );
}

function selectionStats(focus, count) {
  if (focus.retained == null) return "All attributions are zero. No concepts selected.";
  const amount = v => String(Number(v.toPrecision(5)));
  return `<span><b>${focus.concepts.length} of ${count}</b> concepts</span>
    <span><b>${percent(focus.retained)}</b> retained</span>
    <span>Score change <b>${amount(focus.error)}</b></span>
    <span>Upper bound <b>${amount(focus.bound)}</b></span>`;
}


function summaryView(source, trace, vision, balance, row, baseline) {
  const {concepts,measure} = trace.focus;
  const values = source.groups.Attribution || source.groups[measure];
  const measurement = source.groups.Attribution ? "Attribution" : measure;
  const facts = concepts.map(i => {
    const value = values[i].value;
    return `<span>${conceptLabel(source.names[i])} <b class="${value < 0 ? "minus" : ""}">${source.groups.Attribution ? signedTerm(value) : fmt(value)}</b></span>`;
  }).join("");
  const story = trace.synthesis.map(s =>
    `<p>${s.title==="Agent interpretation"?"":`<strong>${conceptLabel(s.title)} ·</strong> `}${conceptLabel(s.raw)}</p>`).join("");
  let takeaway = "";
  if (balance) {
    // Keep CXAI terms visible even if a writer drops a name or swaps two amounts.
    const term = i => {
      const value = values[i].value;
      const label = source.names[i];
      return `<strong>${conceptLabel(label)}</strong> <b class="${value < 0 ? "minus" : "plus"}">(${signedTerm(value)})</b>`;
    };
    const effect = (indices, verb) => {
      if (!indices.length) return "";
      const list = indices.slice(0,3).map(term);
      if (indices.length>3) list.push(`${indices.length-3} more`);
      const names = list.length>1 ? list.slice(0,-1).join(", ")+" and "+list.at(-1) : list[0];
      const one = indices.length===1 && !["Wheels", "Pedals"].includes(source.names[indices[0]]);
      return `${names} ${verb}${one?"s":""} the score.`;
    };
    const up = concepts.filter(i=>values[i].value>0), down = concepts.filter(i=>values[i].value<0);
    const contribution = concepts.length
      ? [effect(up,"raise"),effect(down,"lower")].filter(Boolean).join(" ")
      : "All concept contributions are zero.";
    const score = fmt(balance.total);
    const comparison = Number.isFinite(row.f)
      ? Math.abs(row.f-balance.total)<1e-5
        ? `The full explanation matches the model score of <b>${score}</b>.`
        : `The full explanation gives <b>${score}</b>, while the model gives <b>${fmt(row.f)}</b>.`
      : `The full explanation gives <b>${score}</b> including the reference.`;
    const rest = up.length>3 || down.length>3
      ? `<details><summary>All selected terms</summary><div class="measured">${facts}</div></details>` : "";
    const reference = Math.abs(balance.reference)>1e-12 ? `Reference <b>${signedTerm(balance.reference)}</b>. ` : "";
    const subtotal = reference + (trace.focus.bound>0
      ? `Subtotal <b>${fmt(balance.selected)}</b>. ` : "");
    takeaway = `<p class="comparison-message">${contribution}</p>${rest}
      <p class="recovery">${subtotal}${comparison}</p>`;
  }
  const reversal = dataset.id === "triangles" && balance && (balance.selected > 0) !== (balance.total > 0)
    ? `<p><b>Omitting terms changes the answer.</b> The subtotal gives ${balance.selected > 0 ? "Yes" : "No"}. All terms together give ${balance.total > 0 ? "Yes" : "No"}.</p>` : "";
  const warning = vision && concepts.length
    ? `<small class="guess-note">${trace.note
        ? conceptLabel(trace.note)
        : "Names are guesses from example images, not proof that the object is present."}
        <button id="inspect-names">Inspect the crops ↓</button></small>` : "";
  return `<div class="summary-label">Concept summary <span>${vision ? "Suggested names · " : ""}${concepts.length} selected</span></div>
    ${takeaway}
    ${facts && !balance ? `<div class="measured">${text(measurement)} ${facts}</div>` : ""}
    ${reversal}
    ${!baseline && story ? `<div class="story"><div class="eyebrow">What the agent said</div>${story}</div>` : ""}
    ${!balance && (!story || baseline) ? `<div class="story">${story || text(trace.summary)}</div>` : ""}
    ${warning}`;
}
// The supplied drawing labels are comparison data only. They are never
// shown to the vision model or the text agent when it uses proposed names.
function vehicleNames(sample, source, route) {
  if (!sample.naming?.context || !["context","presence"].includes(route)) return "";
  const wide = sample.naming.context, tight = sample.naming.presence;
  const rows = sample.concepts.map((name,i) => {
    const proposed = (key, block) => {
      const current = source.names[i].match(/“(.+)”$/)?.[1];
      return text((route===key && current) || block.label || "—");
    };
    return `<div><img src="${wide[i].panel}" alt="Marked part and crop for concept ${i+1}">
      <small>Concept ${i+1} · ${text(name)}</small>
      <span>Wide view <b>${proposed("context",wide[i])}</b></span>
      <span>Close-ups <b>${proposed("presence",tight[i])}</b></span></div>`;
  }).join("");
  return `<div class="part-names">${rows}</div>`;
}

function visualInput(block, index, prompt, observations) {
  if (!block?.panel) return "";
  const split = !!block.observations;
  const answers = observations ?? block.observations ?? [block.strip_answer ?? block.label];
  if (block.consensus) {
    // Split the exact strip back into the individual square inputs seen by the model.
    return `<div class="visual-input">
      <div class="eyebrow">Independent vision calls</div>
      <div class="ballots">${answers.map((answer,j) => {
        const [ref,value] = block.references[j];
        const position = 100*j/Math.max(1,answers.length-1);
        return `<div><div class="tile" role="img" aria-label="Crop from ${text(ref)}" style="background-image:url('${block.panel}');background-position:${position}% 0"></div>
          <b>${text(answer)}</b><small>${text(ref)} · ${fmt(value)}</small></div>`;
      }).join("")}</div>
      <details><summary>Prompt for each crop</summary><blockquote>${text(block.crop_prompt)}</blockquote></details>
    </div>`;
  }
  return `<div class="visual-input">
    <div class="eyebrow">Vision input</div>
    <img alt="Localized reference crops for concept ${index + 1}" src="${block.panel}">
    ${block.crop_answers ? `<div class="crop-labels">${block.crop_answers.map(a => `<span>${text(a)}</span>`).join("")}</div>` : ""}
    <small>${block.references.map(([key, v]) => `<span>${text(key)} · ${fmt(v)}</span>`).join(" ")}</small>
    <details><summary>Vision ${split ? "calls" : "call"}</summary>
      <b>Prompt</b><blockquote>${text(prompt)}</blockquote>
      ${answers.map((answer, j) => `<b>${split ? text(block.references[j][0]) + " · " : ""}Response</b><blockquote>${text(answer)}</blockquote>`).join("")}
      ${block.crop_answers ? `<b>Separate calls · one per crop</b><blockquote>${text(block.crop_prompt)}</blockquote>` : ""}
    </details></div>`;
}

// These overlays explain how the location phrase was selected. Only the
// phrase and concept name are passed to the reader.
function positionEvidence(sample, target, cue, concept) {
  if (!cue || selected.domain === "vehicles") return "";
  const key = Object.keys(maps).find(k => maps[k] === cue);
  const field = sample.targets[target][version][key];
  const values = field.map(row => row[concept]);
  const peak = Math.max(...field.flat().map(Math.abs));
  const map = selected.domain === "text"
    ? tokens(data.text[input], values, peak)
    : graph(selected.id === "gcexplainer" ? Number(target.split(" ")[1]) : null, values, peak);
  return `<div class="position-evidence"><div class="eyebrow">${text(cue)}</div>${map}</div>`;
}

function evidenceView(sample, route, source, trace, baseline, naming) {
  const {measure, concepts} = trace.focus;
  const {groups, names, target} = source;
  const blocks = route === "provided" ? null : route === "attribution"
    ? sample.naming.attribution[target] : sample.naming[route];
  const picture = i => visualInput(blocks?.[i], i, route==="context" ? blocks[i].crop_prompt : sample.naming?.prompt, naming?.observations[i]);
  const additive = "bound" in trace.focus;
  const score = i => additive ? "Share " + percent(groups[measure][i].value) : measure ? `${text(measure)} ${fmt(groups[measure][i].value)}` : "";
  const readers = trace.stages.map(s => {
    const i = s.concept;
    const cue = ["Attribution map", "Relevance map", "Concept map"].find(k => groups[k]?.[i].value);
    return `<article class="reader-card${route==="context" || blocks?.[i]?.crop_answers || blocks?.[i]?.consensus ? " crop-card" : ""}">
      <div class="reader-title"><b>${conceptLabel(s.title)}</b><span>${score(i)}</span></div>
      <div class="reader-body">${picture(i)}
        <div class="messages">
          ${positionEvidence(sample, target, cue, i)}
          <div class="eyebrow">${baseline ? "Rule input" : "Reader input · text only"}</div>
          <div class="payload">${s.inputs.map(text).join("\n")}</div>
          ${cue && selected.domain === "vehicles" ? `<small>Location from the ${cue.toLowerCase()}.</small>` : ""}
          ${baseline ? "" : `<div class="eyebrow">Reader response</div><div class="payload">${text(s.raw)}</div>
            <details><summary>Reader prompt</summary><blockquote>${text(s.question)}</blockquote></details>`}
        </div>
      </div>
    </article>`;
  }).join("");
  const writers = trace.synthesis.filter(s => s.question).map(s =>
    `<div class="writer"><div class="eyebrow">Writer input · reader responses only</div>
      ${s.inputs.map(line => `<div class="payload">${text(line)}</div>`).join("")}
      <details><summary>Writer prompt and response</summary>
      <blockquote>${text(s.question)}</blockquote><b>Response</b><blockquote>${text(s.raw)}</blockquote></details></div>`
  ).join("");
  const others = blocks?.map((b, i) => concepts.includes(i) ? "" :
    `<div><b>${conceptLabel(names[i])}</b>${picture(i) || "<p>No nonzero localized evidence.</p>"}</div>`).join("");
  const positions = selected.domain === "text" ? "tokens" : "nodes";
  const hasMap = trace.stages.some(s => s.inputs.length > 1);
  const supplied = selected.domain === "vehicles" || !hasMap
    ? "The example supplies the concept names."
    : `The maps show which ${positions} contribute to each location cue. Blue is positive and red is negative. The ${baseline ? "rule" : "reader"} receives text only.`;
  const namingInfo = !blocks ? supplied : route === "context"
    ? "For each concept the highest-presence drawing is shown beside a wider crop. The pink box encloses pixels reaching at least half the peak concept response. The model sees both views in one call. Compare with Close-ups on the same drawings." :
    `${naming ? "Live names apply to this summary. The comparison table keeps the saved names. Live" : "Recorded"} vision calls use ${route === "presence" ? "concept maps from the highest-presence examples" : "maps matching the strongest attribution’s sign for this target"}. ${blocks.some(b=>b.consensus)
      ? "Each crop shows the quadrant with the most map weight on colored pixels. The six highest-ranked distinct layouts each get a separate call. A name needs more than half the votes. A split vote can leave just the color, just the shape or “mixed shapes”."
      : blocks.some(b => b.observations)
      ? "Each photo crop goes to a separate call."
      : sample.image ? "Each strip goes to one call." : "Each panel shows the outlined region and close-ups."} Reference IDs and scores are for display only.`;
  const cropInfo = blocks?.some(b => b.crop_answers)
    ? " Each title uses the guess for the whole strip. Captions under the crops show three independent calls on the individual images. Only the strip guess is passed on." : "";
  const note = selected.id === "mcd" && dataset.id === "kandinsky" && route === "presence" && !naming
    ? " The saved vision model calls all five concepts red triangles. Switch to Attribution to compare target-specific regions, or Provided to use concept numbers."
    : "";
  return `<p class="pipeline">${namingInfo}${cropInfo}${note}</p>
    ${readers ? `<div class="readers">${readers}</div>` : ""}
    ${writers}
    <p class="boundary">${baseline ? "Fixed rules summarize these cues." : trace.balance ? "Each reader gets one signed attribution. The writer combines reader responses. Arithmetic is computed separately. Generated descriptions can be wrong." : "These readers describe individual concepts. The writer combines observations of the same sign. Generated descriptions can be wrong."} CXAI supplies the signs and values. The prompts exclude the target field and prediction scores.</p>
    <details><summary>How CXAI selected the concepts</summary>
      <p>${additive
        ? "For selection, each concept’s relevance is its share of total absolute attribution. Keep the largest shares until the requested coverage is reached. The comparison table retains the method’s own relevance. Score change is the absolute sum of omitted signed terms. The upper bound sums their magnitudes, so opposite signs can make the change smaller. Higher coverage can reduce cancellation and increase the actual change. The reference stays fixed."
        : "Keep up to two nonzero concepts, ranked by relevance. If unavailable, use absolute attribution, localized evidence or detection scores in that order. No additive bound is assumed."} Ties follow concept order. The location cue uses the strongest absolute map mass across a 3 × 3 grid, tokens or nodes.</p>
      ${measure ? groups[measure].map(f => `<div class="rank-row">${text(f.text)}${concepts.includes(f.concept) ? " · Selected" : ""}</div>`).join("") : ""}
    </details>
    ${others ? `<details ${route==="context"?"open":""}><summary>Other saved names · ${blocks.length - concepts.length}</summary><div class="ref-grid">${others}</div></details>` : ""}
    ${source.rule ? `<details><summary>Attribution rule</summary><p>${text(source.rule)} Recovery uses all concepts, including those omitted from the summary.</p></details>` : ""}`;
}

function languagePanel(sample, targets, preferredTarget, preferredEngine, evidenceOpen) {
  const panel = $("language");
  const route = sample.naming && version ? namingRoute : "provided";
  const branch = label => {
    const lang = sample.targets[label][version].language;
    return route === "provided" ? lang : lang[route];
  };
  const replay = targets.every(t => branch(t).recorded);
  const trial = targets.every(t => branch(t).numericTrial);
  const engines = [
    ...(replay ? [["recorded", trial ? "Qwen · locations replay" : "Qwen3-VL 2B · replay"]] : []),
    ...(trial ? [["numericTrial", "Qwen · numbers replay"]] : []),
    ["baseline", "Rule baseline"],
    ...(document.body.dataset.live ? [["live", "Local model · live"]] : []),
    ...(route !== "provided" && document.body.dataset.vision ? [["vision", "Vision + text · live"]] : []),
  ];
  const action = selected.domain === "text"
    ? (model.id === "next-token" ? "Explain next token" : "Explain class")
    : selected.id === "gcexplainer" ? "Explain node" : "Explain";
  panel.innerHTML = `
    <div class="card">
      <div class="verbal-controls">
        <label>${action} <select id="target">${sample.comparison && version ? option("compare","cup vs pot",preferredTarget??targets[0]) : ""}${targets.map(t => option(t, t, preferredTarget)).join("")}</select></label>
        <select aria-label="Explanation engine" id="engine">${engines.map(([id, name]) => option(id, name, preferredEngine)).join("")}</select>
        <button id="speak" hidden>Verbalize</button>
      </div>
      <div class="${selected.domain === "vehicles" || sample.comparison ? "count-summary" : "overview"}">${selected.domain === "vehicles" || sample.comparison ? "" : `<div class="input">${inputPicker(selected.domain)}</div>`}
        <div id="result" aria-live="polite"></div></div>
      <div id="selection" hidden>
        <div class="coverage-control">
          <label for="coverage">Relevance coverage</label>
          <input type="range" min="1" max="100" step="1" id="coverage" value="${coveragePercent}" aria-describedby="coverage-note">
          <output for="coverage" id="requested"></output>
        </div>
        <div id="retained" aria-live="polite"></div>
        <small id="coverage-note">Adjust how many concepts the summary covers. The full CXAI output always includes every concept.</small>
      </div>

    </div>
    ${inspection("naming","Explanation evidence","Concept selection and agent inputs",`
      ${sample.naming && version ? `<div class="route-control">Concept names
        <div class="switch" aria-label="Source of concept names">
        ${[["provided", "Provided"], ...(sample.naming.context ? [["context","Wide view"],["presence","Close-ups"]] :
            [["presence", sample.naming.presence.some(b=>b.consensus) ? "Presence · 6 crops" : "Presence"]]), ["attribution", "Attribution"]]
          .map(([key, title]) => `<button data-route="${key}" aria-pressed="${route === key}">${title}</button>`).join("")}
        </div></div>` : ""}
      <div id="evidence"></div>`,evidenceOpen)}`;
  const button = $("speak"), result = $("result"), target = $("target"),
    engine = $("engine"), evidence = $("evidence");
  const slider = $("coverage"), selection = $("selection"), retained = $("retained"), requested = $("requested");
  function showRequested() {
    requested.textContent = coveragePercent + "%";
    slider.setAttribute("aria-valuetext", requested.textContent);
  }
  function display(source, trace, mode, naming = null) {
    selection.hidden = !("bound" in trace.focus);
    if (!selection.hidden) {
      slider.disabled = trace.focus.retained === null;
      showRequested();
      retained.innerHTML = selectionStats(trace.focus, source.names.length);
    }
    const balance = trace.balance ?? atCoverage(branch(target.value).baseline).balance;
    showWalkthrough(target.value, mode, trace.focus);
    result.innerHTML = summaryView(source, trace, route !== "provided", balance, sample.targets[target.value][version], mode === "baseline");
    if (mode==="numericTrial") result.insertAdjacentHTML("beforeend", '<small class="guess-note">This trial gives each reader a number and a location. Check for repeated values or invented scores at individual locations.</small>');
    if (version) result.insertAdjacentHTML("beforeend", vehicleNames(sample, source, route));
    if ($("inspect-names")) $("inspect-names").onclick = e => {
      e.preventDefault();
      $("naming").open=true;
      $("naming").scrollIntoView({block: "start"});
    };
    $("naming").querySelector("summary span").textContent = mode === "baseline" ? "Rule inputs and concept selection" : "What the agent saw";
    evidence.innerHTML = (balance ? `<p><b>Score calculation</b> ${text(balance.text)}</p>` : "") + evidenceView(sample, route, source, trace, mode === "baseline", naming);
  }
  let activeTrace;
  function preview() {
    const data = branch(target.value);
    const live = ["live", "vision"].includes(engine.value);
    button.hidden = !live;
    const mode = live ? engines[0][0] : engine.value;
    activeTrace = atCoverage(data[mode]);
    display(data.source, activeTrace, mode);
    if (live) result.insertAdjacentHTML("beforeend", `<small>Preview · ${text(engines[0][1])}. Click Verbalize for a fresh run.</small>`);
  }
  engine.onchange = preview;
  slider.oninput = () => {
    coveragePercent = Number(slider.value);
    showRequested();
    // Preserve open evidence and any live response while the same prefix applies.
    const mode = button.hidden ? engine.value : engines[0][0];
    if (atCoverage(branch(target.value)[mode]) !== activeTrace) preview();
  };
  slider.onchange = target.onchange = event => {
    if (target.value === "compare") return;
    if (event.currentTarget === target) preview();
    else if (Number(slider.value) !== coveragePercent) slider.oninput();
    const params = new URLSearchParams(location.hash.slice(1));
    params.set("target", target.value);
    params.set("coverage", coveragePercent);
    history.replaceState(null, "", "#" + params);
  };
  preview();
  $("naming").onclick = e => {
    const next = e.target.closest("[data-route]")?.dataset.route;
    if (!next || next === route) return;
    namingRoute = next;
    render(false, null, !["live","vision"].includes(engine.value));
    document.querySelector(`[data-route="${next}"]`).focus({preventScroll: true});
  };
  button.onclick = async () => {
    const label = target.value, mode = engine.value;
    const data = branch(label);
    if (!["live", "vision"].includes(mode)) return preview();
    try {
      target.disabled = engine.disabled = button.disabled = true;
      slider.disabled = true;
      button.textContent = "Running…";
      result.innerHTML = "<div class='summary-label'>Summary</div>Reading the selected evidence locally…";
      evidence.innerHTML = "";
      const response = await fetch("/verbalize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({input, direction, version, method: selected.id, target: label, route, coverage: coveragePercent / 100, vision: mode === "vision"}),
      });
      if (!response.ok) throw Error("Local agent unavailable. Check the server or choose the rule baseline.");
      const answer = await response.json();
      if (panel.isConnected) display(answer.naming?.source || data.source, answer.trace, mode, answer.naming);
    } catch (error) {
      preview();
      const message = document.createElement("p");
      message.textContent = String(error);
      result.append(message);
    } finally {
      target.disabled = engine.disabled = button.disabled = false;
      button.textContent = "Verbalize";
    }
  };
}

// The predictor is used only in the comparison table. Reader calls get
// one concept each and the writer gets only the reader responses.
function wordControls(sample) {
  const ax = selected.id === "axbench";
  return `<div class="word-controls card">
    <label>Prefix <select id="sample">${Object.keys(samples).map(key =>
      option(key, data.text[key].join(" ") + " …", input)).join("")}</select></label>
    ${ax ? `<div class="switch" aria-label="Concept set">
      <button data-direction="0" aria-pressed="${!direction}">Pouring + Beverage</button>
      <button data-direction="1" aria-pressed="${direction}">Add Direction</button>
    </div>` : `<button data-method="axbench" class="contrast">Try the Direction probe in AxBench</button>`}
    <small>${ax ? "Direction contrasts “into” with “from”. Changing probes leaves the predictor fixed." : "This extension fixes the auxiliary coordinate at zero. Only the two named concepts contribute."}</small>
  </div>`;
}

function comparePanel(sample, preferredEngine, evidenceOpen) {
  const pair = sample.comparison, panel = $("language");
  const targets = Object.keys(sample.targets);
  const rows = targets.map(t => sample.targets[t][1]);
  const engines = [
    ...(pair.recorded ? [["recorded", "Qwen3-VL 2B · replay"]] : []),
    ["baseline", "Rule baseline"],
    ...(document.body.dataset.live ? [["live", "Local model · live"]] : []),
  ];
  const gap = pair.baseline.gap;
  const delta = rows[0].f - rows[1].f;
  const winner = n => Math.abs(n)<1e-9 ? "Tie" : n>0 ? "cup" : "pot";
  const signed = n => (n>0?"+":"") + fmt(n);
  const agree = winner(delta) === winner(gap);
  const axis = (title, scores) => `<tr><th>${title}</th>${scores.map(n => `<td>${fmt(n)}</td>`).join("")}<td>${winner(scores[0]-scores[1])}</td></tr>`;
  panel.innerHTML = `<div class="card">
    <div class="verbal-controls">
      <label>Explain <select id="target">${["compare", ...targets].map(t=>option(t,t==="compare"?"cup vs pot":t,"compare")).join("")}</select></label>
      <select aria-label="Explanation engine" id="engine">${engines.map(([id,name])=>option(id,name,preferredEngine)).join("")}</select>
      <button id="speak" hidden>Verbalize</button>
    </div>
    <div class="word-grid">
      <div class="word-data">
        <h2>Which word comes next?</h2>
        ${tokens(data.text[input])}
        <table class="scores"><thead><tr><th>Logits</th><th>cup</th><th>pot</th><th>Choice</th></tr></thead>
          <tbody>${axis("Predictor",rows.map(r=>r.f))}${axis("From concepts",rows.map(r=>r.recovered))}</tbody></table>
        ${["into","from"].includes(input) ? `<button class="contrast" data-input="${input==="into"?"from":"into"}">Replace “${input}” with “${input==="into"?"from":"into"}”</button>` : ""}
      </div>
      <div id="result">
        <div class="summary-label">Concept summary <span>${agree ? "Same choice":"Preference missing"}</span></div>
        ${conceptComparison(pair.blocks,targets,rows.map(r=>r.f),rows.map(r=>r.recovered))}
        <div id="word-summary"></div>
      </div>
    </div>
  </div>
  ${inspection("naming","Explanation evidence","What the agent saw",'<div id="evidence"></div>',evidenceOpen)}`;
  const engine=$("engine"), button=$("speak");
  function display(trace,baseline) {
    const generated = !baseline && trace.stages.length;
    $("naming").querySelector("summary span").textContent = generated ? "What the agent saw" : "Measured terms and token responses";
    $("word-summary").innerHTML = generated ? `<div class="story"><strong>What the agent said · first = cup, second = pot</strong><p>${text(trace.summary)}</p></div>` : "";
    const readers=trace.stages.map(s=>{
      const block=pair.blocks.find(b=>b.name===s.title);
      const values=rows[0].native_maps.map(v=>v[pair.blocks.indexOf(block)]);
      return `<article class="reader-card"><div class="reader-title"><b>${conceptLabel(s.title)}</b>
        <span>cup ${signed(block.values[0])} · pot ${signed(block.values[1])}</span></div>
        ${tokens(data.text[input],values,Math.max(...values.map(Math.abs)))}
        <div class="eyebrow">${generated ? "Reader input":"Measured terms"}</div><p>${text(s.inputs.join(" "))}</p>
        ${generated ? `<div class="eyebrow">Reader response</div><p>${text(s.raw)}</p>`:""}</article>`;
    }).join("");
    $("evidence").innerHTML = `<p class="pipeline">First score = cup. Second score = pot. Color shows the signed detector response across tokens. The first peak in absolute response locates the cue. The model reads the final token state. A detector peak by itself does not establish a causal effect.</p>
      <div class="readers">${readers || "No nonzero terms to verbalize."}</div>
      ${generated ? `<details><summary>Reader and writer calls</summary><b>Reader prompt</b><blockquote>${text(trace.reader)}</blockquote>
       <b>Writer input · reader responses only</b><blockquote>${trace.stages.map(s=>text(s.raw)).join("<br>")}</blockquote>
       <b>Writer prompt</b><blockquote>${text(trace.writer)}</blockquote></details>`:""}
      ${pair.trial ? `<details><summary>When the writer invents a preference</summary>
       <p>In another recording, both readers correctly reported equal contributions. The writer still claimed that tea broke the tie. Beverage adds +2 to both words.</p>
       <b>Reader prompt</b><blockquote>${text(pair.trial.reader)}</blockquote>
       ${pair.trial.stages.map(s=>`<b>Input</b><blockquote>${text(s.inputs.join(" "))}</blockquote><b>Reader response</b><blockquote>${text(s.raw)}</blockquote>`).join("")}
       <b>Writer prompt</b><blockquote>${text(pair.trial.writer)}</blockquote>
       <b>Writer response</b><blockquote>${text(pair.trial.summary)}</blockquote></details>`:""}
      <p class="boundary">The comparison uses all terms. Agents receive neither the original logits nor the candidate names. Choose a single word to inspect its attribution map and adjust coverage.</p>`;
  }
  function preview(){
    button.hidden=engine.value!=="live";
    const baseline=engine.value==="baseline" || !pair.recorded;
    display(baseline ? pair.baseline : pair.recorded,baseline);
    if(!button.hidden) $("word-summary").insertAdjacentHTML("beforeend","<small>Preview · Click Verbalize for a fresh run.</small>");
  }
  engine.onchange=preview;
  preview();
  button.onclick=async()=>{
    button.disabled=engine.disabled=$("target").disabled=true;
    button.textContent="Running…";
    try {
      const response=await fetch("/verbalize",{method:"POST", headers:{"Content-Type":"application/json"},
        body: JSON.stringify({method:selected.id,input,direction,version,target:"compare"})});
      if(!response.ok) throw Error();
      const answer=await response.json();
      if(button.isConnected)display(answer.trace,false);
    } catch {
      if(button.isConnected)$("word-summary").textContent="Local call failed. Choose the rule baseline or replay.";
    } finally {
      if(button.isConnected){button.disabled=engine.disabled=$("target").disabled=false;button.textContent="Verbalize";}
    }
  };
}
