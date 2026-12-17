// The three digits compare prediction with answer, recovery with prediction,
// and recorded prose with the recovered evidence, in that order.
function caseEvidence(item) {
  return `<p class="hint">Each reader gets one concept, its strongest token and two contributions. The writer only sees their replies. Neither sees the story, candidate names or model scores.</p>
    <div class="readers">${item.inputs.map((line,i)=>`
      <article class="reader-card">
        <h3>${text(item.blocks[i].name)}</h3>
        <div class="eyebrow">Reader input</div><p>${text(line)}</p>
        <div class="eyebrow">Reader response</div><p>${text(item.reads[i])}</p>
      </article>`).join("")}</div>
    <div class="writer"><div class="eyebrow">Writer input · all reader responses above</div>
      <p>${text(item.writer.prompt)}</p>
      <div class="eyebrow">Writer response</div><p>${text(item.writer.output)}</p></div>
    <details><summary>Shared reader instruction</summary><p>${text(item.reader)}</p></details>`;
}

function caseOutput(item) {
  const values = (label, numbers, total=false) => `<tr class="${total?"total":""}"><th>${label}</th>
      ${numbers.map(n=>`<td>${fmt(n)}</td>`).join("")}</tr>`;
  const maps = [
    ["native_maps","Detector response"], ["concept_maps","Presence"],
    ["attribution_maps","Attribution"], ["relevance_maps","Relevance"],
    ["C","Concept representation"],
  ];
  return `<p class="hint">Extended AxBench DiM · a separate score for each candidate. The signed attributions plus the reference recover the score computed from the concepts.</p>
    <table aria-label="Model scores and concept attributions">
      <thead><tr><th>Scores</th>${item.candidates.map(w=>`<th>${text(w)}</th>`).join("")}</tr></thead>
      <tbody>${values("Model",item.scores,true)}
        ${values("Induced by concepts",item.reports.map(r=>r.f_A))}
        ${values("Reference",item.reports.map(r=>r.bias))}
        ${item.blocks.map(b=>values(text(b.name),b.values)).join("")}
        ${values("Recovered",item.recovered,true)}</tbody>
    </table>
    <div class="case-options">
      <label>Candidate <select id="report-word">${item.candidates.map((w,i)=>option(i,w,0)).join("")}</select></label>
      <label>Token map <select id="report-map">${maps.map(([key,name])=>option(key,name,"native_maps")).join("")}</select></label>
    </div>
    <div id="case-maps"></div>
    <div class="actions"><span>Values rounded for display</span><button id="case-download">Download full output ↓</button></div>`;
}

function caseMaps(item) {
  const row = item.reports[Number($("report-word").value)];
  const field = row[$("report-map").value];
  const peak = Math.max(...field.flat().map(Math.abs));
  $("case-maps").innerHTML = `<table aria-label="Concept values"><thead><tr>
      <th>Concept</th><th>Native score</th><th>Presence</th><th>Attribution</th><th>Relevance</th>
    </tr></thead><tbody>${item.blocks.map((b,i)=>`<tr><th>${text(b.name)}</th>
      ${["native_scores","c","phi","r"].map(k=>`<td>${fmt(row[k][i])}</td>`).join("")}</tr>`).join("")}</tbody></table>
    <p class="hint">Blue is positive. Red is negative. The detector can peak earlier in the sentence even though the predictor reads the last token.</p>
    ${item.blocks.map((b,i)=>`<div class="case-tokens"><b>${text(b.name)}</b><div>${tokens(item.tokens,field.map(v=>v[i]),peak)}</div></div>`).join("")}`;
}

function renderStates(args) {
  const examples = data.languageStates;
  const story = Object.hasOwn(examples, args.get("story")) ? args.get("story") : "tea";
  const {states, asksSource} = examples[story];
  const code = /^[01]{3}$/.test(args.get("state")) ? args.get("state") : "100";
  const item = states[code], words = item.candidates;
  const [a,b] = words.map(text);
  const win = text(words[item.scores[0] > item.scores[1] ? 0 : 1]);
  const link = (story, code) => "#view=states&story=" + story + "&state=" + code;
  const badge = (ok, good, bad) => `<span class="verdict ${ok?"yes":"no"}">${ok?"✓ "+good:"✕ "+bad}</span>`;
  const names = Object.entries(examples).map(([id,t]) =>
    `<a href="${link(id,code)}" aria-current="${story===id}">${text(t.title)}</a>`).join("");
  const ids = Object.keys(states).sort().reverse();
  const rows = ids.map((id,i)=>{
    const row=states[id];
    return `<a class="outcome-row" href="${link(story,id)}" aria-current="${id===code}">
      <span>${i+1}</span>${badge(row.correct,"Right","Wrong")}${badge(row.faithful,"Exact","Mismatch")}${badge(row.writer.accurate,"Faithful","Mistake")}
      <span aria-hidden="true">›</span></a>`;
  }).join("");
  const mobileChoices = ids.map((id,i)=>{
    const r=states[id];
    return option(id,`${i+1} · ${r.correct?"Right":"Wrong"} model / ${r.faithful?"Exact":"Lossy"} method / ${r.writer.accurate?"Faithful":"Wrong"} agent`,code);
  }).join("");
  const firstVisit = !$("case-lab");
  const keepEvidence = $("case-prompts")?.open;
  const keepOutput = $("case-output")?.open;
  const metric = $("report-map")?.value;
  const candidate = $("report-word")?.value;
  const summary = conceptComparison(item.blocks, words, item.scores, item.recovered);
  $("content").innerHTML = `<div id="case-lab">
    <a class="return-link" href="#dataset=text&method=axbench&target=compare">← Explanation explorer</a>
    <div class="lab-title"><h1>Can you trust this explanation?</h1>
      <nav aria-label="Story">${names}</nav></div>
    <p class="lab-lead">Choose a case to compare the answer, the concept evidence and the agent’s account.</p>
    <div class="lab-columns">
      <section>
        <label class="mobile-case">Case<select id="case-select">${mobileChoices}</select></label>
        <div class="card outcome-list">
          <div class="outcome-row outcome-head"><span>#</span><strong>Model</strong><strong>Method</strong><strong>Agent</strong><span></span></div>
          ${rows}
        </div>
        <div class="lab-key">
          <p><b>Model</b> Did it choose the correct word?</p>
          <p><b>Method</b> Did the concepts recover both model scores?</p>
          <p><b>Agent</b> Did it describe the concept evidence faithfully?</p>
        </div>
      </section>
      <section id="case-detail">
        <div class="card">
          <div class="case-intro">
            <div class="eyebrow">Case ${8-parseInt(code,2)} of 8 · ${text(item.fact)}</div>
            <h2>${text(item.prefix)} <span>${text(item.answer)}</span>.</h2>
            <p>The ${asksSource?"source":"destination"} is <b>${text(item.answer)}</b>. The model ${item.correct?"correctly chooses":"instead chooses"} <b>${win}</b>.</p>
          </div>
          <div class="case-concepts"><h3>Concept summary</h3>${summary}</div>
          <div class="case-quote">
            <div class="quote-head"><strong>What the agent said</strong> ${badge(item.writer.accurate,"Faithful","Mistake")}</div>
            <small>First = ${a} · Second = ${b} · Qwen3-VL 2B replay</small>
            <blockquote>${text(item.writer.output)}</blockquote>
            <p>${item.writer.accurate
              ? item.faithful ? "The writer preserves all the contributions, including Direction." : "The writer accurately describes the tie. The method had already lost the model’s preference."
              : text(item.mistake)}</p>
          </div>
        </div>
        ${inspection("case-prompts","What the agent saw","Reader inputs, replies and writer prompt",caseEvidence(item),keepEvidence)}
        ${inspection("case-output","Full CXAI output","Scores, concept values and token maps",caseOutput(item),keepOutput)}
      </section>
    </div>
    <p class="lab-note">The toy predictor uses action, object and direction cues. It ignores the source and destination names, so swapping them changes the answer but leaves the scores fixed. We selected and labeled contrasting writer responses from different prompts. Identical evidence reuses the same recordings. These examples illustrate possible errors, not their frequency.</p>
  </div>`;
  $("case-select").onchange = e => { location.hash = link(story,e.target.value); };
  if (metric) $("report-map").value = metric;
  if (candidate) $("report-word").value = candidate;
  $("report-map").onchange = $("report-word").onchange = () => caseMaps(item);
  caseMaps(item);
  $("case-download").onclick = () => downloadJSON(`${story}-${code}.json`,item);
  if(firstVisit) window.scrollTo(0,0);
  else if (window.matchMedia("(max-width: 800px)").matches) $("case-select").focus({preventScroll:true});
  else document.querySelector('.outcome-list [aria-current="true"]').focus({preventScroll:true});
}
