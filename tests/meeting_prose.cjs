// The browser must show the exact deterministic output, even for empty selections.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const root = __dirname + "/../";
const context = {};
vm.runInNewContext(fs.readFileSync(root+"examples/web/meeting/prose.js","utf8"), context);
const html = fs.readFileSync(root+"docs/index.html","utf8");
const payload = key => JSON.parse(html.split('<script id="'+key+'" type="application/json">')[1].split("</script>")[0]);
const ids=[...html.matchAll(/<[^<>]+\sid="([^"]+)"/g)].map(match=>match[1]);
assert.equal(new Set(ids).size, ids.length, "Duplicate IDs can shadow agent recordings");
let count=0;
function check(obj){
  if (!obj || typeof obj !== "object")return;
  if(obj.trace?.writer){
    const text=context.writerParagraph(obj.trace.writer);
    assert.ok(text && !/undefined|NaN/.test(text));
    assert.equal(text,obj.trace.writer.text);
    for(const row of obj.trace.readers)assert.ok(text.includes(row.name));
    count++;
  }
  for(const entry of Object.values(obj))check(entry);
}
check(payload("data"));
assert.ok(count>0);
for(const key of ["blind-recordings","context-recordings","located-recordings","observed"]){
  const traces=Object.values(payload(key));
  assert.ok(traces.length);
  for(const trace of traces)check({trace});
}
console.log(count+" explanations checked");
// Every guided stop must have a reply for its actual input, not a preview.
const located = payload("located-recordings");
const tour = html.split("const route=[")[1].split("const stops=")[0];
const choices = [...tour.matchAll(/\["(pairs\/[^"]+)"/g)].map(m=>m[1]);
assert.ok(choices.length);
for (const path of choices) {
  const trace = located[path];
  assert.equal(trace.pending, false, path);
  for (const {relevanceView:view} of trace.readers) {
    if (view.prompt) assert.ok(view.reply && view.heatmap && view.original && view.image, path);
  }
  assert.doesNotMatch(trace.writer.text, /observer reports|undefined|NaN/i);
}
console.log(choices.length+" guided stops with complete recordings");

// The slider uses magnitudes and keeps every concept tied at the cutoff.
context.number=(v,signed=false)=>(signed&&v>0?"+":"")+v;
const choose=(terms,pct)=>Array.from(context.contributionSelection(terms,pct).ids);
assert.deepEqual(choose([8,-1,1,0],80),[0]);
assert.deepEqual(choose([8,-1,1,0],81),[0,1,2]);
assert.deepEqual(choose([1,0,-1e-20],99),[0]);
assert.deepEqual(choose([1,0,-1e-20],100),[0,2]);
assert.deepEqual(choose([0,0],100),[]);
const bundle=payload("data");
for(const [path,trace] of Object.entries(located)){
 const [set,model,method,input]=path.split("/");
 const row=set==="pairs"?bundle.pairs.cases[[model,method,input].join("-")]:
   set==="vehicles"?bundle.vehicles[input][method]:
   set==="digits"?bundle.digits.models[model].samples[input][method]:null;
 if(!row?.coverage)continue;
 for(const p of [1,50,90,99,100]){
   const t=context.coveredTrace(trace,row.coverage,p);
   assert(t.selection.covered>=p/100-1e-12);
   assert.equal(t.reporter.recovered,trace.reporter.recovered);
   assert.equal(t.writer.rows.length,t.readers.length);
   for(const r of t.readers)assert(t.writer.text.includes(r.name));
   if(p===100)assert.equal(t.selection.total,t.selected.length);
 }
}
