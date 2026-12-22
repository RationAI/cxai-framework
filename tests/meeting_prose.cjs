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
const tour = vm.runInNewContext(fs.readFileSync(root+"examples/web/meeting/tour.js","utf8")+"\nroute");
const paths = new Set(tour.map(entry=>entry.path));
assert.equal(paths.size,tour.length);
for(const [i,entry] of tour.entries()){
  assert(entry.title && entry.point && entry.evidence && entry.action);
  if(entry.compare)assert(tour[entry.compare-1] && entry.compare!==i+1);
}
const gallery = payload("gallery").datasets;
const choices = tour.map(entry=>entry.path).filter(path=>!gallery[path.split("/")[0]]);
assert.ok(choices.length);
for (const path of choices) {
  const trace = located[path];
  assert.equal(trace.pending, false, path);
  for (const {relevanceView:view} of trace.readers) {
    if (view.prompt) assert.ok(view.reply && (view.text || (view.heatmap && view.original && view.image)), path);
  }
  assert.doesNotMatch(trace.writer.text, /observer reports|undefined|NaN/i);
}
console.log(choices.length+" embedded guided stops with complete recordings");

// The threshold applies to relevance, even when the score has multiple targets.
context.number=(v,signed=false)=>(signed&&v>0?"+":"")+v;
const choose=(scores,p)=>Array.from(context.selectRelevant(scores,p));
assert.deepEqual(choose([0,1e-20,.3,.3,1],0),[1,2,3,4]);
assert.deepEqual(choose([0,.3,.3,1],.3),[3]);
assert.deepEqual(choose([1,1],1),[]);
assert.throws(()=>choose([NaN],0));
assert.throws(()=>choose([1],-1));
const bundle=payload("data");
for(const [path,trace] of Object.entries(located)){
 const [set,model,method,input]=path.split("/");
 const row=set==="pairs"?bundle.pairs.cases[[model,method,input].join("-")]:
   set==="vehicles"?bundle.vehicles[input][method]:
   set==="digits"?bundle.digits.models[model].samples[input][method]:bundle.words[input][method];
 const data=row.selectionData;
 for(const p of [0,.10,.5,1,...trace.relevance]){
   const t=context.selectedTrace(trace,data,p);
   const expected=trace.relevance.flatMap((r,i)=>r>p?[i]:[]);
   assert.deepEqual(Array.from(t.selected),expected,path);
   assert.equal(t.reporter.recovered,trace.reporter.recovered,path);
   assert.equal(t.writer.rows.length,expected.length,path);
   assert.equal(t.readers.length,expected.length,path);
   for(const r of t.readers)assert(t.writer.text.includes(r.name));
   if(data.emptyReport){
     assert.equal(t.selection.coverage,undefined);
     if(p===1)assert.equal(t.reporter.text,data.emptyReport.text);
     continue;
   }
   data.targets.forEach((target,j)=>{
     const total=data.effects.reduce((s,v)=>s+Math.abs(v[j]),0);
     const shown=expected.reduce((s,i)=>s+Math.abs(data.effects[i][j]),0);
     if(total)assert(Math.abs(t.selection.coverage[j]-shown/total)<1e-12,path);
     else assert.equal(t.selection.coverage[j],null);
   });
 }
}
console.log(Object.keys(located).length+" threshold sweeps checked");
