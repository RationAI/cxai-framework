// Run with the exported fixtures, before publishing a new recorded gallery.
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const zlib=require("node:zlib");
const vm=require("node:vm");
const root=path.resolve(__dirname,"..");
const web=path.join(root,"examples/web/meeting");
const {datasets}=JSON.parse(fs.readFileSync(path.join(web,"gallery.json")));
const folder=process.argv[2]||path.join(root,"build/gallery-export");
const context={number:String};
vm.runInNewContext(fs.readFileSync(path.join(web,"prose.js"),"utf8"),context);
const winners=new Map();
let cases=0,readings=0,names=0,tokenNames=0,measured=0,textCalls=0,featureNames=0;
for(const [set,d] of Object.entries(datasets)){
  assert(d.recorded&&!d.live);
  assert(new Set(d.inputs).size>=4);
  assert.equal(d.inputs.length,d.labels.length);
  for(const key of d.inputs)for(const model of Object.keys(d.models))for(const method of Object.keys(d.methods)){
    const choice=[set,model,method,key];
    const file=choice.join("-")+".gz";
    const bytes=fs.readFileSync(path.join(folder,file));
    const {extended:o,original,shared,choice:actual}=JSON.parse(zlib.gunzipSync(bytes));
    assert.deepEqual(actual,choice);
    assert(shared.includes("score")&&shared.includes("answer"));
    assert(!shared.includes("trace")&&!original.trace);
    const id=[set,model,key].join("/");
    if(winners.has(id))assert.deepEqual(winners.get(id),[o.answer,o.score]);
    else winners.set(id,[o.answer,o.score]);
    assert.equal(o.trace.agent,"located");
    assert.equal(o.trace.pending,false);
    assert(o.trace.observerModel);
    assert(o.trace.readers.length>0,file);
    assert(Math.abs(o.terms.reduce((s,v)=>s+v,o.baseline)-(o.induced??o.score))<.001,file);
    assert.deepEqual(o.trace.relevance,o.r);
    for(const reader of o.trace.readers){
      const view=reader.relevance_view;
      assert.equal(reader.name,(o.naming??o).names[reader.index]);
      if(view.prompt){
        assert(view.reply?.length&& (view.image||view.text),file);
        readings++;
        if(view.text){
          textCalls++;
          if(view.position)measured++;
          else assert(view.text.includes(view.reply.trim()),file);
        }
      }else assert.equal(view.observation,"No location stands out.");
    }
    if(!o.exemplars&&model!=="lf_cbm"){
      assert(o.naming?.source&&o.naming?.prompt&&shared.includes("naming"),file);
      for(const [index,entry] of Object.entries(o.naming.records)){
        assert(entry.reply&&o.trace.selected.includes(Number(index)),file);
        assert(o.naming.names[index].includes(o.names[index]),file);
        if(set==="language"){
          assert(entry.text.includes("[["),file);
          assert.equal(entry.repeated,Boolean(entry.name));
          if(entry.name)tokenNames++;
          assert.equal(o.names[index],"Feature "+o.ids[index]);
          assert(!entry.text.includes(o.text));
        }else {
          assert(entry.image.startsWith("data:image/"),file);
          if(entry.name)featureNames++;
        }
        names++;
      }
    }
    if(o.exemplars){
      assert(o.naming?.prompt&&shared.includes("naming"),file);
      for(const [index,crops] of Object.entries(o.exemplars)){
        if(crops.length!==3||o.names[index]==="Residual")continue;
        const entry=o.naming.records[index];
        assert(entry?.image&&entry.reply,file);
        names++;
      }
    }
    for(const threshold of [0,.10,.80,1]){
      const t=context.selectedTrace(o.trace,o.selectionData,threshold);
      assert.equal(t.reporter.recovered,o.trace.reporter.recovered,file);
      assert.equal(t.readers.length,o.r.filter(r=>r>threshold).length,file);
      assert(!/undefined|NaN/.test(t.writer.text),file);
    }
    cases++;
  }
}
console.log({cases,readings,names,textCalls,tokenNames,measured,featureNames});
