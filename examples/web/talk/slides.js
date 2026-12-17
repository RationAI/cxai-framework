"use strict";
const $=id=>document.getElementById(id);
const {pairs,agents}=JSON.parse($("examples").textContent);
$("examples").remove();
const pages=Array.from(document.querySelectorAll("article"));
const start=pages.indexOf($("demo"));
const steps=[
  ["orange","biased","cbm","Which shape carries more weight?",
    "The model gives twice as much weight to the diamond as to the pair. What if we change its color?"],
  ["purple","biased","cbm","Change only the diamond",
    "The prediction is wrong. The contributions still recover the score exactly."],
  ["purple","biased","ice","Change only the explanation method",
    "The writer describes all of the ICE evidence. The missing diamond reverses the sign of the recovered score."],
  ["purple","balanced","ice","Change only the classifier",
    "Both diamond colors now occur equally often for each label in training. ICE gets the sign right. Does it recover the score?"]
];
const end=start+steps.length, count=pages.length+steps.length-1;
const signed=v=> (v>=0?"+":"−")+Math.abs(v).toFixed(3);
const hash=i=>i<start?"#frame="+(i+1):i<end?"#slide="+(i-start+1):"#frame="+(i-steps.length+2);
let index=0, choice, mode;
function advance(d){
  if(!$("evidence").open && index+d>=0)location.hash=hash((index+d)%count);
}
function row(name,value){
  const line=document.createElement("div");
  line.className="term";
  const label=document.createElement("span"),score=document.createElement("strong");
  label.textContent=name;
  score.textContent=signed(value);
  line.append(label,score);
  return line;
}
function showCase(config){
  const [color,model,method]=config;
  choice=[model,method,color].join("-");
  mode="full";
  const key="blue-"+color;
  const image=pairs.images[key],sample=pairs.models[model].samples[key];
  const result=sample[method], yes=sample.answer>0, same=Math.abs(sample.answer-result.recovered)<1e-5;
  $("color").value=color;
  $("model").value=model;
  $("method").value=method;
  $("sceneImage").src=image.image;
  $("sceneImage").alt="Two blue triangles with "+(color==="orange"?"an orange":"a purple")+" diamond";
  $("truth").textContent="Triangles match · Correct answer "+(image.matches?"Yes":"No");
  $("answer").textContent=(yes?"Yes  ":"No  ")+signed(sample.answer);
  $("answer").classList.toggle("neg",!yes);
  $("evidenceTitle").textContent=(method==="ice"?"ICE":"Concept bottleneck")+" · contributions";
  const info=agents.cases[choice];
  $("terms").replaceChildren(...info.terms.map((t,i)=>row(info.full.readers[i].name,t.value)));
  $("total").replaceChildren(row(same?"Sum matches model":"Sum differs from model",result.recovered));
  $("total").classList.toggle("neg",!same);
  $("response").textContent="“"+info.full.writer.raw.trim()+"”";
  $("coverage").textContent=info.terms.length+" of "+info.size+" concepts contribute · bias "+info.bias;
  $("demoTitle").textContent=config[3]||"Do the triangles match in color?";
  $("takeaway").textContent=config[4]||(same?"The contributions recover the model score.":"ICE omits the purple diamond. The writer only hears about the triangle pair.");
}
function render(){
  const params=new URLSearchParams(location.hash.slice(1));
  const frame=Number(params.get("frame")||1)-1;
  const step=Number(params.get("slide"))-1;
  const active=Number.isInteger(step)&&!!steps[step];
  index=active?start+step:!Number.isInteger(frame)||!pages[frame]?0:frame>start?frame+steps.length-1:frame;
  const demo=index>=start && index<end;
  const page=pages[demo?start:index>=end?index-steps.length+1:index];
  $("evidence").close();
  pages.forEach(p=>p.hidden=p!==page);
  if(demo)showCase(steps[index-start]);
  $("part").textContent=page.dataset.part;
  $("pageNo").textContent=(index+1)+" / "+count;
  $("jump").textContent=demo?"Takeaways":index>=end?"Replay demo":"Jump to demo";
  $("jump").href=hash(demo?end:start);
  $("inspect").hidden=!demo;
  $("backSlide").disabled=index===0;
  $("forwardSlide").textContent=index===start-1?"Start demo →":index===end-1?"Takeaways →":index===count-1?"Restart ↺":"Next →";
  $("deck").scrollTop=0;
  document.title=page.querySelector("h1").innerText.replaceAll("\n"," ")+" · RationAI";
}

function el(tag,text,cls){
  const node=document.createElement(tag);
  node.textContent=text;
  if(cls)node.className=cls;
  return node;
}
function details(label,body){
  const box=el("details","");
  box.append(el("summary",label),el("p",body,"small"));
  return box;
}
function renderCalls(info,trace,names,live=false){
  const block=$("chain");
  block.replaceChildren(el("p",live?"Fresh local calls · Qwen3-VL 2B":"Recorded calls · Qwen3-VL 2B","small"));
  const terms=info.terms.slice(0,trace.readers.length);
  block.append(el("h3","1 · Name from reference images"));
  block.append(el("p","Each row shows the detected tiles from one training image. The three examples tie for maximum presence (1)."));
  for(const term of terms){
    const ref=agents.refs[term.key];
    const section=el("section","","sourceRow"), panel=el("img","");
    panel.src=ref.image;
    panel.alt="Three sets of localized crops for concept "+term.key;
    const caption=el("div","");
    caption.append(el("b","“"+(names?names[term.key]:ref.raw)+"”"),
      el("p","Training images "+ref.indices.join(", "),"small"),
      details("Naming prompt and masks",ref.question+"\n"+ref.masks.map((m,i)=>ref.indices[i]+" · "+JSON.stringify(m)).join("\n")));
    section.append(panel,caption);
    block.append(section);
  }
  block.append(el("h3","2 · Read each concept separately"),el("p","We split each concept’s share of absolute attribution evenly over its detected tiles. The highlight shows the tiles the reader receives by position."));
  trace.readers.forEach((reader,i)=>{
    const section=el("section","","sourceRow"),mask=el("div","","tiles");
    mask.style.backgroundImage="url("+$("sceneImage").src+")";
    for(const v of terms[i].mask.flat())mask.append(el("span","",v?"on":"off"));
    const caption=el("div","");
    caption.append(el("b",reader.name+"  "+signed(terms[i].value)),
      el("p","“"+reader.raw+"”"),details("Reader input and prompt",[...reader.inputs,reader.question].join("\n")));
    section.append(mask,caption);block.append(section);
  });
  block.append(el("h3","3 · Combine the reader replies"),el("p",info.rule),el("p",trace.writer.inputs.at(-1)),
    el("blockquote","“"+trace.writer.raw+"”"),
    details("Writer input and prompt",[...trace.writer.inputs,trace.writer.question].join("\n")));
  block.append(el("p","The readers received "+(100*trace.share).toFixed(1)+"% of the total absolute attribution. This measures coverage, not agreement with the model or the accuracy of the words.","small"));
}
function showEvidence(){
  const [model,method]=choice.split("-");
  const run=pairs.models[model],info=agents.cases[choice];
  renderCalls(info,info[mode]);
  const actions=$("live");
  actions.replaceChildren();
  if(info.first){
    const button=el("button",mode==="full"?"Use only the largest contribution":"Use both contributions");
    button.onclick=()=>{mode=mode==="first"?"full":"first";showEvidence()};
    actions.append(button);
  }
  $("methodNote").textContent="Both classifiers use the same trained shape detector. Each decision head trained on 512 images. Changing the diamond flipped "+run.stats.flips+" of 256 paired test decisions for this classifier. "+
    (method==="ice"?"Invertible Concept-based Explanations (ICE) uses a dictionary fitted on matching training scenes with orange diamonds. It retains orange diamonds, blue pairs and red pairs.":"The bottleneck records triangle colors and diamond color. Their learned weights sum to the decision score.")+
    " A positive score means Yes. Our spatial extension uses the detector’s tile assignments. The number of highlighted tiles distinguishes the pair from a single shape.";
  if(document.body.dataset.live){
    const button=el("button","Rerun readers and writer"),output=el("p","");
    const repeat=async fresh=>{
      const key=choice,shown=mode;
      actions.querySelectorAll("button").forEach(b=>b.disabled=true);
      output.textContent="Running locally…";
      try{
        const res=await fetch("/talk-agent",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({case:key,mode:shown,fresh})});
        if(!res.ok)throw Error();
        const data=await res.json();
        if(!button.isConnected)return;
        renderCalls(info,data.trace,fresh?data.names:null,true);
        output.textContent="Live run complete. The slide keeps its recorded comparison.";
      }catch{output.textContent="The local agent could not complete this call."}
      finally{if(button.isConnected)actions.querySelectorAll("button").forEach(b=>b.disabled=false)}
    };
    button.onclick=()=>repeat(false);actions.append(button);
    if(document.body.dataset.vision){
      const full=el("button","Rerun all stages");full.onclick=()=>repeat(true);actions.append(full);
    }
    actions.append(output);
  }
}
$("inspect").onclick=()=>{
  mode="full";
  showEvidence();
  $("evidence").showModal();
  $("evidence").scrollTop=0;
};
for(const id of ["color","model","method"]){
  $(id).onchange=()=>{
    const options=[$("color").value,$("model").value,$("method").value];
    const pos=steps.findIndex(row=>options.every((value,i)=>value===row[i]));
    if(pos<0||start+pos===index)showCase(pos<0?options:steps[pos]);
    else location.hash=hash(start+pos);
    $(id).blur();
  };
}
$("forwardSlide").onclick=()=>advance(1);
$("backSlide").onclick=()=>advance(-1);
window.addEventListener("keydown",event=>{
  if($("evidence").open||event.target.tagName==="SELECT"||event.altKey||event.metaKey||event.ctrlKey)return;
  if(["ArrowLeft","ArrowRight"].includes(event.key)){
    event.preventDefault();
    advance(event.key==="ArrowLeft"?-1:1);
  }
});
window.addEventListener("hashchange",render);
render();
