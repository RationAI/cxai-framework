"use strict";
const $ = id => document.getElementById(id);
const examples = JSON.parse($("examples").textContent);
$("examples").remove();
const escapeText = s => String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const number = v => String(+v.toFixed(3)).replace("-", "−");
const score = v => (v>0?"+":"") + number(v);
const percent = (n,total) => (100*n/total).toFixed(1)+"%";
const datasetInfo = {
  nsfr:nsfrChoice,
  pairs:{title:"Kandinsky · color pairs", question:"Do the triangles match in color?", models:{biased:"Biased CNN",balanced:"Balanced CNN"},
    methods:{cbm:"Concept bottleneck",ice:"ICE · 3 directions"}, images:examples.pairs.images},
  sums:{title:"Handwritten digits", question:"What is the sum?", models:{cnn:"Digit CNN",linear:"Linear classifier"},
    methods:{cbm:"Concept bottleneck", ice:"ICE · 6 directions"}, images:examples.sums.images},
  vehicles:{title:"Vehicle drawings", question:"Bicycle or motorcycle?",models:{parts:"Four-part classifier"},
    methods:{ice:"ICE",mcd:"MCD"}, images:examples.vehicles},
  triangles:{title:"Kandinsky · counting",question:"At least two triangles?",models:{count:"Counting CNN"},
    methods:{ice:"ICE",mcd:"MCD"},images:examples.triangles}
};
// Each step fixes a particular input and recording. Notes never enter agent calls.
const tour = [
  ["pairs","biased","cbm","blue-orange","writer","Right for the right reason?","The diamond gets twice the weight of the matching triangles. What if we change only its color?"],
  ["pairs","biased","cbm","blue-purple","writer","The answer flips.","The triangles still match. The model learned that purple meant No. Its explanation faithfully describes a mistake."],
  ["pairs","biased","ice","blue-purple","writer","Does the explanation follow the model?","The agent faithfully reports ICE’s evidence for Yes. ICE left out the purple diamond that made the model say No."],
  ["pairs","balanced","cbm","blue-purple","writer","Change the training data.","Swapping the diamond flipped 256 of 256 answers for the biased model and none for the balanced model."],
  ["triangles","count","mcd","t185","writer","Would you call this a green triangle?","The score adds up, but the crops show several shapes and colors. A name can suggest more than the evidence supports."],
  ["sums","cnn","cbm","1292-648","writer","Can the agent follow the evidence?","Each reader reports one digit. The writer preserves both in its answer."],
  ["sums","cnn","ice","1292-648","reader","One digit disappears.","The model still says 7. The six concepts ICE learned include 5 but omit 2. Only one reader has evidence."],
  ["sums","cnn","ice","1292-648","writer","Where did the 6 come from?","ICE omitted the 2. The writer received only the statement about 5 and invented a 6. These are two separate failures."],
  ...patternTour
];
let choice, current, step;
function setOptions(id, choices, value) {
  $(id).replaceChildren(...Object.entries(choices).map(([v,label])=>new Option(label,v)));
  $(id).value=value;
}
function go(parts) {
  const pos=tour.findIndex(row=>parts.every((v,i)=>v===row[i]));
  location.hash=pos<0?"pick="+parts.join(","):"slide="+(pos+1);
}
function imagesFor(dataset,model){
  return dataset==="nsfr"?examples.nsfr[model].samples:datasetInfo[dataset].images;
}
function pick(index,value) {
  const parts=choice.slice();
  parts[index]=value;
  if(index===0){
    const info=datasetInfo[value];
    parts[1]=Object.keys(info.models)[0];
    parts[2]=Object.keys(info.methods)[0];
    parts[3]=value==="vehicles"?"x3":Object.keys(imagesFor(value,parts[1]))[0];
  } else if(index===1 && parts[0]==="nsfr"){
    parts[3]=Object.keys(imagesFor("nsfr",value))[0];
  }
  parts[4]="writer";
  go(parts);
}
["dataset","model","method"].forEach((key,i)=>$(key).onchange=()=>pick(i,$(key).value));
function advance(direction) {
  const pos=step<0 || step===tour.length-1 && direction>0 ? 0 : step+direction;
  if(pos>=0) go(tour[pos].slice(0,5));
}
$("next").onclick=()=>advance(1);
$("prev").onclick=()=>advance(-1);
window.addEventListener("keydown",event=>{
  if($("evidence").open || event.target.tagName==="SELECT" || event.altKey || event.metaKey || event.ctrlKey) return;
  if(["ArrowLeft","ArrowRight"].includes(event.key)){
    event.preventDefault();
    advance(event.key==="ArrowLeft"?-1:1);
  }
});
function describe([dataset,model,method,input,stage]) {
  const item=datasetInfo[dataset].images[input];
  if(dataset==="pairs"){
    const run=examples.pairs.models[model], sample=run.samples[input], result=sample[method];
    const original=sample.answer, yes=original>0, {correct,total,flips}=run.stats;
    const mate=run.samples[input.replace(item.purple?"purple":"orange",item.purple?"orange":"purple")];
    const other=mate?" Switching only the diamond to "+(item.purple?"orange":"purple")+" gives "+score(mate.answer)+".":"";
    return {
      result, original, answer:yes?"Yes":"No", correct:yes===item.matches,
      truth:"Truth · "+(item.matches?"Yes":"No"), name:"Score", say:result.trace.writer.raw,
      caption:"A positive score means Yes. A negative score means No. Only the triangle colors matter to the task."+other,
      method:method==="cbm"?"A CNN recognizes shapes in four tiles. A fixed rule groups the triangles by color. The classifier adds the learned weights for that pair and the diamond. Names come from the predefined categories.":
      "ICE kept three concepts from matching training scenes with orange diamonds. It can represent two blue triangles, two red triangles and an orange diamond. Missing features contribute zero. This dictionary stays fixed across both models.",
      evaluation:"Both classifiers use the same trained tile detector. Each prediction head learned from 512 scenes. "+
        (model==="biased"?"In training every match had an orange diamond and every mismatch a purple diamond.":"Within each label half the diamonds were purple and half orange.")+
        " It answered "+correct+" of "+total+" held-out scenes correctly ("+percent(correct,total)+"). Swapping only the diamond changed "+flips+" of "+(total/2)+" decisions.",
      note:(yes===item.matches?"The prediction is correct.":"The model is wrong.")+
        ((result.recovered>0)!==yes?" The concept evidence points to the opposite answer.":Math.abs(result.recovered-original)>1e-5?" The concepts preserve the decision but lose part of the score.":" The concepts recover its full score.")
    };
  }
  if(dataset==="sums"){
    const run=examples.sums.models[model], sample=run.samples[input], result=sample[method];
    const expected=item.labels[0]+item.labels[1];
    const {correct,total}=run.stats;
    const single=stage==="reader" && result.trace.readers.length===1;
    return {
      result, answer:sample.answer, correct:sample.answer===expected, truth:"True sum "+expected,
      say:single?result.trace.readers[0].raw:result.trace.writer.raw, single,
      original:sample.answer, name:"Sum", caption:"Each side is classified separately. A fixed rule adds the two predicted digits.",
      method:method==="cbm" ? "The bottleneck records a digit on each side. Each active digit contributes its value." :
        "ICE was fitted to the predicted digit indicators on training images. Its six directions cover "+run.axes.slice().sort().join(", ")+". Other digits contribute zero to the reconstruction.",
      evaluation:`The ${datasetInfo.sums.models[model]} got ${correct.toLocaleString("en-US")} of ${total.toLocaleString("en-US")} sums right (${percent(correct,total)}). These are all unordered pairs of distinct images from the same 360 held-out examples. Pairs share images. Each classifier trained on 1,437 separate images from scikit-learn’s digits dataset. The images here are enlarged from 8 × 8 pixels.`,
      note:sample.answer!==expected ? "Compare the predicted digits with the handwriting." :
        result.recovered!==sample.answer ? "The model gets the sum right. The retained concepts explain only part of it." :
        "The concept contributions add up to the model’s answer."
    };
  }
  const result=item[method], vehicle=dataset==="vehicles";
  const answer=vehicle?item.answer:item.answer>0?"Yes":"No";
  const original=vehicle?item.scores[answer]:item.answer;
  const correct=vehicle?answer===item.label:(answer==="Yes")===(item.count>=2);
  const title=method.toUpperCase();
  const {correct:hits,total}=examples.cnn;
  return {
    result,answer,correct,original,name:vehicle?answer+" score":"Triangle score",
    truth:vehicle?"Label · "+item.label:item.count+" triangle"+(item.count===1?"":"s"),
    say:result.trace.writer.raw,
    caption:vehicle?`Bicycle scores ${item.scores.Bicycle} and motorcycle scores ${item.scores.Motorcycle}. The larger score wins. Here the agent describes the evidence for ${answer.toLowerCase()}.`:
      "Positive scores mean yes. Count only the triangles. The diamond is irrelevant to the task, but its color was correlated with the label in training.",
    method:vehicle?(method==="ice"?"The three ICE concepts are wheels, pedals and helmet. There is no basket concept.":"MCD retains the feature outside its three subspaces. In these drawings that residual captures the basket."):
      `${title} assigns signed terms to spatial concepts. Their names are visual guesses from reference crops. “Block” in the recorded response means one concept.`,
    evaluation:vehicle?"A fixed illustrative classifier on four drawings. The scores come from handcrafted part detectors. No accuracy estimate is implied.":
      `The CNN trained on 640 generated scenes. It answered ${hits} of ${total} test scenes correctly (${percent(hits,total)}). Each of the 128 layouts appeared with both diamond colors.`,
    note:!correct?"The prediction is wrong. Does the explanation still recover the model score?":
      Math.abs(original-result.recovered)<1e-5?"The method recovers the model score. Check the agent’s description against the evidence.":
      "The prediction is correct, but the explanation recovers a different score."
  };
}
function render(){
  const args=new URLSearchParams(location.hash.slice(1));
  if(args.has("dataset")||args.has("view")||args.has("method")){
    location.replace("index.html"+location.hash);
    return;
  }
  if($("evidence").open) $("evidence").close();
  step=Number(args.get("slide")||1)-1;
  if(!Number.isInteger(step)||!tour[step]) step=0;
  choice=tour[step].slice(0,5);
  if(args.has("pick")){
    const parts=args.get("pick").split(",");
    const [d,m,a,k,v]=parts, def=Object.hasOwn(datasetInfo,d)?datasetInfo[d]:null;
    if(def && parts.length===5 && Object.hasOwn(def.models,m) && Object.hasOwn(def.methods,a) &&
        Object.hasOwn(imagesFor(d,m),k) && v==="writer"){
      choice=parts;
      step=-1;
    }
  }
  const [dataset,model,method,input]=choice, info=datasetInfo[dataset];
  const isPaper=dataset==="nsfr", images=imagesFor(dataset,model);
  current=isPaper?nsfrExample(model,method,input):describe(choice);
  $("challengeRule").replaceChildren();
  $("intervene").replaceChildren();
  $("outputTitle").textContent="Model prediction";
  $("evidenceTitle").textContent=current.groupMode?"Sufficient groups":isPaper?"Object Shapley values":"Concept evidence";
  $("paper").href=isPaper?"#slide=1":"#slide=9";
  $("paper").textContent=isPaper?"Other examples":"NSFR examples";
  setOptions("dataset",Object.fromEntries(Object.entries(datasetInfo).map(([k,v])=>[k,v.title])),dataset);
  setOptions("model",info.models,model);
  $("model").disabled=Object.keys(info.models).length===1;
  setOptions("method",info.methods,method);
  $("question").textContent=isPaper?patterns[model].question:info.question;
  const image=key=>{const img=new Image();img.src=images[key].image;img.alt="";return img};
  const style=dataset==="sums"?"sum":"drawing";
  $("picture").className=style;
  const art=image(input);
  art.alt=isPaper?current.item.parts.map(p=>p.id+" "+p.name).join(", "):dataset==="sums"?"Handwritten "+images[input].labels.join(" plus "):
    dataset==="vehicles"?images[input].label+" drawing":
    dataset==="pairs"?input.split("-")[0]+" triangles with a "+input.split("-")[1]+" diamond":
    images[input].count+" triangles among four shapes";
  $("picture").replaceChildren(art);
  $("choices").replaceChildren(...Object.keys(images).map((key,i)=>{
    const button=document.createElement("button");
    button.className=style;
    button.setAttribute("aria-label","Show image "+(i+1));
    button.setAttribute("aria-pressed",key===input);
    button.append(image(key));
    button.onclick=()=>pick(3,key);
    return button;
  }));
  const {result,original}=current;
  const signed=dataset==="pairs"||dataset==="triangles";
  const format=signed?score:number;
  const full=Math.abs(result.recovered-original)<1e-5;
  $("signs").textContent=signed?"＋ Yes   − No":"";
  const setTerms=(hide=false)=>{
    $("terms").innerHTML=result.terms.map(t=>termRow(hide?t.name.split(" “")[0]:t.name,score(t.value))).join("")+
    (!isPaper && Math.abs(result.reference||0)>1e-5?termRow("Starting score",score(result.reference)):"");
  };
  const challenge=!!result.panels && step>=0;
  setTerms(challenge);
  $("balance").className=full?"":"gap";
  $("balance").textContent=full?"Matches the model score · "+format(original):
    "Recovered "+format(result.recovered)+" · model "+format(original);
  $("gallery").replaceChildren();
  $("reveal").hidden=!challenge;
  if(result.panels){
    const strip=new Image();
    strip.src=result.panels[0].panel;
    strip.alt="Reference crops for the largest contribution by magnitude";
    $("gallery").append("Reference crops for "+result.terms[0].name.split(" “")[0],strip);
    if(challenge){
      $("reveal").onclick=()=>{
        setTerms();
        $("response").textContent="“"+result.panels[0].label+"”";
        $("response").hidden=false;
        $("reveal").hidden=true;
        showNote();
      };
    }
  }
  $("picture").classList.toggle("compact",!!result.panels);
  $("prediction").innerHTML=`<strong>${escapeText(current.answer)}</strong><small class="${current.correct?"":"wrong"}">${current.correct?"✓":"×"} ${escapeText(current.truth)}</small>`;
  $("response").hidden=challenge;
  $("response").classList.toggle("objectSummary",isPaper);
  $("agent").textContent=challenge?"Visual agent · concept 1":current.single?"Agent · concept reader":step>=0 && tour[step-1]?.[4]==="reader"?"Agent · summary writer":"Agent explanation";
  $("response").textContent="“"+current.say.trim()+"”";
  $("response").classList.toggle("long",current.say.length>112);
  function showNote(){
    $("takeaway").innerHTML=step<0?escapeText(current.note):`<b>${tour[step][5]}</b> ${tour[step][6]}`;
  }
  if(challenge){
    $("takeaway").innerHTML="<b>What would you call Concept 1?</b> Look at the crops before revealing the name. The score is recovered exactly, but is the concept understandable?";
  } else showNote();
  $("counter").textContent=step<0?"":(step+1)+" / "+tour.length;
  $("prev").disabled=step<=0;
  $("next").textContent=step<0?"Start tour →":step===tour.length-1?"Restart ↺":"Next →";
  if(isPaper){
    showPattern(current,art,model);
    if(!current.groupMode) $("signs").textContent="Yes above "+current.threshold;
  }
  const labArgs=new URLSearchParams({dataset,method,input,coverage:100,route:images[input].route||"provided"});
  if(dataset==="vehicles") labArgs.set("target",current.answer);
  $("lab").href=(isPaper||dataset==="pairs"||dataset==="sums")?"index.html":"index.html#"+labArgs;
  document.title=info.title+" · CXAI";
}
function termRow(label,value,total=false){
  return `<div class="term ${total?"total":""}"><span>${escapeText(label)}</span><strong>${escapeText(value)}</strong></div>`;
}
function transcript(title,call){
  return `<h4>${title}</h4><small>${escapeText(call.question)}</small><div class="raw">${call.inputs.map(escapeText).join("\n")}</div><b>Response</b> · ${escapeText(call.raw)}`;
}
$("inspect").onclick=()=>{
  const {result,original,name,single}=current;
  const {trace,terms,panels,reference,recovered}=result;
  const explanation=terms.map(t=>termRow(t.name,score(t.value))).join("");
  const crops=panels?.map((b,i)=>`<h4>${escapeText(terms[i].name)}</h4><img class="crop" src="${b.panel}" alt="Reference crops">
    <small>${escapeText(b.observations?.join(" · ") || b.strip_answer || b.label)}</small>`).join("");
  $("details").innerHTML=`
    <p>${escapeText(current.caption)}</p>
    ${current.item?patternDetails(current):""}
    <div class="math">${explanation}${reference?termRow("Reference",score(reference)):""}
      ${termRow("Recovered from concepts",number(recovered),true)}
      ${termRow(name+" from the model",number(original))}</div>
    <p>${escapeText(current.method)}</p>
    ${crops?`<details><summary>Where the names came from</summary><p>${result.panels[0].strip_answer?"The visual agent saw each sheet of highlighted regions and tried to name the common shape and color. Its raw answer appears under each sheet.":"The visual agent described each crop separately. The labels below show its observations."}</p>${crops}</details>`:""}
    <details><summary>${panels?"What the language agent saw":"What the agent saw"}</summary>
      <p>Qwen3-VL 2B · recorded calls. ${current.item?(current.groupMode?"Readers receive one sufficient group each, or the absence of any such group.":"Readers receive the two largest absolute contributions, including ties within 0.001, one object each."):"Each reader sees one concept."} ${current.item?"The writer sees only reader responses. The raw score, image and label are withheld. Group evidence implies the decision.":"Neither reader nor writer sees the model’s answer, label or test image."} ${choice[0]==="pairs"?"The writer receives reader responses in order of absolute contribution. The signs specify which answer each concept favors.":""}</p>
      ${trace.readers.map((r,i)=>transcript("Reader "+(i+1),r)).join("")}
      ${single?"<p>Only this reader’s response is shown.</p>":trace.writer.question?transcript("Writer · reader responses only",trace.writer):""}</details>
    <details><summary>How the model was tested</summary><p>${escapeText(current.evaluation)}</p>
    ${current.item?'<a href="https://github.com/ml-research/nsfr/tree/e96faeba2d5ff15b9203992cbc9e977d0ff81e5b">Released model and images ↗</a> · <a href="https://arxiv.org/abs/2110.09383">NSFR paper ↗</a>':""}</details>
    <div id="action"></div>`;
  if(document.body.dataset.live){
    const button=document.createElement("button");
    button.id="rerun";button.textContent="Run the language agent again";
    const output=document.createElement("p");
    button.onclick=async()=>{
      button.disabled=true;output.textContent="Running locally…";
      try {
        const response=await fetch("/present",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({choice})});
        if(!response.ok) throw Error();
        const fresh=await response.json();
        output.textContent="Live response · "+fresh.response;
      } catch {output.textContent="The local agent could not complete this call."}
      finally {button.disabled=false}
    };
    $("action").append(button,output);
  }
  $("evidence").showModal();
  $("evidence").scrollTop=0;
};
$("evidence").onclick=event=>{
  if(event.target!==$("evidence")) return;
  const box=event.target.getBoundingClientRect();
  if(event.clientX<box.left || event.clientX>box.right || event.clientY<box.top || event.clientY>box.bottom) $("evidence").close();
};
window.addEventListener("hashchange",render);
render();
