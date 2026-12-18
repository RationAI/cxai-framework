"use strict";
const $=id=>document.getElementById(id);
const read=id=>JSON.parse($(id).textContent);
const data=read("data"), slides=read("slides");
$("data").remove();$("slides").remove();
const datasets={
 pairs:{name:"Kandinsky patterns",question:"Triangle color matching",
   models:{balanced:"CNN A",biased:"CNN B"},
   methods:{cbm:"Concept bottleneck",ice:"ICE"},inputs:Object.keys(data.pairs.images)},
 words:{name:"Sentence prefixes",question:"Which word comes next, cup or pot?",
   models:{toy:"Toy next-word model"},
   methods:{axbench:"AxBench, two concepts",direction:"AxBench with direction","cbllm-gen":"CB-LLM, two concepts"},
   inputs:["into","from","water"]},
 vehicles:{name:"Vehicle drawings",question:"Is this a bicycle or a motorcycle?",
   models:{parts:"Vehicle Classifier"},methods:Object.fromEntries(Object.entries(data.vehicleMethods).map(([id,m])=>[id,m.name])),inputs:Object.keys(data.vehicles)},
 digits:{name:"Handwritten digits",question:"What is the sum of these digits?",
   models:{cnn:"Convolutional network",linear:"Linear classifier"},
   methods:{cbm:"Concept bottleneck",ice:"ICE"},inputs:Object.keys(data.digits.images)}
};
const route=[
 ["pairs/balanced/cbm/purple","What should make the answer change?"],
 ["pairs/biased/cbm/red-orange","New layout, new classifier. Same rule?"],
 ["pairs/biased/cbm/red-purple","Why did changing the diamond flip the answer?"],
 ["pairs/biased/ice/red-purple","Does ICE explain why CNN B said No?"],
 ["pairs/balanced/ice/purple","Back to example 1. What did ICE leave out?"]
];
const stops=route.map(([path])=>path);
const titles=["Agentic Framework for Concept-Based Explanation","Recap of the original idea","What the user sees","How LLEXICORP interpreted the fifth concept","LLEXICORP's summary","Where we left off","A common framework for concept explanations","What the framework lets us do","Demo with Kandinsky patterns","Conclusion and future work"];
const lastSlide=titles.length, demoSlide=9, conclusionSlide=demoSlide+1;
let current, page;
function node(tag,text="",cls=""){
 const n=document.createElement(tag); n.textContent=text; n.className=cls; return n;
}
function picture(src,alt){
 const img=node("img");img.src=src;img.alt=alt;return img;
}
function number(v,sign=false){
 const s=Math.abs(v).toFixed(3).replace(/\.000$/,"");
 return (v< -1e-8?"−":sign&&v>1e-8?"+":"")+s;
}
function options(id,values,selected){
 $(id).replaceChildren(...Object.entries(values).map(([v,label])=>new Option(label,v,false,v===selected)));
}
function vehicleOptions(selected){
 const groups=[true,false].map(shared=>{
   const group=node("optgroup");
   group.label=shared?"Same classifier":"Method-specific classifiers";
   for(const [id,m] of Object.entries(data.vehicleMethods)){
     if(m.shared===shared)group.append(new Option(m.name,id,false,id===selected));
   }
   return group;
 });
 $("method").replaceChildren(...groups);
}
function parse(path){
 const [set,model,method,input]=path.split("/");
 const d=datasets[set];
 if(!Object.hasOwn(datasets,set)||!Object.hasOwn(d.models,model)||!Object.hasOwn(d.methods,method)||!d.inputs.includes(input))return parse(stops[0]);
 return {set,model,method,input,d,path:[set,model,method,input].join("/")};
}
function go(path){location.hash="demo/"+path}
function datasetChange(){
 const set=$("dataset").value,d=datasets[set];
 go([set,Object.keys(d.models)[0],Object.keys(d.methods)[0],d.inputs[0]].join("/"));
}
$("dataset").onchange=datasetChange;
for(const field of ["model","method"]){
 $(field).onchange=()=>go([current.set,$("model").value,$("method").value,current.input].join("/"));
}
function imageFor(set,input){
 if(set==="vehicles")return data.vehicles[input].image;
 const src=data[set].images[input];
 return set==="pairs"?src:src.image;
}
function inputLabel(set,key){
 if(set==="pairs")return data.pairs.labels[key];
 if(set==="words")return {into:"Tea into",from:"Tea from",water:"Water into"}[key];
 return "Example "+(datasets[set].inputs.indexOf(key)+1);
}
function vehicleSummary(item){
 const list=parts=>new Intl.ListFormat("en").format(parts);
 if(item.reference===null){
   const lowest=item.terms.filter(t=>Math.abs(t.value-item.recovered)<1e-9);
   return "The lowest rule value sets the score. "+list(lowest.map(t=>t.name))+
     (lowest.length>1?" share":" has")+" the minimum of "+number(item.recovered)+".";
 }
 const terms=item.terms.filter(t=>Math.abs(t.value)>1e-8).sort((a,b)=>Math.abs(b.value)-Math.abs(a.value));
 const sentences=[];
 for(const sign of [1,-1]){
   const group=terms.filter(t=>sign*t.value>0).map(t=>t.name+" ("+number(t.value,true)+")");
   if(group.length)sentences.push("The score "+(sign===1?"rises":"falls")+" with "+list(group)+".");
 }
 const start=Math.abs(item.reference)>1e-8?"With a starting value of "+number(item.reference)+", the":"The";
 sentences.push(start+" concepts recover "+number(item.recovered)+".");
 return sentences.join(" ");
}
function getCase(state){
 const {set,input,model,method}=state;
 if(set==="pairs"){
   const c=data.pairs.cases[[model,method,input].join("-")];
   const trace=c.full;
   const summary=trace?undefined:"ICE found no contributing concepts in this image. The agent received no evidence, so it did not generate an explanation.";
   return {answer:c.score>0?"Yes":"No",score:"Yes logit "+number(c.score,true),truth:"Correct answer: "+(c.matches?"Yes":"No"),trace,summary,
    original:[c.score],terms:c.terms.map((t,i)=>({name:trace.readers[i].name,values:[t.value],mask:t.mask,key:t.key})),
    bias:c.bias,labels:["Yes logit"],rule:"Positive contributions favor Yes. Negative contributions favor No. Add them to the starting logit to recover the method’s Yes logit. The triangle pair contributes once."};
 }
 if(set==="words"){
   const row=data.words[input],item=row[method],t=item.trace;
   const trace={live:t.live,readers:t.stages.map(r=>({...r,question:t.reader})),writer:{inputs:t.stages.map(r=>r.raw),question:t.writer,raw:t.summary}};
   return {answer:row.scores[0]>row.scores[1]?"Cup":"Pot",score:"Cup "+row.scores[0]+"   /   Pot "+row.scores[1],
     truth:"First option: cup. Second option: pot.",trace,original:row.scores,terms:item.blocks,bias:0,labels:["Cup","Pot"],
     rule:"The higher score wins. Each reader sees the peak token and the two contributions. The writer sees only reader replies."};
 }
 if(set==="vehicles"){
   const row=data.vehicles[input],item=row[method],meta=data.vehicleMethods[method];
   const tie=Math.abs(item.scores.Bicycle-item.scores.Motorcycle)<1e-9;
   return {item,meta,tie,answer:tie?"Tie":item.answer,score:meta.score+" "+number(item.scores[item.answer]),
      truth:"Correct answer: "+row.label,trace:item.trace,summary:item.trace?.writer.raw??vehicleSummary(item)};
 }
 const row=data.digits.models[model].samples[input],item=row[method];
 return {answer:row.answer,score:"Predicted sum",truth:"Correct answer: "+data.digits.images[input].labels.reduce((a,b)=>a+b),
   original:[row.answer],terms:item.terms.map(t=>({name:t.name,values:[t.value]})),
   bias:item.reference||0,trace:item.trace,labels:["Sum"],
   rule:"Each digit contributes its value. A missing term means the method did not supply that digit to the reader."};
}
function showCase(path){
 if(document.activeElement.tagName==="SELECT")document.activeElement.blur();
 current=parse(path);
 const {set,model,method,input,d}=current;
 const c=getCase(current);
 $("lab").dataset.dataset=set;
 options("dataset",Object.fromEntries(Object.entries(datasets).map(([k,v])=>[k,v.name])),set);
 options("model",d.models,model);
 if(set==="vehicles")vehicleOptions(method);
 else options("method",d.methods,method);
 $("model").disabled=Object.keys(d.models).length===1;
 $("question").textContent=d.question;
 $("vehicle-task").hidden=set!=="vehicles";
 if(set==="vehicles"){
   $("vehicle-task").textContent=method==="hu-mcd"?"HU-MCD scores the left half of this drawing with the right half masked.":
     c.meta.shared?"ICE, MCD, TCAV, CRP and CBM logits explain the same classifier.":c.meta.name+" uses its own illustrative classifier. Changing the method can change the prediction.";
   if(c.tie)$("vehicle-task").textContent+=" Both classes tie. The explanation shows the bicycle score.";
 }
 $("digit-task").hidden=set!=="digits";
 $("pattern").hidden=$("threshold").hidden=set!=="pairs";
 document.title=d.question+" | RationAI";
 if(set==="words"){
   const str=data.words[input].tokens.join(" ");
   $("stimulus").replaceChildren(node("p",str[0].toUpperCase()+str.slice(1)+" …","sentence"));
 }else $("stimulus").replaceChildren(picture(imageFor(set,input),inputLabel(set,input)));
 options("inputs",Object.fromEntries(d.inputs.map(k=>[k,inputLabel(set,k)])),input);
 $("inputs").onchange=()=>go([set,model,method,$("inputs").value].join("/"));
 for(const id of ["answer","score","truth"])$(id).textContent=c[id];
 $("response").textContent=c.summary??c.trace.writer.raw;
 $("report").querySelectorAll(".eyebrow")[1].textContent=c.trace?"Agent explanation":set==="pairs"?"No agent explanation":"Computed concept summary";
 const i=stops.indexOf(current.path);
 $("before").disabled=i===0;
 $("counter").textContent=i<0?"":route[i][1]+"  ·  "+(i+1)+" / "+stops.length;
 $("after").textContent=i<0?"Start examples →":i===stops.length-1?"Conclusion →":"Next example →";
 $("finish").href=(slides.length?"":"meeting.html")+"#"+conclusionSlide;
}
function render(){
 $("detail").close();
 const h=location.hash.slice(1);
 page=slides.length&&!h.startsWith("demo")?Number(h)||1:0;
 if(page&&(!Number.isInteger(page)||page<1||page>lastSlide))page=1;
 $("deck").hidden=!page;$("lab").hidden=!!page;
 if(page){
   $("slide").src=slides[page-1];$("slide").alt=titles[page-1];
   $("play").hidden=page!==demoSlide;
   $("advance").setAttribute("aria-label",page===demoSlide?"Launch demonstration":page===lastSlide?"Restart slides":"Next slide");
   document.title=titles[page-1]+" | RationAI";
 }else showCase(h.startsWith("demo/")?h.slice(5):stops[0]);
 window.scrollTo(0,0);
}
function move(step){
 if(page){
   if(page===demoSlide&&step>0)go(stops[0]);
   else if(page===conclusionSlide&&step<0)go(stops.at(-1));
   else location.hash=page===lastSlide&&step>0?1:Math.max(1,page+step);
 }else{
   const i=stops.indexOf(current.path);
   if(i===stops.length-1&&step>0)$("finish").click();
   else if(i===0&&step<0&&slides.length)location.hash=demoSlide;
   else go(stops[Math.max(0,i+step)]);
 }
}
$("prev").onclick=$("before").onclick=()=>move(-1);
$("advance").onclick=$("after").onclick=$("play").onclick=()=>move(1);
window.addEventListener("keydown",event=>{
 if($("detail").open||event.target.tagName==="SELECT"||event.metaKey||event.ctrlKey||event.altKey)return;
 const key=event.key;
 if(!page&&/^[1-9]$/.test(key)&&Number(key)<=stops.length)go(stops[Number(key)-1]);
 else if(key==="Escape"&&!page&&slides.length)location.hash=conclusionSlide;
 else if(key.toLowerCase()==="e"&&!page)$("inspect").click();
 else if(key==="Home"&&slides.length)location.hash=1;
 else if(key==="End"&&slides.length)location.hash=lastSlide;
 else if(key==="ArrowRight"||key==="PageDown"||key==="ArrowLeft"||key==="PageUp"||key===" "){
    if(key===" "&&event.target.tagName==="BUTTON")return;
    event.preventDefault();move(["ArrowLeft","PageUp"].includes(key)?-1:1);
 }
});
const help={
 pairs:[
  "Each image contains two triangles, an orange or purple diamond and a green circle. Each shape can occupy any of the four cells, one shape per cell. Sizes and positions within cells vary slightly. Only the triangle colors determine the answer. Two red or two blue triangles give Yes. One of each gives No.",
  "A convolutional network detects shapes in four tiles. Two classifiers use the same detections. CNN A saw both diamond colors equally often for each label. For CNN B, orange always accompanied a match and purple a mismatch during training.",
  "The concept bottleneck exposes five features. Invertible Concept-based Explanations (ICE) learns three from matching examples with orange diamonds. It has no feature for a purple diamond or a mixed pair."],
 words:[
  "The toy predictor ranks two possible next words. Neither continuation is designated as ground truth.",
  "The model remembers the action, the beverage and the preposition. It assigns opposite effects to “into” and “from”. This is a fixed illustrative model.",
  "The two-concept AxBench and CB-LLM examples report Pouring and Beverage. We add a Direction probe in the three-concept version of AxBench. The scoring rules are extensions for this demonstration."],
 vehicles:[
  "Classify each drawing as a bicycle or a motorcycle.",
  "The first group uses a shared model that gives bicycles points for wheels and a basket. Other methods use their own illustrative parameters. Compare scores only within the same model.",
  "All examples use supplied concept names. The five methods in the first group have recorded agent replies. Other methods show summaries computed directly from their extended concept outputs. A pattern can mix several parts."],
 digits:[
  "Read two handwritten digits and add their values. The test pairs come from the scikit-learn digits dataset.",
  "The convolutional and linear classifiers each predict one digit at a time. Both trained on the same 1,437 digits.",
  "The bottleneck exposes both predicted digits. ICE retains a smaller dictionary of digit and side combinations. The reader receives only the contributions the method reports."]
};
function open(title){
 $("heading").textContent=title;
 $("body").replaceChildren();
 $("detail").showModal();$("detail").scrollTop=0;
 return $("body");
}
$("context").onclick=()=>{
 const body=open(current.d.name);
 help[current.set].forEach((text,i)=>body.append(node("h3",["Task","Model","Explanation methods"][i]),node("p",text)));
 body.append(node("p","These are selected examples and recorded agent calls. They illustrate possible behavior. They do not measure its frequency.","supplement"));
};
function fold(title,content){
 const entry=node("details");entry.append(node("summary",title),node("p",content));return entry;
}
function traceRow(panel,content){
 const line=node("div","","trace");line.append(panel,content);return line;
}
function maskPanel(mask,input){
 const panel=node("div","","tiles");
 panel.style.backgroundImage="url("+imageFor("pairs",input)+")";
 for(const value of mask.flat())panel.append(node("span","",value?"on":"off"));
 return panel;
}
function evidenceTable(headings,rows){
 const table=node("table");
 for(const [i,cells] of [headings,...rows].entries()){
   const tr=node("tr");
   for(const value of cells)tr.append(node(i?"td":"th",value));
   table.append(tr);
 }
 return table;
}
function modelChecks(){
 const {model,input,d}=current;
 const checks=data.pairs.checks,stats=data.pairs.stats[model];
 const other=data.pairs.swaps[input];
 const cases=[...checks[input],checks[other][0]];
 const edits=[...checks[input].map(test=>test.edit),"Diamond turns "+other.split("-").at(-1)];
 const panel=fold("What changes the decision?","Only a change in triangle color should flip the answer. These model tests were hidden from the agents.");
 const table=evidenceTable(["Image edit","Detected pair","Rule",d.models[model],"Yes logit"],cases.map((test,i)=>{
   const score=test.scores[model];
   return [edits[i],test.pair,test.matches?"Yes":"No",score>0?"Yes":"No",number(score,true)];
 }));
 table.className="checks";
 cases.forEach((test,i)=>{
   if((test.scores[model]>0)!==test.matches)table.rows[i+1].cells[3].className="mismatch";
 });
 panel.append(table,node("p","Changing only the diamond flipped the decision in "+stats.flips+" of "+stats.layouts+" held-out layouts. "+d.models[model]+" classified "+stats.correct+" of "+stats.total+" images correctly."));
 return panel;
}
function pairEvidence(body,c){
 const {model,method,input,d}=current;
 const total=c.trace?.total??c.bias,score=c.original[0],gap=score-total;
 if(method==="ice"){
   const baseline=data.pairs.cases[model+"-cbm-"+input];
   const rows=baseline.terms.map((t,i)=>{
     const match=c.terms.find(term=>term.key===t.key);
     return [baseline.full.readers[i].name,number(t.value,true),match?number(match.values[0],true):"Missing"];
   });
   rows.push(["Starting logit",number(baseline.bias),number(c.bias)],
             ["Recovered Yes logit",number(baseline.full.total,true),number(total,true)]);
   body.append(evidenceTable(["Concept","Bottleneck","ICE"],rows),
     node("p","Both methods explain the same image and model. ICE learned from matching pairs with orange diamonds. It has no concept for a mixed pair or a purple diamond.","supplement"));
 }else{
   const rows=c.terms.map(t=>{
     const v=t.values[0],share=t.mask.flat().reduce((s,x)=>s+x,0);
     return [t.name,v>0?"Yes":"No",(100*share).toFixed(1)+"%",number(v,true)];
   });
   rows.push(["Starting logit","","",number(c.bias)],["Recovered Yes logit","","",number(total,true)]);
   const table=evidenceTable(["Concept","Favors","Share","Contribution"],rows);
   table.rows[0].cells[3].replaceChildren(node("span","Contribution","wide"),node("span","Logit","small"));
   body.append(table,
     node("p","Share measures each concept’s fraction of the total absolute contribution. The two triangles contribute once as a pair.","supplement"));
 }
 const comparison=node("p","","balance");
 comparison.append(node("b",d.models[model]+" Yes logit "+number(score,true)),document.createElement("br"),
   !c.trace?"Both concepts are missing. Only the starting logit remains. No reader or writer ran.":
   Math.abs(gap)<1e-6?"The contributions and starting logit match the model score.":
    "ICE leaves out "+number(gap,true)+". "+((total>0)===(score>0)?"Both scores favor the same answer.":"ICE favors "+(total>0?"Yes":"No")+" while the model predicts "+c.answer+"."));
 body.append(comparison,modelChecks());
 if(!c.trace)return;
 const naming=fold("How were the concepts named?","The naming agent saw three reference examples per concept, cropped to the most active tiles. It named the shape and colors. The number of active tiles determines whether the label describes a pair.");
 for(const t of c.terms){
   const ref=data.pairs.refs[t.key],text=node("div");
   text.append(node("b",t.name),node("p",c.trace.names?.[t.key]??ref.raw),fold("Naming prompt and masks",ref.question+"\n"+ref.masks.map((m,i)=>"Image "+ref.indices[i]+"   "+JSON.stringify(m)).join("\n")));
   naming.append(traceRow(picture(ref.image,"Reference crops for "+t.name),text));
 }
 body.append(naming);
}
function vehicleEvidence(body,c){
 const {item,meta,tie}=c,logic=item.reference===null;
 const rows=item.terms.map(t=>[t.name,number(t.presence),number(t.value,!logic)]);
 if(!logic)rows.push(["Starting score","",number(item.reference)]);
 rows.push(["Recovered score","",number(item.recovered)],["Model score","",number(item.scores[item.answer])]);
 body.append(node("h3",meta.name+" · "+item.answer+" · "+meta.score.toLowerCase()),
   evidenceTable(["Concept","Presence",logic?"Rule value":"Contribution"],rows),
   node("p",logic?"The lowest gated truth value determines the score.":"Add the signed contributions to the starting score. Values are rounded after calculation.","supplement"),
   node("p","Bicycle "+number(item.scores.Bicycle)+" · Motorcycle "+number(item.scores.Motorcycle)+(tie?" · Tied scores":""),"balance"));
 const notes=[item.added?"The framework adds attribution or score recovery to this example.":"This example already supplies the scoring rule."];
 if(!meta.shared)notes.push("Pattern names describe the main features used in this toy configuration. Several parts can contribute to one pattern.");
 if(c.trace)notes.push("The readers received the concept names, signed values and any listed locations.");
 else notes.push("The summary uses the displayed concept values directly.");
 body.append(node("p",notes.join(" "),"supplement"));
}
function addEvidence(body,c){
 if(current.set==="pairs"){
   pairEvidence(body,c);
   if(!c.trace)return;
 }
 else if(current.set==="vehicles"){
   vehicleEvidence(body,c);
   if(!c.trace)return;
 }
 else{
   const sums=c.original.map(()=>c.bias);
   const rows=c.terms.map(t=>[t.name+(t.token?" (“"+t.token+"”)":""),...t.values.map((v,i)=>{sums[i]+=v;return number(v,true)})]);
   rows.push(["Starting score",...sums.map(()=>number(c.bias))],
             ["Recovered score",...sums.map(v=>number(v))],
             ["Original model",...c.original.map(v=>number(v))]);
   body.append(evidenceTable(["Concept",...c.labels],rows),node("p",c.rule,"supplement"));
 }
 body.append(node("h3","What the readers reported"));
 if(current.set==="pairs")body.append(node("p","Each reader received one concept’s name, relevance by tile and signed contribution. The highlights show the tiles described to the reader.","supplement"));
 for(const [i,r] of c.trace.readers.entries()){
   const text=node("div");
   text.append(node("p",r.raw),fold("Reader input and prompt",[...r.inputs,r.question].join("\n")));
   body.append(c.terms?.[i]?.mask?traceRow(maskPanel(c.terms[i].mask,current.input),text):text);
 }
 const w=c.trace.writer;
 if(w.question)body.append(node("h3","What the writer said"),node("blockquote",w.raw),fold("Writer input and prompt",[...w.inputs,w.question].join("\n")));
 body.append(node("p",(c.trace.live?"Live calls. ":"Recorded calls. ")+"The agents received only concept evidence, instructions and previous replies. The original prediction is shown here for comparison.","supplement"));
}
async function rerun(state,full){
 const {set,input,model,method}=state;
 let endpoint,body;
 if(set==="pairs"){
   endpoint="/talk-agent";body={case:[model,method,input].join("-"),mode:"full",fresh:full};
 }else if(set==="vehicles"){
   endpoint="/vehicle-agent";body={method,input};
 }else if(set==="words"){
   endpoint="/verbalize";body={method:method==="direction"?"axbench":method,input,direction:method==="direction",version:1,target:"compare"};
 }else{
   endpoint="/present";body={choice:["sums",model,method,input,getCase(state).trace.writer.question?"writer":"reader"]};
 }
 const res=await fetch(endpoint,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
 if(!res.ok)throw Error();
 const reply=await res.json();
 const trace=reply.trace;
 trace.live=true;
 if(set==="vehicles")data.vehicles[input][method].trace=trace;
 else if(set==="words")data.words[input][method].trace=trace;
 else if(set==="digits")data.digits.models[model].samples[input][method].trace=trace;
 else{
   trace.names=reply.names;
   data.pairs.cases[[model,method,input].join("-")].full=trace;
 }
}
function inspectEvidence(){
 const body=open("Evidence behind the explanation");
 addEvidence(body,getCase(current));
 if(!document.body.dataset.live||(current.set==="pairs"&&!getCase(current).trace))return;
 const result=node("div"),buttons=node("div");
 function addButton(label,full){
   const b=node("button",label);buttons.append(b);
   b.onclick=async()=>{
     for(const btn of buttons.children)btn.disabled=true;
     result.textContent="Running locally…";
     try{
       const state=current;
       await rerun(state,full);
       if(state.path!==current.path)return;
       const next=getCase(current);
       $("response").textContent=next.trace.writer.raw;
       $("report").querySelectorAll(".eyebrow")[1].textContent="Agent explanation";
       if(b.isConnected&&$("detail").open){
         $("detail").close();
         inspectEvidence();
       }
     }
     catch{result.textContent="Could not run the local model."}
     finally{for(const btn of buttons.children)btn.disabled=false}
   };
 }
 addButton(getCase(current).trace?"Rerun language calls":"Run local agent",false);
 if(current.set==="pairs"&&document.body.dataset.vision)addButton("Rerun naming too",true);
 body.append(buttons,result);
}
$("inspect").onclick=inspectEvidence;
window.addEventListener("hashchange",render);
render();
