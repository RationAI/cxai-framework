"use strict";
const $=id=>document.getElementById(id);
const read=id=>JSON.parse($(id).textContent);
const data=read("data"), slides=read("slides");
$("data").remove();$("slides").remove();
const datasets={
 pairs:{name:"Kandinsky patterns",question:"Triangle color matching",
   models:{balanced:"Good model",biased:"Bad model"},
   methods:{ice5:"ICE (k = 5)",ice3:"ICE (k = 3)",ice5grouped:"ICE (k = 5, grouped)"},inputs:Object.keys(data.pairs.images)},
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
 ["pairs/balanced/ice5/purple","What supports Yes?"],
 ["pairs/balanced/ice5/split-orange","What supports No?"],
 ["pairs/biased/ice5/red-orange","Right answer. What did the model rely on?"],
 ["pairs/biased/ice5/red-purple","Why did changing the diamond flip the answer?"],
 ["pairs/biased/ice3/red-purple","With k = 3, does ICE still explain the No?"],
 ["pairs/balanced/ice3/purple","Back to example 1. What changes at k = 3?"],
 ["pairs/balanced/ice5/mixed-orange","Would you trust this explanation?"],
 ["pairs/balanced/ice5grouped/purple","Does the concept name fit the image?"]
];
const stops=route.map(([path])=>path);
const titles=["Agentic Framework for Concept-Based Explanation","Recap of the original idea","What the user sees","How LLEXICORP interpreted the fifth concept","LLEXICORP's summary","Where we left off","A common framework for concept explanations","What the framework lets us do","Demo of the revised framework","Conclusion and future work"];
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
function getCase(state){
 const {set,input,model,method}=state;
 if(set==="pairs"){
   const c=data.pairs.cases[[model,method,input].join("-")];
   const trace=c.trace;
   const summary=trace?undefined:"ICE found no contributing concepts in this image. The agent received no evidence, so it did not generate an explanation.";
   return {answer:c.score>0?"Yes":"No",score:"Yes logit "+number(c.score,true),truth:"Correct answer: "+(c.matches?"Yes":"No"),trace,summary,
    original:[c.score],terms:c.terms.map((t,i)=>({name:trace.readers[i].name,values:[t.value],mask:t.mask,key:t.key})),
    bias:c.bias,labels:["Yes logit"],rule:"Positive contributions favor Yes. Negative contributions favor No. Add them to the starting logit to recover the method’s Yes logit. The triangle pair contributes once."};
 }
 if(set==="words"){
   const row=data.words[input],item=row[method],trace=item.trace;
   return {answer:row.scores[0]>row.scores[1]?"Cup":"Pot",score:"Cup "+row.scores[0]+"   /   Pot "+row.scores[1],
     truth:"First option: cup. Second option: pot.",trace,original:row.scores,terms:item.blocks,bias:0,labels:["Cup","Pot"],
     rule:"The higher score wins. Each reader sees the peak token and the two contributions. The writer gets the reader reports, scoring rule and recovered scores."};
 }
 if(set==="vehicles"){
   const row=data.vehicles[input],item=row[method],meta=data.vehicleMethods[method];
   const tie=Math.abs(item.scores.Bicycle-item.scores.Motorcycle)<1e-9;
   return {item,meta,tie,answer:tie?"Tie":item.answer,score:meta.score+" "+number(item.scores[item.answer]),
      truth:"Correct answer: "+row.label,trace:item.trace};
 }
 const row=data.digits.models[model].samples[input],item=row[method];
 return {answer:row.answer,score:"Predicted sum",truth:"Correct answer: "+data.digits.images[input].labels.reduce((a,b)=>a+b),
   original:[row.answer],terms:item.terms.map(t=>({name:t.name,values:[t.value]})),
   bias:item.reference||0,trace:item.trace,labels:["Sum"],
   rule:"Each digit contributes its value. A missing term means the method did not supply that digit to the reader."};
}
function displayResponse(c){
 $("response").textContent=c.trace?writerParagraph(c.trace.writer):c.summary;
 $("report").querySelectorAll(".eyebrow")[1].textContent=c.trace?"Agent explanation · formatted":"No agent explanation";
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
 $("model-tests").hidden=$("pattern").hidden=$("threshold").hidden=set!=="pairs";
 document.title=d.question+" | RationAI";
 if(set==="words"){
   const str=data.words[input].tokens.join(" ");
   $("stimulus").replaceChildren(node("p",str[0].toUpperCase()+str.slice(1)+" …","sentence"));
 }else $("stimulus").replaceChildren(picture(imageFor(set,input),inputLabel(set,input)));
 options("inputs",Object.fromEntries(d.inputs.map(k=>[k,inputLabel(set,k)])),input);
 $("inputs").onchange=()=>go([set,model,method,$("inputs").value].join("/"));
 for(const id of ["answer","score","truth"])$(id).textContent=c[id];
 displayResponse(c);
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
 else if(key.toLowerCase()==="m"&&!page&&!$("model-tests").hidden)$("model-tests").click();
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
  "A convolutional network detects shapes in four tiles. Two classifiers use the same detections. The good model saw both diamond colors equally often for each label. The bad model saw orange only with matching triangles and purple only with mismatches. On 512 held-out images, the good model got 512 right and the bad model got 256 right.",
  "ICE explains the Yes logit using a dictionary of k concepts. Both fits use the same 320 training images. With k = 5, ICE captures all five features. With k = 3, it keeps the three most frequent ones and misses mixed pairs and purple diamonds. The grouped view combines the two matching-pair concepts after fitting ICE with k = 5."],
 words:[
  "The toy predictor ranks two possible next words. Neither continuation is designated as ground truth.",
  "The model remembers the action, the beverage and the preposition. It assigns opposite effects to “into” and “from”. This is a fixed illustrative model.",
  "The two-concept AxBench and CB-LLM examples report Pouring and Beverage. We add a Direction probe in the three-concept version of AxBench. The scoring rules are extensions for this demonstration."],
 vehicles:[
  "Classify each drawing as a bicycle or a motorcycle.",
  "The first group uses a shared model that gives bicycles points for wheels and a basket. Other methods use their own illustrative parameters. Compare scores only within the same model.",
  "Vehicle examples use supplied concept names. A pattern can combine several vehicle parts. Each agent explains a single score without seeing which class won."],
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
 body.append(node("p","All datasets use the same reader and writer instructions. The concept evidence and scoring rule vary. These selected examples illustrate possible behavior, without measuring its frequency.","supplement"));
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
   for(const value of cells){
     const cell=node(i?"td":"th");
     cell.append(value);tr.append(cell);
   }
   table.append(tr);
 }
 return table;
}
$("model-tests").onclick=()=>{
 const body=open("Model tests");
 const panel=node("section","","evidence");
 body.append(panel);
 const {model,input,d}=current;
 const checks=data.pairs.checks,stats=data.pairs.stats[model];
 const other=data.pairs.swaps[input];
 const cases=[...checks[input],checks[other][0]];
 const edits=[...checks[input].map(test=>test.edit),"Diamond turns "+other.split("-").at(-1)];
 const table=evidenceTable(["Image edit","Detected pair","Rule",d.models[model],"Yes logit"],cases.map((test,i)=>{
   const score=test.scores[model];
   return [edits[i],test.pair,test.matches?"Yes":"No",score>0?"Yes":"No",number(score,true)];
 }));
 table.className="checks";
 cases.forEach((test,i)=>{
   const cells=table.rows[i+1].cells;
   const edit=node("div","","concept");
   edit.append(picture(test.image,""),node("span",edits[i]));
   cells[0].replaceChildren(edit);
   if((test.scores[model]>0)!==test.matches)cells[3].className="mismatch";
 });
 $("heading").append(node("span",d.models[model],"context"));
 panel.append(node("h3","What changes the decision?"),
   node("p","Each test changes the color of one shape. Only the triangles matter for the task. The agent never sees these tests.","supplement"),
   table,node("p","Changing only the diamond flipped "+stats.flips+" of "+stats.layouts+" decisions. The "+d.models[model].toLowerCase()+" classified "+stats.correct+" of "+stats.total+" held-out images correctly.","balance"));
};
function comparePairNames(panel,c){
 const comparison=node("div","","pair-names");
 const names={...data.pairs.pairNames};
 for(const [key,meaning] of [["5","Same color"],["2","Different colors"]]){
   const active=c.terms.find(t=>t.key===key);
   if(active)names[key]=active.name;
   const group=node("div");
   group.append(node("strong",meaning),picture(data.pairs.refs[key].image,meaning+" · three training pairs"),
     node("span",names[key]));
   comparison.append(group);
 }
 panel.append(node("h3","What do the two detectors recognize?"),comparison,
   node("p",names["5"]===names["2"]?
     "Each row shows one training pair. Combining color names across examples gives both detectors the same label, even though they recognize opposite conditions.":
     "Each row is one example. Compare the colors within each pair with the name below it.","supplement"));
}
function pairEvidence(panel,c){
 const {model,method,input}=current;
 const reduced=method==="ice3",grouped=method==="ice5grouped";
 const total=c.trace?.totals[0]??c.bias,score=c.original[0],gap=score-total;
 const baseline=data.pairs.cases[[model,grouped?method:"ice5",input].join("-")];
 const rows=baseline.terms.map((base,i)=>{
   const t=c.terms.find(term=>term.key===base.key);
   const name=t?.name??baseline.trace.readers[i].name;
   const concept=node("div","","concept");
   const mask=maskPanel(base.mask,input);
   mask.setAttribute("role","img");
   mask.setAttribute("aria-label",["top left","top right","bottom left","bottom right"].filter((_,j)=>base.mask.flat()[j]).join(" and "));
   concept.append(mask,node("span",name));
   if(reduced)return [concept,number(base.value,true),t?number(t.values[0],true):node("span","Missing","missing")];
   const share=t.mask.flat().reduce((s,x)=>s+x,0);
   return [concept,t.values[0]>0?"Yes":"No",(100*share).toFixed(1)+"%",number(t.values[0],true)];
 });
 if(c.bias||baseline.bias)rows.push(reduced?["Starting logit",number(baseline.bias),number(c.bias)]:["Starting logit","","",number(c.bias)]);
 rows.push(reduced?["Yes logit",number(baseline.trace.totals[0],true),number(total,true)]:["Total","","",number(total,true)]);
 const table=evidenceTable(reduced?["Concept","ICE (k = 5)","ICE (k = 3)"]:[grouped?"Assigned name":"Concept","Favors","Share","Yes logit"],rows);
 table.className="contributions";
 const same=Math.abs(gap)<1e-6;
 const outcome=!c.trace?"At k = 3, ICE captures neither active feature. The agent received no evidence.":
   same?"The concepts recover the model’s score exactly.":
   (total>0)===(score>0)?"With k = 3, ICE leaves out "+number(gap,true)+". Both scores still favor "+c.answer+".":
   "With k = 3, ICE favors "+(total>0?"Yes":"No")+", but the model predicts "+c.answer+".";
 if(grouped)comparePairNames(panel,c);
 panel.append(table,node("p",outcome,"balance"));
 const details=fold("How to read the scores",c.rule+" The starting logit is "+number(c.bias)+".");
 const {samples,counts}=data.pairs.fit;
 details.append(node("p",reduced?
   "Only the k = 3 contributions reach the agent. The k = 5 column shows what the smaller dictionary omits.":
   "Share is the absolute contribution divided by the sum of all absolute contributions. It measures the size of the effect in either direction."));
 if(grouped)details.append(node("p","This view adds the red-pair and blue-pair contributions before naming the combined concept. The fitted dictionary still has five concepts."));
 details.append(node("p",`Both ICE fits use the same ${samples} training images. Each image activates one triangle pair and one diamond. With these features, keeping the k most frequent types minimizes reconstruction error.`),
   evidenceTable(["Feature","Images","k = 5","k = 3"],["Red pair","Blue pair","Mixed pair","Orange diamond","Purple diamond"].map((label,i)=>
     [label,counts[i],...[5,3].map(k=>data.pairs.fit.axes[k].includes(i)?"Kept":"Omitted")])));
 panel.append(details);
}
function namingEvidence(c){
 const naming=fold("How were the concepts named?","The naming agent saw three reference examples per concept. We combine repeated shape labels into one name with all the colors it listed. Two active tiles add the word “pair”.");
 for(const t of c.terms){
   const ref=data.pairs.refs[t.key],text=node("div");
   text.append(node("b",t.name),node("p",c.trace.names?.[t.key]??ref.raw),fold("Naming prompt and masks",ref.question+"\n"+ref.masks.map((m,i)=>"Image "+ref.indices[i]+"   "+JSON.stringify(m)).join("\n")));
   naming.append(traceRow(picture(ref.image,"Reference crops for "+t.name),text));
 }
 return naming;
}
function vehicleEvidence(panel,c){
 const {item,meta,tie}=c,logic=item.reference===null;
 const rows=item.terms.map(t=>[t.name,number(t.presence),number(t.value,!logic)]);
 if(!logic&&item.reference)rows.push(["Starting score","",number(item.reference)]);
 rows.push(["Recovered score","",number(item.recovered)],["Model score","",number(item.scores[item.answer])]);
 const details=fold("How to read the scores",logic?"The lowest gated truth value determines the score.":
    "Add the signed contributions to the starting score of "+number(item.reference)+". Values are rounded after calculation.");
 const notes=[item.added?"The framework adds attribution or score recovery to this example.":"This example already supplies the scoring rule."];
 if(!meta.shared)notes.push("A pattern can combine several parts of a vehicle.");
 notes.push("Readers see the supplied names, contributions or rule values, and any locations. Additive terms of zero are skipped.");
 details.append(node("p",notes.join(" ")));
 panel.append(node("h3",item.answer+" · "+meta.score),
   evidenceTable(["Concept","Presence",logic?"Rule value":"Contribution"],rows),
   node("p","Bicycle "+number(item.scores.Bicycle)+" · Motorcycle "+number(item.scores.Motorcycle)+(tie?" · Tied scores":""),"balance"),details);
}
function conceptEvidence(panel,c){
 if(current.set==="pairs")return pairEvidence(panel,c);
 if(current.set==="vehicles")return vehicleEvidence(panel,c);
 const sums=c.original.map(()=>c.bias);
 const rows=c.terms.map(t=>[t.name+(t.token?" (“"+t.token+"”)":""),...t.values.map((v,i)=>{sums[i]+=v;return number(v,true)})]);
 if(c.bias)rows.push(["Starting score",...sums.map(()=>number(c.bias))]);
 rows.push(["Recovered score",...sums.map(v=>number(v))],["Model score",...c.original.map(v=>number(v))]);
 const same=sums.every((v,i)=>Math.abs(v-c.original[i])<1e-6);
 const outcome=same?"The concepts recover the model’s "+(sums.length===1?"sum.":"scores."):
   current.set==="words"&&sums[0]===sums[1]?"The concepts give a tie. The model prefers “"+c.answer.toLowerCase()+"”.":
   "The concept total differs from the model’s prediction.";
 panel.append(evidenceTable(["Concept",...c.labels],rows),node("p",outcome,"balance"),fold("How to read the scores",c.rule+" The starting score is "+number(c.bias)+"."));
}
function agentEvidence(panel,c){
 const origin=c.trace.live?"Live language calls": "Recorded calls · "+data.agent;
 panel.append(node("p",origin,"supplement"),
   node("p","One reader per concept. The writer gets their reports, the scoring rule and the result calculated from the explanation. Neither sees the original prediction.","supplement"));
 if(current.set!=="pairs")panel.append(node("p","This example supplies concept names directly.","supplement"));
 if(current.set==="pairs")panel.append(namingEvidence(c));
 panel.append(node("h3","Reader reports"));
 for(const [i,r] of c.trace.readers.entries()){
   const text=node("div"),mask=c.terms?.[i]?.mask;
   text.append(node("p",r.raw),fold("Reader input and prompt",[...r.inputs,r.question].join("\n")));
   panel.append(mask?traceRow(maskPanel(mask,current.input),text):text);
 }
 const w=c.trace.writer;
 if(w.question)panel.append(node("h3","Writer summary"),node("p","Original reply. The main view formats the writer’s notes as sentences without recalculating the numbers.","supplement"),node("blockquote",w.raw),fold("Writer input and prompt",[...w.inputs,w.question].join("\n")));
}
function addEvidence(body,c,selected){
 const {model,method,d}=current;
 const tabs=node("div","","tabs");
 const panels=[];
 function add(label,render){
   const button=node("button",label);
   const panel=node("section","","evidence");
   panel.id="evidence-"+panels.length;
   panel.setAttribute("aria-label",label);
   panel.tabIndex=0;
   button.setAttribute("aria-controls",panel.id);
   button.onclick=()=>{
     panels.forEach(([b,p])=>{
       p.hidden=b!==button;
       b.setAttribute("aria-pressed",String(!p.hidden));
     });
     panel.scrollTop=0;
   };
   tabs.append(button);panels.push([button,panel]);render(panel,c);
   return panel;
 }
 const concepts=add("Concepts",conceptEvidence);
 const calls=c.trace?add("Agent steps",agentEvidence):null;
 $("heading").append(node("span",d.models[model]+" · "+d.methods[method],"context"));
 if(panels.length>1)body.append(tabs);
 for(const [,panel] of panels)body.append(panel);
 (panels[selected]??panels[0])[0].click();
 return calls??concepts;
}
async function rerun(state,full){
 const {set,input,model,method}=state;
 const body={choice:[set,model,method,input],fresh:full};
 const res=await fetch("/meeting-agent",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
 if(!res.ok)throw Error();
 const {trace,names}=await res.json();
 trace.live=true;
 trace.names=names;
 const row=set==="pairs"?data.pairs.cases[[model,method,input].join("-")]:
   set==="digits"?data.digits.models[model].samples[input][method]:data[set][input][method];
 row.trace=trace;
}
function inspectEvidence(selected=0){
 const body=addEvidence(open("Evidence"),getCase(current),selected);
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
       displayResponse(next);
       if(b.isConnected&&$("detail").open){
         $("detail").close();
         inspectEvidence(1);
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
$("inspect").onclick=()=>inspectEvidence();
window.addEventListener("hashchange",render);
render();
