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
function getCase({set,input,model,method}){
 if(set==="pairs"){
   const item=data.pairs.cases[[model,method,input].join("-")];
   const summary="ICE found no contributing concepts in this image. The agent received no evidence, so it did not generate an explanation.";
   return {item,answer:item.score>0?"Yes":"No",score:"Yes logit "+number(item.score,true),
     truth:"Correct answer: "+(item.matches?"Yes":"No"),trace:item.trace,summary};
 }
 if(set==="words"){
   const row=data.words[input],item=row[method];
   return {item,answer:row.scores[0]>row.scores[1]?"Cup":"Pot",score:"Cup "+row.scores[0]+"   /   Pot "+row.scores[1],
     truth:"First option: cup. Second option: pot.",trace:item.trace};
 }
 if(set==="vehicles"){
   const row=data.vehicles[input],item=row[method],meta=data.vehicleMethods[method];
   const tie=Math.abs(item.scores.Bicycle-item.scores.Motorcycle)<1e-9;
   return {item,meta,tie,answer:tie?"Tie":item.answer,score:meta.score+" "+number(item.scores[item.answer]),
      truth:"Correct answer: "+row.label,trace:item.trace};
 }
 const row=data.digits.models[model].samples[input],item=row[method];
 return {item,answer:row.answer,score:"Predicted sum",truth:"Correct answer: "+data.digits.images[input].labels.reduce((a,b)=>a+b),trace:item.trace};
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
 $("pattern").hidden=$("threshold").hidden=set!=="pairs";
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
function maskPanel(mask,input){
 const panel=node("div","","tiles");
 panel.setAttribute("role","img");
 const positions=["top left","top right","bottom left","bottom right"].filter((_,j)=>mask.flat()[j]);
 panel.setAttribute("aria-label",positions.join(" and ")||"No detected tiles");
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
function conceptId(i){return "C"+(i+1)}
function percent(value){return (100*value).toFixed(1)+"%"}
function tileValues(values,signed){
 const grid=node("div","","tile-values");
 for(const v of values.flat()){
   const text=!v?"0":signed?number(v,true):percent(v);
   grid.append(node("span",text,!v?"":v<0?"negative":"positive"));
 }
 return grid;
}
function outputTable(panel,headings,rows,css=""){
 const table=evidenceTable(headings,rows);
 table.className="fields "+css;
 panel.append(table);
}
function pairOutput(panel,item){
 const concepts=item.concepts;
 const total=concepts.reduce((sum,t)=>sum+t.value,item.bias);
 const grouped=current.method==="ice5grouped";
 panel.append(node("p","Recovered Yes logit  "+number(total,true)+"   ·   Starting logit "+number(item.bias)+" plus signed attributions","balance"));
 if(grouped)panel.append(node("p","C1 combines two directions after fitting, giving four groups from five directions.","supplement"));
 function localized(value,map,signed){
   const cell=node("div","","localized");
   cell.append(node("strong",value),tileValues(map,signed));
   return cell;
 }
 outputTable(panel,["ID","Location","Activation","Attribution","Relevance"],concepts.map((t,i)=>{
   const activation=node("span",number(t.activation));
   activation.append(node("small","("+t.representation.join(", ")+")"));
   return [conceptId(i),maskPanel(t.support,current.input),activation,
     localized(number(t.value,true),t.attribution,true),
     localized(percent(t.relevance.flat().reduce((s,v)=>s+v,0)),t.relevance,false)];
 }),"tile-table");
 panel.append(node("p","Activation averages the two cell coefficients in parentheses. Relevance is the share of total absolute attribution. The demo splits each value evenly across the outlined tiles. Values are rounded.","supplement"));
 const details=fold("Dictionary and fit","ICE fits "+data.pairs.fit.samples+" training images. For these one-hot features, retaining the most frequent directions minimizes reconstruction error.");
 const counts=data.pairs.fit.counts;
 outputTable(details,["Concept","Training images"],concepts.map(({key},i)=>[conceptId(i),key==="5"?counts[0]+counts[1]:counts[key]]));
 panel.append(details);
 return {concepts:concepts.map(({key,...values},i)=>({id:conceptId(i),...values})),native_relevance:concepts.map(t=>t.value),reconstructed:item.reconstructed,f_A:item.f_A,bias:item.bias,recovered:total};
}
const mapLabels={native_maps:"Native response",concept_maps:"Presence",attribution_maps:"Attribution",relevance_maps:"Relevance"};
function vehicleOutput(panel,item){
 const {r,native_relevance:native}=item.measures;
 const logic=item.reference===null;
 const rows=item.terms.map((t,i)=>[conceptId(i),number(t.presence),number(t.value,!logic),number((r??native)[i])]);
 outputTable(panel,["Concept","Presence",logic?"Attribution (rule)":"Attribution",r?"Relevance":"Native relevance"],rows,"scores");
 const rule=logic?"Minimum rule value":"Starting score "+number(item.reference)+" plus signed attributions";
 panel.append(node("p","Recovered "+item.answer+" score  "+number(item.recovered)+"   ·   "+rule,"balance"));
 const extra=Object.entries(item.measures).filter(([key])=>key!=="r"&&(r||key!=="native_relevance"));
 if(extra.length){
   const labels={native_scores:"Activation",original_relevance:"Original relevance",native_relevance:"Native relevance"};
   panel.append(node("h3","Native scores"));
   outputTable(panel,["Concept",...extra.map(([key])=>labels[key])],rows.map((row,i)=>[row[0],...extra.map(([,values])=>number(values[i]))]));
 }
 panel.append(node("h3","Localizations"),node("p","Blue is positive, red is negative and white is zero. Each column uses one scale across all concepts.","supplement"));
 const fields=Object.entries(item.maps);
 const headers=fields.map(([key,{peak}])=>{
   const title=node("span",mapLabels[key]);
   title.append(node("small","Max |value| "+Number(peak.toPrecision(3))));
   return title;
 });
 outputTable(panel,[picture(imageFor("vehicles",current.input),"Input drawing"),...headers],
   rows.map(([id],i)=>[id,...fields.map(([key,field])=>picture(field.images[i],id+" · "+mapLabels[key]))]),"drawings");
 for(const [key,reason] of Object.entries(item.undefined)){
   panel.append(node("p",mapLabels[key]+" map unavailable. "+reason+".","supplement"));
 }
 if(item.added)panel.append(node("p","This realization includes a framework extension for attribution or score recovery.","supplement"));
 return item.numeric;
}
function wordOutput(panel,item){
 const {outputs}=item,labels=["Cup","Pot"];
 const {native_scores,c,r}=outputs[0];
 const ids=c.map((_,i)=>conceptId(i));
 outputTable(panel,["Concept","Activation","Presence","Relevance"],ids.map((id,i)=>[id,number(native_scores[i]),number(c[i]),number(r[i])]));
 panel.append(node("h3","Attributions"));
 outputTable(panel,["Concept",...labels],ids.map((id,i)=>[id,...outputs.map(out=>number(out.phi[i],true))]));
 panel.append(node("p","Recovered scores   ·   "+outputs.map((out,i)=>labels[i]+" "+number(out.recovered)).join("   /   "),"balance"),
   node("h3","Localizations"),node("p","A detector can respond to an early word even when the prediction uses the final token.","supplement"));
 const tokens=data.words[current.input].tokens;
 for(const [key,label] of Object.entries(mapLabels)){
   const [a,b]=outputs.map(row=>row[key]);
   const shared=a.every((row,i)=>row.every((v,j)=>v===b[i][j]));
   for(const [idx,field] of (shared?[a]:[a,b]).entries()){
     panel.append(node("h4",label+" · "+(shared?"Cup and Pot":labels[idx])));
     outputTable(panel,["Token",...ids],field.map((row,i)=>[tokens[i],...row.map(value=>number(value,key==="attribution_maps"))]));
   }
 }
 return {tokens,cup:outputs[0],pot:outputs[1]};
}
function digitOutput(panel,item){
 const out=item.output;
 const scores=out.c??out.native_scores;
 const ids=scores.map((_,i)=>i).sort((a,b)=>scores[b]-scores[a]);
 const rows=ids.map(i=>[conceptId(i),number(scores[i]),number(out.phi[i],true),...out.by_side.map(side=>number(side[i],true))]);
 panel.append(node("p","Recovered sum   "+number(out.recovered)+"   ·   Sum of attributions","balance"),
   node("h3","Scores and attribution by location"),
   node("p","Left and right refer to whole digits. Their contributions add up to the attribution for each concept.","supplement"));
 outputTable(panel,["Concept",out.c?"Presence":"Activation","Attribution","Left","Right"],rows,"scores");
 return out;
}
const outputs={pairs:pairOutput,vehicles:vehicleOutput,words:wordOutput,digits:digitOutput};
function methodOutput(panel,item){
 const output=outputs[current.set](panel,item);
 const details=node("details","","numeric"),file=current.path.replaceAll("/","-")+".json";
 details.append(node("summary","Full numerical output"));
 // Vehicle arrays are compressed for the offline presentation. Decode only on demand.
 details.ontoggle=async()=>{
   if(!details.open)return;
   details.ontoggle=null;
   let values=output;
   if(typeof output==="string"){
     const bytes=Uint8Array.from(atob(output),v=>v.charCodeAt(0));
     const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
     values=await new Response(stream).json();
   }
   const text=JSON.stringify(values,null,2);
   const download=node("button","Save JSON");
   download.onclick=()=>{
     const link=node("a");
     link.download=file;
     link.href=URL.createObjectURL(new Blob([text],{type:"application/json"}));
     link.click();
     setTimeout(()=>URL.revokeObjectURL(link.href),1000);
   };
   details.append(download,node("pre",text));
 };
 panel.append(details);
}
function namingCalls(panel,item){
 panel.append(node("h3","Naming calls"),node("p","Each call sees three training examples. The formatter combines colors and adds “pair” for two tiles.","supplement"));
 const grid=node("div","","name-grid");
 item.concepts.forEach(({key},i)=>{
   const ref=data.pairs.refs[key],active=item.terms.findIndex(t=>t.key===key);
   const raw=item.trace?.names?.[key]??ref.raw;
   const name=item.trace?.readers[active]?.name??data.pairs.pairNames[key];
   const card=node("article","","name-card");
   const id=conceptId(i);
   card.append(node("strong",id),picture(ref.image,id+" naming input"),node("span",name,"name-result"));
   const details=node("details");
   details.append(node("summary","Input and reply"),node("h4","Prompt"),node("p",ref.question));
   details.append(node("h4","Raw reply"),node("p",raw),node("h4","Formatted name"),node("p",name),
     node("p",active<0?"Saved reference. No reader called.":"Passed to reader "+(active+1)+".","supplement"));
   const masks=fold("How the crops were selected",ref.masks.map((m,j)=>"Image "+ref.indices[j]+"   "+JSON.stringify(m)).join("\n"));
   details.append(masks);
   card.append(details);
   grid.append(card);
 });
 panel.append(grid);
}
function callRecord(title,call){
 const card=node("details","","call");
 card.append(node("summary",title),node("h4","Input"),node("p",call.inputs.join("\n")),
   node("h4","Prompt"),node("p",call.question),node("h4","Raw reply"),node("p",call.raw,"reply"));
 return card;
}
function agentCalls(panel,item){
 const {trace}=item;
 const origin=trace?.live?"Live language calls":"Recorded calls · "+data.agent.replace(/-Instruct.*$/,"");
 panel.append(node("p",origin+". The readers and writer do not receive the model prediction.","supplement"));
 let ids;
 if(current.set==="pairs"){
   namingCalls(panel,item);
   ids=item.terms.map(t=>item.concepts.findIndex(field=>field.key===t.key));
 }else{
   panel.append(node("p","This example supplies the labels directly. There is no naming call.","supplement"));
   if(current.set==="vehicles")ids=item.terms.flatMap((t,i)=>item.reference===null||Math.abs(t.value)>1e-10?[i]:[]);
   if(current.set==="words")ids=item.blocks.map((_,i)=>i);
   if(current.set==="digits")ids=item.reader_ids;
 }
 if(!trace){
   panel.append(node("p","No nonzero attribution. No reader or writer ran for this input.","balance"));
   return;
 }
 panel.append(node("h3","Reader calls"));
 trace.readers.forEach((reader,i)=>{
   panel.append(callRecord("Reader "+(i+1)+" · "+conceptId(ids[i])+" · "+reader.name,reader));
 });
 panel.append(node("h3","Writer call"),callRecord("Writer · combine the reader replies",trace.writer),
   node("p","The main screen formats the writer’s reply as prose without recalculating the numbers.","supplement"));
 if(document.body.dataset.live)liveControls(panel);
}
function addEvidence(body,item,selected){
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
     if(!panel.hasChildNodes())render(panel,item);
     panel.scrollTop=0;
   };
   tabs.append(button);panels.push([button,panel]);
   return panel;
 }
 add("CXAI output",methodOutput);
 add("Agent calls",agentCalls);
 $("heading").append(node("span",d.models[model]+" · "+d.methods[method],"context"));
 if(panels.length>1)body.append(tabs);
 for(const [,panel] of panels)body.append(panel);
 (panels.find(([,p])=>p.getAttribute("aria-label")===selected)??panels[0])[0].click();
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
function inspectEvidence(selected="CXAI output"){
 addEvidence(open("Evidence"),getCase(current).item,selected);
}
function liveControls(body){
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
         inspectEvidence("Agent calls");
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
