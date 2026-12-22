"use strict";
const $=id=>document.getElementById(id);
const read=id=>JSON.parse($(id).textContent);
const data=read("data");
const recordings=read("located-recordings");
if(window.localBirds){
 data.birds=window.localBirds.data;
 Object.assign(recordings,window.localBirds.located);
}
for (const id of ["data","observed","blind-recordings","context-recordings","located-recordings"]) $(id).remove();
let realization="extended";
// Remember Original across inputs for the selected dataset, model and method.
const originals=new Set();
function setting(example=current){return [example.set,example.model,example.method].join("/")}
function markModes(){
 for(const id of ["original","extended"]){
   $(id).setAttribute("aria-pressed",String(id===realization));
 }
}
const inputNames={c:"bounded presence",r:"bounded relevance",concept_maps:"concept localization",relevance_maps:"relevance localization",phi:"attributions",recovered:"score recovery"};
const listing=new Intl.ListFormat("en",{type:"conjunction"});
function inputsText(keys){return listing.format(keys.map(k=>inputNames[k]));}
function choose(next){
 if(next==="original")originals.add(setting());
 else originals.delete(setting());
 if(location.hash.startsWith("#extended/") && next==="original")
   history.replaceState(null,"","#demo/"+current.path);
 showCase(current.path);
}
for(const id of ["original","extended"])$(id).onclick=()=>choose(id);
$("use-extension").onclick=()=>choose("extended");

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
if(data.birds)datasets.birds={
 name:"Bird photographs",question:"Which species does the model predict?",
 models:{resnet18:"ResNet-18 · CUB"},methods:{"lf-cbm":"Label-free CBM"},
 inputs:data.birds.order
};
Object.assign(datasets,gallery.datasets);
Object.assign(datasets,window.liveModels);
if(window.liveModels){
 const button=node("a","Try live inference →");
 const [id,d]=Object.entries(window.liveModels)[0];
 button.href="#demo/"+[id,Object.keys(d.models)[0],d.defaultMethod??Object.keys(d.methods)[0],d.inputs[0]].join("/");
 $("start").after(button);
}else if(datasets.imagenet?.recorded){
 const button=node("a","Explore ImageNet →");
 button.href="#demo/imagenet/resnet50/ice/0";
 $("start").after(button);
}
const route=[
 ["pairs/balanced/ice5/purple","What supports Yes?"],
 ["pairs/balanced/ice5/split-orange","What supports No?"],
 ["pairs/biased/ice5/red-orange","Right answer. What did the model rely on?"],
 ["pairs/biased/ice5/red-purple","Why did changing the diamond flip the answer?"],
 ["pairs/biased/ice3/red-purple","With k = 3, does ICE still explain the No?"],
 ["pairs/balanced/ice3/purple","Back to example 1. What changes at k = 3?"],
 ["pairs/balanced/ice5/mixed-orange","Same effects as 2. Did moving the shapes change the wording?"],
 ["pairs/balanced/ice5grouped/purple","Does the concept name fit the image?"]
];
const stops=route.map(([path])=>path);
const initial="pairs/balanced/ice5/orange";
let current, touring=false;
function node(tag,text="",cls=""){
 const n=document.createElement(tag); n.textContent=text; n.className=cls; return n;
}
function picture(src,alt){
 const img=node("img");img.src=src;img.alt=alt;return img;
}
function number(v,sign=false){
 if(v!==0 && Math.abs(v)<.001)return (v<0?"−":sign?"+":"")+Math.abs(v).toPrecision(3);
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
 go([set,Object.keys(d.models)[0],d.defaultMethod??Object.keys(d.methods)[0],d.inputs[0]].join("/"));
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
 if(set==="birds")return "CUB "+key;
 if(set==="pairs")return data.pairs.labels[key];
 if(set==="words")return {into:"Tea into",from:"Tea from",water:"Water into"}[key];
 return "Example "+(datasets[set].inputs.indexOf(key)+1);
}
function getCase({set,input,model,method}){
 if(set==="pairs"){
   const item=data.pairs.cases[[model,method,input].join("-")];
   return {item,answer:item.score>0?"Yes":"No",
     truth:"Correct answer: "+(item.matches?"Yes":"No"),trace:item.trace};
 }
 if(set==="words"){
   const row=data.words[input],item=row[method];
   return {item,answer:row.scores[0]>row.scores[1]?"Cup":"Pot",
     truth:"Locations show where relevance peaks, not necessarily where a concept first appears.",trace:item.trace};
 }
 if(set==="vehicles"){
   const row=data.vehicles[input],item=row[method],meta=data.vehicleMethods[method];
   const tie=Math.abs(item.scores.Bicycle-item.scores.Motorcycle)<1e-9;
   return {item,meta,tie,answer:tie?"Tie":item.answer,
      truth:"Correct answer: "+row.label,trace:item.trace};
 }
 if(set==="birds"){
   const item=data.birds.images[input];
   return {item,answer:item.answer,truth:"Dataset label: "+item.label,trace:item.trace};
 }
 const row=data.digits.models[model].samples[input],item=row[method];
 return {item,answer:row.answer,truth:"Correct answer: "+data.digits.images[input].labels.reduce((a,b)=>a+b),trace:item.trace};
}
function thresholdControl(selection){
 const control=$("threshold-control");
 control.hidden=!selection;
 $("expand-prose").hidden=true;

 if(!selection)return;
 const {ids,total,threshold,coverage,targets}=selection;
 const value=threshold.toFixed(2);
 const share=v=>v===1?"100%":v>=.9995?">99.9%":v>0&&v<.0005?"<0.1%":percent(v);
 const parts=coverage?.flatMap((v,j)=>v==null?[]:[(targets.length>1?targets[j]+" ":"")+share(v)])??[];
 $("threshold-value").textContent=value;
 $("threshold-info").textContent=ids.length+" of "+total+" concepts selected"+
   (parts.length?" · "+parts.join(", ")+" of absolute attribution":"");
 $("threshold").setAttribute("aria-valuetext","relevance greater than "+value);
 $("report").classList.toggle("many",ids.length>3);
}
function showWriter(writer){
 const expand=$("expand-prose");
 $("response").textContent=writerParagraph(writer);
 if(writer.preview){
   expand.hidden=false;
   const toggle=open=>{
     $("response").textContent=open?writer.text:writer.preview;
     expand.setAttribute("aria-expanded",String(open));
     expand.textContent=open?"Show less":"Read all "+writer.rows.length+" contributions";
   };
   toggle(false);
   expand.onclick=()=>toggle(expand.getAttribute("aria-expanded")!=="true");
 }
}
$("threshold").oninput=()=>{
 if(current.d.live||current.d.recorded)liveDemo.updateThreshold();
 else displayResponse(getCase(current));
};
function activeTrace(item){
 if(item.missing[realization].blind.length || realization!=="extended")return null;
 const recording=recordings[current.path];
 return recording?selectedTrace({...item.trace,...recording},item.selectionData,$("threshold").valueAsNumber):null;
}
function displayResponse({item,meta}){
 const trace=activeTrace(item);
 thresholdControl(trace?.selection);
 const gaps=item.missing[realization].blind;
 const stillMissing=item.missing.extended.blind;
 const canExtend=realization==="original" && gaps.length>stillMissing.length;
 const original=item.trace.reporter.original;
 let label;
 if(meta)label=meta.score+" "+number(item.scores[item.answer]);
 else if(current.set==="words"){
   const [cup,pot]=data.words[current.input].scores;
   label="Cup "+number(cup)+" · Pot "+number(pot);
 }else label={pairs:"Yes score "+original.replace(/^Yes logit /,""),digits:"Predicted sum",birds:original}[current.set];
 $("score").textContent=label;
 $("availability").hidden=!!trace && !trace.pending;
 $("use-extension").hidden=!canExtend;
 $("get-reading").hidden=(!!trace && !trace.pending)||gaps.length>0||!document.body.dataset.observer;
 $("report").classList.toggle("many",!!trace && trace.writer.rows.length>3);
 if(trace)showWriter(trace.writer);else $("response").textContent="";
 $("recovery").textContent=trace?trace.reporter.text:"";
 $("response").hidden=$("recovery").hidden=!trace;
 if(trace){
   if(trace.pending)$("reason").textContent="Some observations are unavailable. Show evidence to inspect the inputs.";
   $("writer-heading").textContent=trace.writer.rows.length?"Concept explanation":"Concept selection";
   return;
 }
 $("writer-heading").textContent=gaps.length?"Explanation evidence":"Concept explanation";
 if(realization==="original" && current.set==="birds"){
   const {native_scores,phi,bias,recovered}=item.original;
   const summary=linearSummary(data.birds.names,native_scores,phi,bias,recovered);
   $("writer-heading").textContent="Largest concept contributions";
   $("response").textContent=summary.text;
   $("recovery").textContent=summary.recovery;
   $("response").hidden=$("recovery").hidden=false;
   $("reason").textContent="Extended also shows where each concept matters.";
   return;
 }
 if(realization==="original" && current.set==="pairs"){
   const {phi,recovered}=item.original;
   const contributions=phi.flatMap((v,i)=>v?[conceptId(i)+" contributes "+number(v,true)]:[]);
   const terms=contributions.length?listing.format(contributions)+".":"All contributions are zero.";
   $("writer-heading").textContent="ICE attributions";
   $("response").textContent=terms+" The recovered Yes score is "+number(recovered,true)+".";
   $("response").hidden=false;
 }
 let message=gaps.length?"To describe the evidence, this agent also needs "+inputsText(gaps)+".":"No recorded reading for this input.";
 if(!gaps.length&&!document.body.dataset.observer)message+=" Live readings require the local vision server.";
 if(canExtend&&stillMissing.length)message+=" The extension still lacks "+inputsText(stillMissing)+".";
 $("reason").textContent=message;
}
function showCase(path){
 if(document.activeElement.tagName==="SELECT")document.activeElement.blur();
 current=parse(path);
 realization=originals.has(setting())?"original":"extended";
 markModes();
 const {set,model,method,input,d}=current;
 liveDemo.reset(current);
 if(d.live||d.recorded){liveDemo.show(current);return;}
 const c=getCase(current);
 $("lab").dataset.dataset=set;
 options("dataset",Object.fromEntries(Object.entries(datasets).map(([k,v])=>[k,v.name])),set);
 options("model",d.models,model);
 if(set==="vehicles")vehicleOptions(method);
 else options("method",d.methods,method);
 if(set==="vehicles"&&!c.meta.shared)$("model").selectedOptions[0].textContent=c.meta.name+" classifier";
 $("model").disabled=Object.keys(d.models).length===1;
 $("question").textContent=d.question;
 $("vehicle-task").hidden=set!=="vehicles";
 if(set==="vehicles"){
   $("vehicle-task").textContent=method==="hu-mcd"?"HU-MCD scores the left half of this drawing with the right half masked.":
     c.meta.shared?"ICE, MCD, TCAV, CRP and CBM logits explain the same classifier.":c.meta.name+" uses its own illustrative classifier. Changing the method can change the prediction.";
   if(c.tie)$("vehicle-task").textContent+=" Both classes tie. The explanation shows the bicycle score.";
 }
 if(set==="birds"){
   $("vehicle-task").hidden=false;
   $("vehicle-task").textContent="The model scores 200 species. The highest score wins.";
 }
 $("digit-task").hidden=set!=="digits";
 $("pattern").hidden=set!=="pairs";
 document.title=d.question+" | RationAI";
 if(set==="words"){
   const str=data.words[input].tokens.join(" ");
   $("stimulus").replaceChildren(node("p",str[0].toUpperCase()+str.slice(1)+" …","sentence"));
 }else $("stimulus").replaceChildren(picture(imageFor(set,input),inputLabel(set,input)));
 options("inputs",Object.fromEntries(d.inputs.map(k=>[k,inputLabel(set,k)])),input);
 $("inputs").onchange=()=>go([set,model,method,$("inputs").value].join("/"));
 for(const id of ["answer","truth"])$(id).textContent=c[id];
 displayResponse(c);
 $("input-kind").textContent=set==="words"?"Sentence":"Image";
 const pos=touring ? stops.indexOf(current.path) : d.inputs.indexOf(input);
 const size=touring ? stops.length : d.inputs.length;
 $("before").disabled=pos<=0;
 $("counter").textContent=(touring ? route[pos][1]+"  ·  " : "")+(pos+1)+" / "+size;
 $("after").textContent=touring?(pos===size-1?"End tour":"Next example →"):
   (set==="words"?"Next sentence →":"Next image →");
 $("after").disabled=!touring&&pos===size-1;
 $("tour").textContent=touring?"Leave tour":"Guided tour";
}
function preview(color){
 const key="red-"+color;
 const item=data.pairs.cases["biased-ice5-"+key];
 $("scene").src=imageFor("pairs",key);
 $("scene").alt="Two red triangles, a green circle and "+(color==="orange"?"an orange":"a purple")+" diamond";
 $("guess").textContent=item.score>0?"Yes":"No";
 $("preview-score").textContent="Yes score "+number(item.score,true);
 $("trace-link").href="#extended/pairs/biased/ice5/"+key;
 for(const button of document.querySelectorAll("[data-color]"))
   button.setAttribute("aria-pressed",String(button.dataset.color===color));
}
for(const button of document.querySelectorAll("[data-color]"))
 button.onclick=()=>preview(button.dataset.color);
preview("orange");

const slides=Array.from(document.querySelectorAll("#intro .slide"));
let slide=0;
function slideHash(index){
 return index===0?"#intro":"#intro/"+(index+1);
}
function showSlide(hash){
 const index=hash==="guide"?slides.indexOf($("guide")):
   /^intro\/[1-9]\d*$/.test(hash)?Number(hash.slice(6))-1:0;
 slide=slides[index]?index:0;
 slides.forEach((section,i)=>section.hidden=i!==slide);
 $("previous-slide").disabled=slide===0;
 $("slide-count").textContent=(slide+1)+" / "+slides.length;
 const last=slide===slides.length-1;
 $("next-slide").textContent=last?"Start guided tour →":"Next →";
 $("next-slide").href=last?"#tour/1":slideHash(slide+1);
 document.title=slides[slide].querySelector("h1").textContent+" | RationAI";
}
$("previous-slide").onclick=()=>{if(slide)location.hash=slideHash(slide-1);};
function render(){
 $("detail").close();
 const h=location.hash.slice(1);
 const stop=Number(h.split("/")[1])-1;
 touring=h.startsWith("tour/") && Number.isInteger(stop) && stop>=0 && stop<stops.length;
 const expanded=h.startsWith("extended/");
 const lab=touring || expanded || h==="demo" || h.startsWith("demo/");
 $("intro").hidden=lab;
 $("lab").hidden=!lab;
 $("nav").textContent=lab?"← Presentation":"Jump to demo →";
 $("nav").classList.toggle("primary",!lab);
 $("nav").href=lab?slideHash(slide):"#tour/1";
 if(lab){
   const path=touring?stops[stop]:h.split("/").slice(1).join("/")||initial;
   if(expanded){
     const example=parse(path);
     if(example.path===path)originals.delete(setting(example));
   }
   showCase(path);
 }else showSlide(h);
 window.scrollTo(0,0);
}
function move(step){
 if(touring){
   const next=stops.indexOf(current.path)+step;
   if(next>=stops.length)go(current.path);
   else if(next>=0)location.hash="tour/"+(next+1);
   return;
 }
 const {set,model,method,input,d}=current;
 const key=d.inputs[d.inputs.indexOf(input)+step];
 if(key)go([set,model,method,key].join("/"));
}
$("tour").onclick=()=>{if(touring)go(current.path);else location.hash="tour/1";};
$("before").onclick=()=>move(-1);
$("after").onclick=()=>move(1);
window.addEventListener("keydown",event=>{
 if($("detail").open||["SELECT","INPUT","TEXTAREA"].includes(event.target.tagName)||event.metaKey||event.ctrlKey||event.altKey)return;
 const key=event.key;
 if($("lab").hidden){
   if(key==="ArrowRight"||key==="PageDown")location.hash=$("next-slide").hash;
   else if(key==="ArrowLeft"||key==="PageUp")$("previous-slide").click();
   else return;
   event.preventDefault();
   return;
 }
 if(/^[1-8]$/.test(key))location.hash="tour/"+key;
 else if(key==="Escape")location.hash="intro";
 else if(key.toLowerCase()==="e")$("inspect").click();
 else if(["ArrowRight","PageDown","ArrowLeft","PageUp"," "].includes(key)){
    if(key===" "&&["BUTTON","A"].includes(event.target.tagName))return;
    event.preventDefault();move(["ArrowLeft","PageUp"].includes(key)?-1:1);
 }
});
const help={
 birds:[
  "Identify a species from a photograph. These are selected test images from CUB-200-2011, shown as the exact 224 × 224 center crops used for classification.",
  "The published Label-free CBM uses ResNet-18 to compute 208 standardized concept responses. Each species has its own weights and starting score. The largest of the 200 scores wins.",
  "We explain the winner’s score, not its margin over the runner-up. A below-average response can increase the score if its weight is negative. The model supplies the concept names. They can be misleading even when the score is recovered exactly. The extension adds bounded presence and 7 × 7 concept and relevance maps."],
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
  "Vehicle examples use supplied concept names. A pattern can combine several vehicle parts. The agent explains a single score without seeing which class won."],
 digits:[
  "Read two handwritten digits and add their values. The test pairs come from the scikit-learn digits dataset.",
  "The convolutional and linear classifiers each predict one digit at a time. Both trained on the same 1,437 digits.",
  "The bottleneck exposes both predicted digits. ICE retains a smaller dictionary of digit and side combinations. The reader uses the location of peak relevance, on the left or right digit."]
};
function open(title){
 $("heading").textContent=title;
 $("body").className="";
 $("body").replaceChildren();
 $("detail").showModal();$("detail").scrollTop=0;
 return $("body");
}
$("context").onclick=()=>{
 if(current.d.live||current.d.recorded){liveDemo.about();return;}
 const body=open(current.d.name);
 help[current.set].forEach((text,i)=>body.append(node("h3",["Task","Model","Explanation methods"][i]),node("p",text)));
 body.append(node("p","The reporter compares the model output with the score recovered from all attributions. The induced prediction is available under Show evidence for comparison. The writer sees only selected descriptions and attributions. These selected examples illustrate possible behavior, without measuring its frequency.","supplement"));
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
function birdMap(item,i,key="relevance_maps",name){
 const map=item[key][i].flat(),peak=Math.max(...map);
 const label=mapLabels[key];
 const fig=node("div","","bird-map");
 fig.style.backgroundImage="url("+item.image+")";
 fig.setAttribute("role","img");
 fig.setAttribute("aria-label",(name??data.birds.names[i])+" · "+label+" · maximum "+number(peak));
 for(const v of map){
   const cell=node("span");
   cell.style.backgroundColor="rgba(13,20,36,"+(.76*(1-(peak?v/peak:0)))+")";
   if(v===peak&&peak>0)cell.className="peak";
   cell.title=label+" "+v.toPrecision(4);
   fig.append(cell);
 }
 return fig;
}
function birdOutput(panel,item){
 const {trace,image,original,missing,selectionData,...out}=item;
 const names=data.birds.names;
 panel.append(node("h3",item.answer+" · "+number(item.score)),
   node("p","A concept’s signed contribution is its standardized response times its weight for this species. Add all contributions to the baseline of "+number(item.bias)+".","supplement"));
 const columns=["Concept","Response","Presence","Weight","Contribution","Relevance"];
 const values=i=>[conceptId(i)+" · "+names[i],number(item.z[i],true),number(item.c[i]),number(item.weight[i],true),number(item.phi[i],true),number(item.r[i])];
 const ranked=rankedTerms(item.phi);
 const top=ranked.filter(i=>item.r[i]>0 && item.r[i]>=item.r[ranked[2]]);
 outputTable(panel,columns,top.map(values));
 const all=node("details");
 all.append(node("summary","All "+names.length+" concepts, by absolute contribution"));
 outputTable(all,columns,ranked.map(values));
 panel.append(all,node("h3","Concept and relevance maps"),
   node("p","Each row shows the same concepts. Brighter cells have higher values within that map. The outline marks the maximum on the 7 × 7 grid.","supplement"));
 for(const key of ["concept_maps","relevance_maps"]){
   panel.append(node("h4",key==="concept_maps"?"Presence · sigmoid of the local response":"Relevance · share of the absolute local contributions"));
   const grid=node("div","","bird-grid");
   for(const i of top){
     const card=node("div");
     card.append(birdMap(item,i,key),node("strong",names[i]));
     grid.append(card);
   }
   panel.append(grid);
 }
 panel.append(node("p","CUB-200-2011 · "+item.file,"supplement"));
 return {...out,concepts:names,classes:data.birds.classes};
}
const outputs={birds:birdOutput,pairs:pairOutput,vehicles:vehicleOutput,words:wordOutput,digits:digitOutput};
function originalOutput(panel,item){
 if(current.set==="birds"){
   const {native_scores,weight,phi,bias,recovered}=item.original;
   const names=data.birds.names,ranked=rankedTerms(phi);
   const columns=["Concept","Response","Weight","Contribution"];
   const values=i=>[names[i],number(native_scores[i],true),number(weight[i],true),number(phi[i],true)];
   panel.append(node("h3",item.answer+" · "+number(item.score)),
     node("p","Each contribution is the standardized response times the class weight. A below-average response raises the score when its weight is negative.","supplement"));
   outputTable(panel,columns,ranked.slice(0,3).map(values));
   panel.append(node("p","Baseline "+number(bias)+" plus all "+names.length+" contributions gives "+number(recovered)+".","balance"));
   const all=node("details");
   all.append(node("summary","All concepts by absolute contribution"));
   outputTable(all,[...columns,"Native relevance"],ranked.map(i=>[...values(i),number(item.original.native_relevance[i])]));
   panel.append(all);
   return {...item.original,concepts:names,classes:data.birds.classes};
 }
 const labels={native_scores:"Native activation",c:"Presence",native_relevance:"Native relevance",r:"Relevance",weight:"Weight",phi:"Attribution"};
 const reports=Array.isArray(item.original)?item.original:[item.original];
 reports.forEach((out,i)=>{
   if(reports.length>1)panel.append(node("h3",["Cup","Pot"][i]));
   const columns=Object.keys(labels).filter(k=>Array.isArray(out[k])&&!Array.isArray(out[k][0]));
   if(Array.isArray(out.phi?.[0]))panel.append(node("p","Each attribution is a pair of the native activation and its coefficient. Recovery sums their products.","supplement"));
   if(columns.length){
     const rows=out[columns[0]].map((_,j)=>[conceptId(j),...columns.map(k=>number(out[k][j]))]);
     outputTable(panel,["Concept",...columns.map(k=>labels[k])],rows);
   }else if(out.C||item.originalNumeric)panel.append(node("p","Concept representations are available in the numerical output."));
   if(out.recovered!=null)panel.append(node("p","Recovered score "+number(out.recovered),"balance"));
   if(out.f_A!=null && typeof out.f_A==="number")panel.append(node("p","Induced score "+number(out.f_A),"supplement"));
   if(out.native_scores && !out.c)panel.append(node("p","Native activations are shown on their original scale. The reader requires a bounded presence.","supplement"));
 });
 if(current.set==="pairs"){
    panel.append(node("p","The two ICE cells encode a triangle pair and a diamond. Locating the shapes in the input requires extra detector masks.","supplement"));
 }
 if(item.originalMaps){
    const fields=Object.entries(item.originalMaps);
    if(fields.length){
      panel.append(node("p","Blue indicates positive values, red negative and white zero. Each column has its own scale.","supplement"));
      outputTable(panel,["Concept",...fields.map(([k,m])=>mapLabels[k]+" · max |value| "+number(m.peak))],
        fields[0][1].images.map((_,i)=>[conceptId(i),...fields.map(([k,m])=>picture(m.images[i],conceptId(i)+" · "+mapLabels[k]))]),"drawings");
    }
 }
 return item.originalNumeric??item.original;
}
function methodOutput(panel,item){
 const extended=realization==="extended";
 panel.append(node("h3",extended?"Extended realization":"Original realization"));
 if(extended){
   const added=item.missing.original.blind.filter(k=>!item.missing.extended.blind.includes(k));
   if(added.length)panel.append(node("p","For this agent the extension supplies "+inputsText(added)+".","supplement"));
   if(item.missing.extended.blind.length)panel.append(node("p","Still missing "+inputsText(item.missing.extended.blind)+".","supplement"));
 }
 const output=extended?outputs[current.set](panel,item):originalOutput(panel,item);
 numericalOutput(panel,output);
}
function numericalOutput(panel,output){
 const details=node("details","","numeric"),file=current.path.replaceAll("/","-")+"-"+realization+".json";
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
 panel.append(node("p","The catalogue is built once. Each name uses three positive training crops and three negative scenes. Names come from the observer’s replies. The formatter sorts and deduplicates listed names.","supplement"));
 const grid=node("div","","name-grid");
 item.concepts.forEach(({key},i)=>{
   const ref=data.pairs.refs[key],active=item.trace.selected.includes(i);
   const raw=ref.raw;
   const name=data.pairs.pairNames[key];
   const card=node("article","","name-card");
   const id=conceptId(i);
   card.append(node("strong",id),picture(ref.image,id+" naming input"),node("span",name,"name-result"));
   const details=node("details");
   details.append(node("summary","Input and reply"),node("h4","Contrast · absent"),picture(ref.contrast,"Negative examples"),node("h4","Prompt"),node("p",ref.question));
   details.append(node("h4","Raw reply"),node("p",raw),node("h4","Formatted name"),node("p",name),
     node("p",active?"Passed to the reader for "+id+".":"Saved reference. No reader called.","supplement"));
   const masks=fold("How the crops were selected",ref.masks.map((m,j)=>"Image "+ref.indices[j]+"   "+JSON.stringify(m)).join("\n"));
   details.append(masks);
   card.append(details);
   grid.append(card);
 });
 panel.append(grid);
}
function observation(view){
 const card=node("div","","observer-call");
 if(!view.prompt){
   card.append(node("h4","No observer call"),node("p",view.observation));
   return card;
 }
 const pending=view.reply==null;
 if(view.image){
   card.append(node("h4",pending?"Image preview":"Image sent to the observer"),
     picture(view.image,view.encoding==="photo"?"Original photo and the same photo with peak relevance outlined in pink":"Relevance overlay"));
   if(view.encoding==="photo"){
     card.classList.add("photo-observation");
     card.append(node("p","Pink marks the highest relevance on the grid. The position is measured. The visual description is an interpretation and can be wrong.","supplement"));
   }
 }
 // A text call joins the instruction and marked passage in a single message.
 const prompt=view.text==null?view.prompt:view.prompt+"\n"+view.text;
 card.append(node("h4",pending?"Prompt preview":"Prompt"),
   node("p",prompt,"observer-prompt"));
 if(pending)card.append(node("p","No recorded reply for this input.","supplement"));
 else card.append(node("h4","Observer reply"),node("p",view.reply,"reply"));
 if(view.position)card.append(node("h4","Position measured from the relevance map"),node("p",view.position));
 if(view.text&&view.position)card.append(node("p","The reply was not an exact excerpt covering all marked tokens. The description uses their measured positions, counting the start token first.","supplement"));
 if(!pending&&view.encoding==="photo"&&view.observation===view.position){
   card.append(node("p","The reply did not identify anything inside the outline. The summary keeps the measured position.","supplement"));
 }
 return card;
}
function explanationSteps(panel,trace,{names,induced,minimum=false,item}={}){
 const {writer,reporter}=trace;
 const long=trace.selection&&trace.readers.length>7;
 const indices=new Map(trace.readers.map((r,j)=>[r.index,j]));
 const readers=long?trace.selection.ids.map(i=>trace.readers[indices.get(i)]):trace.readers;
 function foldList(title){
   if(!long)return panel;
   const details=node("details");
   details.append(node("summary",title));
   panel.append(details);
   return details;
 }
 const selected=trace.selected??readers.map(r=>r.index);
 const label=i=>names?.[i]??conceptId(i);
 panel.append(node("h3","1. Select concepts"));
 if(current.set==="pairs"){
   const catalogue=node("details");
   catalogue.append(node("summary","How the concepts were named"));
   namingCalls(catalogue,{...item,trace});
   panel.append(catalogue);
 }
 if(trace.relevance){
   const selection=trace.selection;
   if(selection){
     const cutoff=selection.threshold===0?"Keep every concept with positive relevance.":"Keep concepts with relevance > "+selection.threshold.toFixed(2)+".";
     const note=minimum?"Only concepts tied for the minimum have relevance 1. All others have relevance 0.":"Coverage is the selected share of absolute attribution, excluding the baseline. All terms enter score recovery.";
     panel.append(node("p",cutoff+" "+note,"supplement"));
     if(readers.some(r=>r.measured))panel.append(node("p","Concepts without an observer reading use measured peaks only.","supplement"));
   }else panel.append(node("p",minimum?"Keep all concepts tied for the minimum.":"Keep up to three concepts with the highest positive relevance, including ties.","supplement"));
   if(selected.length){
     const rows=readers.map(r=>[
       names?label(r.index):label(r.index)+" · "+r.name,
       ...(selection?[writer.rows[indices.get(r.index)].value]:[]),Number(trace.relevance[r.index].toPrecision(4))
     ]);
     const headings=["Selected concept",...(selection?["Attribution"]:[]),"Relevance"];
     outputTable(panel,headings,long?rows.slice(0,4):rows);
     if(long)outputTable(foldList("Remaining "+(rows.length-4)+" contributions"),headings,rows.slice(4));
   }
 }else{
   panel.append(node("p","Keep up to three nonzero effects with the largest magnitudes. No observer is connected.","supplement"));
 }
 if(readers.length){
   panel.append(node("h3","2. Describe each concept"));
   let section=panel;
   for(const [j,r] of readers.entries()){
     if(long&&j===4)section=foldList("Remaining "+(readers.length-4)+" descriptions");
     const details=node("details","","reading");
     details.open=r===readers[0];
     details.append(node("summary",names?label(r.index):label(r.index)+" · "+r.name));
     const view=r.relevanceView??r.relevance_view;
     if(view){
       if(view.prompt&&trace.observerModel)details.append(node("p","Recorded observer · "+trace.observerModel,"supplement"));
       details.append(observation(view));
     }
     if(r.measured)details.append(node("p","Measured from the relevance map. No observer call.","supplement"));
     details.append(node("h4","Reader input"),node("p",r.inputs.join("\n"),"balance"),
       node("h4","Description sent to the writer"),node("p",r.description));
     section.append(details);
   }
   panel.append(node("h3","3. Compose the explanation"),
     node("p",minimum?"The writer lists all concepts tied for the minimum.":current.set==="words"?"The writer describes both targets together in concept order.":"The writer groups effects by direction, starting with the largest absolute effect.","supplement"));
   outputTable(foldList("Writer inputs"),["Description",minimum?"Rule value":"Attribution"],
     writer.rows.map(t=>[t.description,t.value]));
   if(long)foldList("Full writer output").append(node("p",writer.text));
   else panel.append(node("h4","Writer output"),node("p",writer.text));
 }else panel.append(node("p","No concept was selected for the explanation.","balance"));
 if(reporter){
   panel.append(node("h3",(readers.length?"4":"2")+". Check score recovery"),
     node("p",reporter.rule,"supplement"),
     node("p",["Model · "+reporter.original,induced!=null?"From concepts · "+induced:null,
       "From attributions · "+reporter.recovered].filter(Boolean).join("\n"),"balance"),
     node("p",reporter.text));
 }
}
function evidenceTabs(body,steps,output){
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
     if(!panel.hasChildNodes())render(panel);
     panel.scrollTop=0;
   };
   tabs.append(button);panels.push([button,panel]);
   return panel;
 }
 if(steps)add("Explanation steps",steps);
 add("CXAI output",output);
 $("heading").append(node("span",current.d.models[current.model]+" · "+$("method").selectedOptions[0].textContent,"context"));
 if(panels.length>1)body.append(tabs);
 for(const [,panel] of panels)body.append(panel);
 panels[0][0].click();
}
function inspectEvidence(){
 const {item}=getCase(current);
 const trace=activeTrace(item);
 const steps=trace?panel=>explanationSteps(panel,trace,{item,induced:trace.induced,minimum:item.reference===null}):null;
 evidenceTabs(open("Evidence"),steps,panel=>methodOutput(panel,{...item,trace}));
}
$("get-reading").onclick=async()=>{
 const state=current;
 const button=$("get-reading");
 button.disabled=true;
 button.textContent="Reading the evidence…";
 try{
   const res=await fetch("/meeting-agent",{method:"POST",headers:{"Content-Type":"application/json"},
     body:JSON.stringify({choice:state.path.split("/"),realization,agent:"located"})});
   if(!res.ok)throw Error();
   recordings[state.path]={...await res.json(),live:true};
   if(state.path===current.path)displayResponse(getCase(current));
 }catch{
   if(state.path===current.path && realization==="extended")$("reason").textContent="The local reading failed. Try again.";
 }finally{button.disabled=false;button.textContent="Run observer";}
};
$("inspect").onclick=()=>(current.d.live||current.d.recorded)?liveDemo.inspect():inspectEvidence();
async function startDemo(){
 if(location.protocol==="file:"){
   // Only the local file checks the launcher's loopback port. Never send input data.
   const local="http://127.0.0.1:8765/";
   try{
     const ready=await fetch(local+"cxai-ready",{signal:AbortSignal.timeout(1200),redirect:"error",credentials:"omit"});
     if(ready.status===204&&ready.headers.get("X-CXAI-Demo")==="live"){
       location.replace(local+location.hash);
       return;
     }
   }catch{/* The standalone demo also works without the server. */}
   $("offline").hidden=false;
 }
 window.addEventListener("hashchange",render);
 render();
}
startDemo();
