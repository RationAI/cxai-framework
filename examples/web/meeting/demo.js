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
    original:[c.score],concepts:c.concepts,terms:c.terms.map((t,i)=>({name:trace.readers[i].name,values:[t.value],mask:t.mask,key:t.key})),
    bias:c.bias,labels:["Yes logit"],rule:"Positive contributions favor Yes. Negative contributions favor No. Add them to the starting logit to recover the method’s Yes logit. The triangle pair contributes once."};
 }
 if(set==="words"){
   const row=data.words[input],item=row[method],trace=item.trace;
   return {answer:row.scores[0]>row.scores[1]?"Cup":"Pot",score:"Cup "+row.scores[0]+"   /   Pot "+row.scores[1],
     truth:"First option: cup. Second option: pot.",trace,outputs:item.outputs,tokens:row.tokens,original:row.scores,terms:item.blocks,bias:0,labels:["Cup","Pot"],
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
 const names={};
 for(const [key,meaning] of [["5","Same color"],["2","Different colors"]]){
   const active=c.terms.find(t=>t.key===key);
   names[key]=active?.name??data.pairs.pairNames[key];
   const group=node("div");
   group.append(node("strong",meaning),picture(data.pairs.refs[key].image,meaning+" · three training pairs"),
     node("span",names[key]));
   comparison.append(group);
 }
 panel.append(node("h3","What do the two detectors recognize?"),comparison,
   node("p",names["5"]===names["2"]?
     "The naming agent lists colors across examples. Both detectors get the same name.":
     "Each row is one example. Compare the colors within each pair with the name below it.","supplement"));
}
function pairConcepts(c){
 return c.concepts.map(field=>{
   const term=c.terms.find(t=>t.key===field.key);
   const name=term?.name??data.pairs.pairNames[field.key];
   const relevance=term?.mask??[[0,0],[0,0]];
   const share=relevance.flat().reduce((s,x)=>s+x,0);
   const detector=current.method==="ice5grouped"?({"5":"Same color","2":"Different colors"})[field.key]:null;
   const label=node("span",name);
   if(detector)label.append(node("small",detector+" detector"));
   return {...field,label,relevance,share,value:term?.values[0]??0};
 }).sort((a,b)=>b.share-a.share);
}
function pairEvidence(panel,c){
 const grouped=current.method==="ice5grouped";
 const concepts=pairConcepts(c);
 const rows=concepts.map(t=>{
   const cell=node("div","",t.activation?"concept":"inactive");
   if(t.activation)cell.append(maskPanel(t.support,current.input));
   cell.append(t.label);
   return [cell,number(t.activation),number(t.value,true),(100*t.share).toFixed(1)+"%"];
 });
 if(c.bias)rows.push(["Starting logit","",number(c.bias),""]);
 const total=c.terms.reduce((s,t)=>s+t.values[0],c.bias);
 rows.push(["Recovered Yes logit","",number(total,true),""]);
 const table=evidenceTable([grouped?"Assigned name":"Concept","Activation","Attribution","Relevance"],rows);
 table.className="contributions";
 if(grouped)comparePairNames(panel,c);
 panel.append(table,node("p",!c.trace?"No concept contributed. The agent received no evidence.":
   Math.abs(total-c.original[0])<1e-6?"The attributions recover the model’s Yes logit.":
   "ICE gives "+number(total,true)+" for the Yes logit. The model gives "+number(c.original[0],true)+". "+
   ((total>0)===(c.original[0]>0)?"Both favor "+c.answer+".":"The method favors "+(total>0?"Yes":"No")+", but the model predicts "+c.answer+"."),"balance"));
 const details=fold("How to read the scores",c.rule+" The starting logit is "+number(c.bias)+".");
 details.append(node("p","Activation averages the ICE coefficients over two features, the pair and the diamond. Relevance is the concept’s share of absolute attribution. Only nonzero attributions go to the readers."));
 if(grouped)details.append(node("p","After fitting, the two matching-pair concepts are combined. The other three stay separate."));
 const {samples,counts}=data.pairs.fit;
 details.append(node("p",`ICE uses ${samples} training images. For these one-hot features, retaining the most frequent directions minimizes reconstruction error.`),
   evidenceTable(["Detector","Training images"],c.concepts.map(({key})=>[
     ["Red pair","Blue pair","Mixed pair","Orange diamond","Purple diamond","Same-color pair"][key],
     key==="5"?counts[0]+counts[1]:counts[key]
   ])));
 panel.append(details);
}
function tileValues(values,signed){
 const grid=node("div","","tile-values");
 for(const v of values.flat()){
   const text=!v?"0":signed?number(v,true):(100*v).toFixed(1)+"%";
   grid.append(node("span",text,!v?"":v<0?"negative":"positive"));
 }
 return grid;
}
function pairMaps(panel,c){
 panel.append(node("p","Each concept’s signed Yes logit attribution and share of absolute attribution are split evenly across the outlined tiles. A triangle pair counts once. Values are rounded.","supplement"));
 const table=evidenceTable(["Concept","Location","Attribution","Relevance"],pairConcepts(c).map(t=>[
   t.label,maskPanel(t.support,current.input),tileValues(t.attribution,true),tileValues(t.relevance,false)
 ]));
 table.className="fields tile-table";
 panel.append(table);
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
 const {r,native_relevance:native}=item.measures;
 const rows=item.terms.map((t,i)=>[t.name,number(t.presence),number(t.value,!logic),number((r??native)[i])]);
 if(!logic&&item.reference)rows.push(["Starting score","",number(item.reference),""]);
 rows.push(["Recovered score","",number(item.recovered),""],["Model score","",number(item.scores[item.answer]),""]);
 const details=fold("How to read the scores",logic?"The lowest gated truth value determines the score.":
    "Add the signed contributions to the starting score of "+number(item.reference)+". Values are rounded after calculation.");
 const notes=[item.added?"The framework adds attribution or score recovery to this example.":"This example already supplies the scoring rule."];
 if(!meta.shared)notes.push("A pattern can combine several parts of a vehicle.");
 notes.push("Readers see the supplied names, contributions or rule values, and any locations. Additive terms of zero are skipped.");
 details.append(node("p",notes.join(" ")));
 panel.append(node("h3",item.answer+" · "+meta.score),
   evidenceTable(["Concept","Presence",logic?"Attribution (rule)":"Attribution",r?"Relevance":"Native relevance"],rows),
   node("p","Bicycle "+number(item.scores.Bicycle)+" · Motorcycle "+number(item.scores.Motorcycle)+(tie?" · Tied scores":""),"balance"));
 const extra=Object.entries(item.measures).filter(([key])=>key!=="r"&&(r||key!=="native_relevance"));
 if(extra.length){
   const labels={native_scores:"Activation",original_relevance:"Original relevance",native_relevance:"Native relevance"};
   const table=evidenceTable(["Concept",...extra.map(([key])=>labels[key])],item.terms.map((t,i)=>[t.name,...extra.map(([,values])=>number(values[i]))]));
   table.className="fields";
   panel.append(node("h3","Native scores"),table);
 }
 panel.append(details);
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
 panel.append(node("h3","Attributions"),evidenceTable(["Concept",...c.labels],rows),node("p",outcome,"balance"),fold("How to read the scores",c.rule+" The starting score is "+number(c.bias)+"."));
 if(current.set==="words"){
   const {native_scores,c:presence,r}=c.outputs[0];
   const table=evidenceTable(["Concept","Activation","Presence","Relevance"],c.terms.map((t,i)=>
     [t.name,number(native_scores[i]),number(presence[i]),number(r[i])]));
   table.className="fields";
   panel.append(node("h3","Concept scores · Cup and Pot"),table);
 }
}
const mapLabels={native_maps:"Native response",concept_maps:"Presence",attribution_maps:"Attribution",relevance_maps:"Relevance"};
function vehicleMaps(panel,{item}){
 const fields=Object.entries(item.maps);
 panel.append(node("p",item.answer+" · Blue marks positive values and red marks negative values. White means zero. Each column uses one scale across all concepts.","supplement"));
 const scale=peak=>peak===0?"0":Number(peak.toPrecision(3)).toString();
 const headers=fields.map(([key,{peak}])=>{
   const title=node("span",mapLabels[key]);
   title.append(node("small","Max |value| "+scale(peak)));
   return title;
 });
 const table=evidenceTable([picture(imageFor("vehicles",current.input),"Input drawing"),...headers],
   item.terms.map((t,i)=>[t.name,...fields.map(([key,field])=>picture(field.images[i],t.name+" · "+mapLabels[key]))]));
 table.className="fields drawings";
 panel.append(table);
 for(const [key,reason] of Object.entries(item.undefined)){
   panel.append(node("p",mapLabels[key]+" map unavailable. "+reason+".","supplement"));
 }
}
function tokenMaps(panel,c){
 panel.append(node("p","A detector can respond to an early word even when the prediction uses the final token. The readers receive the peak token and the two scalar attributions.","supplement"));
 for(const [key,label] of Object.entries(mapLabels)){
   const [a,b]=c.outputs.map(row=>row[key]);
   const shared=a.every((row,i)=>row.every((v,j)=>v===b[i][j]));
   for(const [idx,field] of (shared?[a]:[a,b]).entries()){
     const table=evidenceTable(["Token",...c.terms.map(t=>t.name)],field.map((row,i)=>
       [c.tokens[i],...row.map(value=>number(value,key==="attribution_maps"))]));
     table.className="fields token-table";
     panel.append(node("h3",label+" · "+(shared?"Cup and Pot":c.labels[idx])),table);
   }
 }
}
function digitMaps(panel,c){
 const rows=c.terms.map(t=>{
   const left=t.name.startsWith("Left");
   const crop=node("div","","digit-crop"+(left?"":" right"));
   crop.append(picture(imageFor("digits",current.input),left?"Left digit":"Right digit"));
   return [t.name,crop,number(t.values[0],true)];
 });
 panel.append(node("p","Each attribution belongs to one whole digit. The method gives no pixel-level attribution.","supplement"),
   evidenceTable(["Concept","Location","Attribution"],rows));
}
const localizations={pairs:pairMaps,vehicles:vehicleMaps,words:tokenMaps,digits:digitMaps};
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
 add("Localizations",localizations[current.set]);
 const calls=c.trace?add("Agent steps",agentEvidence):null;
 $("heading").append(node("span",d.models[model]+" · "+d.methods[method],"context"));
 if(panels.length>1)body.append(tabs);
 for(const [,panel] of panels)body.append(panel);
 (panels.find(([,p])=>p.getAttribute("aria-label")===selected)??panels[0])[0].click();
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
function inspectEvidence(selected="Concepts"){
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
         inspectEvidence("Agent steps");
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
