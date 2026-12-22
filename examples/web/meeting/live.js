"use strict";
// Live inference and recorded examples use the same presentation and evidence.
const liveDemo=(()=>{
 let serial=0,result,displayTrace,custom=null,previous="",target=null;
 const text=()=>current.set==="language";
 const displayNames=o=>o.naming?.names??o.names;
 const featureNames=()=>current.model==="lf_cbm";
 const prefix=()=>document.getElementById("live-prefix");
 function reset({d,set,input}){
   ++serial;
   thresholdControl();
   result=null;
   if(previous!==set+"/"+input){custom=null;target=null;}
   $("logit-control").hidden=!d.targets;
   previous=set+"/"+input;
   $("lab").classList.toggle("live",!!(d.live||d.recorded));
   $("live-controls").hidden=!d.live;
   $("inspect").disabled=$("method").disabled=false;

 }
 function show({d,set,model,method,input}){
   $("lab").dataset.dataset=set;
   options("dataset",Object.fromEntries(Object.entries(datasets).map(([k,v])=>[k,v.name])),set);
   options("model",d.models,model);
   $("model").disabled=Object.keys(d.models).length===1;
   options("method",text()?d.methods:{...d.methods,terms:featureNames()?"Label-free CBM":"Linear feature weights"},method);
   $("method").disabled=Object.keys(d.methods).length===1;
   if(d.targets){
     const choices=d.targets.map((name,i)=>new Option(name+" · "+i,String(i),false,i===target));
     choices.sort((a,b)=>a.text.localeCompare(b.text));
     $("logit").replaceChildren(new Option("Predicted class","",false,target===null),...choices);
     $("logit").onchange=()=>{target=$("logit").value===""?null:Number($("logit").value);run();};
   }
   $("inputs").replaceChildren(...d.inputs.map((k,i)=>new Option(d.labels[i],k,false,k===input)));
   $("inputs").onchange=()=>go([set,model,method,$("inputs").value].join("/"));
   $("question").textContent=document.title=d.question;
   $("input-kind").textContent=text()?"Prefix":"Image";
   $("digit-task").hidden=$("pattern").hidden=true;
   $("vehicle-task").hidden=false;
   $("vehicle-task").textContent=text()?(d.recorded?"Switch layers.":"Edit the passage or switch layers.")+" Each sparse autoencoder reconstructs a different point in the same frozen language model.":
     set==="imagenet"&&method!=="terms"?"The highest logit wins. "+(method==="crp"?"CRP traces the selected class score through individual channels.":"Concepts are fitted on ten other photos of "+(d.recorded?"the predicted":"the selected")+" class.")+" Names describe patterns in reference photos. A response here does not establish that the named object is present.":
     "The highest of "+d.count+" scores wins. "+(featureNames()?"Concept names come from the trained model.":"This classifier uses feature channels.")+(set==="places365"?" The photos are from ImageNet and have no reference scene label.":"");
   if(d.recorded)$("vehicle-task").textContent+=" "+d.notes[input];
   $("run-prefix").hidden=!text();
   $("open-upload").hidden=text();
   $("reset-input").onclick=()=>{custom=null;showCase(current.path);};
   $("open-upload").onclick=()=>$("upload").click();
   $("upload").onchange=async e=>{
     const file=e.target.files[0];e.target.value="";
     if(!file)return;
     if(file.size>5500000){$("truth").textContent="Choose a JPEG, PNG or WebP under 5.5 MB.";return;}
     const id=serial,reader=new FileReader();
     reader.onload=()=>{if(serial===id){custom=reader.result.split(",")[1];run();}};
     reader.readAsDataURL(file);
   };
   $("stimulus").replaceChildren();
   if(text()){
     const box=node("textarea");
     box.readOnly=!!d.recorded;box.id="live-prefix";box.maxLength=2000;box.setAttribute("aria-label","Text for GPT-2");
     box.oninput=()=>{
       ++serial;custom=box.value;result=null;thresholdControl();
       $("answer").textContent="Prefix edited";$("score").textContent=$("truth").textContent="";
       $("response").hidden=$("recovery").hidden=$("inspect").disabled=true;
       $("writer-heading").textContent="Run the model to update the explanation.";
       $("reset-input").hidden=false;
     };
     $("stimulus").append(box);
     $("run-prefix").onclick=()=>run();
   }
   const index=d.inputs.indexOf(input);
   $("before").disabled=index===0;
   $("after").disabled=index===d.inputs.length-1;
   $("after").textContent=text()?"Next prefix →":"Next image →";
   $("counter").textContent=(index+1)+" / "+d.inputs.length;
   $("tour").textContent="Guided tour";
   run();
 }
 async function run(){
   const request=++serial;
   thresholdControl();
   displayTrace=null;
   result=null;
   const mode=realization==="extended"&&document.body.dataset.observer?"located":"peaks";
   $("report").classList.remove("many");
   $("truth").textContent=$("writer-heading").textContent=$("score").textContent="";
   $("availability").hidden=$("inspect").disabled=$("response").hidden=$("recovery").hidden=true;
   $("reset-input").hidden=custom===null;
   $("answer").textContent=current.d.recorded?"Loading recording…":mode==="peaks"?"Running…":"Reading evidence…";
   if(!text())$("stimulus").replaceChildren();
   else {prefix().disabled=true;prefix().value=custom??prefix().value;}
   try{
     let o;
     if(current.d.recorded)o=await gallery.replay(current.path,realization);
     else{
       const response=await fetch("/pretrained",{method:"POST",headers:{"Content-Type":"application/json"},
         body:JSON.stringify({choice:current.path.split("/"),version:realization,agent:mode,custom,target})});
       if(!response.ok)throw Error("Live server unavailable.");
       o=await response.json();
     }
     if(request!==serial)return;
     if(o.error)throw Error(o.error);
     result=o;
     if(o.naming?.source){
       const task=$("vehicle-task");
       if(!task.querySelector(".suggestion"))task.append(node("span"," Feature names are tentative. See the reference examples under Show evidence.","suggestion"));
     }
     if(text())prefix().value=o.text;
     else $("stimulus").replaceChildren(picture(o.image,"Classifier input"));
     $("truth").textContent=o.reference?(text()?"Next word in the passage: ":"Dataset label: ")+o.reference:(text()?"Custom prefix":"");
     $("answer").textContent=text()?JSON.stringify(o.answer):o.answer;
     $("score").textContent="Logit "+number(o.winner_score??o.score);
     $("response").hidden=$("recovery").hidden=$("inspect").disabled=false;
     const title=current.set!=="imagenet"?"":" · "+o.target_name+(o.target!==o.winner?" logit "+number(o.score):"");
     if(o.method&&!o.trace){
       const values=o.terms??o.sobol;
       const ids=rankedTerms(values).filter(i=>values[i]!==0).slice(0,3);
       $("writer-heading").textContent=(o.terms?"Largest contributions":"Sobol importance")+title;
       $("response").textContent=ids.map(i=>displayNames(o)[i]+" "+number(values[i],!!o.terms)).join(", ")||"All values are zero.";
       $("recovery").textContent="Reconstructed logit "+number(o.induced)+". "+(o.terms?"Adding all terms to the baseline of "+number(o.baseline)+" gives "+number(o.recovered)+".":"Sobol indices measure sensitivity. They do not add up to a logit.");
       return;
     }
     if(!o.trace&&!text()&&o.terms){
       const summary=linearSummary(displayNames(o),o.native,o.terms,o.baseline,o.recovered);
       $("writer-heading").textContent="Largest concept contributions"+title;
       $("response").textContent=summary.text;
       $("recovery").textContent=summary.recovery;
       return;
     }
     if(o.trace){
       $("writer-heading").textContent=text()?"Largest effects on the reconstructed score":"Largest contributions"+title;
       updateThreshold();
       if(displayTrace.reporter)return;
     }else{
       $("writer-heading").textContent=text()?"Active SAE features":"Model responses"+title;
       $("response").textContent=text()?o.ids.length+" of "+o.size+" features activate across the prefix. Inspect their token responses.":
          "The model supplies standardized feature responses. The extension adds a breakdown of the score.";
     }
     $("recovery").textContent=o.trace?.reporter?.text??(text()?"After SAE reconstruction, this token’s logit is "+number(o.induced)+"."+(o.trace?" Removing "+o.path.length+" activations in sequence leaves "+number(o.baseline)+".":""):
        o.terms?"The baseline of "+number(o.baseline)+" plus all "+o.size+" terms gives "+number(o.recovered)+".":"");
   }catch(error){
     if(request!==serial)return;
     $("answer").textContent=current.d.recorded?"Recording unavailable":"Couldn’t run this input";
     $("response").hidden=false;
     $("response").textContent=current.d.recorded?"Check your connection and reload the page, or choose another input.":error.message;
   }finally{if(request===serial&&text())prefix().disabled=false;}
 }
 function updateThreshold(){
   if(!result?.trace)return;
   displayTrace=selectedTrace(result.trace,result.selectionData,$("threshold").valueAsNumber);
   thresholdControl(displayTrace.selection);
   showWriter(displayTrace.writer);
   if(displayTrace.reporter)$("recovery").textContent=displayTrace.reporter.text;
 }
 function about(){
   const body=open(current.d.name);
   const detail=text()?[
     "GPT-2 Small scores the next token after a start token and up to 127 input tokens. LAMBADA provides a reference word, which can span several tokens.",
     "The sparse autoencoder (SAE) uses published JBloom weights. Feature IDs are local to the selected layer. Its reconstructed residual goes through the remaining GPT-2 layers, measuring the same token’s logit.",
     "Extended selects up to 12 active token–feature pairs by absolute activation times gradient at the reconstruction. It removes them in that order. A positive effect means removal lowered the logit. These changes depend on order. Untested activations remain in the final score."]:
     ["The frozen classifier receives the displayed 224 × 224 crop. Switching the model changes the classifier.",
      "LF-CBM supplies the names and a linear readout of standardized responses. A linear baseline reads standardized features directly. Generated names are suggestions based on reference examples.",
      "Extended uses sigmoid for presence. It decomposes each weighted response on the 7 × 7 grid. "+(current.set.startsWith("cifar")?"CLIP’s global token and output bias are shared evenly over the grid.":"The network averages the grid before classification.")];
   if(result?.method){
     detail.splice(1,2,"All methods use the frozen final 7 × 7 grid of ResNet-50. Each score uses the selected class weights and bias, including any learned projection and standardization.",methodNote(result),
       "Reference photos come from ImageNetV2. IDs are local to the shown method and class. The observer sees the current photo beside a copy with peak relevance outlined.",
       "Extended converts nonnegative responses to presence using one minus exp(−response). These are display scales, not probabilities.");
   }
   if(current.d.recorded)body.append(node("p","Recorded example. The prediction, method output and agent calls were computed in advance. The threshold changes which concepts you see. These examples were selected for comparison and do not estimate accuracy."));
   for(const p of detail)body.append(node("p",p));
   body.append(node("p","Relevance is one minus exp(−|effect|), distributed in proportion to absolute local effects. The selector keeps concepts whose relevance exceeds the threshold. The observer interprets up to three of the most relevant concepts and any ties. Only the reporter compares these with the model score."));
 }
 function naming(panel,o){
   const {model,prompt,records,source}=o.naming;
   const details=node("details","","reference-naming");
   details.append(node("summary","How the concepts were named"),
     node("p",(source??("The namer sees three high-response patches from separate ImageNetV2 photos for “"+o.target_name+"”."))+" It never sees the current prediction, class name or input.","supplement"),
     node("h4","Naming prompt · "+model),node("p",prompt));
   if(source)details.append(node("p","These are tentative labels. Features without a usable label keep their IDs.","supplement"));
   if(Object.values(records).some(r=>r.reviewed))details.append(node("p","A second AI reviewed these suggestions against the patches. The labels describe the examples. They do not establish what the network detects.","supplement"));
   if(o.method==="crp")details.append(node("p","Names for the strongest channels use reference images for this logit. Names are reused for the same channel and class.","supplement"));
   if(o.method==="mcd")details.append(node("p","The residual combines the remaining directions and has no visual label.","supplement"));
   for(const [i,r] of Object.entries(records)){
     const row=node("div","","observer-call");
     row.append(node("h4",o.names[i]),r.text?node("pre",r.text,"naming-text"):picture(r.image,o.names[i]+" · three patches sent to the namer"),
       node("p","Namer reply · "+r.reply,"supplement"),
       node("strong",(r.repeated?"Repeated token":r.reviewed?"AI-reviewed label":"Display label")+" · "+displayNames(o)[i]));
     details.append(row);
   }
   panel.append(details);
 }
 function inspect(){
   if(!result)return;
   const o=result;
   const steps=o.trace||o.naming?panel=>{
     if(o.naming)naming(panel,o);
     else if(featureNames()&&!o.method)panel.append(node("p","The label-free CBM supplies its concept names. No naming call is needed.","supplement"));
     else panel.append(node("p","These IDs identify features in the model. No semantic names were supplied.","supplement"));
     if(o.trace)explanationSteps(panel,displayTrace,{names:displayNames(o),induced:o.induced==null?null:number(o.induced)});
     else panel.querySelector("details").open=true;
   }:null;
   const body=open(current.set==="imagenet"?"Evidence · "+o.target_name:"Evidence");
   evidenceTabs(body,steps,panel=>modelEvidence(panel,o));
 }
 function methodNote(o){
   switch(o.method){
     case "ice":return "ICE fits six directions to 490 spatial vectors. The mean coefficient times the class weight gives each contribution. The mask marks cells above the midpoint of the coefficient range.";
     case "mcd":return "MCD fits six rank-four subspaces. The residual contains everything outside their span. Together they reconstruct the original score. Response is the mean component norm.";
     case "craft":return "CRAFT fits six directions on 90 overlapping crops. Sobol indices measure importance for the reconstructed logit. Extended adds signed terms using the affine head and distributes them over detector Grad-CAM maps.";
     case "crp":return "CRP sums each channel’s contributions to the selected logit. For the three largest magnitudes, including ties, it propagates each channel separately to the input. Response is the sum of channel activations.";
   }
 }
 function modelEvidence(body,o){
   const scoreRows=[["Model",number(o.score)]];
   if(o.induced!==undefined)scoreRows.push(["From reconstructed state",number(o.induced)]);
   if(o.terms)scoreRows.push([text()?"Remaining score":"Baseline",number(o.baseline)],["Sum of effects plus "+(text()?"remainder":"baseline"),number(o.recovered)]);
   outputTable(body,[text()?"Token "+JSON.stringify(o.answer):o.target_name??o.answer,"Logit"],scoreRows);
   const choices=node("details");choices.append(node("summary","Top five predictions"));
   outputTable(choices,["Prediction","Logit"],o.top.map(([name,value])=>[JSON.stringify(name),number(value)]));
   body.append(choices);
   if(o.path){
     body.append(node("h3","Removal sequence"),node("p","Starting from the reconstruction, remove the largest activation × gradient magnitudes in order. Effects depend on order. A dash means untested.","supplement"));
     let last=o.induced;
     outputTable(body,["Feature","Token","Effect","After removal"],o.path.map(p=>{
       const change=last-p.score;last=p.score;
       return [o.names[p.feature],p.token+" · "+JSON.stringify(o.tokens[p.token]),number(change,true),number(last)];
     }));
   }
   if(o.method)body.append(node("p",methodNote(o),"supplement"));
   const tested=new Set(o.path?.map(p=>p.feature));
   const indices=o.names.map((_,i)=>i);
   const strength=i=>Math.abs((o.terms||o.sobol||o.native)[i]);
   indices.sort((a,b)=>strength(b)-strength(a)||Math.abs(o.native[b])-Math.abs(o.native[a]));
   body.append(node("h3",text()?"Features active in the prefix" :o.method?"Concepts for "+o.target_name:"Responses and weights"),
     node("p",text()?"Peak is the highest activation over tokens. Select an ID to see the response at every position.":o.method?"Select a row to inspect the maps. These are the method’s own IDs. Search by ID or proposed name.":"Select a response to inspect its maps when available. The response is measured relative to the training mean.","supplement"));
   const search=node("input","","live-search");search.type="search";search.placeholder="Search "+indices.length+" responses";
   search.setAttribute("aria-label",search.placeholder);
   const table=node("div"),maps=node("div");body.append(search,table,maps);
   function focus(i){
     if(!text()&&!o.maps&&!o.native_maps)return;
     maps.replaceChildren(node("h3",o.names[i]));
     if(text()){
       const sequence=node("p","","live-tokens"),max=o.native[i];
       o.tokens.forEach((token,j)=>{
         const v=o.responses[i][j],word=node(v===max?"mark":"span",token);
         word.style.backgroundColor="rgba(104,95,241,"+(.35*v/max)+")";
         word.title="Token "+j+" · response "+number(v);sequence.append(word);
       });
       maps.append(node("p","Darker tokens have higher activation. The outline marks the peak.","supplement"),sequence);
     }else if(o.maps||o.native_maps){
       if(o.exemplars?.[i]){
         const examples=node("div","","live-exemplars");
         for(const src of o.exemplars[i])examples.append(picture(src,"High response on a separate photograph"));
         maps.append(node("h4","Reference patches · ImageNetV2 · "+o.target_name),examples,
           node("p","Peak responses on three separate photos. Only the namer uses these references when proposing a label.","supplement"));
       }
       const panels=node("div","","bird-grid");
       for(const [label,key,values] of [[o.method?"Concept map":"Presence","concept_maps",o.native_maps??o.maps],["Relevance","relevance_maps",o.relevance]]){
         if(!values)continue;
         const cell=node("div");cell.append(node("h4",label),birdMap({image:o.image,[key]:values},i,key,o.names[i]));panels.append(cell);
       }
       function signedMap(values,label){
       const effect=node("div"),field=node("div","","bird-map");
       field.style.backgroundImage="url("+o.image+")";
       const max=Math.max(...values.flat().map(Math.abs));
       for(const v of values.flat()){
         const pixel=node("span");
         pixel.style.backgroundColor="rgba("+(v<0?"192,39,48":"18,80,219")+","+(max ? .8*Math.abs(v)/max : 0)+")";
         pixel.title=number(v,true);field.append(pixel);
       }
       effect.append(node("h4",label),field);panels.append(effect);
       }
       if(o.effects)signedMap(o.effects[i],o.method==="crp"?"Channel effect":"Signed effect");
       if(o.conditioned?.[i])signedMap(o.conditioned[i],"Input propagation");
       maps.append(panels,node("p","Bright cells mark high responses. "+(o.effects?"Blue indicates positive effects, red negative. ":"")+"Each map uses its own peak.","supplement"));
       if(o.method==="crp")maps.append(node("p",o.conditioned[i]?"Input propagation sums conditional LRP within each 32 × 32 tile. Stabilization can change the total. The relevance map uses the tile magnitudes.":"Only the layer response is shown for this channel. Input propagation is limited to the strongest channels.","supplement"));
     }
   }
   function refresh(){
     table.replaceChildren();
     const query=search.value.toLowerCase();
     const found=indices.filter(i=>[o.names[i],displayNames(o)[i]].some(s=>s.toLowerCase().includes(query))).slice(0,query?50:(o.method?7:5));
     const columns=[o.method||featureNames()?"Concept":"Feature",text()?"Peak":"Response"];
     if(o.sobol)columns.push("Sobol");
     if(o.weights)columns.push("Weight");
     if(o.terms)columns.push("Effect");
     if(o.r||o.native_relevance)columns.push(o.r?"Relevance":"Magnitude");
     outputTable(table,columns,found.map(i=>{
       const link=node(text()||o.maps||o.native_maps?"button":"span",o.names[i]);link.onclick=()=>{focus(i);maps.scrollIntoView({block:"nearest"});};
       const cells=[link,number(o.native[i])];
       if(o.sobol)cells.push(number(o.sobol[i]));
       if(o.weights)cells.push(number(o.weights[i]));
       const known=!o.path||tested.has(i);
       if(o.terms)cells.push(known?number(o.terms[i],true):"—");
       if(o.r||o.native_relevance)cells.push(known?number((o.r||o.native_relevance)[i]):"—");
       return cells;
     }));
     if(found.length)focus(found[0]);else maps.replaceChildren();
   }
   search.oninput=refresh;refresh();
   const {trace,naming,selectionData,...raw}=o;
   numericalOutput(body,raw);
 }
 return {reset,show,run,about,inspect,updateThreshold};
})();
