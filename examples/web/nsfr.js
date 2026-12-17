// Fixed perception, intervenable reasoning. A mask indexes the cached model call
// retaining exactly those detections. No thresholds are learned in the browser.
const patterns = {
  "red-triangle": {
    name:"NSFR · Red triangle",
    question:"Does a red triangle have a match?",
    rule:"Yes if a blue or yellow circle or square is nearby."
  },
  twopairs:{
    name:"NSFR · Two pairs", question:"Can the four objects form two pairs?",
    rule:"Pair by shape. One pair must match in color and the other must differ."
  },
  closeby:{
    name:"NSFR · Close by", question:"Are any two objects close together?",
    rule:"A learned function of the distance between object centers measures closeness."
  }
};
const nsfrChoice={
  title:"Kandinsky · NSFR",
  models:Object.fromEntries(Object.entries(patterns).map(([k,p])=>[k,p.name])),
  methods:{groups:"Sufficient groups",shapley:"Object Shapley"}
};

function nsfrExample(model, method, input){
  const run=examples.nsfr[model], item=run.samples[input];
  const {parts,values,masks:groups}=item, original=values.at(-1), yes=original>run.threshold;
  const label=input.startsWith("true/");
  const groupMode=method==="groups";
  const terms=parts.map(p=>({name:p.id+" · "+p.name,value:p.value}));
  const reference=values[0], recovered=terms.reduce((s,t)=>s+t.value,reference);
  const trace=item[method].trace;
  const count=Object.keys(run.scores).length;
  return {
    item,groupMode,threshold:run.threshold,
    original,answer:yes?"Yes":"No", correct:yes===label, truth:"Label · "+(label?"Yes":"No"),
    name:"Score",result:{trace,terms,reference,recovered},say:trace.writer.raw,
    caption:patterns[model].rule+" NSFR says Yes above "+run.threshold+". We tested all "+values.length+" subsets with the detector fixed. Hiding an object sets its vector to zero before reasoning.",
    method:"Object names come from the detector’s color and shape predictions. Each Shapley value averages the score change when adding one detection across every order. The empty scene has a nonzero score because the reasoner uses a smooth approximation to logical OR.",
    evaluation:"Shindo, Dhami and Kersting’s NSFR combines a pretrained YOLOv5 detector with differentiable logic. We ran four reasoning steps on each image separately. It classified "+run.correct+" of "+count+" images in the released "+model+" demo test split correctly. These figures apply only to that split. The subset tests and Shapley values are our additions. Image "+input+".png.",
    note:groups.length?"Click a group to keep only its objects. Try removing one more object. Does the answer change?":"No subset of detections reaches the threshold. Try keeping just the objects you think matter."
  };
}

function groupIds(mask,parts){
  return parts.filter((_,i)=>mask & (1<<i)).map(p=>p.id).join(" + ");
}

function showPattern(view,art,model){
  const {item,threshold,groupMode}=view;
  const {parts,values,masks:groups}=item;
  const all=values.length-1;
  let active=all;
  const board=document.createElement("div");
  board.className="objects";
  board.append(art);
  $("picture").replaceChildren(board);
  $("picture").className="pattern";
  $("challengeRule").textContent=patterns[model].rule;
  const state=document.createElement("span");
  state.setAttribute("aria-live","polite");
  const reset=document.createElement("button");
  reset.textContent="Reset";
  reset.onclick=()=>apply(all);
  $("intervene").replaceChildren(state,reset);
  // Keep the letters clear of nearby shapes, even on a small screen.
  const taken=parts.map(p=>p.box);
  const regions=parts.map((p,i)=>{
    const b=document.createElement("button"),[x,y,x2,y2]=p.box;
    Object.assign(b.style,{left:x*100+"%",top:y*100+"%",width:(x2-x)*100+"%",height:(y2-y)*100+"%"});
    b.title=p.id+" · "+p.name;
    b.setAttribute("aria-label","Include "+b.title);
    const letter=document.createElement("span");
    letter.textContent=p.id;
    const cx=(x+x2)/2,cy=(y+y2)/2;
    const offsets=[[cx,y-.05],[cx,y2+.05],[x-.05,cy],[x2+.05,cy]];
    const [lx,ly]=offsets.find(([a,c])=>a>=0 && a<=1 && c>=0 && c<=1 &&
      taken.every(([l,t,r,d])=>a+.043<l || a-.043>r || c+.043<t || c-.043>d)) || offsets[0];
    taken.push([lx-.045,ly-.045,lx+.045,ly+.045]);
    letter.style.left=(lx-x)*100/(x2-x)+"%";
    letter.style.top=(ly-y)*100/(y2-y)+"%";
    b.append(letter);
    b.onclick=()=>apply(active^(1<<i));
    board.append(b);
    return b;
  });
  const buttons=[];
  if(groupMode){
    $("terms").replaceChildren();
    for(const mask of groups){
      const b=document.createElement("button");
      b.innerHTML=termRow(groupIds(mask,parts),number(values[mask]));
      b.setAttribute("aria-label","Keep only "+groupIds(mask,parts));
      b.onclick=()=>apply(mask);
      buttons.push([mask,b]);
      $("terms").append(b);
    }
    if(!groups.length) $("terms").textContent="No group crosses the threshold.";
    $("balance").textContent="Full scene "+number(view.original)+" · Yes above "+threshold;
    $("balance").className="";
  } else {
    $("balance").textContent="Baseline "+number(values[0])+" + contributions ≈ "+number(view.original);
  }
  function apply(mask){
    active=mask;
    regions.forEach((b,i)=>b.setAttribute("aria-pressed",!!(mask&(1<<i))));
    buttons.forEach(([m,b])=>b.setAttribute("aria-pressed",mask===m));
    reset.hidden=mask===all;
    state.textContent=reset.hidden?"Click any object to hide it from the reasoner":
      "With "+(groupIds(mask,parts)||"no objects")+" → "+(values[mask]>threshold?"Yes":"No")+" ("+number(values[mask])+")";
    $("outputTitle").textContent=reset.hidden?"Model prediction":"Original prediction";
    $("agent").textContent=reset.hidden?"Agent explanation":"Agent · original scene";
  }
  apply(all);
}

function patternDetails(view){
  const {parts,values,masks:groups}=view.item;
  const rows=groups.map(m=>termRow(groupIds(m,parts),number(values[m]))).join("");
  return `<h4>Smallest groups by inclusion</h4>
    <p>Each group alone gives Yes. Every proper subset gives No.</p>
    ${rows || "None of the subsets gives Yes."}
    <details><summary>Remove one detection</summary>
      ${parts.map((p,i)=>termRow("Without "+p.id+" · "+p.name,number(values[(values.length-1)^(1<<i)]))).join("")}
    </details><h4>Object Shapley values</h4>`;
}

const patternTour=[
  ["nsfr","red-triangle","groups","true/000002","writer","Which objects are enough?","Click C + E to keep just the circle and triangle. Hide either one and the answer flips."],
  ["nsfr","red-triangle","groups","true/000000","writer","Two ways to get Yes.","Either pair is enough. Removing any one object leaves the answer unchanged. Does that make every object irrelevant?"],
  ["nsfr","red-triangle","shapley","true/000000","writer","Same scene, different question.","Shapley gives credit for helping across many smaller scenes. Both pairs matter, even though neither is necessary."],
  ["nsfr","red-triangle","groups","false/000007","writer","The model disagrees with the label.","Keep just the pair. The learned proximity rule accepts it. The agent can accurately describe a model mistake."],
  ["nsfr","twopairs","groups","true/000000","writer","A rule that needs four objects.","The yellow circles match. The squares differ in color. Try removing any object."],
  ["nsfr","closeby","groups","true/000004","writer","How many alternatives did you hear?","Three different pairs suffice. Check the agent’s wording against the groups, then test each pair."]
];
