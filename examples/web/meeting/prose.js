"use strict";

// Only display the composed explanation. The raw LM reply belongs in the trace.
function writerParagraph(writer) {
  return writer.text;
}

// LF-CBM supplies signed terms even when there is no localized evidence.
function rankedTerms(terms){
 return terms.map((_,i)=>i).sort((a,b)=>Math.abs(terms[b])-Math.abs(terms[a]));
}
function linearSummary(names,responses,terms,baseline,recovered){
 const ranked=rankedTerms(terms).filter(i=>terms[i]!==0);
 const top=ranked.slice(0,3);
 const sentences=top.map(i=>{
   const level=responses[i]<0?"below-average":"above-average";
   const direction=terms[i]<0?"lowers":"raises";
   return "The "+level+" response to “"+names[i]+"” "+direction+" the score by "+number(Math.abs(terms[i]))+".";
 });
 const rest=ranked.slice(top.length).reduce((sum,i)=>sum+terms[i],0);
 const remainder=ranked.length>top.length?"The other contributions total "+number(rest,true)+". ":"";
 return {
   text:sentences.join(" ")||"All concept contributions are zero.",
   recovery:remainder+"With the baseline of "+number(baseline)+", the recovered score is "+number(recovered)+"."
 };
}

// Same selector as cxai.agents.select. The attribution rule only affects reporting.
function selectRelevant(relevance,threshold){
 if(!(threshold>=0&&threshold<=1)||relevance.some(r=>!(r>=0&&r<=1)))
   throw Error("Expected relevance and threshold in [0,1]");
 return relevance.flatMap((r,i)=>r>threshold?[i]:[]);
}

function attributionReport(effects,selected,targets){
 const ids=new Set(selected);
 const omitted=effects.filter((v,i)=>!ids.has(i)&&v.some(x=>x!==0));
 const rest=targets.map((_,j)=>omitted.reduce((s,v)=>s+v[j],0));
 const coverage=targets.map((_,j)=>{
   const total=effects.reduce((s,v)=>s+Math.abs(v[j]),0);
   if(!total)return null;
   const missing=omitted.reduce((s,v)=>s+Math.abs(v[j]),0);
   if(!missing)return 1;
   const included=selected.reduce((s,i)=>s+Math.abs(effects[i][j]),0);
   return Math.min(included/total,1-Number.EPSILON);
 });
 return {coverage,rest:omitted.length?rest:null};
}

function selectedTrace(trace,data,threshold){
 if(!trace?.relevance)return trace;
 const selected=selectRelevant(trace.relevance,threshold);
 const ids=selected.slice().sort((i,j)=>trace.relevance[j]-trace.relevance[i]);
 const selection={ids,threshold,total:trace.relevance.length};
 if(data?.effects)Object.assign(selection,attributionReport(data.effects,selected,data.targets),{targets:data.targets});
 const base={...trace,selection,threshold,selected};

 if(selected.length===trace.selected.length&&selected.every((i,j)=>trace.selected[j]===i))
   return base;
 const empty="No concept exceeds this threshold. Lower it to include more concepts.";
 if(data.emptyReport)return {...base,readers:[],pending:false,writer:{text:empty,rows:[]},reporter:data.emptyReport};
 const {effects,extra,targets,fullReport}=data;
 const recorded=new Map(trace.readers.map(r=>[r.index,r]));
 const readers=selected.map(i=>recorded.get(i)??extra[i]);
 const pending=readers.some(r=>(r.relevanceView??r.relevance_view)?.observation===null);
 const byId=new Map(readers.map(r=>[r.index,r]));
 const format=v=>targets.map((t,j)=>t+" "+number(v[j],true)).join(" · ");
 const rows=readers.map(r=>({description:r.description,value:format(effects[r.index])}));
 const single=targets.length===1;
 const order=selected.slice();
 if(single){
   order.sort((i,j)=>Math.abs(effects[j][0])-Math.abs(effects[i][0]));
   const first=Math.sign(effects[order[0]]?.[0]);
   order.sort((i,j)=>Number(Math.sign(effects[j][0])===first)-Number(Math.sign(effects[i][0])===first));
 }
 const sentence=i=>{
   const description=byId.get(i).description;
   const clauses=targets.map((target,j)=>{
     const term=effects[i][j];
     const label=single?(target==="Score"?"the score":target==="Sum"?"the sum":"the "+target.replace(/ logit$/,"")+" score"):"the "+target+" score";
     return term===0?"leaves "+label+" unchanged":(term<0?"lowers ":"raises ")+label+" by "+number(Math.abs(term));
   });
   return description+(description.endsWith(".")?" It ":" ")+clauses.join(" and ")+".";
 };
 const text=order.map(sentence).join(" ")||empty;
 const preview=order.length>3?ids.slice(0,3).map(sentence).join(" "):null;
 const others=preview?"Concepts outside the selection":"The other concepts";
 const rest=selection.rest?others+" contribute "+(single?number(selection.rest[0],true):format(selection.rest))+" in total. ":"";
 return {...base,readers,pending,writer:{text,rows,preview},reporter:{...fullReport,text:rest+fullReport.text}};
}
