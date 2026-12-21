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

// Coverage is a fraction of absolute attribution, never of the signed logit.
// A tie at the boundary stays together. At 100% include even sub-precision terms.
function contributionSelection(effects,percent){
 const ranked=rankedTerms(effects).filter(i=>effects[i]!==0);
 const total=ranked.reduce((sum,i)=>sum+Math.abs(effects[i]),0);
 let count=0,sum=0;
 while(count<ranked.length){
   const value=Math.abs(effects[ranked[count]]);
   if(percent<100 && sum>=total*(percent/100) && value!==Math.abs(effects[ranked[count-1]]))break;
   sum+=value;
   count++;
 }
 const omitted=ranked.slice(count);
 return {ids:ranked.slice(0,count),total:ranked.length,percent,
   covered:total?sum/total:0,rest:omitted.reduce((s,i)=>s+effects[i],0)};
}

function coveredTrace(trace,data,percent){
 if(!data||!trace)return trace;
 const {effects,extra,target,fullReport}=data;
 const selection=contributionSelection(effects,percent);
 const selected=[...selection.ids].sort((a,b)=>a-b);
 if(selected.length===trace.selected.length&&selected.every((i,j)=>trace.selected[j]===i))
   return {...trace,selection};
 const recorded=new Map(trace.readers.map(r=>[r.index,r]));
 const readers=selected.map(i=>recorded.get(i)??extra[i]);
 const byId=new Map(readers.map(r=>[r.index,r]));
 const rows=readers.map(r=>({description:r.description,value:target+" "+number(effects[r.index],true)}));
 const label=target==="Score"?"the score":target==="Sum"?"the sum":"the "+target.replace(/ logit$/,"")+" score";
 const first=Math.sign(effects[selection.ids[0]]);
 const groups=[first,-first].flatMap(sign=>selection.ids.filter(i=>Math.sign(effects[i])===sign));
 const sentence=i=>{
   const term=effects[i];
   const description=byId.get(i).description;
   return description+(description.endsWith(".")?" It ":" ")+(term<0?"lowers ":"raises ")+label+" by "+number(Math.abs(term))+".";
 };
 const text=groups.map(sentence).join(" ");
 // Preview the strongest effects of either sign before grouping the full text.
 const preview=groups.length>7?selection.ids.slice(0,3).map(sentence).join(" "):null;
 const others=preview?"Concepts outside the selection":"The other concepts";
 const rest=selected.length===selection.total?"":others+" contribute "+number(selection.rest,true)+" in total. ";
 return {...trace,readers,selected,selection,writer:{text,rows,preview},
   reporter:{...fullReport,text:rest+fullReport.text}};
}
