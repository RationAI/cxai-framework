"use strict";

// Static replays carry both method versions. Only the current input is downloaded.
const gallery=(()=>{
 const {base,datasets}=JSON.parse(document.getElementById("gallery").textContent);
 let lastPath,last;
 async function load(path){
   const response=await fetch(base+path.replaceAll("/","-")+".gz");
   if(!response.ok)throw Error("Recording unavailable. Try another input or reload the page.");
   const bytes=new Uint8Array(await response.arrayBuffer());
   // A CDN can already have decoded the gzip content.
   const body=bytes[0]===31&&bytes[1]===139?
     new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip")):bytes;
   const data=await new Response(body).json();
   if(data.choice.join("/")!==path)throw Error("This recording belongs to another example.");
   return data;
 }
 async function replay(path,version){
   if(path!==lastPath){
     lastPath=path;
     last=load(path).catch(e=>{if(lastPath===path)lastPath=null;throw e;});
   }
   const {extended,original,shared}=await last;
   if(version==="extended")return extended;
   return {...Object.fromEntries(shared.map(key=>[key,extended[key]])),...original};
 }
 return {datasets,replay};
})();
