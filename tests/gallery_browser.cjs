// Exercise the static site without a local inference server or downloaded weights.
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {chromium}=require("playwright");
const root=path.resolve(__dirname,"..");
const folder=path.join(root,"build/gallery-export");
const out=path.join(root,"build/observer-check");
const url=process.env.GALLERY_URL||"http://demo.test/index.html";
const samples=process.argv.slice(2);
const routes=samples.length?samples:[
  "imagenet/resnet50/ice/0","imagenet/lf_cbm/mcd/5","imagenet/sparse_ft/craft/2",
  "imagenet/resnet50/crp/7","places365/ft/terms/7","cifar10/lf_cbm/terms/2",
  "cifar100/sparse_ft/terms/6","cub/lf_cbm/terms/56","language/gpt2/12/0","language/gpt2/7/0"
];
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME_BIN});
 fs.mkdirSync(out,{recursive:true});
 try{
   for(const width of [1280,375]){
     const page=await browser.newPage({viewport:{width,height:900}});
     page.setDefaultTimeout(25000);
     const errors=[];
     page.on("pageerror",error=>errors.push(error.message));
     page.on("request",r=>{
       if(r.method()!=="POST")return;
       // The host posts its own consent form and browser timing metrics.
       const host=new URL(url).hostname;
       if(host==="raw.githack.com"&&((r.isNavigationRequest()&&r.url()===url)||
          r.url()==="https://cloudflareinsights.com/cdn-cgi/rum"))return;
       errors.push(r.url());
     });
     if(!process.env.GALLERY_URL)await page.route("**/*",route=>{
       const pathname=new URL(route.request().url()).pathname;
       if(pathname.endsWith(".gz"))return route.fulfill({path:path.join(folder,path.basename(pathname)),headers:{"access-control-allow-origin":"*"}});
       if(pathname==="/index.html")return route.fulfill({path:path.join(root,"docs/index.html")});
       return route.abort();
     });
     for(const route of routes){
       const [set,model,method,key]=route.split("/");
       await page.goto(url+"#demo/"+route);
       if(process.env.GALLERY_URL&&await page.title()==="External Content Notice | rawgit.hack"){
         await page.getByText("Open the page",{exact:true}).click();
       }
       await page.waitForFunction(path=>typeof current!=="undefined"&&current?.path===path&&!document.getElementById("inspect").disabled,route);
       assert.equal(await page.inputValue("#inputs"),key);
       assert(await page.locator("#inputs option").count()>=4);
       assert(await page.isHidden("#live-controls"));
       assert(await page.isHidden("#logit-control"));
       const answer=await page.innerText("#answer");
       const words=await page.innerText("#response");
       assert(words&&!/NaN|undefined|unavailable/i.test(words),route);
       assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),route);
       const prefix=path.join(out,width+"-gallery-"+route.replaceAll("/","-"));
       await page.screenshot({path:prefix+".png",fullPage:true});
       await page.locator("#threshold").fill("0");
       await page.click("#inspect");
       if(model!=="lf_cbm"||method!=="terms"){
         const naming=page.locator(".reference-naming");
         await naming.locator("summary").click();
         assert((await naming.innerText()).includes("Namer reply"));
         if(set==="language")assert((await naming.locator(".naming-text").first().innerText()).includes("[["));
         else await naming.locator("img").first().evaluate(img=>img.decode());
         await page.screenshot({path:prefix+"-name.png"});
         await naming.locator("summary").click();
       }
       const call=page.locator(".reading:has(.reply)").first();
       await call.evaluate(el=>el.open=true);
       const obs=call.locator(".observer-call");
       assert((await obs.locator(".observer-prompt").textContent()).length);
       assert((await obs.locator(".reply").textContent()).length);
       if(set!=="language")await obs.locator("img").first().evaluate(img=>img.decode());
       await obs.evaluate(el=>el.scrollIntoView({block:"start"}));
       await page.screenshot({path:prefix+"-call.png"});
       await page.getByRole("button",{name:"CXAI output"}).click();
       await page.locator(".live-search").waitFor();
       await page.keyboard.press("Escape");
       await page.locator("#threshold").fill("0.1");
       await page.click("#original");
       await page.locator("#threshold-control").waitFor({state:"hidden"});
       assert.equal(await page.innerText("#answer"),answer);
       await page.click("#extended");
       await page.locator("#threshold").waitFor();
       assert.equal(await page.innerText("#response"),words);
       assert.deepEqual(errors,[]);
       console.log(width,route,answer);
     }
     await page.click("#after");
     await page.waitForFunction(()=>document.getElementById("counter").textContent.startsWith("2 /"));
     await page.close();
   }
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exit(1)});
