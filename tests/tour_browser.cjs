// Test every stop, its teaching note and evidence, without running inference.
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {chromium}=require("playwright");
const root=path.resolve(__dirname,"..");
const folder=path.join(root,"build/gallery-export");
const out=path.join(root,"build/observer-check/tour");
const url=process.env.GALLERY_URL||"http://demo.test/index.html";

(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME_BIN});
 fs.mkdirSync(out,{recursive:true});
 try{
   for(const width of [1280,375]){
     const page=await browser.newPage({viewport:{width,height:width===1280?800:812}});
     page.setDefaultTimeout(20000);
     const errors=[];
     page.on("pageerror",error=>errors.push(error.message));
     if(!process.env.GALLERY_URL)await page.route("**/*",route=>{
       const pathname=new URL(route.request().url()).pathname;
       if(pathname.endsWith(".gz"))return route.fulfill({path:path.join(folder,path.basename(pathname)),headers:{"access-control-allow-origin":"*"}});
       if(pathname==="/index.html")return route.fulfill({path:path.join(root,"docs/index.html")});
       return route.abort();
     });
     await page.goto(url+"#tour/1");
     if((await page.title()).includes("External Content Notice"))
       await page.getByText("Open the page",{exact:true}).click();
     await page.waitForSelector("#tour-stop");
     const size=await page.locator("#tour-stop option").count();
     assert.equal(size,23);
     const loaded=i=>page.waitForFunction(i=>document.querySelector("#tour-stop").value===String(i)&&!document.querySelector("#inspect").disabled,i);
     for(let i=1;i<=size;i++){
       await loaded(i);
       const prefix=path.join(out,width+"-"+String(i).padStart(2,"0"));
       const summary=await page.innerText("#response");
       console.log(width,i,await page.innerText("#answer"),await page.innerText("#score"),summary.slice(0,100));
       assert(summary.length>15);
       assert.doesNotMatch(summary,/undefined|NaN|unavailable/);
       assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
       await page.screenshot({path:prefix+".png",fullPage:true});
       await page.click("#tour-info");
       assert(await page.isVisible("dialog .tour-notes"));
       assert((await page.innerText("#body")).includes("What to notice"));
       assert(await page.evaluate(()=>document.querySelector("dialog").scrollWidth<=document.querySelector("dialog").clientWidth));
       await page.locator("dialog").screenshot({path:prefix+"-info.png"});
       await page.click(".tour-notes button");
       await page.waitForSelector("dialog .tabs");
       await page.keyboard.press("Escape");
       if(i===10){
         await page.locator("#threshold").fill("0.9");
         assert.doesNotMatch(await page.innerText("#response"),/Basket/);
         assert.match(await page.innerText("#recovery"),/other concepts contribute .*2 .*matches.*5/);
         await page.locator("#threshold").fill("0.1");
       }
       await page.click("#after");
     }
     await page.waitForSelector("#tour-info",{state:"hidden"});
     assert(page.url().includes("#demo/language/"));
     await page.click("#tour");
     await loaded(1);
     await page.selectOption("#tour-stop","4");
     await loaded(4);
     await page.click("#tour-info");
     await page.click(".tour-notes a");
     await loaded(3);
     await page.click("#before");
     await loaded(2);
     await page.click("#tour");
     await page.waitForSelector("#tour-stop",{state:"hidden"});
     assert.deepEqual(errors,[]);
     await page.close();
   }
 }finally{await browser.close();}
})().catch(err=>{console.error(err);process.exitCode=1;});
