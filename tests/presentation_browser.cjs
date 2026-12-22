// Exercise the presentation, including its handoff to the interactive demo.
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {chromium}=require("playwright");
const root=path.resolve(__dirname,"..");
const out=path.join(root,"build/observer-check");
const url=process.env.GALLERY_URL||"http://demo.test/index.html";
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME_BIN});
 fs.mkdirSync(out,{recursive:true});
 try{
   for(const width of [1280,375]){
     const page=await browser.newPage({viewport:{width,height:width===1280?720:812}});
     page.setDefaultTimeout(15000);
     const errors=[];
     page.on("pageerror",error=>errors.push(error.message));
     if(!process.env.GALLERY_URL)await page.route("**/*",route=>route.request().url()===url?
       route.fulfill({path:path.join(root,"docs/index.html")}):route.abort());
     await page.goto(url);
     if((await page.title()).includes("External Content Notice"))
       await page.getByText("Open the page",{exact:true}).click();
     const slide=i=>page.waitForFunction(i=>document.getElementById("slide-count")?.textContent===i+" / 9",i);
     await slide(1);
     await page.locator(".brand img").evaluate(img=>img.decode());
     assert.equal(await page.locator(".brand img").evaluate(img=>img.naturalWidth),500);
     await page.click("#nav");
     await page.waitForSelector("#lab");
     await page.click("#nav");
     await page.waitForSelector("#start");
     await page.keyboard.press("ArrowRight");
     await slide(2);
     assert.match(await page.innerText(".slide:visible"),/Is this really a human-understandable explanation/);
     await page.keyboard.press("ArrowLeft");
     for(let i=1;i<=9;i++){
       await slide(i);
       assert.equal(await page.locator(".slide:visible").count(),1);
       assert.equal(await page.locator("#nav").getAttribute("href"),"#tour/1");
       await page.locator(".slide:visible img").evaluateAll(images=>Promise.all(images.map(im=>im.decode())));
       const [w,h]=await page.evaluate(()=>[document.documentElement.scrollWidth,document.documentElement.scrollHeight]);
       console.log(width,i,w,h);
       assert(w<=width);
       await page.screenshot({path:path.join(out,width+"-slide-"+i+".png"),fullPage:true});
       if(i===9){
         assert.equal(await page.innerText("#guess"),"Yes");
         await page.click("[data-color=purple]");
         assert.equal(await page.innerText("#guess"),"No");
         await page.click("#trace-link");
         await page.waitForSelector("#lab");
         assert.equal(await page.innerText("#answer"),"No");
         await page.click("#nav");
         await slide(9);
       }
       await page.click(i===1?"#start":"#next-slide");
     }
     await page.waitForSelector("#lab");
     assert(page.url().endsWith("#tour/1"));
     await page.click("#inspect");
     await page.waitForSelector("#detail[open]");
     await page.keyboard.press("Escape");
     await page.evaluate(()=>location.hash="guide");
     await slide(7);
     assert.deepEqual(await page.locator("#guide tbody th").allTextContents(),
       ["Namer","Selector","Observer","Reader","Writer","Reporter"]);
     assert.deepEqual(errors,[]);
     await page.close();
   }
 }finally{await browser.close();}
})().catch(err=>{console.error(err);process.exitCode=1;});
