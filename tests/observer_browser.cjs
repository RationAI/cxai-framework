// Test the actual bundled page, including the route from the reported failure.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");

const root = path.resolve(__dirname, "..");
const url = process.env.DEMO_URL || pathToFileURL(path.join(root, "docs/index.html")).href;
const html=fs.readFileSync(path.join(root,"docs/index.html"),"utf8");
const traces=JSON.parse(html.split('id="located-recordings" type="application/json">')[1].split('</script>')[0]);
const out = path.join(root, "build/observer-check");
fs.mkdirSync(out, {recursive:true});

(async()=>{
  const browser = await chromium.launch({
    executablePath:process.env.CHROME_BIN || undefined,
    args:["--disable-dev-shm-usage","--disable-background-networking"]
  });
  const errors = [];
  try {
    for (const width of [1280,375]) {
      const page = await browser.newPage({viewport:{width,height:850}});
      page.setDefaultTimeout(12000);
      // Exercise standalone mode even when the local launcher is running.
      await page.route("http://127.0.0.1:8765/cxai-ready",route=>route.abort());
      page.on("pageerror", e=>errors.push(e.message));
      for (const [choice, keyword, evidence] of [
        ["pairs/balanced/ice3/purple","1.592","two blue triangles"],
        ["pairs/balanced/ice5/split-orange","lowers","two triangles"],
        ["vehicles/parts/ice/x1","Wheels","wheel"],
        ["vehicles/parts/crp/x3","Basket","wheel"],
      ]) {
        await page.goto(url+"?agent=context#demo/"+choice);
        await page.locator("#response").filter({hasText:keyword}).waitFor();
        const prose = await page.innerText("#response");
        assert.doesNotMatch(prose,/circle|icon|rectangle|region|undefined|NaN/i);
        assert.equal(await page.locator("#agent").count(),0);
        if (choice.includes("crp/x3")) {
          assert.match(prose,/Wheels.*bottom left, on the wheel.*Basket.*middle left, on the basket/);
          assert.match(await page.innerText("#recovery"),/matches.*5/);
        }
        if (choice.includes("ice3")) {
          assert.match(await page.innerText("#recovery"),/1\.592.*1\.924/);
        }
        assert(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth+1));
        await page.click("#inspect");
        assert.equal(await page.getByRole("button",{name:"Explanation steps"}).getAttribute("aria-pressed"),"true");
        if(url.startsWith("file:"))assert(await page.isVisible("#offline"));
        const reader=page.locator("details.reading").first();
        const images=reader.locator("img");
        assert.equal(await images.count(),1);
        await images.evaluate(img=>img.decode());
        const rect=await images.boundingBox();
        assert(rect.width>=100 && rect.x>=0 && rect.x+rect.width<=width);
        assert.doesNotMatch(await reader.innerText(),/Region [0-9]|close-up/);
        assert((await reader.locator(".reply").first().innerText()).toLowerCase().includes(evidence));
        const expected=traces[choice].readers[0].relevanceView;
        assert(await reader.locator(".observer-prompt").isVisible());
        assert.equal(await reader.locator(".observer-prompt").textContent(),expected.prompt);
        assert.equal(await reader.locator(".reply").first().textContent(),expected.reply);
        assert.equal(await images.last().getAttribute("src"),expected.image);
        await images.screenshot({path:path.join(out,width+"-"+choice.split("/").pop()+".png")});
        await page.getByRole("button",{name:"CXAI output"}).click();
        await page.locator(".numeric").waitFor();
        await page.keyboard.press("Escape");
        assert.doesNotMatch(await page.innerText("#response"),/circle|icon|rectangle|region/i);
        await page.click("#original");
        assert(await page.locator("#use-extension").isVisible() || await page.isVisible("#response"));
        await page.click("#extended");
        assert.equal(await page.innerText("#response"),prose);
      }
      const threshold=page.locator("#threshold");
      assert.equal(Number(await threshold.inputValue()),.10);
      await threshold.fill("0.9");
      assert.match(await page.innerText("#threshold-info"),/1 of 4 concepts selected · 60.0% of absolute attribution/);
      assert.doesNotMatch(await page.innerText("#response"),/Basket/);
      assert.match(await page.innerText("#recovery"),/other concepts contribute .*2 .*matches.*5/);
      await page.click("#inspect");
      assert.equal(await page.locator("details.reading").count(),1);
      await page.keyboard.press("Escape");
      await threshold.fill("0");
      assert.match(await page.innerText("#response"),/Basket/);
      assert.doesNotMatch(await page.innerText("#recovery"),/other concepts/);
      await threshold.fill("1");
      assert.match(await page.innerText("#threshold-info"),/0 of 4/);
      assert.match(await page.innerText("#response"),/No concept/);
      assert.match(await page.innerText("#recovery"),/matches.*5/);
      await threshold.fill("0.1");
      await page.goto(url+"#demo/vehicles/parts/dcr/x3");
      assert.equal(await page.innerText("#threshold-info"),"2 of 3 concepts selected");
      await threshold.fill("1");
      assert.equal(await page.innerText("#threshold-info"),"0 of 3 concepts selected");
      await threshold.fill("0.1");
      const textChoice="words/toy/axbench/into";
      await page.goto(url+"#demo/"+textChoice);
      await threshold.fill("0.75");
      assert.match(await page.innerText("#threshold-info"),/1 of 2.*Cup 66.7%.*Pot 66.7%/);
      await threshold.fill("0.1");
      await page.click("#inspect");
      await page.getByRole("button",{name:"Explanation steps"}).click();
      const passage=page.locator("details.reading").first();
      assert.equal(await passage.locator("img").count(),0);
      const expected=traces[textChoice].readers[0].relevanceView;
      assert.equal(await passage.locator(".observer-prompt").textContent(),expected.prompt+"\n"+expected.text);
      assert((await passage.innerText()).includes(expected.text));
      assert.equal(await passage.locator(".reply").first().textContent(),expected.reply);
      await page.keyboard.press("Escape");
      await page.goto(url+"#demo/pairs/balanced/ice3/purple");
      await page.locator("#response").filter({hasText:"two blue triangles"}).waitFor();
      assert.equal(await page.locator("#agent").count(),0);
      const summary=await page.innerText("#response");
      assert.match(summary,/top right and bottom left, where two blue triangles appear\. It raises/i);
      assert.match(summary,/raises the Yes score by 1\.592/);
      assert.match(await page.innerText("#recovery"),/1\.592.*1\.924/);
      assert(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth+1));
      await page.locator("#response").screenshot({path:path.join(out,width+"-located.png")});
      await page.click("#inspect");
      await page.getByRole("button",{name:"Explanation steps"}).click();
      const openReader=page.locator("details.reading").first();
      assert.doesNotMatch(await openReader.innerText(),/Relevance peak:|Only the overlay/);
      assert.match(await openReader.innerText(),/Position measured from the relevance map/);
      assert.match(await openReader.innerText(),/Observer reply/);
      assert.doesNotMatch(summary,/observer reports|region [0-9]/i);
      const raw=await openReader.locator(".reply").first().innerText();
      assert(summary.includes(raw.replace(/\.$/,"")));
      await openReader.locator(".observer-call").screenshot({path:path.join(out,width+"-evidence.png")});
      await openReader.locator(".observer-prompt").screenshot({path:path.join(out,width+"-prompt.png")});
      const description=openReader.locator("p").last();
      await description.evaluate(el=>el.scrollIntoView({block:"center"}));
      assert(summary.includes(await description.innerText()));
      await description.screenshot({path:path.join(out,width+"-reader.png")});
      if(await page.locator('#dataset option[value="birds"]').count()){
        await page.goto(url+"#demo/birds/resnet18/lf-cbm/721");
        await page.click("#original");
        const bundle=JSON.parse(fs.readFileSync(path.join(root,"docs/local/birds.js"),"utf8")
          .replace(/^window.localBirds=/,"").replace(/;\s*$/,""));
        const birds=bundle.data;
        for(const id of birds.order){
          await page.selectOption("#inputs",id);
          await page.waitForFunction(id=>location.hash.endsWith("/"+id)&&document.getElementById("inputs").value===id,id);
          const {phi,bias,recovered,native_scores}=birds.images[id].original;
          const top=phi.map((_,i)=>i).sort((a,b)=>Math.abs(phi[b])-Math.abs(phi[a])).slice(0,3);
          await page.locator("#response").filter({hasText:birds.names[top[0]]}).waitFor();
          const explanation=await page.innerText("#response");
          for(const j of top){
            const level=native_scores[j]<0?"below-average":"above-average";
            const effect=phi[j]<0?"lowers":"raises";
            assert(explanation.includes(level+" response to “"+birds.names[j]+"” "+effect));
          }
          assert(Math.abs(phi.reduce((a,b)=>a+b,bias)-recovered)<1e-4);
          assert((await page.innerText("#recovery")).includes(recovered.toFixed(3).replace(/\.000$/,"")));
          assert(await page.locator("#use-extension").isVisible());
          assert.doesNotMatch(explanation,/most relevant|observer|undefined|NaN/);
        }
        await page.selectOption("#inputs","721");
        await page.locator("#response").filter({hasText:"2.889"}).waitFor();
        await page.locator("#report").screenshot({path:path.join(out,width+"-bird.png")});
        await page.click("#inspect");
        assert.equal(await page.locator(".observer-call").count(),0);
        const first=page.locator(".fields").first();
        assert.match(await first.innerText(),/brown and white color scheme/);
        await first.screenshot({path:path.join(out,width+"-terms.png")});
        await page.keyboard.press("Escape");
        await page.click("#use-extension");
        assert.equal(await page.getAttribute("#extended","aria-pressed"),"true");
        if(birds.order.includes("4077")){
          await page.selectOption("#inputs","4077");
          const trace=bundle.located["birds/resnet18/lf-cbm/4077"];
          const strongest=trace.readers.find(r=>r.name==="a swift, acrobatic flight");
          const view=strongest.relevanceView;
          assert.match(view.reply,/rock/i);
          await page.locator("#response").filter({hasText:strongest.description}).waitFor();
          const preview=await page.innerText("#response");
          assert.match(preview,/rock/i);
          assert.match(preview,/lowers the score by 0\.554/);
          for(const reader of trace.readers)assert(preview.includes(reader.description));
          assert.match(await page.innerText("#recovery"),/4\.234/);
          await page.locator("#report").screenshot({path:path.join(out,width+"-photo.png")});
          await page.click("#inspect");
          await page.getByRole("button",{name:"Explanation steps"}).click();
          const detail=page.locator("details.reading").filter({hasText:strongest.name}).first();
          if(!await detail.evaluate(el=>el.open))await detail.locator("summary").click();
          assert.equal(await detail.locator(".reply").textContent(),view.reply);
          assert.equal(await detail.locator(".observer-prompt").textContent(),view.prompt);
          assert.equal(await detail.locator("img").getAttribute("src"),view.image);
          assert((await detail.innerText()).includes(strongest.description));
          await detail.locator(".observer-call").screenshot({path:path.join(out,width+"-photo-call.png")});
          await page.keyboard.press("Escape");
        }
      }
      await page.close();
    }
    assert.deepEqual(errors,[]);
    console.log("Desktop and mobile evidence checks passed. Screenshots in build/observer-check.");
  } finally { await browser.close(); }
})().catch(err=>{console.error(err);process.exitCode=1;});
