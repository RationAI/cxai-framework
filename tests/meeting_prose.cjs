// Run with node tests/meeting_prose.cjs. No browser or language model required.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const dir = __dirname + "/../examples/web/meeting/";
const context = {};
vm.runInNewContext(fs.readFileSync(dir + "prose.js", "utf8"), context);
const {writerParagraph} = context;
const {traces} = JSON.parse(fs.readFileSync(dir + "agents.json", "utf8"));

function numbers(text) {
  return [...new Set(text.match(/[+-]?\d+\.\d+/g))].sort();
}
for (const [key, trace] of Object.entries(traces)) {
  if (!trace) continue;
  const {raw, inputs} = trace.writer;
  const paragraph = writerParagraph({raw, inputs: [inputs[0]]});
  assert.equal(paragraph, writerParagraph(trace.writer), key);
  assert.deepEqual(numbers(paragraph), numbers(raw), key);
  assert.ok(!/undefined|NaN/.test(paragraph), key);
}

const prose = key => writerParagraph(traces[key].writer);
const correct = prose("pairs/balanced/ice5/split-orange");
assert.match(correct, /top right and bottom right contributes -2\.520, while the orange diamond at the top left contributes \+0\.332/);
const error = prose("pairs/balanced/ice5/mixed-orange");
assert.equal(error.match(/\+0\.332/g).length, 2);
assert.match(error, /Yes logit is -2\.188/);
assert.match(prose("vehicles/parts/dcr/x1"), /rule value of/);
assert.match(prose("words/toy/direction/into"), /At “into”.*\+1\.000 to Cup and -1\.000 to Pot/);
assert.doesNotMatch(prose("words/toy/direction/into"), /pouring/i);
assert.match(prose("digits/cnn/cbm/1292-648"), /sum is \+7\.000/);
