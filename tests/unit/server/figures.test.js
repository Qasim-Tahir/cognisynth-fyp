// Unit test for the live GET /api/figures route in server.js: `picture_index` per image.
// The route reads extracted_assets/pictures and enriched_output.md under the repo, so fs
// reads of exactly those two paths are redirected to a temporary directory for the test.
// Nothing is written into the repo tree. (The saved-run branch is covered in saved_runs.test.js.)
process.env.NEO4J_URI = "bolt://127.0.0.1:1";
process.env.PIPELINE_VERSION = "v2";

const { test, after } = require("node:test");
const assert = require("node:assert/strict");
const { once } = require("node:events");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const repo = path.resolve(__dirname, "../../..");
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "live-figures-"));
const pictures = path.join(tmp, "pictures");
const markdown = path.join(tmp, "enriched_output.md");
fs.mkdirSync(pictures);
for (const name of [
  "pic_1_#_pictures_0.png",
  "pic_2_#_pictures_1.png",
  "pic_3_#_pictures_2.png",
]) {
  fs.writeFileSync(path.join(pictures, name), "png");
}
// The label key is the number of `<!-- image -->` markers before the block: 0, 1, 2.
fs.writeFileSync(
  markdown,
  [
    "[OTHER]\nA logo.\n\n<!-- image -->\n",
    "[ARCHITECTURE]\nModel overview.\n\n<!-- image -->\nFigure 1",
    "[CHART]\nAccuracy bars.\n\n<!-- image -->\nFigure 2",
  ].join("\n\n"),
);

const redirects = new Map([
  [path.join(repo, "extracted_assets/pictures"), pictures],
  [path.join(repo, "enriched_output.md"), markdown],
]);
const originals = {};
for (const fn of ["existsSync", "readdirSync", "readFileSync"]) {
  originals[fn] = fs[fn];
  fs[fn] = (p, ...rest) => originals[fn](redirects.get(p) ?? p, ...rest);
}

const { app, driver } = require("../../../server.js");

let server;
let base;

test.before(async () => {
  server = app.listen(0, "127.0.0.1");
  await once(server, "listening");
  base = `http://127.0.0.1:${server.address().port}`;
});

after(async () => {
  for (const fn of Object.keys(originals)) fs[fn] = originals[fn];
  server.close();
  await driver.close();
  fs.rmSync(tmp, { recursive: true, force: true });
});

test("live /api/figures returns picture_index as a number matching the file name", async () => {
  const res = await fetch(`${base}/api/figures`);
  assert.equal(res.status, 200);
  const { images } = await res.json();
  // The OTHER-tagged picture 0 is filtered out; the others keep indices 1 and 2, not positions 0 and 1.
  assert.deepEqual(
    images.map((i) => [i.tag, i.picture_index]),
    [
      ["ARCHITECTURE", 1],
      ["CHART", 2],
    ],
  );
  for (const i of images) {
    assert.equal(typeof i.picture_index, "number");
    assert.match(i.url, new RegExp(`_pictures_${i.picture_index}\\.png$`));
    assert.equal(typeof i.label, "string");
  }
});
