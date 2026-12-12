// Unit test for GET /api/health in server.js (run: npm test).
// The app is required, not started, and bound to an ephemeral port on 127.0.0.1.
// NEO4J_URI points at a closed port: the health check must not need the database.
process.env.NEO4J_URI = "bolt://127.0.0.1:1";
process.env.PIPELINE_VERSION = "v2";

const { test, after } = require("node:test");
const assert = require("node:assert/strict");
const { once } = require("node:events");
const { app, driver } = require("../../../server.js");

let server;
let base;

test.before(async () => {
  server = app.listen(0, "127.0.0.1");
  await once(server, "listening");
  base = `http://127.0.0.1:${server.address().port}`;
});

after(async () => {
  server.close();
  await driver.close();
});

test("GET /api/health answers 200 with status ok", async () => {
  const res = await fetch(`${base}/api/health`);
  assert.equal(res.status, 200);
  assert.match(res.headers.get("content-type"), /application\/json/);
  const body = await res.json();
  assert.equal(body.status, "ok");
  assert.equal(body.pipeline, "v2");
  assert.equal(typeof body.uptime_s, "number");
  assert.ok(body.uptime_s >= 0);
});

test("health does not depend on Neo4j being reachable", async () => {
  // Several calls in a row stay fast and healthy although bolt://127.0.0.1:1 is closed.
  for (let i = 0; i < 3; i++) {
    const res = await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(2000) });
    assert.equal(res.status, 200);
  }
});

test("unknown routes are 404, so the smoke test cannot pass by accident", async () => {
  const res = await fetch(`${base}/api/does-not-exist`);
  assert.equal(res.status, 404);
});
