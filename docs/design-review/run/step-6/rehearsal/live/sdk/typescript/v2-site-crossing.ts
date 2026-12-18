import { strict as assert } from "node:assert";
import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { Client, DatasetRef, load } from "./src/index.node.ts";

const origin = "http://127.0.0.1:58092";
const root = "__WORK__/logs/v2-crossing";
const ref = DatasetRef.fromJSON(await readFile(resolve(root, "python-ref.json"), "utf8"));
const pythonData = await load(resolve(root, "python.parquet"));
const requests: string[] = [];
const client = new Client({
  baseUrl: `${origin}/api/v1`,
  dataApi: "v2",
  apiKey: false,
  fetch: (input, init) => {
    const request = new Request(input, init);
    const url = new URL(request.url);
    assert.equal(url.origin, origin);
    requests.push(`${request.method} ${url.pathname}`);
    return fetch(request);
  },
});
const data = await client.fetch(ref);
assert.ok(data.ref.equals(ref));
assert.ok(data.ref.equals(pythonData.ref));
assert.equal(data.rowCount, 18);
assert.deepEqual(await data.toRows(), await pythonData.toRows());
assert.ok(requests.some((request) => request.startsWith("GET /v2/datasets/")));
assert.ok(requests.some((request) => request.includes("/versions/") && request.endsWith("/data")));
await data.save(resolve(root, "typescript.parquet"));
await writeFile(resolve(root, "typescript-ref.json"), JSON.stringify(data.ref.toJSON()));
console.log("TypeScript verified Python Parquet and exact API reread:", data.ref.toString(), "18 rows");
console.log("TypeScript API calls:", requests.filter((request) => request.includes(" /v2/")));
