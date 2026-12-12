// Print every resolve response the website's search test fixtures export, as JSON lines.
//
// The fixtures are TypeScript modules under src/lib/search/test/fixtures. Each export that is a
// resolve envelope (an object whose `kind` is resolution, declined or catalogue) is printed
// with the file and export name. Run with bun, which loads TypeScript directly:
//   bun website_fixtures.ts /home/user/developmentfinanceobservatory/website/src/lib/search/test/fixtures > out.jsonl

import { readdirSync } from "node:fs";
import { join } from "node:path";

const dir = process.argv[2];
const KINDS = new Set(["resolution", "declined", "catalogue"]);

function* envelopes(value: unknown, at: string): Generator<[string, unknown]> {
  if (Array.isArray(value)) {
    for (const [i, item] of value.entries())
      yield* envelopes(item, `${at}[${i}]`);
    return;
  }
  if (value && typeof value === "object") {
    const obj = value as Record<string, unknown>;
    if (
      typeof obj.kind === "string" &&
      KINDS.has(obj.kind) &&
      ("diagnostics" in obj || "schema_version" in obj)
    ) {
      yield [at, obj];
      return;
    }
    for (const [k, v] of Object.entries(obj)) yield* envelopes(v, `${at}.${k}`);
  }
}

for (const name of readdirSync(dir).sort()) {
  if (!name.endsWith(".ts")) continue;
  let mod: Record<string, unknown>;
  try {
    mod = await import(join(dir, name));
  } catch (err) {
    console.error(`skip ${name}: ${(err as Error).message}`);
    continue;
  }
  for (const [exp, value] of Object.entries(mod)) {
    for (const [at, env] of envelopes(value, exp)) {
      console.log(
        JSON.stringify({
          source: `website/src/lib/search/test/fixtures/${name}#${at}`,
          envelope: env,
        }),
      );
    }
  }
}
