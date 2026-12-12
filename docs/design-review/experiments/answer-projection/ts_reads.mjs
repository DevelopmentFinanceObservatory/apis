// List every member of a generated wire schema that a TypeScript code base reads.
//
// Builds a TypeScript program over a source tree and visits every property access, element
// access with a literal key, destructuring element and `'name' in x` test. When the member the
// checker resolves is declared in the generated OpenAPI types (`generated/openapi.d.ts` or
// `.ts`), the read is recorded with its schema, the member's path inside the schema, and the
// file and line. Reads through `any` or `unknown` are invisible to this pass; `grep_reads.py`
// covers those by name.
//
// Usage (TypeScript is installed in the scratchpad, not in any repo):
//   NODE_PATH=<scratch>/tsx/node_modules node ts_reads.mjs <src-root> <client-dist> <out.json>
//
// <client-dist> is the `dist` folder of the vendored @developmentfinance/client tarball for the
// website, or the SDK's own `typescript/src` for the SDK.

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(process.env.NODE_PATH + "/");
const ts = require("typescript");

const [srcRoot, clientDist, outFile] = process.argv.slice(2);

function listFiles(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (
        ["node_modules", "__tests__", "test", "tests", "generated"].includes(
          entry.name,
        )
      )
        continue;
      out.push(...listFiles(p));
    } else if (
      /\.(ts|tsx|mts)$/.test(entry.name) &&
      !/\.(test|spec|stories)\.tsx?$/.test(entry.name) &&
      !entry.name.endsWith(".d.ts")
    ) {
      out.push(p);
    }
  }
  return out;
}

const files = listFiles(srcRoot);
const options = {
  target: ts.ScriptTarget.ES2022,
  module: ts.ModuleKind.ESNext,
  moduleResolution: ts.ModuleResolutionKind.Bundler,
  jsx: ts.JsxEmit.Preserve,
  strict: true,
  noEmit: true,
  skipLibCheck: true,
  allowImportingTsExtensions: true,
  allowJs: false,
  baseUrl: srcRoot,
  paths: {
    "@developmentfinance/client/wire": [path.join(clientDist, "wire.d.ts")],
    "@developmentfinance/client/types": [path.join(clientDist, "types.d.ts")],
    "@developmentfinance/client": [path.join(clientDist, "index.d.ts")],
    "@developmentfinance/client/*": [path.join(clientDist, "*")],
    "@/*": [path.join(srcRoot, "*")],
  },
};
const program = ts.createProgram(files, options);
const checker = program.getTypeChecker();

const isWireFile = (f) => /generated[\\/]openapi\.(d\.)?ts$/.test(f);
// Hand-written page and stream types that mirror the wire (the website's `types.ts` and the
// stream union in `searchClient.ts`). Set SITE_TYPES to a regex over file paths to record them.
const siteTypes = process.env.SITE_TYPES ? new RegExp(process.env.SITE_TYPES) : null;
const isSiteFile = (f) => siteTypes !== null && siteTypes.test(f);

// The enclosing named type of a hand-written declaration, and the member path inside it.
function sitePath(decl) {
  const names = [];
  let node = decl;
  while (node) {
    if ((ts.isPropertySignature(node) || ts.isPropertyDeclaration(node)) && node.name) {
      names.push(node.name.getText().replace(/^["']|["']$/g, ""));
    }
    if (ts.isTypeAliasDeclaration(node) || ts.isInterfaceDeclaration(node)) {
      return { schema: "site:" + node.name.text, member: names.reverse().join(".") };
    }
    node = node.parent;
  }
  return null;
}

// The schema a declaration sits in and the member path inside it: walk up through nested
// type literals until the property whose parent is the `schemas` literal.
function schemaPath(decl) {
  const names = [];
  let node = decl;
  while (node) {
    if (ts.isPropertySignature(node) && node.name) {
      const parentLit = node.parent;
      const grand = parentLit && parentLit.parent;
      if (
        grand &&
        ts.isPropertySignature(grand) &&
        grand.name &&
        grand.name.getText() === "schemas"
      ) {
        return {
          schema: node.name.getText().replace(/^["']|["']$/g, ""),
          member: names.reverse().join("."),
        };
      }
      names.push(node.name.getText().replace(/^["']|["']$/g, ""));
    }
    node = node.parent;
  }
  return null;
}

const reads = [];
function record(sym, at, how) {
  if (!sym) return;
  const decls = sym.declarations || [];
  for (const d of decls) {
    const f = d.getSourceFile().fileName;
    if (!isWireFile(f) && !isSiteFile(f)) continue;
    const sp = isWireFile(f) ? schemaPath(d) : sitePath(d);
    if (!sp) continue;
    const sf = at.getSourceFile();
    const { line } = sf.getLineAndCharacterOfPosition(at.getStart());
    reads.push({
      schema: sp.schema,
      member: sp.member,
      file: path.relative(srcRoot, sf.fileName),
      line: line + 1,
      how,
    });
    return;
  }
}

function propOf(type, name) {
  if (!type) return undefined;
  const t = checker.getNonNullableType(type);
  let p = checker.getPropertyOfType(t, name);
  if (p) return p;
  if (t.isUnion())
    for (const u of t.types) {
      p = checker.getPropertyOfType(u, name);
      if (p) return p;
    }
  return undefined;
}

function visit(node) {
  if (ts.isPropertyAccessExpression(node)) {
    let sym = checker.getSymbolAtLocation(node.name);
    if (
      !sym ||
      !(sym.declarations || []).some((d) =>
        isWireFile(d.getSourceFile().fileName) ||
        isSiteFile(d.getSourceFile().fileName),
      )
    ) {
      sym =
        propOf(checker.getTypeAtLocation(node.expression), node.name.text) ||
        sym;
    }
    record(sym, node.name, "access");
  } else if (
    ts.isElementAccessExpression(node) &&
    ts.isStringLiteralLike(node.argumentExpression)
  ) {
    record(
      propOf(
        checker.getTypeAtLocation(node.expression),
        node.argumentExpression.text,
      ),
      node,
      "index",
    );
  } else if (
    ts.isBindingElement(node) &&
    ts.isObjectBindingPattern(node.parent)
  ) {
    const name = node.propertyName
      ? node.propertyName.getText()
      : node.name.getText();
    const t = checker.getTypeAtLocation(node.parent);
    record(propOf(t, name.replace(/^["']|["']$/g, "")), node, "destructure");
  } else if (
    ts.isBinaryExpression(node) &&
    node.operatorToken.kind === ts.SyntaxKind.InKeyword &&
    ts.isStringLiteralLike(node.left)
  ) {
    record(
      propOf(checker.getTypeAtLocation(node.right), node.left.text),
      node,
      "in",
    );
  }
  ts.forEachChild(node, visit);
}

for (const sf of program.getSourceFiles()) {
  if (!sf.fileName.startsWith(path.resolve(srcRoot))) continue;
  visit(sf);
}
fs.writeFileSync(outFile, JSON.stringify(reads, null, 0));
const keys = new Set(reads.map((r) => r.schema + "." + r.member));
console.log(
  `files ${files.length}, wire reads ${reads.length}, distinct schema members ${keys.size}`,
);
