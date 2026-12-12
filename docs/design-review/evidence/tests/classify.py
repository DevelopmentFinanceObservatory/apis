#!/usr/bin/env python3
"""Mechanical coupling classifier for the test estate. Reads only; imports nothing from the project.

Usage: python classify.py <repo> <outdir> [--v2]
Writes <outdir>/classified.csv
"""

import ast
import csv
import re
import sys
from pathlib import Path

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
V3 = "--v3" in sys.argv
V2 = "--v2" in sys.argv or V3

# ---------- source package universe ----------
SRC_PKGS = set()
for base in [REPO / "src", *REPO.glob("packages/*/src")]:
    for d in base.iterdir():
        if (d.is_dir() and (d / "__init__.py").exists()) or d.suffix == ".py":
            SRC_PKGS.add(d.stem)
SRC_PKGS.discard("__pycache__")
if V3:
    SRC_PKGS |= {"promptlab", "scripts"}

SEARCH_DIRS = {
    "engine",
    "scope",
    "render",
    "retrieval",
    "heading",
    "observations",
    "models",
    "search_catalogue",
    "search",
    "eval",
}
SURFACE_OF_PKG = {
    "search": "search",
    "datasets_api": "datasets",
    "graph_api": "graph",
    "presentation_api": "presentation",
    "skills_api": "skills",
}
DIR_ALIAS = {
    "engine": "search",
    "scope": "search",
    "render": "search",
    "retrieval": "search",
    "heading": "search",
    "observations": "search",
    "models": "search",
    "search_catalogue": "search",
    "search": "search",
    "eval": "search-eval",
    "datasets_api": "datasets",
    "graph_api": "graph",
    "presentation_api": "presentation",
    "skills_api": "skills",
    "ci": "repo-meta",
    "scripts": "repo-meta",
    "conformance": "repo-meta",
    "contract": "repo-meta",
    "promptlab": "promptlab",
    "e2e": "cross-surface",
    "live_refresh": "cross-surface",
    "fixtures": "test-infra",
    "models": "search",
}


def read(p):
    return p.read_text(encoding="utf-8", errors="replace")


files = []
for root in [REPO / "tests", *REPO.glob("packages/*/tests")]:
    for p in root.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        files.append(p)
files.sort()

# ---------- client builders: function names whose body builds a client ----------
CLIENT_TOK = re.compile(
    (r"\bTestClient\s*\(|RunningClient\s*\(|ASGITransport\s*\(" if V3 else r"\bTestClient\s*\(|RunningClient\s*\(|ASGITransport\s*\(|httpx\.AsyncClient\s*\(|AsyncClient\s*\(")
)
builders = set()  # fixture/helper function names
builder_modules = set()  # modules (dotted) that hold a builder
src_cache = {}
for p in files:
    s = read(p)
    src_cache[p] = s
    try:
        t = ast.parse(s)
    except SyntaxError:
        continue
    for n in ast.walk(t):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith(
            "test_"
        ):
            seg = ast.get_source_segment(s, n) or ""
            if CLIENT_TOK.search(seg):
                builders.add(n.name)
                builder_modules.add(".".join(p.relative_to(REPO).with_suffix("").parts))
# generic fixture names commonly used as client
if not V3:
    builders |= {
        "client",
        "surface_client",
        "client_for",
        "newest_client",
        "make_client",
        "async_client",
    }
# fixpoint: helper functions with "client" in the name that call a known builder
for _ in range(3):
    for p in files:
        try:
            t0 = ast.parse(src_cache[p])
        except SyntaxError:
            continue
        for n in ast.walk(t0):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("test_") and "client" in n.name.lower() and n.name not in builders:
                seg = ast.get_source_segment(src_cache[p], n) or ""
                if any((b + "(") in seg for b in builders):
                    builders.add(n.name)
                    builder_modules.add(".".join(p.relative_to(REPO).with_suffix("").parts))



def dotted(p):
    return ".".join(p.relative_to(REPO).with_suffix("").parts)


# ---------- per-file analysis ----------
WIRE_ASSERT = re.compile(r"\.status_code\b|\.json\(\)|\.headers\b")
MOCK_ASSERT = re.compile(
    r"\.call_count\b|\.assert_called|\.assert_not_called|\.assert_has_calls|\.call_args|\.mock_calls|\bcaplog\b"
)
GOLD_WORDS = re.compile(
    r"golden|snapshot|vector|expected_|recorded|replay|baseline|wire_pairs|cassette", re.I
)
DATA_EXT = re.compile(r"\.(json|jsonl|parquet|yaml|yml|csv|sqlite|db|zip)\b")
META_TOK = re.compile(
    r"\.github|\bdocs/|pyproject\.toml|justfile|Dockerfile|mkdocs|CONTRIBUTING|ast\.parse\(|importlib\.metadata|subprocess\.(run|check_output|Popen)|\.read_text\(\)\.splitlines|workflow"
)
CONF_ID = re.compile(r"\b[CQ]\d{2,4}\b")

rows = []
for p in files:
    s = src_cache[p]
    rel = p.relative_to(REPO).as_posix()
    nlines = s.count("\n") + (0 if s.endswith("\n") or not s else 1)
    try:
        t = ast.parse(s)
    except SyntaxError:
        continue
    # test functions: module-level or in classes
    ntests = 0
    test_nodes = []

    def visit(body):
        global ntests
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_"):
                ntests += 1
                test_nodes.append(n)
            elif isinstance(n, ast.ClassDef):
                visit(n.body)

    visit(t.body)
    is_test_file = p.name.startswith("test_") or p.name.endswith("_test.py")
    if ntests == 0 and not is_test_file:
        kind = "support"
    else:
        kind = "test"
    # imports
    alias_src = {}  # local alias -> src dotted module (or module.name)
    priv_names = 0
    priv_mods = 0
    deep = 0
    top = 0
    src_imports = 0
    pkgs = {}
    mods = set()
    imported_names = set()
    imports_builder_module = False
    for n in ast.walk(t):
        if isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            root = n.module.split(".")[0]
            if root in SRC_PKGS:
                src_imports += 1
                mods.add(n.module)
                pkgs[root] = pkgs.get(root, 0) + 1
                comps = n.module.split(".")
                if any(c.startswith("_") for c in comps[1:]):
                    priv_mods += 1
                if len(comps) >= 3:
                    deep += 1
                else:
                    top += 1
                for a in n.names:
                    local = a.asname or a.name
                    alias_src[local] = n.module + "." + a.name
                    if a.name.startswith("_") and not a.name.startswith("__"):
                        priv_names += 1
            if n.module.startswith("tests") or True:
                for a in n.names:
                    imported_names.add(a.name)
                if n.module in builder_modules:
                    imports_builder_module = True
        elif isinstance(n, ast.Import):
            for a in n.names:
                root = a.name.split(".")[0]
                if root in SRC_PKGS:
                    src_imports += 1
                    pkgs[root] = pkgs.get(root, 0) + 1
                    alias_src[(a.asname or a.name).split(".")[0]] = a.name
                    comps = a.name.split(".")
                    if any(c.startswith("_") for c in comps[1:]):
                        priv_mods += 1
                    if len(comps) >= 3:
                        deep += 1
                    else:
                        top += 1
    CLOCK_NAMES = {"now", "current_year", "time", "monotonic", "sleep", "today", "utcnow", "perf_counter", "date", "datetime", "_now", "_today"}
# monkeypatch / patch targets
    mp_src = 0
    mp_other = 0
    patch_src = 0
    patch_other = 0
    for n in ast.walk(t):
        if isinstance(n, ast.Call):
            f = n.func
            fname = ""
            if isinstance(f, ast.Attribute):
                fname = f.attr
                base = f.value
                basename = (
                    base.id
                    if isinstance(base, ast.Name)
                    else (base.attr if isinstance(base, ast.Attribute) else "")
                )
            elif isinstance(f, ast.Name):
                fname = f.id
                basename = ""
            else:
                continue
            tgt_root = None
            if n.args:
                a0 = n.args[0]
                if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                    tgt_root = a0.value.split(".")[0]
                    is_src = tgt_root in SRC_PKGS
                else:
                    r = a0
                    while isinstance(r, ast.Attribute):
                        r = r.value
                    is_src = isinstance(r, ast.Name) and (r.id in alias_src)
            else:
                is_src = False
            knob = False
            if V3 and fname in ("setattr", "setitem", "object") and len(n.args) >= 2:
                a1 = n.args[1]
                nm = a1.value if isinstance(a1, ast.Constant) and isinstance(a1.value, str) else ""
                if not nm and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                    nm = n.args[0].value.split(".")[-1]
                if nm and (nm.upper() == nm or nm in CLOCK_NAMES):
                    knob = True
            if V3 and fname == "patch" and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                if n.args[0].value.split(".")[-1] in CLOCK_NAMES or n.args[0].value.split(".")[-1].upper() == n.args[0].value.split(".")[-1]:
                    knob = True
            if knob:
                is_src = False
            if fname in ("setattr", "setitem") and basename in ("monkeypatch", "mp", "m", "monkey"):
                if is_src:
                    mp_src += 1
                else:
                    mp_other += 1
            elif (
                fname == "patch"
                or (fname == "object" and basename == "patch")
                or (fname == "dict" and basename == "patch")
            ):
                if fname == "object" and n.args:
                    r = n.args[0]
                    while isinstance(r, ast.Attribute):
                        r = r.value
                    is_src = isinstance(r, ast.Name) and (r.id in alias_src)
                if is_src:
                    patch_src += 1
                else:
                    patch_other += 1
    priv_attr = 0
    if V3:
        for n in ast.walk(t):
            if isinstance(n, ast.Attribute) and n.attr.startswith("_") and not n.attr.startswith("__"):
                b = n.value
                if isinstance(b, ast.Name) and b.id in alias_src and b.id not in ("self", "cls"):
                    priv_attr += 1
    priv_names += priv_attr
    mock_asserts = len(MOCK_ASSERT.findall(s))
    # wire
    for n in ast.walk(t):
        if isinstance(n, ast.ImportFrom) and n.level > 0:
            for a in n.names:
                imported_names.add(a.name)
    direct_client = bool(CLIENT_TOK.search(s)) or bool(
        re.search(r"\b(TestClient|RunningClient|ASGITransport)\b", s)
    )
    fixture_client = False
    for tn in test_nodes:
        args = [a.arg for a in tn.args.args + tn.args.kwonlyargs]
        if any(a in builders for a in args):
            fixture_client = True
            break
    uses_builder_import = bool(builders & imported_names)
    uses_builder_call = any(
        b in s
        for b in ("make_client(", "_client(", "surface_client", "client_for(", "newest_client")
    )
    wire_capable = direct_client or fixture_client or uses_builder_import or imports_builder_module
    wire_asserts = len(WIRE_ASSERT.findall(s))
    http_verbs = len(re.findall(r"\.(get|post|put|patch|delete|request|stream)\(\s*[\"'f/]", s))
    # wire-level test functions
    wire_funcs = 0
    for tn in test_nodes:
        seg = ast.get_source_segment(s, tn) or ""
        args = [a.arg for a in tn.args.args + tn.args.kwonlyargs]
        uses = (
            any(a in builders for a in args)
            or bool(CLIENT_TOK.search(seg))
            or any(b in seg for b in ("client", "make_client"))
        )
        if uses and WIRE_ASSERT.search(seg):
            wire_funcs += 1
    # golden
    strings = [
        n.value for n in ast.walk(t) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]
    data_refs = [x for x in strings if len(x) < 200 and DATA_EXT.search(x)]
    gold_in_name = bool(GOLD_WORDS.search(p.name)) or any(
        GOLD_WORDS.search(x) and DATA_EXT.search(x) for x in strings if len(x) < 200
    )
    snapshot_fixture = any("snapshot" in a.arg for tn in test_nodes for a in tn.args.args)
    loads_data = bool(
        re.search(
            r"json\.loads?\(|read_parquet|read_text\(|yaml\.safe_load|load_fixture|_fixture\(|\.jsonl",
            s,
        )
    ) and bool(data_refs or "fixtures" in s)
    if V3:
        fixture_refs = [x for x in data_refs if "fixtures" in x or "vectors" in x]
        golden = (gold_in_name and loads_data) or snapshot_fixture or (loads_data and bool(fixture_refs) and ntests <= 6) or bool(re.search(r"\.jsonl|load_fixture\(|IMPLEMENTATIONS", s))
    else:
        golden = (gold_in_name and loads_data) or snapshot_fixture
    # meta
    meta_hits = len(META_TOK.findall(s))
    top_dir = rel.split("/")[1] if rel.startswith("tests/") and rel.count("/") > 1 else ""
    meta_path = (
        top_dir in ("ci", "conformance", "contract")
        or p.name
        in ("test_conftest_independence.py", "test_file_shards.py", "test_llm_miss_guard.py")
        or rel.startswith("tests/fixtures/test_")
    )
    meta = meta_path or (meta_hits >= 3 and src_imports <= 2 and not (V3 and golden))
    conf_ids = sorted(set(CONF_ID.findall(s)))
    # surface by path and imports
    if rel.startswith("packages/"):
        surf = rel.split("/")[1].replace("-", "_")
        surf = "dfo_analysis_engine" if "analysis" in surf else "dfo_data_tools"
        # refine data-tools by tests dir? none have tests dir
    else:
        parts = rel.split("/")
        d = parts[1] if len(parts) > 2 else "(tests root)"
        if d in DIR_ALIAS:
            surf = DIR_ALIAS[d]
        elif d in SRC_PKGS:
            surf = d
        elif d == "(tests root)":
            # by imports
            if pkgs:
                top1 = max(pkgs, key=pkgs.get)
                surf = SURFACE_OF_PKG.get(top1, top1)
            else:
                surf = "test-infra"
        else:
            surf = d
    # primary package by imports (secondary info)
    imp_pkg = max(pkgs, key=pkgs.get) if pkgs else ""
    # file-level indicators
    I = priv_names + priv_mods + mp_src + patch_src + mock_asserts
    rows.append(
        dict(
            path=rel,
            kind=kind,
            surface=surf,
            imp_pkg=imp_pkg,
            lines=nlines,
            tests=ntests,
            priv_names=priv_names,
            priv_mods=priv_mods,
            deep_imports=deep,
            top_imports=top,
            src_imports=src_imports,
            mp_src=mp_src,
            mp_other=mp_other,
            patch_src=patch_src,
            patch_other=patch_other,
            mock_asserts=mock_asserts,
            wire_capable=int(wire_capable),
            direct_client=int(direct_client),
            wire_asserts=wire_asserts,
            http_verbs=http_verbs,
            wire_funcs=wire_funcs,
            golden=int(golden),
            data_refs=len(data_refs),
            meta=int(meta),
            meta_hits=meta_hits,
            internals_score=I,
            conf_ids=";".join(conf_ids),
            mods=";".join(sorted(mods)),
        pkgs=";".join(f"{k}:{v}" for k, v in sorted(pkgs.items(), key=lambda x: -x[1])[:4]),
        )
    )


# ---------- level assignment ----------
ORCH = {"search": ("search.engine",), "datasets": ("datasets_api",), "graph": ("graph_api",),
        "presentation": ("presentation_api",), "skills": ("skills_api",)}

def flags(r):
    T = max(r["tests"], 1)
    A = r["priv_names"] + r["priv_mods"]
    B = r["mp_src"] + r["patch_src"]
    C = r["mock_asserts"]
    wire = bool(r["wire_capable"] and r["wire_asserts"] >= 1)
    if V2:
        internals = (A >= 2) or (B >= 3) or ((A + B + C) / T >= 0.5 and A + B + C >= 3)
        if wire and r["wire_funcs"] >= 0.5 * T:
            internals = A >= 6 or (B >= 6 and not V3)
        internals_any = (A + B + C) >= 1
    else:
        internals = (A + B + C) >= 3
        internals_any = internals
    return wire, internals, internals_any

def level(r):
    wire, internals, _ = flags(r)
    if r["meta"]: return "meta"
    if internals: return "internals"
    if V3 and wire and r["wire_funcs"] >= 0.5 * max(r["tests"], 1) and not re.search(r"golden|vector|snapshot", r["path"]):
        return "wire"
    if r["golden"]: return "golden"
    if wire: return "wire"
    if r["src_imports"] > 0: return "public"
    return "meta"

for r in rows:
    r["level"] = level(r) if r["kind"] == "test" else "support"
    w_, i_, ia_ = flags(r)
    r["wire_flag"] = int(w_); r["internals_flag"] = int(i_); r["internals_any"] = int(ia_)
    # golden subtype
    if r["level"] == "golden":
        r["golden_type"] = (
            "wire body"
            if r["wire_capable"] and r["wire_asserts"]
            else (
                "identity vector"
                if re.search(r"vector|identity", r["path"])
                else "internal structure/other"
            )
        )
    else:
        r["golden_type"] = ""

with open(OUT / ("classified_v3.csv" if V3 else ("classified_v2.csv" if V2 else "classified.csv")), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(
    len(rows),
    "files;",
    sum(1 for r in rows if r["kind"] == "test"),
    "test files;",
    sum(r["tests"] for r in rows),
    "test funcs",
)
