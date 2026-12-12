Verdict: no step is blocked, but step 2, step 6 and step 7 are understated in size, and step 0 items 1 to 3 describe work that partly exists. Counts, then findings by step. Nothing was edited.

STEP 0

- [changes size, medium] Item 1 (per-call logging) partly exists. Every response carries `x-dfo-trace-id` (dfo_platform/trace.py:25). `Server-Timing` is emitted (dfo_platform/app.py:564). The Search `resolve` log line already has cache outcome, memo hits, llm_usage and a per-phase graph read tally (src/search/engine/core.py:120-161, dc_graph/read_tally.py). Missing: per-read latency, hedged, instance age. This probably trims the 0.5 to 1 week.
- [changes size, medium] Item 2. Fail-open graph reads are already bounded at 2.0 s (search/engine/config.py:313). Hedging already exists for SDMX `/data` at 0.5 s (dc_sdmx/client.py:128). The 30 s reads are the graph client default (config.py:300), and they are fail-closed by design (config.py comment, `convertibility._dated_plan`). Moving them onto the degraded path changes answers: a cut read is unwarned and uncached (degraded_reads.py). "Every read bounded" is therefore an answer-changing edit, and the unchanged-degraded-rate check is load-bearing.
- [changes size, high] Item 3 omits that `min_instances = 1` already holds (infra stacks/apis/main.tf:364) and that `.github/scripts/deploy_warm.sh` warms each revision before traffic moves. The new parts are `cpu_idle = false`, an HTTP probe (none today; main.tf:381 leaves the default TCP probe), and warming of scale-out instances. No `/readyz` exists in src (grep).
- [correction of fact, low] "About ten call sites" is a lower bound. Wall-date reads number 9 (`grep date.today|datetime.now`). `E6` lists 5 more deadline mechanisms, and `time.monotonic()` appears 61 times in src/search/engine. 3 to 5 days may be light.
- [minor, high] Eval gate: `eval-gate.yml` header says "The eval is advisory". `gh run list` (30 runs) gives 9 success, 16 failure, 4 skipped, 1 running, which fits "10 of 30". Corpus: `scripts/eval_corpus.py check` prints 671 cases, 645 eligible.

STEP 1

- [changes size, high] "Canonical keys that already exist" is partly true. The RFC 8785 SHA-256 builders exist (response_cache_keys.py:125-180). But the key holds `build_commit`, `today`, `seed`, the graph-generation token (the Data Commons Cloud Run revisions, stamp.py:1-15) and the coverage stamp. No hand-assigned answer version exists (only the derived `EXTRACT_VERSION`, extract.py:614). Nothing records "release content the interpreter read". The extraction store is memory or file only. The memo key is a new design, so 2 to 3 weeks looks light.
- [changes order, medium] Search has no database dependency: `grep dataset_store|pg8000 src/search` finds nothing, and dfo_apis/app.py keeps pg8000 out of engine-only installs. A memo table in the Datasets database couples Search to the Datasets surface flag, and the engine-only eval app.

STEP 2

- [changes size, high] "Mostly file moves" is false. spec-kit publishes six Python packages, about 9,950 source lines (python/\*/src). Imports in apis: `dfo_frame_grammar` 197 files, `dfo_spec_kit` 54, `dfo_client_contract` 12, `dfo_descriptions` 11, `dfo_provenance_docs` 5. In `ai`: 92, 13 and 19. The step moves vectors, registries, scenarios and OpenAPI, and says nothing on where this code lives after the archive.
- [changes size, high] Ten pins in apis is true (3 pyprojects, grep `rev = "d8ffbc5` gives 10). `ai` has ten more at the same rev in 6 pyprojects, and step 2's consumers omit it. The website vendors a tarball (provenance commit 33e1a1d) and a copied proxy-codes.json (32fc744). The SDK's `contract/SOURCE` is a third state, fetched as a GitHub archive. That is four consumers on different revs. The shallow spec-kit clone lacks the pinned commits, so I could not diff them.
- [correction of fact, high] OpenAPI is already committed, in spec-kit `served/openapi.json`, captured from apis (served/SOURCE.json), with tests/contract checking it. The step moves it and adds the error responses.
- [minor] The changelog comment is pyproject.toml:209-415, 207 lines. Line 208 is a source line. `sync_contract.py` is 288 lines.

STEP 6

- [changes size, high] Route counts from app_routes.json, excluding HEAD/OPTIONS and the 7 hidden catch-alls: search 7, datasets 33, graph 21, presentation 21, skills 4, plus `/codes` makes 87. After D3 and D4, step 6 removes about 19 presentation, 1 pin and about 11 graph routes. Graph v1 consumers go unlisted: `ai` data-mcp (nodes, resolve, node, sources, documentation), analysis-mcp, common/breakdown_labels, and the website's Sources pages, graphReads, descriptionBlocks and data-availability.
- [changes size, medium] The Explorer calls `graph/schema/node` 7 times (website lib/graphExplorer). Appendix A row 53 merges it into v2 route 14 and keeps only 8 schema routes. "Other than the Explorer's" would delete a route the Explorer uses.
- [changes size, medium] Owners "from `share_token`": the table (website db/schema.ts:159) is keyed by `share_id`, signed-in users only, and guest shares have no row. Components have no owner source there.
- [correction of fact, medium, outside scope] Six principal secrets exist (infra stacks/apis/\*\_principal.tf). The verify principal also opens analysis `verify` for the telemetry replay job (verify_principal.tf:1-8), so D3's "leaves with share-sample" is contradicted. Step 6's list is 5, not 4.
- [minor, low] Admission by class is partly built: `CallerClass` has 3 values (datasets_api/ledger.py:109) and `ClassSeats` (door_executor.py). I could not reproduce "4 copies".

STEP 7

- [changes size, high] The MCP server lives in the `ai` harness. `public_mcp` (12,648 lines) fronts data-mcp (20,180), analysis-mcp (13,055) and presentation-mcp (7,455): 40,690 source lines, not "about 20,000". Studio calls the children in process (combined.py docstring), and the harness imports them in 94 source files. `PUBLIC_TOOLS` is seven tools, but they are not thin. `mcp.developmentfinance.org` and its redirect rule already exist (cloudflare_dns.tf:12,66; cloudflare_rules.tf:110) and the plan never mentions them.
- [changes size, medium] The load balancer has one backend, the website's NEG (lb.tf url_map). apis is IAM-only (dfo-prod/apis env.auto.tfvars `allow_unauthenticated = false`). A public host needs a DNS record, a NEG and backend, a host rule, and an invoker grant on apis. That grant ends the IAM-only boundary, which the plan does not state as part of the change. The wildcard certificate already covers `api.` (certificate.tf).
- [minor, medium] The two rate-limit rules match only `/api/...` paths (cloudflare_rules.tf:19-27), so merging means editing an expression. The cache rule's precondition (cloudflare_rules.tf, `edge_cache_logpush_check`) ties caching to Logpush counting reads, which clashes with "neither authenticated nor counted".
- [low] The "125 s" origin timeout is not in the infra repo, and I recall Cloudflare's default as 100 s. Cannot check here.

CLAIMS CHECKED AND TRUE

- 671 cases, 645 eligible: eval_corpus.py output.
- Existing BigQuery sink: infra stacks/telemetry/logs.tf:24.
- 22.5 s skills wait: search/engine/app.py:565 (soft deadline 45 s halved).
- 137 identity vectors and 50 unit vectors: `ls vectors/*.json | wc -l`.
- Pro plan has two rate-limit rules: cloudflare_rules.tf:97.
- Exclusion at cloudflare_rules.tf:209.
- Three cache layers `l1_`, `l2_`, `m_`: response_cache_keys.py:10.
- Extraction written only when two samples agree: extraction_store.py header.
- Presentation tables exist: presentation_store/migrations/0003 and 0012.
- Seven public MCP tools: combined.py.

NOT CHECKED

- Timings and percentiles (A18, E7), the "12/4/4" failure causes, costs.
- Whether ai's residual MCP code is 20,000 after steps 4 and 5.
- Behaviour of unknown stream events in the SDKs and website.
- The `docs` repo and Cloudflare documentation.
