Verdict: Step 5's consumer claims are partly false. Three named consumer pieces do not exist under those names, and "merged and deployed together" cannot happen. Four release mechanisms force an order, and published SDKs cannot be rolled forward in step. Step 5 is larger than "four codebases moving together". It is a five-repo, ordered, multi-release job.

Findings (the plan is 07-migration.md; Step 5 is lines 129-136, the rule is §1 point 2 and §7 line 183)

1. Blocks the design (high). "Merged and deployed together" contradicts each repo's own release process.

- ai deploys on push to main (ai/.github/workflows/deploy-prod.yml), apart from apis. `ai/deploy/README.md:162` says "An apis release reaches prod before the ai release that reads it" and tells you to "release ai first or keep the old response shape in apis for one more release". `ai/deploy/release_pair_check.py` enforces that. The plan's v1/v2-share-one-process design allows this order, but not the "same set" deletion.
- The website deploys on push to main behind a release-reviewers approval (website/.github/workflows/deploy-prod.yml). The SDK publishes by tag to PyPI and npm (sdk/.github/workflows/release.yml). spec-kit has no deploy.
- Effect on size and order: Step 5 must be three or more releases: add v2, move consumers, then delete the v1 resolve route.

2. Blocks (high). Installed SDKs and the public gateway call the route Step 5 deletes.

- sdk/python/src/dfo/\_http/transport.py:137: `DEFAULT_BASE_URL = "https://developmentfinance.org/api/v1"`.
- The website mirrors `/api/v1/search/*` publicly (website/src/app/api/v1/search/[...path]/route.ts). Its docs playground and `DocsTryIt` call `/api/v1/search/resolve`.
- Every published SDK (0.10.0 now) posts `/search/resolve` from 3 Python sites and 2 TypeScript sites. Deleting v1 breaks old installs, and a release cannot be rolled back on user machines.
- The plan's §3 row for SDK downloads already concedes a notice period. That contradicts Step 5's "deleted in the same set" and §7's "no long 410 window".

3. Changes size and order (high). The consumer names are wrong.

- ai has no `refine` tool. Its search-resolve call sites are the `search` tool (data-mcp/src/data_mcp/search/tool.py:668 into `resolve_and_register`, one HTTP call at :495) and `resolve_definition` (definitions/resolve_tool.py:160). `refine` exists only in website/src/lib/search/refine.ts (145 lines), which re-posts raw text.
- The SDK has no `ask`. It has `search()`, `Answer.choose` and `Answer.follow`. Python `dfo/_datasets/fetch.py:912,976` and TypeScript `datasets/convert.ts:284` also post resolve, so `fetch` is a consumer the plan omits.
- "Studio harness's refine path" is the website's `refine.ts` or ai's planner/switch/seed resubmit machinery. These are different codebases.

4. Changes size (high). The v1 shape reaches far beyond the named files.

- Website resolve stream: it parses nine event kinds (interpretation, frame, shape, sentence, step, response, route, done, error), against the plan's five. `searchClient.ts` is 1,459 lines and `view.ts` 2,897.
- ai: 86 non-test files touch the resolve envelope or the `dataset_resubmit` door. The harness plan/search package alone is 2,743 lines (plan/search/\*.py), and `resolve_definition` is used across the harness, apart from the data-mcp digest.
- The plan's "refusal mapping (about 5,000 lines across ai)" is closer to 6,100 lines (`find` over files with "refusal" in the path) than the 2,110 in data-mcp alone.

5. Changes order (high). Hidden coupling chain: apis served OpenAPI, then spec-kit, then SDK, then the website, then ai.

- spec-kit `served/SOURCE.json` records the apis commit. The SDK's `contract/SOURCE` must be an ancestor of apis's spec-kit pin (sdk/scripts/check_contract_pin.py).
- The website vendors an SDK tarball (website/package.json:37, vendor/developmentfinance-client.provenance.json, scripts/check-client-provenance.mjs). Its wire types come from that tarball (`@developmentfinance/client/wire`). The website cannot take a v2 type until an SDK build exists.
- Pins observed: apis and ai pin spec-kit at d8ffbc5. The SDK and the website tarball sit at 33e1a1d. ai also pins apis's `dfo-analysis-engine` by git rev (ai/services/\*/pyproject.toml).
- The plan's Step 2 mentions only the website's `proxy-codes.json`. It misses the tarball.

6. Changes size (medium). Recorded answers the plan does not count.

- spec-kit: 85 of 162 client-contract scenarios record `/search/resolve` (grep over scenarios/). All must be re-recorded.
- ai: 349 JSON files carry the envelope (306 in evals, 32 harness tests, 9 data-mcp, 1 analysis-mcp, 1 evals/tests). 98 are planner_entry `recording.json` files, plus `runner_replies.json` (1.98 MB).
- Website: 28 fixture files (49,543 lines) in `src/lib/search/test/fixtures`. `scripts/check-search-fixtures.mts` validates them against an apis checkout, and no workflow runs it (grep found none). Also 7 e2e studio-replay fixtures.
- The plan's "42 literal field paths" covers only apis's corpus.

7. Rollback hazard (medium). Step 5's "revert the set" is wrong for stored v1 shapes.

- Website: `share_ref` rows (db/schema.ts:128, `identity` jsonb), `?s=` permalinks holding `dataset_resubmit` entries, and the Studio seeds that carry the browser's Spec to ai's `seeds.py`. The seeds are a website-to-ai wire the plan does not name.
- SDK: `Answer.to_json()` formats 1 to 3 and `from_json` re-post stored `entry` to resolve (sdk/python/CHANGELOG.md, Unreleased).
- ai: a traffic move to an older revision runs no workflow and no gate (ai/deploy/README.md:131). Old revisions keep speaking v1.

Table

| Consumer | Call sites                                                                            | Recorded-answer files               | Release                 | Pins                                |
| -------- | ------------------------------------------------------------------------------------- | ----------------------------------- | ----------------------- | ----------------------------------- |
| website  | 1 fetch (`searchClient.ts:1115`), 2 `resolveStream` calls, 1 mirror route, playground | 28 + 7 e2e                          | push to main, approval  | vendored SDK tarball 0.10.0         |
| ai       | 1 HTTP site, 2 tools, 86 files on the shape                                           | 349 JSON (98 recordings)            | push to main, Cloud Run | apis engine and spec-kit by git rev |
| sdk      | 3 Python + 3 generated sync + 2 TypeScript                                            | 75 + 7 data files, ~21 with resolve | tag to PyPI and npm     | spec-kit `contract/SOURCE`          |
| spec-kit | none                                                                                  | 85 of 162 scenarios                 | none                    | read by pin                         |

Not checked: apis's own side; whether any outside caller exists (no traffic data); live Cloud Run revisions; the infra repo; whether the pinned spec-kit commits exist (the clone is shallow); the website's `docs/` and generated API-reference content; the `options` and `catalogue` doors.
