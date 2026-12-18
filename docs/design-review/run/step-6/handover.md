# Step 6 integration handover

Updated 18 December 2026. **Hold integration merges and keep rollout switches off.** The six `v2-api` branches are for joint testing. None is a release branch. The [release order](implementation.md#release-order) and [Step 6 gate](../../gates/step-6.md) still apply.

## Where to resume

1. Check the six heads below before testing. Fetch each repository separately and compare `git rev-parse origin/v2-api` with its recorded commit. Use immutable revisions for test results. A branch update invalidates evidence for the affected paths.
2. Check [#949](https://github.com/DevelopmentFinanceObservatory/apis/pull/949), [#950](https://github.com/DevelopmentFinanceObservatory/apis/pull/950), [#951](https://github.com/DevelopmentFinanceObservatory/apis/pull/951), and [#1006](https://github.com/DevelopmentFinanceObservatory/apis/pull/1006). All are ready. #1006 passed its GitHub checks at `7d978efa9`. #949, #950, and #951 still had jobs in progress on the last read. The earlier rollback failures on #950 and #951 used a floor ending at 1017. Both branches now include the merged Step 5 base, with floor 1019. Verify CI at `a1b33f84d` and `ef10be97d` respectively. CI on #949 failed in a shallow checkout because its fixture test required a parent commit. This reproduced locally. With the fix in `5472b3e72`, all 14 module tests passed locally with only one commit visible. The API candidate includes this fix. CI on #988 reported a queue time of 161.4 ms against a 100 ms bound in `test_shared.py`. Shard 7 and the aggregate check passed on retry at the same revision. GitHub reported #988 clean at `fb4572957` with 24 successful checks and 18 skipped. Check the [run](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/50253378066). A skipped job provides no evidence.
3. Leave the merge and deployment of [#988](https://github.com/DevelopmentFinanceObservatory/apis/pull/988) to the release owner. Its seven approval hashes match the proposed SQL. The current base and floor do not approve Datasets 1020–1021 or Presentation 1000–1004. Verify the actual serving image and both stores before moving the floor in `rollback_preflight.py`, the landing workflow, deployment guide, and rollback tests. Drain writers and jobs before the last check and keep them fenced until traffic has switched.
4. Transfer verified repairs from the API test branch into their existing PRs. The [stack](https://github.com/DevelopmentFinanceObservatory/apis/stack/957) has 84 ready PRs. The [original tip](https://github.com/DevelopmentFinanceObservatory/apis/pull/1041) at `8657fcefa` has failing CI. The candidate contains fixes absent from that tip. The published lower layers run through #967. Local integration reached #1007 (`8bd1b12b6`). The focused checks passed 28, 48, 27, 31, 41, and 675 tests at #1001, #1002, #1003, #1004, #1005, and #1007 respectively. They cover typed Graph reads, presentation limits, ranked versions, fixed inputs, and late copies. At #1008 the Docker context test initially found three missing files. Keep the explicit `.dockerignore` entries from the candidate for DejaVu Sans and both route tombstone files. Resume with the #1008 checks on the local sequence, or use the published candidate and the original PR diffs to reconstruct any unpublished layers. Do not fast-forward every PR to the combined tip or count local integration as merged.
5. Check the following release blockers with the same six builds before approving any rollout. Keep the existing readers until their replacements work.

## Test revisions

| Repository | Integration base | Test commit |
| --- | --- | --- |
| [apis](https://github.com/DevelopmentFinanceObservatory/apis/tree/v2-api) | v2 at `e868729e6` | [`117e808af56f575baa8b35ee254b7130589e15a4`](https://github.com/DevelopmentFinanceObservatory/apis/commit/117e808af56f575baa8b35ee254b7130589e15a4) |
| [website](https://github.com/DevelopmentFinanceObservatory/website/tree/v2-api) | v2 at `877023f5f` | [`34048faa06df42273522ed12850195273aa76266`](https://github.com/DevelopmentFinanceObservatory/website/commit/34048faa06df42273522ed12850195273aa76266) |
| [ai](https://github.com/DevelopmentFinanceObservatory/ai/tree/v2-api) | v2 at `88a515f51` | [`746cf3af3a11bb461bf07c2cdd990bf02eac1c36`](https://github.com/DevelopmentFinanceObservatory/ai/commit/746cf3af3a11bb461bf07c2cdd990bf02eac1c36) |
| [sdk](https://github.com/DevelopmentFinanceObservatory/sdk/tree/v2-api) | v2 at `a9acc13fa` | [`de6dbd95184c62ef3d2046c8565ccfbe693a8505`](https://github.com/DevelopmentFinanceObservatory/sdk/commit/de6dbd95184c62ef3d2046c8565ccfbe693a8505) |
| [analytics](https://github.com/DevelopmentFinanceObservatory/analytics/tree/v2-api) | main at `a5d5ff095` | [`294be6e6f4549aa38401e604fa403ece599ce818`](https://github.com/DevelopmentFinanceObservatory/analytics/commit/294be6e6f4549aa38401e604fa403ece599ce818) |
| [infra](https://github.com/DevelopmentFinanceObservatory/infra/tree/v2-api) | dev at `526c0d288` | [`ef5ceccd996f40676a386a9aed0b66084c6ccb80`](https://github.com/DevelopmentFinanceObservatory/infra/commit/ef5ceccd996f40676a386a9aed0b66084c6ccb80) |

The API and website have merged Steps 4 and 5 into `v2`. API #922 was deferred. The API Step 5 merge is #954. Website #440 is still a draft. AI Step 4 is merged. AI #501 is awaiting checks and #510 needs reconciliation with #501. SDK #92–94 need review in order. Analytics and infra have no `v2` branch. Infra combines the isolated rehearsal and rollback grants with the read-only replay strategy. It excludes the separate mixer proposal.

## Evidence and limits

- API `117e808af` differs from `7aadc3bd2` in two test modules only. The fixture module passed all 16 tests with one visible commit. The component route module passed 23 tests, including mapped frame reads, error responses, the latest valued period, validators, and cursor bounds. Keep this coverage when reconciling later chart changes with the original stack.

- API `7aadc3bd2` passed 216 PostgreSQL tests across the nine component suites and job recovery. A previous run timed out during database teardown. The rerun used two workers. Ruff, production types, imports, and contract preview passed. The broader API run began at `9e92d27f2` and the checkout changed after collection. It had 59,190 passes, 2,831 skips, 11 expected failures, an answer fingerprint mismatch, and a response cache concurrency timeout. All eight tests in `test_answer_version.py` and `test_response_cache_concurrency.py` passed together on `7aadc3bd2`. The cause of the earlier mismatch is unconfirmed. Require a clean run on an immutable revision.
- The API fixes cover owner attribution, conditional writes after gzip reads, frozen page drawings, key numbers, exports, worker retries, and concurrent slot refills. A takedown withdraws a card even after a clean edit because old revisions remain addressable. A separately created clean card remains available.
- Website `34048faa` passed 5,197 tests with PostgreSQL. Two versions of one dataset reopened through distinct part links with matching CSV digests. Chromium read keyed retirement responses on an allowed origin and refused the foreign keyed request. The earlier title failure bypassed the website. The actual fix preserves Unicode at the 500-character query limit and keeps the existing 300-character title limit.
- Website `877023f5` and `53118e3f` reopened 16 pinned downloads from API `642089ed0` and refused eight withdrawn downloads. Interactive derived charts still need the versions switch. Direct downloads alone do not prove interactive rollback.
- The SDK passed 5,996 Python tests and 3,000 TypeScript tests. Seven Python tests skipped and 31 were deselected. API `7aadc3bd2`, website `34048faa`, and SDK `de6dbd951` exchanged 18 rows and Parquet files in both directions over loopback. Queued and inline builds, the three-country rank, the retirement responses, and a live refresh that moved the hold to a new version passed. The local relay rewrites the storage emulator redirect. It does not prove browser access to the deployed bucket.
- The fixture check matched all projected files, contract copies, and AI originals on the six revisions above. It validated 230 AI, 41 website, 18 SDK, and 88 API envelopes. Three SDK and 16 API cases could not be projected. Keep producer `c9c71c310ca9ed3f932d0baca1777931515f31d8` available. Hand-written and unprojectable cases need independent checks.
- AI passed 136 typed reader and loopback tests after missing type columns became an explicit refusal. Blank cells in valid columns still read as untyped. The complete AI workspace has not been rerun on this revision.
- Analytics passed 1,170 tests with 49 skipped and a fresh dbt parse. Terraform mock plans verified that the edge bypasses shared caching for component reads and that only a native rehearsal can supply a single HTTPS gateway origin. Read-only replay still requires an empty origin list. No production changes, cloud rehearsal, or rollback deployment were made.

## Repeat the fixture check

Use clean checkouts at the recorded commits. From the API checkout with its test environment and the three consumer dependencies installed, set `WEBSITE`, `SDK`, and `AI` to the corresponding absolute checkout paths. The checker reads the specified commits and rejects drift from the producer.

```sh
producer=c9c71c310ca9ed3f932d0baca1777931515f31d8
python -m scripts.check_consumer_fixtures \
  --website "$WEBSITE" 34048faa06df42273522ed12850195273aa76266 --check-producer "website=$producer" \
  --sdk "$SDK" de6dbd95184c62ef3d2046c8565ccfbe693a8505 --check-producer "sdk=$producer" \
  --ai "$AI" 746cf3af3a11bb461bf07c2cdd990bf02eac1c36 --check-producer "ai=$producer"
```

For the database check, provision disposable Datasets and Presentation stores with all migrations applied. Run the nine files under `Run the live component and v2 suites against both stores` in `.github/workflows/migrations.yml`, plus `tests/apis/datasets/serving/operations/test_jobs_live.py`. Confirm that all ten modules run without database skips.

## Remaining integration risks

- The [MCP consumer check](mcp.md) is required before switching the existing MCP service. The combined MCP and analysis client suites passed 473 tests at `746cf3af3`. They include the expected refusal of a v2 frame by the legacy runner. They do not prove that the same version passes between tools. Implement and verify the fixed-input derive path from `get_data` through rank. A route 6 response without a definition cannot reliably distinguish a v1 identity from an unreadable v2 identity. Never infer identity from that omission.
- Keep replay cohorts separate. The legacy proof maps a recipe to a dataset without proving an exact historical version. Never replace an `ops_` and `ocv_` drawing with the latest head. An expired first revision can also defer a healthy later revision indefinitely. Verify exact recovery before retiring those links.
- Verify the isolated gateway, visitor issuer, workload grants, browser file redirects, public Graph routes, holds, and withdrawal purges. Component reads must bypass shared caching until purges are proven. The isolated browser origin has not been configured. Verify how an already-issued website bearer should reach the gateway before changing credential precedence.
- The original review reported 10 high, 114 medium, and 178 low open findings at the old tip. Those counts are historical. Reconcile outstanding items against the exact PR heads. A green rehearsal does not clear unrelated findings.
