# Step 6 integration handover

Updated 18 December 2026. **Hold integration merges and keep rollout switches off.** The six `v2-api` branches are for joint testing. None is a release branch. The [release order](implementation.md#release-order) and [Step 6 gate](../../gates/step-6.md) still apply.

## Where to resume

1. Check the six heads below before testing. Fetch each repository separately and compare `git rev-parse origin/v2-api` with its recorded commit. Use immutable revisions for test results. A branch update invalidates evidence for the affected paths.
2. Check [#949](https://github.com/DevelopmentFinanceObservatory/apis/pull/949), [#950](https://github.com/DevelopmentFinanceObservatory/apis/pull/950), [#951](https://github.com/DevelopmentFinanceObservatory/apis/pull/951), and [#1006](https://github.com/DevelopmentFinanceObservatory/apis/pull/1006). All are ready. The last two rollback failures on #950 and #951 used a floor ending at 1017. Both branches now include the merged Step 5 base, with floor 1019. Verify CI at `a1b33f84d` and `ef10be97d` respectively. A skipped job proves nothing.
3. Leave the merge and deployment of [#988](https://github.com/DevelopmentFinanceObservatory/apis/pull/988) to the release owner. Its seven approval hashes match the proposed SQL. The current base and floor do not approve Datasets 1020–1021 or Presentation 1000–1004. Verify the actual serving image and both stores before moving the floor in `rollback_preflight.py`, the landing workflow, deployment guide, and rollback tests. Drain writers and jobs before the last check and keep them fenced until traffic has switched.
4. Transfer verified repairs from the API test branch into their existing PRs. The [stack](https://github.com/DevelopmentFinanceObservatory/apis/stack/957) has 84 ready PRs. The [original tip](https://github.com/DevelopmentFinanceObservatory/apis/pull/1041) at `8657fcefa` has failing CI. The candidate contains fixes absent from that tip. The published lower layers run through #967. Local integration reached #996. At #997 rerun `tests/apis/v2/test_components_routes.py` for mapped frame refusals. Do not fast-forward every PR to the combined tip or count local integration as merged.
5. Check the following release blockers with the same six builds before approving any rollout. Keep the existing readers until their replacements work.

## Test revisions

| Repository | Integration base | Test commit |
| --- | --- | --- |
| [apis](https://github.com/DevelopmentFinanceObservatory/apis/tree/v2-api) | v2 at `e868729e6` | [`7aadc3bd287e6b6a1751bfe2e5ff2808094a88c5`](https://github.com/DevelopmentFinanceObservatory/apis/commit/7aadc3bd287e6b6a1751bfe2e5ff2808094a88c5) |
| [website](https://github.com/DevelopmentFinanceObservatory/website/tree/v2-api) | v2 at `877023f5f` | [`34048faa06df42273522ed12850195273aa76266`](https://github.com/DevelopmentFinanceObservatory/website/commit/34048faa06df42273522ed12850195273aa76266) |
| [ai](https://github.com/DevelopmentFinanceObservatory/ai/tree/v2-api) | v2 at `88a515f51` | [`777fac90152fb708dbddd99f95fbda9461572ca2`](https://github.com/DevelopmentFinanceObservatory/ai/commit/777fac90152fb708dbddd99f95fbda9461572ca2) |
| [sdk](https://github.com/DevelopmentFinanceObservatory/sdk/tree/v2-api) | v2 at `a9acc13fa` | [`de6dbd95184c62ef3d2046c8565ccfbe693a8505`](https://github.com/DevelopmentFinanceObservatory/sdk/commit/de6dbd95184c62ef3d2046c8565ccfbe693a8505) |
| [analytics](https://github.com/DevelopmentFinanceObservatory/analytics/tree/v2-api) | main at `a5d5ff095` | [`294be6e6f4549aa38401e604fa403ece599ce818`](https://github.com/DevelopmentFinanceObservatory/analytics/commit/294be6e6f4549aa38401e604fa403ece599ce818) |
| [infra](https://github.com/DevelopmentFinanceObservatory/infra/tree/v2-api) | dev at `526c0d288` | [`be2d918d17383633f12259b1f886d74258f6886d`](https://github.com/DevelopmentFinanceObservatory/infra/commit/be2d918d17383633f12259b1f886d74258f6886d) |

The API and website have merged Steps 4 and 5 into `v2`. API #922 was deferred. The API Step 5 merge is #954. Website #440 is still a draft. AI Step 4 is merged. AI #501 is awaiting checks and #510 needs reconciliation with #501. SDK #92–94 need review in order. Analytics and infra have no `v2` branch. Infra combines the isolated rehearsal and rollback grants with the read-only replay strategy. It excludes the separate mixer proposal.

## Evidence and limits

- API `7aadc3bd2` passed 216 PostgreSQL tests across the nine component suites and job recovery. A previous run timed out during database teardown. The rerun used two workers. Ruff, production types, imports, and contract preview passed. The broader test run used an earlier checkout that changed after collection. Do not treat it as a pass at this commit.
- The API fixes cover owner attribution, conditional writes after gzip reads, frozen page drawings, key numbers, exports, worker retries, and concurrent slot refills. A takedown withdraws a card even after a clean edit because old revisions remain addressable. A separately created clean card remains available.
- Website `34048faa` passed 5,197 tests with PostgreSQL. Two versions of one dataset reopened through distinct part links with matching CSV digests. Chromium read keyed retirement responses on an allowed origin and refused the foreign keyed request. The earlier title failure bypassed the website. The actual fix preserves Unicode at the 500-character query limit and keeps the existing 300-character title limit.
- Website `877023f5` and `53118e3f` reopened 16 pinned downloads from API `642089ed0` and refused eight withdrawn downloads. Interactive derived charts still need the versions switch. Direct downloads alone do not prove interactive rollback.
- The SDK passed 5,996 Python tests and 3,000 TypeScript tests. Seven Python tests skipped and 31 were deselected. A loopback run exchanged 18 rows and Parquet files in both directions. The local relay rewrites the storage emulator redirect. It does not prove browser access to the deployed bucket.
- The fixture check at API `642089ed0`, website `53118e3f`, SDK `de6dbd951`, and AI `777fac901` matched all projected files, contract copies, and AI originals. Keep producer `c9c71c310ca9ed3f932d0baca1777931515f31d8` available. Repeat with `python -m scripts.check_consumer_fixtures` on the final heads. Hand-written and unprojectable cases need independent checks.
- Analytics passed 1,170 tests with 49 skipped and a fresh dbt parse. Terraform checks used mock providers. No production changes, cloud rehearsal, or rollback deployment were made.

## Remaining integration risks

- AI refuses v2 frames in its legacy analysis runner. Implement and verify the fixed-input derive path from `get_data` through rank. A route 6 response without a definition cannot reliably distinguish a v1 identity from an unreadable v2 identity. Never infer identity from that omission.
- Keep replay cohorts separate. The legacy proof maps a recipe to a dataset, not an exact historical version. Never replace an `ops_` and `ocv_` drawing with the latest head. An expired first revision can also defer a healthy later revision indefinitely. Verify exact recovery before retiring those links.
- Verify the isolated gateway, visitor issuer, workload grants, browser file redirects, public Graph routes, holds, and withdrawal purges. Component reads must bypass shared caching until purges are proven. The isolated browser origin has not been configured.
- The original review reported 10 high, 114 medium, and 178 low open findings at the old tip. Those counts are historical. Reconcile outstanding items against the exact PR heads. A green rehearsal does not clear unrelated findings.
