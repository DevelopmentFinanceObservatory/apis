# Step 4 · The data path, with retention as one rule

Jorge Rivera claimed implementation with Claude Code on 14 December 2026 and the step 4 review with Codex on 15 December 2026. **Changes required before the journey gate.** The [implementation review](../reviews/step-4.md) covers each of the 20 open pull requests below. The local migration and rollback checks failed. Neither gate has run. The journey pull requests wait for the step 3 gate. The takedown, file, and id-map pull requests wait for the step 4 journey gate.

The [decision review](../reviews/step-4-decisions.md) covers A1–A31 and distinguishes the owner's answers from the reviewer's recommendations.

## Brief

Step 4 opens with one journey, end to end, on the v2 environment, over today's engine, with the website's and ai's v2 branches. A v1 search answer comes back, the server resolves its identity version 2 id, and the version request runs inline with the shared lease. A job is resumed, a file downloaded, and the version kept through today's presentation path. v1 search writes a definition row for every dataset it names, behind a production-changing setting that is off at the gate merge. The rest of the data path (routes 1, 2, 5, 6 and 8 to 12 of `05-target-contract.md`, the id map, freshness marking, retention and Presentation rewired onto the keeping function) is built on the journey after its gate passes.

The journey gate, the check that can fail and the back-out are in `07-migration.md` section 5, step 4. The settings the step adds are in `08-implementation.md` section 3: `DFO_V2_MOUNT_SERVICE`, `DFO_V2_MOUNT_DATASETS` and `DFO_V2_MOUNT_JOBS`, off in production, and four production-changing settings at today's behaviour.

## Implementation results, 15 December 2026

The implementation spans five repositories. In `apis`, #830 carries the brief and starts a stack on `v2` at `4c5f5f9ab`. The journey ends at #841. #829 targets `v2` separately. The mount settings default off. Review found that the v1 fallback in #839 runs even with keeping off.

The journey tree passed 467 focused tests on a fresh database. Applying it after #831 and #832 failed because migration 1002 had changed. The previous verifier also rejected 1002 on the full schema. The [ten additional probes](../experiments/step-4-review.md) reproduced failures in publication, expiry, keeping, withdrawal, reads, and redirects. Keep the stack on its branches while the team corrects these issues. No settings changed.

### Pull requests

| Pull request | Branch | What it ships | Kind and setting |
| --- | --- | --- | --- |
| [apis#830](https://github.com/DevelopmentFinanceObservatory/apis/pull/830) | `feat/step-4-mount` | `/v2` mounted as route groups, routes 1 and 2, problems from the contract registry, request body checks, cache classes, and the step brief | Dark-additive; `DFO_V2_MOUNT_SERVICE`, `DFO_V2_MOUNT_DATASETS`, `DFO_V2_MOUNT_JOBS` |
| [apis#831](https://github.com/DevelopmentFinanceObservatory/apis/pull/831) | `feat/step-4-storage` | Migration 1002: v2 datasets, versions, holds, withdrawals, version sources and the id map | Dark-additive |
| [apis#832](https://github.com/DevelopmentFinanceObservatory/apis/pull/832) | `feat/step-4-jobs` | Migration 1003: v2 jobs on the operation table, with the join key, lease, fencing and out-of-memory count | Dark-additive |
| [apis#833](https://github.com/DevelopmentFinanceObservatory/apis/pull/833) | `feat/step-4-build` | The build below `materialise_and_record`, the v2 `cv_`, create-only attempt-scoped files and the fenced publication transaction | Dark-additive |
| [apis#834](https://github.com/DevelopmentFinanceObservatory/apis/pull/834) | `feat/step-4-facts` | Version facts frozen at build, and the CSV with every enrichment column | Dark-additive |
| [apis#835](https://github.com/DevelopmentFinanceObservatory/apis/pull/835) | `feat/step-4-routes` | Routes 8 to 12: admission, inline slots, joins, `Prefer: wait`, rebuild at the recorded periods, 410s, signed files and paging | Dark-additive |
| [apis#836](https://github.com/DevelopmentFinanceObservatory/apis/pull/836) | `feat/step-4-keeping` | The keeping function, the `recover` task, Presentation's v1 doors loading and keeping a v2 version, and the reference gate reading v2 pairs | Production-changing; `DFO_V2_KEEPING` |
| [apis#837](https://github.com/DevelopmentFinanceObservatory/apis/pull/837) | `feat/step-4-pin-door` | The v1 pin route keeping a v2 version | Production-changing; `DFO_V2_KEEPING` |
| [apis#838](https://github.com/DevelopmentFinanceObservatory/apis/pull/838) | `feat/step-4-fix-jobs` | A v1 operation row keeps its kind, and the v2 job reader ignores v1 rows | Dark-additive |
| [apis#839](https://github.com/DevelopmentFinanceObservatory/apis/pull/839) | `feat/step-4-v1-doors` | v1 version, observations, and file reads fall back to a stored v2 version | Production-changing, fallback currently ungated |
| [apis#840](https://github.com/DevelopmentFinanceObservatory/apis/pull/840) | `feat/step-4-review-fixes` | Security and correctness fixes from review across routes 8 to 12 and keeping | Dark-additive and `DFO_V2_KEEPING` |
| [apis#841](https://github.com/DevelopmentFinanceObservatory/apis/pull/841) | `feat/step-4-definitions` | Definition rows written by v1 search, promoted by route 8, and the v2 data path translating at the build boundary | Production-changing; `DFO_V2_DEFINITION_ROWS`, `DFO_V2_IDENTITY` |
| [apis#842](https://github.com/DevelopmentFinanceObservatory/apis/pull/842) | `feat/step-4-takedown` | `datasets-maintenance admin takedown`: withdrawal over derived versions, deletion from both buckets, and the refusal before upload | Dark-additive (operator command) |
| [apis#843](https://github.com/DevelopmentFinanceObservatory/apis/pull/843) | `feat/step-4-files` | The worker's xlsx and bundle file jobs, route 10 links and route 11 downloads | Dark-additive |
| [apis#844](https://github.com/DevelopmentFinanceObservatory/apis/pull/844) | `feat/step-4-id-map` | The 308 for moved ids, route 6, and `admin load-id-map` storing each target before its mapping | Dark-additive |
| [apis#829](https://github.com/DevelopmentFinanceObservatory/apis/pull/829) | `cc/step-4-client-refs` | Client contract: `DatasetRef` format 3 and saved-file format 4 | Dark-additive |
| [sdk#92](https://github.com/DevelopmentFinanceObservatory/sdk/pull/92) | `cc/step-4-sdk-v2` | `fetch` returns today's `Dataset` from a v2 version in Python and TypeScript, and refs name a v2 version | Opt-in; `data_api="v2"`, `dataApi: "v2"` or `DFO_DATA_API=v2` |
| [ai#500](https://github.com/DevelopmentFinanceObservatory/ai/pull/500) | `cc/step-4-ai-identity` | Both identity versions accepted, local edits of a version 2 definition refused, and `get_data` reading a stored version | Deploy setting `GET_DATA_READS_V2_VERSIONS`, off |
| [website#426](https://github.com/DevelopmentFinanceObservatory/website/pull/426) | `cc/step-4-website-v2` | The `/v2/*` gateway at the site root, downloads through the version request, and snapshot shares on v2 versions | Server setting `V2_VERSIONS_ENABLED`, off |
| [infra#334](https://github.com/DevelopmentFinanceObservatory/infra/pull/334) | | Bucket variables for the reference gate job, a `recover` schedule every 5 minutes, and edge rules for `/v2` | Infrastructure |

### Decisions

- A release on the wire is today's 64-hex graph release digest.
- With the setting on, a failed definition write raises a retryable `503 service_unavailable` on v1. The v2 adapter can map that failure to `upstream_unavailable`.
- The v2 data path builds from today's engine: the build translates a v2 definition to a v1 member document (`legacy_member_document`), and the v1 manifest of a v2 build records that member query under the v2 id.
- `ai` accepts both identity versions. Its planner window pin, full-history read, conversation digest and source discovery refuse a version 2 base until route 5 takes edits.
- The SDK's v2 `fetch` returns today's `Dataset`. A ref names a v2 version as `{dataset, version}` in format 3.
- A v1 card loads a v2 version from v1 manifest facts stored on the version row. The column goes when step 6 retires the v1 doors.
- The owner chose the website gateway on 15 December. Bundle links use `{site}/v2/...` and #843 names `https://developmentfinance.org` in OpenAPI.
- Until step 7, an operator with delete rights runs `admin takedown`. The ordinary maintenance identity keeps its current permissions. A late worker can still restore withdrawn bytes after deletion.
- The id-map loader imports each mapped v1 definition, checks it hashes to the mapping's new id, and stores it with its dataset row in the mapping's transaction, so a dataset redirect has a stored target. An old version URL can still redirect to a 404. Route 6 answers `409 identity_quarantined` for a quarantined id.
- For new definitions with an open party role, route 5 defaults to `party_totals: left_out` under the [13 December decision](../07-migration.md#14-decisions-for-the-owner). Preserve each existing reference's choice on import. On 15 December the owner accepted `422 requested_option_unavailable` for unsupported definitions, including public-form and `left_out` definitions, for the opening journey until derivation lands.

### Remaining route work

Route 5 (definition, restore, and edit) ships in [apis#875](https://github.com/DevelopmentFinanceObservatory/apis/pull/875) and derivation in [apis#876](https://github.com/DevelopmentFinanceObservatory/apis/pull/876). Route 5 mounts only when both the dataset group and `DFO_V2_IDENTITY` are on. Route 6 should omit `sentence` until a version exists, then use the latest version's facts. Check `links.options` where applicable. The updated design drops `based_on`, which still appears in #844's OpenAPI document.

The [review](../reviews/step-4.md#design-and-sequencing) also lists outstanding freshness, retention, component, and consumer work for the full gate.

### Verification

The implementation team reported passing API checks on the original heads, 2,434 local tests across 64 files, Ruff, `ty check`, 72 import contracts, migration numbering, OpenAPI sync, and 16 contract preview tasks. The [independent checks](../reviews/step-4.md#evidence-and-limits) identify the revisions, later server change, and remaining CI dependencies. SDK #92 needs a new contract pin after #829 lands.

### Remaining checks

- The public agent still uses v1 because it requests place types. The owner put a place type column on the [later list](../07-migration.md#9-later-on-a-trigger). The registered tool still needs the two-call check.
- `DFO_V2_IDENTITY` refuses to start until `stores/specs/taxonomy/cutover.json`, `working.json` and `aliases.json` ship in the wheel. `scripts/identity_taxonomy.py` generates them against a release, and the owner reviews them before the setting goes on. Route 5 and derived datasets need the setting, so the end-to-end check (`scripts/local-stack/stack.sh smoke-v2`) covers routes 6 and 8 to 11, keeping and takedown, and leaves them out.
- Confirm the provisional cap of 50 open waits per instance at the concurrency sweep.
- Verify definition writes, dual readers, identity, and keeping before enabling website snapshots. With definition rows missing, route 8 can return `404 dataset_unknown` and the share fails with 502. Without keeping, the pin falls back to the legacy store.
- Reconcile the XLSX writer's rejection of illegal characters with the contract's removal rule. Check file job pricing per row and coverage of the derived part's definition.
