# Step 4 · The data path, with retention as one rule

Claimed by Jorge Rivera with Claude Code on 14 December 2026. Status **pull requests open**. Every piece is a ready-for-review pull request into `v2`. The journey pull requests merge in stack order after the step 3 gate passes, and the takedown, file and id-map pull requests merge after the step 4 journey gate. Gates remain ordered.

## Brief

Step 4 opens with one journey, end to end, on the v2 environment, over today's engine, with the website's and ai's v2 branches. A v1 search answer comes back, the server resolves its identity version 2 id, and the version request runs inline with the shared lease. A job is resumed, a file downloaded, and the version kept through today's presentation path. v1 search writes a definition row for every dataset it names, behind a production-changing setting that is off at the gate merge. The rest of the data path (routes 1, 2, 5, 6 and 8 to 12 of `05-target-contract.md`, the id map, freshness marking, retention and Presentation rewired onto the keeping function) is built on the journey after its gate passes.

The journey gate, the check that can fail and the back-out are in `07-migration.md` section 5, step 4. The settings the step adds are in `08-implementation.md` section 3: `DFO_V2_MOUNT_SERVICE`, `DFO_V2_MOUNT_DATASETS` and `DFO_V2_MOUNT_JOBS`, off in production, and four production-changing settings at today's behaviour.

## Implementation results, 15 December 2026

Step 4 is built in `apis`, the SDK, `ai`, the website and `infra`. The `apis` pull requests form one stack: each is based on the branch above it, and the first on `v2`. Each `feat/step-4-*` branch carries `origin/v2` at 4c5f5f9ab, which holds steps 1 and 3. The mounting settings are off in production, and every production-changing setting defaults to today's behaviour.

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
| [apis#839](https://github.com/DevelopmentFinanceObservatory/apis/pull/839) | `feat/step-4-v1-doors` | Released versions kept while a v1 door serves them, and v2 lookup failures mapped to the v1 problems | Production-changing; `DFO_V2_KEEPING` |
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
- A failed definition-row write answers `503 upstream_unavailable` with action `retry` when its setting is on.
- The v2 data path builds from today's engine: the build translates a v2 definition to a v1 member document (`legacy_member_document`), and the v1 manifest of a v2 build records that member query under the v2 id.
- `ai` accepts both identity versions. Its planner window pin, full-history read, conversation digest and source discovery refuse a version 2 base until route 5 takes edits.
- The SDK's v2 `fetch` returns today's `Dataset`. A ref names a v2 version as `{dataset, version}` in format 3.
- A v1 card loads a v2 version from v1 manifest facts stored on the version row. The column goes when step 6 retires the v1 doors.
- A bundle's links point at `{site}/v2/...`, the website's gateway.
- `admin takedown` deletes a withdrawn version's files from the working and pinned buckets, and a build refuses to upload a withdrawn version.
- The id-map loader imports each mapped v1 definition, checks it hashes to the mapping's new id, and stores it with its dataset row in the mapping's transaction, so a 308 always leads to a stored dataset. Route 6 answers `409 identity_quarantined` for a quarantined id.

### Not built

Route 5 (definition, restore and edit) and derivation. Route 6 serves the contract's required members and leaves out `sentence`, `members`, `based_on` and `links.options`.

### Verification

On the stack tip, `feat/step-4-id-map`: ruff, `ty check`, 72 import contracts, migration numbering, the v2 OpenAPI sync and the contract preview check (16 tasks, 0 failed) passed. The 46 test files the stack touches ran against PostgreSQL 18: 1,787 passed, and the three cases of one promotion test that failed were fixed in apis#844 and pass on rerun. The SDK passed 4,132 Python and 1,125 TypeScript targeted tests, `ai` 1,257 data-mcp tests, and the website its targeted tests and type check.

### Open for the owner

- `ai`'s public server sets `place_types` on every `get_data`, and no v2 file carries a place type, so agents read v1 until the contract adds one or `ai` reads types elsewhere.
- The per-instance cap on open waits is 50 until the concurrency sweep sets it.
- `DFO_V2_DEFINITION_ROWS` on the API must be on before `V2_VERSIONS_ENABLED` on the website, or route 8 answers `404 dataset_unknown` and a share fails with 502.
- Whether `https://api.developmentfinance.org`, the contract's server, becomes the public `/v2` host.
- An xlsx cell with a character Excel refuses answers `400`; the problem code for it is open.
- Pricing per row for file jobs, and a test for the derived part row.
