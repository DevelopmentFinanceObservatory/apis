# Step 4 · The data path, with retention as one rule

Claimed by Jorge Rivera with Claude Code on 14 December 2026. Status **building the journey**. No step 4 branch is merged yet. Steps 2 and 3 have open gates, so step 4 builds on branches stacked on their pull requests and merges into v2 only after the step 3 gate passes. Gates remain ordered.

## Brief

Step 4 opens with one journey, end to end, on the v2 environment, over today's engine, with the website's and ai's v2 branches. A v1 search answer comes back, the server resolves its identity version 2 id, and the version request runs inline with the shared lease. A job is resumed, a file downloaded, and the version kept through today's presentation path. v1 search writes a definition row for every dataset it names, behind a production-changing setting that is off at the gate merge. The rest of the data path (routes 1, 2, 5, 6 and 8 to 12 of `05-target-contract.md`, the id map, freshness marking, retention and Presentation rewired onto the keeping function) is built on the journey after its gate passes.

The journey gate, the check that can fail and the back-out are in `07-migration.md` section 5, step 4. The settings the step adds are in `08-implementation.md` section 3: `DFO_V2_MOUNT_SERVICE`, `DFO_V2_MOUNT_DATASETS` and `DFO_V2_MOUNT_JOBS`, off in production, and four production-changing settings at today's behaviour.

## Implementation results, 14 December 2026

The journey is built in `apis`, the SDK, `ai` and the website, except shares on the website and the pieces that need step 3's runtime. Every branch below is on GitHub with no pull request yet. Each opens one pull request into `v2`, stacked in the order shown, and merges only after the step 3 gate passes. The mounting settings are off in production. Every production-changing setting defaults to today's behaviour.

### Branches

| Repository | Branch and head | What it ships | Kind and setting |
| --- | --- | --- | --- |
| apis | [`cc/step-4-mount`](https://github.com/DevelopmentFinanceObservatory/apis/tree/cc/step-4-mount) `cd6868841` | `/v2` mounted as route groups, routes 1 and 2, problems from the contract registry, request body checks, cache classes | Dark-additive; `DFO_V2_MOUNT_SERVICE`, `DFO_V2_MOUNT_DATASETS`, `DFO_V2_MOUNT_JOBS` |
| apis | [`cc/step-4-storage`](https://github.com/DevelopmentFinanceObservatory/apis/tree/cc/step-4-storage) `579365249` | Migration 1002: v2 datasets, versions, holds, withdrawals, version sources and the id map | Dark-additive |
| apis | [`cc/step-4-jobs`](https://github.com/DevelopmentFinanceObservatory/apis/tree/cc/step-4-jobs) `846b0f1f0` | Migration 1003: v2 jobs on the operation table, with the join key, lease, fencing and out-of-memory count | Dark-additive |
| apis | [`cc/step-4-build`](https://github.com/DevelopmentFinanceObservatory/apis/tree/cc/step-4-build) `8134e5ae2` | The build below `materialise_and_record`, the v2 `cv_`, create-only attempt-scoped files, and the fenced publication transaction | Dark-additive |
| apis | [`cc/step-4-facts`](https://github.com/DevelopmentFinanceObservatory/apis/tree/cc/step-4-facts) `22f9401d1` | Version facts frozen at build and the CSV with every enrichment column | Dark-additive |
| apis | [`cc/step-4-routes`](https://github.com/DevelopmentFinanceObservatory/apis/tree/cc/step-4-routes) `bee881173` | Routes 8 to 12: admission, inline slots, joins, `Prefer: wait`, rebuild at the recorded periods, 410s, signed files and paging | Dark-additive |
| apis | [`cc/step-4-keeping`](https://github.com/DevelopmentFinanceObservatory/apis/tree/cc/step-4-keeping) `b22b3f038` | The keeping function, the `recover` task for keeps and lapsed jobs, Presentation's v1 doors loading and keeping a v2 version, and the reference gate reading v2 pairs | Production-changing; `DFO_V2_KEEPING` |
| apis | [`cc/step-4-pin-door`](https://github.com/DevelopmentFinanceObservatory/apis/tree/cc/step-4-pin-door) `70f470edd` | The v1 pin route keeping a v2 version | Production-changing; `DFO_V2_KEEPING` |
| apis | [`cc/step-4-client-refs`](https://github.com/DevelopmentFinanceObservatory/apis/tree/cc/step-4-client-refs) `e85654c18` | Client contract: DatasetRef format 3 and saved-file format 4 | Dark-additive |
| sdk | [`cc/step-4-sdk-v2`](https://github.com/DevelopmentFinanceObservatory/sdk/tree/cc/step-4-sdk-v2) `4f394c9e6` | `fetch` returns today's `Dataset` from a v2 version in Python and TypeScript, and refs name a v2 version | Opt-in; `data_api="v2"`, `dataApi: "v2"` or `DFO_DATA_API=v2` |
| ai | [`cc/step-4-ai-identity`](https://github.com/DevelopmentFinanceObservatory/ai/tree/cc/step-4-ai-identity) `e380cbb20` | Both identity versions accepted, local edits of a version 2 definition refused, and `get_data` reading a stored version | Deploy setting `GET_DATA_READS_V2_VERSIONS`, off |
| website | [`cc/step-4-website-v2`](https://github.com/DevelopmentFinanceObservatory/website/tree/cc/step-4-website-v2) `e1e88b279` | The gateway forwarding `/v2/*`, and downloads through the version request | Server setting `V2_VERSIONS_ENABLED`, off |

### Decisions

- A release on the wire is today's 64-hex graph release digest. The contract's `ReleaseId` and section 7 of `05-target-contract.md` say so.
- A failed definition-row write answers `503 upstream_unavailable` with action `retry` when its setting is on.
- `ai` accepts both identity versions inside the journey. Its planner window pin, full-history read, conversation digest and source discovery refuse a version 2 base until route 5 takes edits.
- The SDK's v2 `fetch` returns today's `Dataset`. A ref names a v2 version as `{dataset, version}` in format 3.
- A v1 card loads a v2 version from v1 manifest facts stored on the version row. The column goes when step 6 retires the v1 doors.

### Waiting on step 3

Routes 5 and 6, the id map loader, the definition-row write, `party_totals` applied in the build, and `next` in the facts need step 3's runtime, canonicaliser and taxonomy files on `v2`. The importer is on `v2`. Until the definition-row write lands, route 8 answers `404 dataset_unknown` for an id missing from `spec_registry`.

### Not started

The worker's xlsx and bundle files, the withdrawal command, and the website's shares. Shares need the v1 pin route above. The snapshot read moves to route 11.

### Verification

On `cc/step-4-keeping`, lint, types, import contracts, migration numbering, the contract validators and preview check, and 825 `/v2`, build and worker tests passed against PostgreSQL 18. Eight answer memo tests failed on their request deadline while the machine's five-minute load was 100 to 165, and step 4 changes none of the memo's code. The Presentation, maintenance and materialiser groups wait for a quiet machine. The SDK passed 4,132 Python and 1,125 TypeScript targeted tests, `ai` 1,257 data-mcp tests, and the website 47 targeted tests with its type check. Code review of the `apis` stack is in progress.

### Open for the owner

- `ai`'s public server sets `place_types` on every `get_data`, and no v2 file carries a place type, so agents read v1 until the contract adds one or `ai` reads types elsewhere. The check that an agent `get_data` makes two API calls depends on this.
- The per-instance cap on open waits is 50 until the concurrency sweep sets it.
- `dfo-infra` needs three changes before the journey runs on the v2 environment: the reference gate job gets `DATASETS_ARTIFACT_BUCKET_WORKING` and `DATASETS_ARTIFACT_BUCKET_PINNED`, a schedule runs `datasets-maintenance recover` every 5 minutes, and the edge rules cover `/v2`.
