# Step 6 · Nodes, components and the v1 clean-up

Jorge Rivera claimed the design with Claude Code on 17 December 2026 and the implementation with Codex on 18 December. The owner asked for a separate [draft stack](https://github.com/DevelopmentFinanceObservatory/apis/stack/957) on the Step 5 tip while earlier work settles. The [implementation plan](../run/step-6/implementation.md) amends the design below. Nothing merges into `v2` before the [Step 4](step-4.md) and [Step 5](step-5.md) gates and the [Step 5½](step-5-half.md) checks pass. This record leaves the gate open.

## Brief

Step 6 ships routes 13 to 20 of `05-target-contract.md`. Routes 13 to 15 read graph nodes: a batch get, name lookup or list by kind, one node's detail, and a node's members by relation. Route 15 with `relation=includes` takes `as_of` and `projection`. Routes 16 to 20 create, list, read, revise and withdraw components over today's Presentation tables. Today's components stay components and today's shares become `page` components. Every component gets a `comp_` id with a map row, an owner, a strong `ETag`, revisions, a `history` of the versions it drew, and 24-hour create de-duplication. A `source` component created or revised with `"cite": true` by a signed-in owner makes its version permanent, at most 50 a day per account. Takedown walks from a withdrawn version to every derived version, component and page that names it, and purges each by Cache-Tag.

The step also moves the platform. Principals become IAM-verified service accounts mapped to grants. Admission becomes one bounded executor per class. The website issues tokens, tier limits bind real callers, and `api` sets the `X-RateLimit-*` headers. The duplicate rules of `07-migration.md` section 10 go one per pull request. After the consumers' switch, the v1 Presentation, pin, `share-sample` and Graph groups (the Explorer's routes stay) are deleted, each after its notice period, a week of zero first-party calls and owner approval.

Consumers move behind their step 6 switches: `ai`'s `chart` and `describe` tools, its Graph reads and the Studio harness's component writes; the website's shares, Library, share and embed pages, pickers and Sources pages; and the SDK's `keep()`, `cite()`, components, `history` and `shown_frame(as_of=)`.

**Check that can fail.** On the v2 environment before the gate merge, `PATCH` without `If-Match` answers `428`, and a stale one `412 edit_conflict`. A strict snapshot must reject any remaining live item before writing. A takedown reaches every derived version, component and page that names the withdrawn version, and every response drawn from them carries the `cv_` and `comp_` tags that a purge names. Tests refuse a token with the wrong algorithm, issuer or skew, an over-long title, fence characters, a non-owner's read and `owner` with `listed`. A citation of a live source or a guest's component answers `400`, and an account's 51st citation of a day `429`. A live component switched twice lists both switches in `history`. `"fix": true` on a page fixes every owned item in one transaction. In production after the consumers' switch, each removed group takes zero first-party calls for the week before it goes. The edge misses after a purge are read in Step 7, where the public host puts `/v2/components*` behind the edge cache.

**Settings.** `DFO_V2_MOUNT_GRAPH` and `DFO_V2_MOUNT_COMPONENTS` mount the two route groups, off in production. Five production-changing settings keep today's behaviour at the gate merge: `DATASETS_PRINCIPAL_SOURCE` (`secret`) for principals as IAM-verified service accounts, `DFO_ADMISSION` (`modules`) for one bounded executor per class, `DFO_TAKEDOWN_COMPONENTS` (off) for takedown through components and pages, `DFO_EMIT_V2_PATHS` (off) for v2 paths in new bundles and citations, and `DFO_EDGE_PURGE_DATASET_FILES` (on) for the purge of the website's dataset files on takedown, off in the v2 environment, which has no edge. Consumer switches stay off in production.

**Point of no return and back-out.** Rehearse the downgrade on an isolated copy before any durable changes. An account fence or operator withdrawal can prevent a downgrade even with component writes off. Once those records or owned components exist, freeze writes and keep readers and cleanup running during recovery. Follow the [release order](../run/step-6/implementation.md#release-order).

## Existing MCP clients, 18 December 2026

Before switching the existing MCP service to v2, pass the [MCP consumer check](../run/step-6/mcp.md). Use one conversation to fetch a version, rank it, draw and read back a chart, and export the result after the source has changed. Check that the input version stays fixed throughout. Keep the existing address and the private API connection. Step 7 covers the separate public host and the move of the MCP server into `apis`.

## Design, 17 December 2026

The design is five documents in [`run/step-6/`](../run/step-6/), read against `apis` `f0e2219f3` (the Step 5 stack tip), `ai` `5b5c10f2`, website `ebae5255` and SDK `8db6518c`.

- [`callers.md`](../run/step-6/callers.md) lists every caller of the v1 groups Step 6 retires, in `apis`, `ai`, the website, both SDKs, `infra` and `dfo-analytics`. Thirteen are missing from the plan. Two change the step's size: the website gateway's public mirrors of the v1 Graph and Presentation routes, whose outside callers the zero-call week counts as first-party, and v1 paths written into bundles and citations already issued. The rest join existing consumer lines.
- [`component-writes.md`](../run/step-6/component-writes.md) gives one recoverable write for create, revise, cite and withdraw: an intent in Presentation, a reserve of counts and keeps in Datasets, a compare-and-set commit in Presentation, one settle in Datasets that checks withdrawals, then the answer. A lost edit, a crash on either side of the commit, a retry and a concurrent takedown each leave a stated end state. It builds the live-component pass that `07-migration.md` places in Step 4, which the code lacks, and extends takedown from derived versions to components and pages.
- [`seams.md`](../run/step-6/seams.md) gives routes 13 to 15 over today's Graph doors, the principals as service accounts (`DATASETS_PRINCIPAL_SOURCE`, default `secret`), admission as one executor per work class (`DFO_ADMISSION`, default `modules`), the `StoredScope` move out of Search, v1 surface removal and the duplicate rules.
- [`access.md`](../run/step-6/access.md) gives website-issued ES256 tokens verified in `api`, guests counted by subject and address, API keys relayed as their account's token, and `X-RateLimit-*` on every counted response.
- [`pull-requests.md`](../run/step-6/pull-requests.md) lists the API, consumer and infrastructure changes. The first Step 6 pull request owns the `StoredScope` move. Step 6 adds Datasets migrations `1020` and `1021` and Presentation migrations `1000` to `1004`.

### Owner decisions

Decided by the owner on 17 December 2026:

- The edge clauses of the check move to Step 7, and Step 6 tests `Cache-Tag` at the origin, since nothing caches `/v2/components*` at the edge before the public host (`component-writes.md` 6).
- Group facts stay off route 14 until a consumer reads them. 05 "Node" and the check drop them, and `07-migration.md` section 9 gains a later item with that trigger (`seams.md` 1).
- v1 and v2 component rows stay in step through a map that runs every `recover` period, and a v1 write to an id edited under `/v2` answers `409` (`component-writes.md` 5).

- The website's Graph and Presentation mirrors carry a `Sunset` date 30 days after the v2 groups are on in production. A mirrored v1 group is deleted once that date has passed and the log line shows a week of zero first-party calls. A 30-day read of the website request log runs first, and a group with an outside caller on `/api/v1/graph/*` or `/api/v1/presentation/*` takes six months. The website answers every issued v1 link for good from one data file in the contract (`callers.md` 10).
- `search` and `conversation` shares stay read-only v1 rows until the website renders them from v2 reads (`component-writes.md` 1).
- Four contract changes take the recommended values: `308` from old component and share ids on route 18 (`component-writes.md` 2), a page staying readable when takedown withdraws one of its items (`component-writes.md` 3), each revision counting one component write (`component-writes.md` 4), and `api` pinning the token keys from a secret file in place of keys the website publishes (`access.md`). Each pull request that builds one changes the contract text with it.

The other decisions in `seams.md` and `access.md` change no contract text, and the build starts from their recommended values.
