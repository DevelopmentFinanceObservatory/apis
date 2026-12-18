# 08 How v2 is built

This document sets out where the work on `/v2` lands and how a change reaches its branch. It gives what has to be true when `v2` merges into `dev` at a gate, and before `/v2` turns on in production. It follows the owner's instructions of 13 December 2026. `07-migration.md` orders the steps and gives every step its check. This document gives the rules all the steps follow.

## 1. The rule in one page

Work lands in three places.

- **On `dev`, as today.** Deletions D1 to D4, the rollback fix, step 0's measurement and ordinary fixes to v1. This is work on today's service that has to run in production to do its job.
- **On `v2`.** Steps 1 to 6 and step 0's thin rehearsal. Every v2 route, id, table, tool and consumer change is built here, one short branch and one pull request at a time.
- **On `dev` after the done checklist, one release apiece.** Turning on every `/v2` route group, every production-changing setting, every consumer's switch, the destructive migrations, the retention migration, the stored-reference rewrite, `ai`'s buckets going read-only, every v1 retirement, and step 7.

`v2` deploys to a separate environment, a writable clone of production stores with sessions, tokens and key secrets removed. Every v2 setting is on there, and every gate is read there. When a step's gate passes, `v2` merges into `dev` in every repository the step touched, one merge commit apiece, with every v2 setting at its default. The merged code reaches production through `dev` and `main` as any change does, and stays unreachable there. Every `/v2` route group is mounted behind a setting that is off in production. Every change to code today's API runs through sits behind a setting whose default is today's behaviour (section 3). `/v2` turns on in production once the checklist in section 9 is true, as the releases of section 10. Tests and evals run when their inputs change and the result can change a decision, so nobody waits on a long run while writing (section 7).

## 2. Branches

- `apis`, `ai`, `website` and `sdk` have a `v2` branch apiece, cut from the default branch: `dev` for `apis`, `ai` and `website`, and `main` for `sdk`. `v2` is the integration branch. It is protected like `dev`, with the same required checks. Every piece of work is a short branch with one pull request into `v2`. Nobody pushes to `v2` directly.
- At every passed gate `v2` merges into the branch it was cut from, in every repository the step touched. A step that stalls does not block another step's gate merge.
- `infra` works on `dev` as today. The v2 roots have separate state in `v2-fin-observatory`. The dev and production apply workflows do not manage those roots. See [the Step 1 record](gates/step-1.md) for provisioning and approval boundaries.
- `spec-kit` has no `v2` branch. Step 2 moves its contents into `apis` on `v2`, and it stays editable for v1 contract fixes until step 2 turns on. `apis/contract/SOURCE` on `v2` names the spec-kit commit last copied over, and the weekly merge copies any newer one. After step 2's first mirror release only the mirror job writes its `main`.
- The SDK's release workflow publishes on any release tag from any branch. Release tags are made on the SDK's `main` only. The website's `v2` branch vendors a tarball built from the SDK's `v2` branch.
- In `apis`, `ci.yml` gains `v2` in its `pull_request` branch filter and in its `push` filter, which today list `dev`, `main` and branch prefixes only. `migrations.yml` and `eval-request.yml` gain `v2` in their branch filters, so a pull request into `v2` can ask for a live eval run. `eval-gate.yml` follows the filter `dev` has: it gains `v2` while that filter lists `dev`. A push to `v2` starts `deploy-v2.yml`. It calls `deploy.yml` only after CI passes for that commit and the commit still heads `v2`. This works before the workflow reaches the default branch. The consumers' CI gains `v2` in the same way.
- `dev` is merged into `v2` at least weekly, and after any `dev` change to a module v2 touches. The update is a pull request with a merge commit, so the history of both branches stays. Rebasing `v2` is forbidden. Automate a trial merge on those changes and before the weekly update. Report conflicts with the two commit IDs and affected paths. Resolve them in the update pull request.
- A fix to today's behaviour lands on `dev` first and reaches `v2` through that merge.
- When a weekly merge leaves the recorded eval bank in conflict, the bank is recorded again on `v2` from the merged tree. Bank files are left out of hand merges.
- Search's answer state is frozen on `dev` from the day `v2` is cut. A change to a Search prompt, to the extraction model or to answer state (`ResolveState` and the response shape) does not land on `dev`. Bug and security fixes continue. A fix that must change one of those needs the owner's go, because the eval bank is then recorded again on `v2` (2 to 4 days [E, review]).
- `apis` cuts `v2` from `dev` after the fourth reorganisation pull request, the Search move, has merged, so no file v2 changes moves under it (`07-migration.md` section 8). The rollback fix landed on `dev` after the cut and reached `v2` through #806.
- The design documents, `docs/design-review/`, live on the design branch `cc/festive-bardeen-ga77ab` only. `v2` and `dev` do not include them, and they never merge. The repository is public, so the design branch, with `reviews/threat-model.md` and `run/`, is readable by anyone until it is deleted.
- A pull request into `dev` that adds or changes a v1 route, field, header or credential comes with a commit to the design branch that adds its line to `appendix-a-disposition.md`, linked from the pull request. API keys shipped during the design and were missing from that appendix, which is the case this rule covers.

## 3. Two kinds of change

Steps 1 to 6 change code that v1 also runs through. Every change on `v2` is one of two kinds, and the description of its pull request gives the kind.

- **Dark-additive.** A new table or nullable column, or code only `/v2` reaches. Every `/v2` route group is mounted behind one setting for that group, off in production and on in the v2 environment, so new v2 code is unreachable in production. A dark-additive change merges into `v2` as it is.
- **Production-changing.** It changes what a v1 caller gets or what production stores. It sits behind a setting whose default is today's behaviour. The setting is turned on as a separate release on `dev`, in the order of section 10, with its check.

The proof at every gate merge has two parts. Offline replay of today's API on the merged tree is identical to `dev` before the merge, with every v2 setting at its default. A rollback drill through `deploy.yml` to the previous image passes on the v2 environment, so the real deploy path is the one tested. A CI test asserts the production default of every v2 setting in the tables below, and fails a release in which one differs.

The mounting settings, one per `/v2` route group:

| Setting                   | Route group                                                   | Step | In production | In the v2 environment |
| ------------------------- | ------------------------------------------------------------- | ---- | ------------- | --------------------- |
| `DFO_V2_MOUNT_SERVICE`    | Routes 1 and 2: the service document and the OpenAPI document | 4    | Off           | On                    |
| `DFO_V2_MOUNT_DATASETS`   | Routes 5, 6 and 8 to 11: datasets and versions; route 5 only with `DFO_V2_IDENTITY` on | 4    | Off           | On                    |
| `DFO_V2_MOUNT_JOBS`       | Route 12: jobs                                                | 4    | Off           | On                    |
| `DFO_V2_MOUNT_SEARCH`     | Routes 4 and 7: the answer, its stream and options            | 5    | Off           | On                    |
| `DFO_V2_MOUNT_GRAPH`      | Routes 13 to 15: graph nodes                                  | 6    | Off           | On                    |
| `DFO_V2_MOUNT_COMPONENTS` | Routes 16 to 20: components                                   | 6    | Off           | On                    |
| `DFO_V2_MOUNT_MCP`        | `/v2/mcp`, built on `dev` in step 7 and turned on at the go   | 7    | Off           | On                    |

A consumer's use of `/v2` sits behind that consumer's switch, off in production and on in the v2 environment:

| Consumer | Switch                                                                                                                                                                         | Steps   |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------- |
| `ai`     | One deploy setting per step: the data path (`get_data`, `run_steps`, live refresh), the answer (`search`, `resolve_definition`, the Studio planner), and components and nodes  | 4, 5, 6 |
| Website  | One server setting per step: downloads and shares on versions, the search client and view mapper, and shares, Library, pickers and Sources pages on components and nodes       | 4, 5, 6 |
| SDK      | The client's default path, which stays `/api/v1` until the release that moves a capability. The v2 calls ship in earlier releases, reachable only by an explicit client option | 4, 5, 6 |

The production-changing settings:

| Step | What it changes for v1 or production                                                                           | Default in production            | Check before it is turned on                                                                                                                                                                                                                                     |
| ---- | -------------------------------------------------------------------------------------------------------------- | -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0    | Request and startup logs (`DFO_REQUEST_METRICS`, `DFO_STARTUP_TIMINGS`) | Off | Verify redaction, completion on disconnect, and weekly query coverage |
| 0    | Graph cap and per-endpoint duplicates (`DFO_GRAPH_BOUND_READS`, `DFO_GRAPH_HEDGE_P90_MS`) | Off, no delays configured | Record p90s first. Compare slow counts, refusals, and nightly degraded answers |
| 0    | Both publishers prepare Graph documents (`DFO_PUBLISH_DOCUMENTS`) | Off | Bootstrap both pointers. Confirm the same mixer and UN settings and prepare the current pair |
| 0    | Warm startup, allocated CPU, and HTTP probe (`DFO_WARM_BEFORE_READY`) | Off, current CPU and probe | Verify swaps, memory, zero schema-building 503s, and share served below 60 seconds |
| 0    | Early Search stream frame (`SEARCH_STREAM_ACCEPTED`) | Off | Check the website and both SDKs and measure time to first event |
| 1    | The durable memo serves v1 resolves                                                                            | Lookup off                       | Offline replay identical with the memo on and off                                                                                                                                                                                                                |
| 3    | Search and Datasets mint and read identity version 2 where v1 reads an id (`DFO_V2_IDENTITY`)                                      | Version 1                        | The definition-row write is on. The importer has filled the id map from stored references, with only `publishable` mappings. The registry rehearsal has been read again on production within a week. The SDK, the website and `ai` accept both identity versions |
| 4    | v1 search writes a definition row for every dataset it names                                                   | Off                              | Route 8 finds every id a v1 answer returned, on the weekly traffic sample                                                                                                                                                                                        |
| 4    | Presentation's v1 doors keep through the keeping function in place of `copy_to_pinned`                         | Today's pin path                 | The crash tests and the interrupted-copy test pass, and the retention rehearsal passes with its back-out drill                                                                                                                                                   |
| 4    | Cache invalidation by the release job and the pointer recheck, in place of `graph_generation`'s 60 s poll (D6) | The poll                         | Caches invalidate after a Data Commons ingestion through the release job, on a recorded pair of releases                                                                                                                                                         |
| 4    | Container concurrency 250, with per-class caps in the application                                              | 80                               | The side-by-side sweep: concurrent answer p95 for v1 within its threshold                                                                                                                                                                                        |
| 5    | The part memo and the extraction-keyed layer 2 of the response cache stop serving, and layer 1 and the parsed-input layer 2 stay (`DFO_SEARCH_CACHE_LAYERS`, `reduced`) | Today's layers (`all`)           | Offline replay identical at `all` and `reduced`, and step 0's repeat-rate measurement read. Kept until the durable memo keys parts                                                                                                                              |
| 6    |  `DFO_V2_COMPONENT_WRITES` enables component writes separately from the reader | Off | Rehearse rollback and recovery, prove the issuer and verify takedown first |
| 6 | `DFO_TAKEDOWN_COMPONENTS` extends the withdrawal walk | Off | Verify the worker, outbox, purge credentials and tags on an isolated copy |
| 6 | `DFO_EMIT_V2_PATHS` changes the links issued in bundles and citations | Off | Verify each destination and the permanent responses for issued links |
| 6 | `DATASETS_PRINCIPAL_SOURCE` selects IAM-verified service accounts mapped to grants                                               | Today's shared-secret principals | Every caller of a principal sends its service account's token, read from production logs with the setting off                                                                                                                                                    |
| 6    | `DFO_ADMISSION` selects one bounded executor per class                                                          | Today's admission modules        | The side-by-side load run: v1 refusals and p95 by class within their thresholds                                                                                                                                                                                  |

The tables grow with the work. A pull request that adds a v2 setting adds its row, and its line in the CI test, in the same pull request. A destructive migration is always a pull request into `dev`, after the setting that stops the code using the table is on in production. Dropping `copy_claim`, `artifact_reference` and `export` are the known ones.

## 4. Migrations

`src/dfo_apis/stores/database/migrate.py` and `src/dfo_apis/presentation/store/migrate.py` take the file name as the version and apply any file not yet applied. Two branches that add a file apiece give the environments different orders, and nothing reports it. Four rules close that gap.

- v2 migrations take a reserved block from `1000` in both stores, `src/dfo_apis/stores/database/migrations` and `src/dfo_apis/presentation/store/migrations`. The highest files on `dev` at `426aaf5a` are `0065` and `0021`.
- v2 migrations are additive only. That is what lets an older image run on a newer schema, which the rollback fix relies on.
- A CI test fails on a duplicate four-digit prefix, and on a new file numbered below the base branch's highest in the same block. The weekly merge brings `dev`'s files below `1000` into `v2`, and the block rule lets it.
- `dev` keeps numbering its files below `1000` after a gate merge brings `1000+` files onto it. The runner applies any pending file in filename order, so a `dev` file below `1000` that arrives after a `1000+` file is applied.

## 5. The v2 environment

`v2` deploys after CI to a separate `api` service, worker, databases and buckets, defined in `infra` as an additive stack. The stores on `v2` are apart from dev and production. The [Step 1 record](gates/step-1.md) distinguishes provisioned resources from this target state. The consumers' `v2` branches deploy against it, so the v2 environment is the whole system. Every v2 setting and every consumer's switch is on there, and every gate is read there.

- **A writable clone.** The stores are cloned from production fresh before every rehearsal, because migrations, builds and rehearsals write. The registry rehearsal, the retention rehearsal and every step gate run on the clone.
- **A scrubbed clone.** Before the clone is used, the website's session rows, OAuth access, refresh and id tokens, password hashes and API key secrets (the stored key hashes) are removed from it. Accounts, key records without their secrets, conversations, question text, the registry and every store stay, so the id and retention rehearsals read production as it is. A scrubbed key cannot authenticate, so the gates that test the key path use keys minted in the v2 environment.
- **Personal data.** The clone has personal data in it, and four rules follow. Its stores sit in a separate cloud project, outside the dev project, where project-level access would reach them, and only the people and service accounts on production's access list can read them. It stays IAM-only with no public address. Email and every other message sent on an account's behalf is turned off in it. Its logs, exports and test fixtures are treated as production data, so nothing from the clone is committed to a repository. Every clone is deleted when the next one is made.
- **Side by side.** Numbers from the v2 environment compare only with other numbers from it. Every gate that compares speed or cost runs v1 and v2 side by side on the v2 environment, sized like production.
- **Nightly offline replay.** The recorded eval bank replays against the tip of `v2` every night.
- **Model comparison.** The dev-only switch on route 4 that runs a second extraction model on the same question is admitted on the v2 environment as on dev, and off in production.
- **Weekly traffic sample.** Step 0's sample of live traffic replays against v1 and v2 on the environment once a week. Latency, cost and answer differences go to the weekly review.

## 6. A pull request into `v2`

- It has one concern.
- It is small enough to review in one sitting.
- It has a test that fails without it.
- The OpenAPI document, its examples and the generated tool schemas change in the same pull request as the behaviour.
- A move and a behaviour change are separate pull requests.
- Until step 2 ships, the contract of record is `05-target-contract.md` on the design branch. A code change that has to differ from it comes with a commit to the design branch, linked from the pull request. From step 2, `apis/contract/` (the OpenAPI document and the policy table) is the contract of record and changes in the same pull request as the code. A change to something in the owner's register waits for the owner.
- Its description gives its kind, dark-additive or production-changing, and names any v2 setting it adds.

Tests are evidence. Never weaken an assertion, remove a difficult case or trim a fixture to accommodate incorrect behaviour. In the contract trial a fixture trimmed to fit a size cap hid a false claim in the contract. Change an expected outcome only when the contract changes and explain that rule in the pull request. Authors may correct setup, isolation or test infrastructure in the same pull request. Reproduce the failure, identify the faulty assumption and show that the original assertions pass under the corrected conditions.

## 7. What runs when

Run a check when its inputs change and its result can change a decision. The suite has 21,369 test functions and takes 11 to 16 minutes on eight CI runners. A live eval takes 6 to 11 minutes and calls the model for every case. A rehearsal needs a fresh clone. Run inside the writing loop, any of them slows the work and finds nothing a narrower check would miss.

| Moment                           | What runs                                                                                                                                                                                               | Who waits                                                     |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| While writing                    | The tests the change names, by path (`just test <paths>`), or a bare `just test`, which selects the tests whose code changed. Lint and type checks on the files touched                                 | The writer, for under 2 minutes [A]                           |
| Before the pull request is ready | One bare `just test`, `just lint` and `just typecheck`, and `just lint-imports` when an import moved                                                                                                    | The writer, once                                              |
| A pull request into `v2` | Full CI coverage of the final implementation before merge. Replay when answer inputs change. Run the examples and generated schemas when the contract changes | The author can work on independent changes while CI runs |
| Every night, on the tip of `v2`  | Offline replay of the whole bank, and the nine journeys across the four `v2` branches                                                                                                                   | Nobody. A red night is read the next morning                  |
| A gate                           | Once, on the tree that merges: the step's check that can fail, offline v1 replay, the rollback drill, and the side-by-side run when the step has a speed or cost threshold                              | The step                                                      |
| A turning-on release             | The check named for that setting in section 3                                                                                                                                                           | The release                                                   |

- **CI runs the whole suite.** `just test-all` and `just check` stay out of the writing loop. They reproduce a CI failure locally, and that is their one use during the build.
- **Batch changes before review.** Push work in progress as a draft. Address prose feedback before marking it ready. Marking it ready starts the suite and any applicable live eval. Batch later implementation fixes to avoid cancelling runs.
- **Use existing traffic.** For a weekly sample, replay a complete historical week as soon as the candidate is ready. Record the source window, omissions and substitutions. Compare the same requests in the same order. Keep the replay duration and load profile with the results. For a check tied to a rollout, count only observations after that rollout.
- **Reuse evidence.** Record the command, revision, inputs and result. Reuse a passing check when its relevant code, dependencies, configuration, test data and environment are unchanged. Reviewers and coordinators read the same evidence. If an input changed or equivalence is uncertain, repeat the affected check. A required status still needs trusted evidence for the merge candidate.
- **A piece of work names its tests.** Its brief lists the test paths that prove it, and those are the tests its author runs. The suite as a whole is left to CI.
- **Prose changes.** Run the formatter and prose checks. CI may reuse a previous full pass only when it verifies that the diff changes prose alone. Treat prompts, examples used as data, directives and generated inputs as executable changes. Until CI can prove equivalence, let it run the suite.
- **The live eval stays out of the loop.** It runs once when a ready pull request touches the answer path, as `eval-gate.yml` does today. The `run-eval` label asks for one more run after a change to a prompt, the extraction model or answer state. The nightly run on `dev` gives the trend. A second run of an unchanged head is forbidden, because it measures the model's sampling and nothing in the change.
- **Offline replay follows the answer path.** A path check decides whether a pull request runs it, as the eval gate's does today. The nightly replay on the tip covers what the path check let through. Step 0 measures the replay's wall time when it records the bank. Above 10 minutes [A] on a pull request, it is split into shards. Failing that, it moves to the nightly run and the gates.
- **Rehearsals and load runs are gate work.** The registry rehearsal, the retention rehearsal, the rollback drill and the side-by-side sweep run at the gate of the step that needs them. They run once more before the turning-on release that depends on them. They need a fresh clone or an environment sized like production, so no pull request runs them.
- **Investigate failures.** A failed shard gets one rerun. Fix a flaky test introduced by the current pull request there under section 6. Fix unrelated flakes separately. A red night blocks the next gate merge. Open pull requests can proceed.
- **The wait is measured.** CI on a pull request into `v2` finishes within 15 minutes [A]. The weekly review reads the slowest shard's time. Past the budget, the shards are split again or the slow tests fixed before new work lands. A new test that takes over 60 seconds has the `slow` marker with its reason, which leaves it out of a local run.

Four checks are never dropped to save time. They are the test that fails without the change, CI's whole suite on the pull request, the gate proof of section 3, and the check named for a turning-on release.

## 8. Gates and order

- **Journey first.** The steps keep the order of `07-migration.md`. The data path starts with the one journey that opens step 4, end to end on the v2 environment with the website's and `ai`'s `v2` branches. The rest of the data path is built on it after its gate, and the plan is re-forecast from it.
- **Parallel work, ordered gates.** Independent pieces may proceed on separate branches while earlier steps are in review. Agree on shared interfaces and sequence dependent edits. Merge a later step into `v2` only after the preceding active gate passes. The owner deferred Step 1 on 15 December 2026 ([decision register](07-migration.md#14-decisions-for-the-owner)). Step 2 follows Step 0. No other gate is skipped.
- **A brief opens every step.** It is one page taken from 07: what ships, the check that can fail, the back-out, and the v2 settings the step adds. It is the description of the step's first pull request into `v2`.
- **A gate merges.** A step is finished when its check that can fail has passed on the v2 environment. `v2` then merges into `dev` in every repository the step touched, with the proof of section 3. The description of the `apis` pull request that merges it is the gate's record: the `apis` commit, the consumer commits, the numbers, what was read and who read it. The consumers' merge pull requests link to it.
- **A tag at every passed gate.** `apis` `v2` is tagged at the gate's commit, as `v2-gate-step-4` and so on. The record lists the consumers' commits.
- **Contract and consumers together.** A contract change lands on `apis` `v2` together with its consumer pull requests on their `v2` branches. A nightly run of the nine journeys across all four `v2` branches on the v2 environment shows whether they fit together.
- **Only the contract is built.** A new idea goes on the list of later items in `07-migration.md` section 9, with a trigger.
- **Stop rules.** A gate that fails twice stops the step. A step whose first pull request finds a caller the plan did not name stops too. A stopped step waits until it is re-sized with the owner.
- **A weekly review with the owner.** It covers gates passed and merged, what moved, open decisions, the re-forecast, conflicts in the weekly merge, CI's wall time on a pull request into `v2`, and days since `v2` last passed its full check.

## 9. Done

`/v2` turns on in production when every item below is true. The checklist is the description of the pull request that turns it on, and the owner approves that pull request.

- Every core route passes its contract examples and vectors.
- The nine journeys pass on the v2 environment with the consumers' `v2` branches.
- Offline replay matches the written list of approved differences.
- Every gate merge passed its proof: offline v1 replay on the merged tree identical to `dev`, with every v2 setting at its default, and the rollback drill through `deploy.yml` to the previous image.
- The registry and retention rehearsals pass on a fresh clone, with the back-out drill.
- Latency and cost are within thresholds in the side-by-side comparison of section 5.
- The threat-model items for the routes that open are closed.
- The docs and SDK releases are ready.
- No item in the owner's register that turning `/v2` on needs is open.

## 10. Turning on

Every active gate has merged `v2` into `dev`, and the code is in production with every v2 setting at its default. Every item below is a separate release on `dev`, in this order, with the check named in section 3 or in its step in 07.

1. `/v2` on: the mounting settings of steps 4 to 6 turned on, with every production-changing setting at its default.
2. Step 1 is deferred. Skip this release and leave the memo off.
3. Step 2: the first mirror release writes the contract files to `spec-kit` under the `apis` tag, and `ai`, the SDK and the website move to that tag.
4. Step 4: the definition-row write on, then D6's invalidation and container concurrency 250, one at a time.
5. Step 3: the importer fills the id map from stored references, and the registry rehearsal is read again on production.
6. The SDK, the website and `ai` ship releases that accept both identity versions, because `ai` validates ids by version 1 rules today.
7. Step 3: identity version 2 on. It mints the first durable v2 id and is the point of no return.
8. Step 4: Presentation's v1 doors on the keeping function, then the retention migration.
9. Step 4's consumers switch in the order their pins force: the SDK, the website, then `ai`. The stored-reference rewrite runs. `ai`'s buckets go read-only once the back-fill check passes.
10. Step 4's deletions: the destructive migrations, `graph_generation` (D6), and the v1 datasets group after a week of zero production calls.
11. Step 5: the memo layer change, the consumers' switch, and the v1 resolve route after its zero-call week and the notice period for installed SDKs.
12. Step 6: the principals and the admission classes, the consumers' switch, the Skills surface (D8), and the remaining v1 groups after their notice period and zero-call weeks.
    - Include the current MCP service in the consumer switch. Verify [search through export](run/step-6/mcp.md) with the public API host absent and `DFO_V2_MOUNT_MCP` off.
13. Step 7: the owner's go or no-go on the public host and the MCP adapter, and `DFO_V2_MOUNT_MCP` on at the go.

## 11. What this costs

From the first gate merge, `dev` and production images contain unfinished v2 code, unreachable behind its settings. The discipline of section 3 keeps it so. It has one mounting setting per route group and a default of today's behaviour for every change to code v1 runs through. A CI test checks every production default, and every gate merge has offline v1 replay and a rollback drill. In return every landing is one step's size, the weekly merge from `dev` stays small, and a step that stalls leaves the others free to merge. Production evidence waits for the turning-on releases of section 10. The v2 environment, the side-by-side comparison and the nightly and weekly replays bring it forward.
