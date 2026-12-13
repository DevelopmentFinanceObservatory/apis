# 08 How v2 is built

This document sets out where the work on `/v2` lands, how a change reaches its branch, and what has to be true before `v2` merges into `dev`. It follows the owner's instruction of 13 December 2026. `07-migration.md` orders the steps and gives every step its check. This document gives the rules all the steps follow.

## 1. The rule in one page

Work lands in three places.

- **On `dev`, as today.** Deletions D1 to D4, step 0's measurement and ordinary fixes to v1. This is work on today's service that has to run in production to do its job.
- **On `v2`.** Steps 1 to 6 and step 0's thin rehearsal. Every v2 route, id, table, tool and consumer change is built here, one short branch and one pull request at a time.
- **On `dev` after the merge, one release apiece.** Turning on every production-changing setting, every consumer's switch, the destructive migrations, the retention migration, the stored-reference rewrite, `ai`'s buckets going read-only, every v1 retirement, and step 7.

`v2` deploys to a separate environment, a writable clone of production stores, and every gate before the merge is read there. `v2` merges into `dev` once, when the owner has signed the checklist in section 8. Until then the work on `v2` stays out of production.

## 2. Branches

- `apis`, `ai`, `website` and `sdk` have a `v2` branch apiece, cut from the default branch: `dev` for `apis`, `ai` and `website`, and `main` for `sdk`. It is protected like `dev`, with the same required checks. Every piece of work is a short branch with one pull request into `v2`. Nobody pushes to `v2` directly.
- `infra` works on `dev` as today. Its apply workflow runs only on `dev` and `main` and the Terraform state is shared, so the v2 environment is an additive stack on `infra`'s `dev`.
- `spec-kit` has no `v2` branch. Step 2 moves its contents into `apis` on `v2`, and it stays editable for v1 contract fixes during the build. `apis/contract/SOURCE` on `v2` names the spec-kit commit last copied over, and the weekly merge copies any newer one. After the merge only the mirror job writes its `main`.
- The SDK's release workflow publishes on any release tag from any branch. Release tags are made on the SDK's `main` only. The website's `v2` branch vendors a tarball built from the SDK's `v2` branch.
- In `apis`, `ci.yml` (push), `migrations.yml` and `eval-request.yml` gain `v2` in their branch filters, so a pull request into `v2` can ask for a live eval run. `eval-gate.yml` follows the filter `dev` has: it gains `v2` while that filter lists `dev`. A `deploy-v2.yml` calls `deploy.yml` for the v2 environment as `deploy-dev.yml` does for dev. The consumers' CI gains `v2` in the same way.
- `dev` is merged into `v2` at least weekly, and after any `dev` change to a module v2 touches. The update is a pull request with a merge commit, so the history of both branches stays. Rebasing `v2` is forbidden.
- A fix to today's behaviour lands on `dev` first and reaches `v2` through that merge.
- When a weekly merge leaves the recorded eval bank in conflict, the bank is recorded again on `v2` from the merged tree. Bank files are left out of hand merges.
- `apis` cuts `v2` from `dev` after the fourth reorganisation pull request, the Search move, has merged, so no file v2 changes moves under it (`07-migration.md` section 8).
- A pull request into `dev` that adds or changes a v1 route, field, header or credential adds its line to `appendix-a-disposition.md` in the same pull request. API keys shipped during the design and were missing from that appendix, which is the case this rule covers.

## 3. Two kinds of change

Steps 1 to 6 change code that v1 also runs through. Every change on `v2` is one of two kinds, and the description of its pull request gives the kind.

- **Dark-additive.** A new route, table or nullable column, or code only `/v2` reaches. It merges into `v2` as it is.
- **Production-changing.** It changes what a v1 caller gets or what production stores. It sits behind a setting whose default is today's behaviour. The setting is turned on after the merge, as a separate release on `dev`, with its check.

The proof at the merge is offline v1 replay on the merged tree, identical to `dev`, with every v2 setting at its default.

| Step | What it changes for v1 or production                                                                           | Default at the merge             | Check before it is turned on                                                                                     |
| ---- | -------------------------------------------------------------------------------------------------------------- | -------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| 1    | The durable memo serves v1 resolves                                                                            | Lookup off                       | Offline replay identical with the memo on and off. Owner decision 3 (Postgres high availability) made            |
| 3    | Search and Datasets mint and read identity version 2 where v1 reads an id                                      | Version 1                        | The registry rehearsal passed on a production clone within a week, and only `publishable` mappings in the id map |
| 4    | v1 search writes a definition row for every dataset it names                                                   | Off                              | Route 8 finds every id a v1 answer returned, on the weekly traffic sample                                        |
| 4    | Presentation's v1 doors keep through the keeping function in place of `copy_to_pinned`                         | Today's pin path                 | The crash tests and the interrupted-copy test pass, and the retention rehearsal passes with its back-out drill   |
| 4    | Cache invalidation by the release job and the pointer recheck, in place of `graph_generation`'s 60 s poll (D6) | The poll                         | Caches invalidate after a Data Commons ingestion through the release job, on a recorded pair of releases         |
| 4    | Container concurrency 250, with per-class caps in the application                                              | 80                               | The side-by-side sweep: concurrent answer p95 for v1 within its threshold                                        |
| 5    | The L2 and part-memo layers edited or removed                                                                  | Today's layers                   | Offline replay identical, and step 0's repeat-rate measurement read                                              |
| 6    | Principals become IAM-verified service accounts mapped to grants                                               | Today's shared-secret principals | Every caller of a principal sends its service account's token, read from production logs with the setting off    |
| 6    | Admission collapses to one bounded executor per class                                                          | Today's admission modules        | The side-by-side load run: v1 refusals and p95 by class within their thresholds                                  |

The table grows with the work. A pull request that adds a production-changing setting adds its row in the same pull request. A destructive migration is always a pull request into `dev` after the merge. Dropping `copy_claim`, `artifact_reference` and `export` are the known ones.

## 4. Migrations

`src/dfo_apis/stores/database/migrate.py` and `src/dfo_apis/presentation/store/migrate.py` take the file name as the version and apply any file not yet applied. Two branches that add a file apiece give the environments different orders, and nothing reports it. Four rules close that gap.

- v2 migrations take a reserved block from `1000` in both stores, `src/dfo_apis/stores/database/migrations` and `src/dfo_apis/presentation/store/migrations`. The highest files on `dev` at `426aaf5a` are `0065` and `0021`.
- v2 migrations are additive only.
- A CI test fails on a duplicate four-digit prefix, and on a new file numbered below the base branch's highest in the same block. The weekly merge brings `dev`'s files below `1000` into `v2`, and the block rule lets it.
- After the merge, numbering on `dev` continues from the highest file, so the first file after the merge follows the v2 block.

## 5. The v2 environment

`v2` deploys after CI to a separate `api` service, worker, databases and buckets, defined in `infra` as an additive stack. The stores on `v2` are apart from dev and production. The consumers' `v2` branches deploy against it, so the v2 environment is the whole system.

- **A writable clone.** The stores are cloned from production fresh before every rehearsal, because migrations, builds and rehearsals write. The registry rehearsal, the retention rehearsal and every step gate before the merge run on the clone.
- **A full copy.** The clone keeps accounts, API keys, conversations and question text, so every rehearsal reads production as it is. The v2 environment therefore has personal data and credentials in it, and four rules follow. Only people and service accounts with access to production data have access to it, and it stays IAM-only with no public address. Email and every other message sent on an account's behalf is turned off in it. Its logs, exports and test fixtures are treated as production data, so nothing from the clone is committed to a repository. Every clone is deleted when the next one is made, and the last one at the merge.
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
- When the code has to differ from the contract, `05-target-contract.md` changes in the same pull request. A change to something in the owner's register waits for the owner.
- Its description gives its kind, dark-additive or production-changing.

Tests are evidence. A test or a fixture changes only when the rule it encodes has changed, in a pull request whose description gives that rule. Editing one to make a failing check pass is forbidden. In the contract trial a fixture trimmed to fit a size cap hid a false claim in the contract.

## 7. Gates and order

- **Journey first.** The steps keep the order of `07-migration.md`. The data path starts with the one journey that opens step 4, end to end on the v2 environment with the website's and `ai`'s `v2` branches. The rest of the data path is built on it after its gate, and the plan is re-forecast from it.
- **One step in flight.** The next step starts on a branch during a wait and merges into `v2` after the gate.
- **A brief opens every step.** It is one page taken from 07: what ships, the check that can fail, the back-out, and the production-changing settings the step adds. It is the first part of the step's file in `docs/design-review/gates/`, for example `gates/step-4.md`.
- **A gate is recorded.** A step is finished when its check that can fail has passed on the v2 environment. The result goes into the same file on `v2`: the `apis` commit, the consumer commits, the numbers, the date and who read them.
- **A tag at every passed gate.** `apis` `v2` is tagged at the recorded commit, as `v2-gate-step-4` and so on. The record lists the consumers' commits.
- **Contract and consumers together.** A contract change lands on `apis` `v2` together with its consumer pull requests on their `v2` branches. A nightly run of the nine journeys across all four `v2` branches on the v2 environment shows whether they fit together.
- **Only the contract is built.** A new idea goes on the list of later items in `07-migration.md` section 9, with a trigger.
- **Stop rules.** A gate that fails twice stops the step. A step whose first pull request finds a caller the plan did not name stops too. A stopped step waits until it is re-sized with the owner.
- **A weekly review with the owner.** It covers gates passed, what moved, open decisions, the re-forecast, conflicts in the weekly merge and days since `v2` last passed its full check.

## 8. Done

`v2` merges into `dev` when every item below is true.

- Every core route passes its contract examples and vectors.
- The nine journeys pass on the v2 environment with the consumers' `v2` branches.
- Offline replay matches the written list of approved differences.
- Offline v1 replay on the merged tree is identical to `dev`, with every v2 setting at its default.
- The registry and retention rehearsals pass on a production clone, with the back-out drill.
- The registry rehearsal has run again within a week of the merge, because production keeps writing.
- A merge dress rehearsal on a fresh production clone passes. It applies the migrations in production's order, deploys, then rolls back to the previous image against the migrated schema.
- Latency and cost are within thresholds in the side-by-side comparison of section 5.
- The threat-model items for the routes that open are closed.
- The docs and SDK releases are ready.
- No item in the owner's register that the merge needs is open.

The owner signs the checklist in `docs/design-review/gates/merge.md`. The merge is one merge commit of `v2` into `dev`, so the history of `v2` stays.

## 9. After the merge

`/v2` reaches production through `dev` and `main` as any change does. Every item below is a separate release on `dev`, in this order, with the check named in section 3 or in its step in 07.

1. The merge, with `/v2` live and every production-changing setting at its default.
2. Step 1: the memo setting on.
3. Step 2: the first mirror release writes the contract files to `spec-kit` under the `apis` tag, and `ai`, the SDK and the website move to that tag.
4. Step 3: the registry rehearsal read again, then identity version 2 on.
5. Step 4: the definition-row write, D6's invalidation and container concurrency 250, one at a time. Then Presentation's v1 doors on the keeping function, the retention migration and the first durable v2 id.
6. Step 4's consumers switch in the order their pins force: the SDK, the website, then `ai`. The stored-reference rewrite runs. `ai`'s buckets go read-only once the back-fill check passes.
7. Step 4's deletions: the destructive migrations, `graph_generation` (D6), and the v1 datasets group after a week of zero production calls.
8. Step 5: the memo layer change, the consumers' switch, and the v1 resolve route after its zero-call week and the notice period for installed SDKs.
9. Step 6: the principals and the admission classes, the consumers' switch, the Skills surface (D8), and the remaining v1 groups after their zero-call weeks.
10. Step 7: the owner's go or no-go on the public host and the MCP adapter.

## 10. What this costs

Production evidence arrives later than it would with a setting on `dev`, and the merge is large. The weekly merge from `dev`, the v2 environment, the side-by-side comparison and the nightly and weekly replays bring evidence forward. The setting defaults, the merge dress rehearsal and offline v1 replay on the merged tree make the single merge safe. The alternative was a merge at every passed gate with `/v2` switched off, which makes every landing smaller and puts unfinished v2 code on `dev` and in production images. The owner chose one merge, when the work is done.
