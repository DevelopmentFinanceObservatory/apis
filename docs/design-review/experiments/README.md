# Experiments on the target design

Eight experiments tested the assumptions most likely to force a design change once building starts. The shape of the design survived all eight: six concepts, nineteen core routes, content-addressed versions and retention by default. Three mechanisms failed as written and have replacements. Five were sound with a change. The estimate for the programme rose from 30 to 50 engineer-weeks to 40 to 62 [estimate].

Two more pieces of work followed. Agents tried the contract on a mock, and the estimate was sized against the team's record.

`05-target-contract.md`, `06-target-architecture.md` and `07-migration.md` include every change listed here.

## Results

| Experiment            | Question                                                                        | Verdict                       | Evidence                                                                                                                                                                                                                                                                                         | Change to the design                                                                                                                                                      |
| --------------------- | ------------------------------------------------------------------------------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `identity-v2`         | Can a dataset id be computed from the definition alone and keep today's rows?   | Sound with a change           | 2,105 of 2,105 definitions that the fixture index decides keep their rows. Hashing bound slots only would change rows for 1,166 of them. 2,527 of 5,015 cannot be placed from the checked-in families                                                                                            | The id hashes an `absent` state and the family's property list. The taxonomy is frozen once from a named graph release. Search mints the id from the taxonomy             |
| `rebuild-determinism` | Does a rebuild return the same version id?                                      | Sound with a change           | 13 of 13 definitions kept their `cv_` across hash seeds, row order, release id, labels and four pyarrow versions. A wall-clock year that ends an open window moved 13 of 13                                                                                                                      | The promise is the same `cv_` and the same rows. A rebuild reads under the window end recorded at first build. File bytes are outside the promise                         |
| `inline-builds`       | Can small builds and file renders run inside the API process?                   | Sound with a change           | A 100,000-row build left concurrent requests at 42 to 75 ms (p95). An xlsx render of that size pushed them to 223 to 1,077 ms                                                                                                                                                                    | Builds stay inline. Spreadsheets and bundles render on the worker. A first build is 6.2 to 7.2 s [estimate] where the design said 4.8 to 5.5 s                            |
| `answer-projection`   | Does the smaller answer serve every field the consumers read?                   | Fails as written              | Consumers read 401 members. 34 had no place in the answer. 3.8% of 947 recorded answers projected with no loss, and 73% once 17 small members were added. Median size fell from 4,430 to 1,486 bytes                                                                                             | The answer gains the 17 members and has about 90 fields. A seven-step rule cuts text for agents to 2,000 characters. The website draws its preview chart from the version |
| `platform-facts`      | Do Cloudflare, Cloud Run, storage and agent hosts behave as the design assumes? | Sound with changes            | Five statements were wrong. The proxy timeout is 125 s. The edge serves cached bodies to requests that have a token. `curl -L -X POST` posts twice. A purge by URL can miss variants. The tool budget is DFO's 45 s setting, where the design named a host limit                                 | Cached routes return the same body to every caller, with or without a token. Takedown purges by Cache-Tag. The examples and the timeout are corrected                     |
| `eval-replay`         | Can a recorded bank make the eval gate deterministic?                           | Fails as written              | Offline replay gave 675 of 675 identical answers over five runs. A bank keyed as planned would miss. A 1 s wall-clock deadline decides 51 of 72 definite answers. In 30 gate runs none failed on an answer                                                                                       | The bank records every read through the app's dependency slot. Replay pins the clock and fails on a miss. Step 0 grows by two weeks                                       |
| `cold-start`          | Can an instance be ready in 10 s?                                               | Sound with a change           | Import, a production-size release and startup measure about 12 s offline before any download. The 61 to 90 s figure is a code comment with no method                                                                                                                                             | Targets are 20 s and 40 s to ready, then 12 s and 25 s once the release includes the documents that are built at start today                                              |
| `freshness`           | Can the release job know when a stored version is out of date?                  | Fails as written              | Base Data Commons and UN sources publish no revision. They are read by 14% and 18% of Studio cards. DFO imports have no revision for a single source in the release                                                                                                                              | The release builder writes a revision for every DFO source. Base and UN datasets go stale 24 hours after a build. Step 4 grows by two to three weeks                      |
| `contract-trial`      | Can agents and developers use the contract as written?                          | Sound with changes            | The OpenAPI file for the 19 routes marks 58 shapes the contract leaves open. It accepts all 54 checkable examples and refuses all 7 bad bodies. On a mock, 11 of 16 agent tasks passed every run, as did all 6 developer runs. The mock does not enforce tiers, limits, tokens or request checks |
| `calibration`         | How long does the plan take at the team's pace?                                 | Eight to twelve weeks of work | 361 active hours built today's service. Three past changes the size of a plan step took 2 to 5 days. A timed removal of 10,005 lines took 68 minutes and stopped on a pin in another repository                                                                                                  |

## The estimate

| Part              | Before   | After    | Why                                                                      |
| ----------------- | -------- | -------- | ------------------------------------------------------------------------ |
| Step 0            | 3 to 5   | 5 to 7   | The eval bank has to record staged data, sort its keys and pin the clock |
| Step 3, identity  | 4 to 8   | 5.5 to 9 | Search and Datasets both change how they mint an id                      |
| Step 4, data path | 5 to 8   | 7 to 11  | Source revisions in the release and the stale marking are new work       |
| Step 5, answer    | 4 to 7   | 8 to 12  | About 90 fields, the text rule, and engine work for ambiguous names      |
| Whole programme   | 30 to 50 | 40 to 62 | The sum of every part, with the steps that did not change                |

The added ten to twelve engineer-weeks are work that would otherwise have appeared during steps 0 to 5.

These are conventional engineer-weeks. A check of every step's claims against the code added the dependants that the steps had not named. The threat model added hardening to steps 4 to 7, and the plan stands at 63 to 91. At the team's measured pace that is about eight to twelve weeks of full-time work, and about four months on the calendar with the team full-time. `calibration/report.md` has the method and `07-migration.md` section 15 the sizes by step.

## What could not be tested here

These need access that the experiments did not have.

- **The production registry.** The identity result rests on fixtures. 218 merges of definitions that walk the graph are untested.
- **Two real releases.** Stale marking on a release flip, and a rebuild across releases built by different code, need two consecutive production manifests.
- **A live Cloudflare zone.** Four questions are open: whether the plan's minimum Edge TTL floors `s-maxage=60`, whether a purge reaches every `Origin` variant, whether the edge answers `If-None-Match` from cache, and whether a stream survives 125 s.
- **Cloud Run on one vCPU.** The spreadsheet stall and the start time were measured on a shared machine.
- **Model keys.** No bank was recorded and no live case ran. How often sampling flips an answer is unmeasured.
- **Production timings.** The 7.16 s first build is not broken down by stage, and the head check's latency is unmeasured.

## Data that would close the gaps

1. An export of `datasets.spec_registry`, `spec_definition` and `spec_alias`, with the member list of the newest version of every stored definition that walks the graph. This turns the identity experiment into the rehearsal for step 3.
2. The manifests and `code_index_blocks` parts of two consecutive production releases, and the release flip log for 30 to 60 days.
3. Cloud Logging lines for a dev revision: the startup stage lines and `datasets.timings`.
4. Pass rates for single cases from the nightly eval runs.
5. A Cloudflare zone to test against.

## Running them again

Every directory has a `report.md` with its method, results and limits, and the scripts and result files behind every number. The scripts read the repository and its test fixtures, and none needs a credential. `contract-trial` has two reports. `report.md` covers the OpenAPI document and `trial-report.md` the agent runs. Its mock server and tool wrapper run locally. `tool-schemas.json` is the schema set the agents used. The contract adds `page` to `refine`, component ids to `describe`, and the `growth` and `share` arguments to `run_steps`.
