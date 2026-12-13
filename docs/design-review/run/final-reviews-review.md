# Triage of the final reviews

Nine reports are in this folder. This file records what was taken, what was left and why.

## R1, the plan's claims against the code (r1a to r1g)

All findings with a file and line were taken as corrections of fact. Ten were spot-checked in the code before the rulings were written and all ten held. The rulings are in `rulings-plan.md`.

| Report | Finding                                                                                    | Taken | Where                         |
| ------ | ------------------------------------------------------------------------------------------ | ----- | ----------------------------- |
| r1a    | Step 3 "Consumers: none" is false. `ai` and spec-kit mint and verify ids                   | Yes   | Step 3, size 8 to 12          |
| r1a    | `"spec1"` literals, more persisted ids, forward migration for `spec_alias`                 | Yes   | Step 3                        |
| r1b    | Six modules marked for deletion in step 4 are imported by Presentation until step 6        | Yes   | Step 4, section 6             |
| r1b    | Head rule is entangled with render-ahead and move-facts                                    | Yes   | Step 4                        |
| r1c    | `ai` deploy gate runs `reference-gate`, buckets have `prevent_destroy`, analytics jobs     | Yes   | Step 4                        |
| r1c    | Stored references are wider than `ops_` and `ocv_`                                         | Yes   | Step 4                        |
| r1c    | "Unmapped routes" (`frames/refresh`, `analysis/anchor`, recipe routes)                     | Part  | Appendix A maps them. 07 only |
| r1d    | Promote and resubmit chain is used by the fresh path                                       | Yes   | Step 5                        |
| r1d    | Response cache layers import `promote_relaunch.py`                                         | Yes   | Step 5                        |
| r1e    | "Merged and deployed together" cannot happen across four repositories                      | Yes   | New release rule              |
| r1e    | Published SDKs and the public mirror call v1                                               | Yes   | Release rule, open decision   |
| r1e    | Consumer names wrong (`refine`, `ask`)                                                     | Yes   | Step 5                        |
| r1f    | D2, D4, D6, D8 have live callers or wrong sizes                                            | Yes   | Section 2                     |
| r1f    | D5 yields 300 to 600 lines against about 1,290 test sites                                  | Yes   | D5 deferred                   |
| r1f    | D7 saves 30 to 60 lines                                                                    | Yes   | D7 dropped                    |
| r1g    | Step 0 partly exists, memo key is new design, step 2 moves six packages                    | Yes   | Steps 0, 1, 2                 |
| r1g    | Step 6 unlisted Graph consumers, step 7 MCP is 40,690 lines and ends the IAM-only boundary | Yes   | Steps 6, 7                    |

Coordinator's own judgment, to report to the owner: the release rule, D5 deferred, D7 dropped, D8 split, every new size.

## R2, the cold read (r2-cold-read.md)

Thirteen findings. Findings 1 to 9 and 13 were ruled in `rulings-contract.md` and applied to 05, 06, appendix C and the OpenAPI document. Findings 10 to 12 concern 07 and went into `rulings-plan.md`.

Left: nothing. Two rulings write a rule where neither side was complete (the rebuild request for an expired version, and the join key for a second request during a build). Both follow decisions the owner has already made (a rebuild of unchanged data returns the same id, and one build per dataset and fingerprint).

After the fix pass the contract editor flagged four loose ends. Three were closed by the coordinator: `get_data` with a dataset and a version reads route 9 then route 10 and returns the facts, `get_data` on an expired version makes the rebuild request itself (untried by agents, and marked so in 05), and the route 10 example is checked against `StoredVersionFacts`. The `chart` description keeps "Revise a card you made by passing its id", because 05 already says a card made without a token cannot be revised.

The plan editor flagged that the deletion rows sum to 7.25 to 10.5, so the total reads 7 to 11 and the whole programme 59 to 86.

## R3, the threat model (r3-threat-model.md)

Fifteen threats. None was applied to 05 or 06. All are written up in `docs/design-review/reviews/threat-model.md` as proposals. Four are policy choices for the owner and go to the owner as questions. The rest are hardening with no product cost and go as one question.

## Not done, and why

- Production logs, the Cloudflare zone, the registry export and release manifests could not be read from here.
- A second model family and a human developer on the quickstart need people or keys outside this session.

## The owner's security decisions (13 December 2026)

The owner adopted every hardening item, split the spend ceiling by tier, put guests on the anonymous tier and kept tokenless MCP cards at 50 a day with free text and an operator withdraw. The anonymous daily answer limit is open. `rulings-security.md` has the rulings. They are applied to 05, 06, appendix C, the OpenAPI document, 07 and the threat model.

Coordinator's judgment, to report to the owner:

- A cross-site script can fetch `GET /v2/answers` with no body, so the `Content-Type` rule does not reach it. The contract refuses a request whose `Sec-Fetch-Site` is `cross-site` from an origin outside the allow-list. The alternative is the `DFO-Client` header on the GET, which costs every curl caller a header on the first call.
- Values the contract editor chose, all marked [A]: the header name `DFO-Client`, the `write` and `read-heavy` limits, file redirects at 1,000 a day and 10 GiB, the hourly cap at a sixth of the anonymous share, and the hosted-client pooled limit at ten times the anonymous one.
- The reserved inline slot and the background queue go to signed-in and first-party callers, because a guest is on the anonymous tier.
- Hardening adds 4 to 5 engineer-weeks across steps 4 to 7, so the plan reads 63 to 91.
