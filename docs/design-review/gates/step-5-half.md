# Step 5½ · Reopen a saved result after rollback

Jorge Rivera claimed this work with Codex on 17 December 2026. **Five drafts await integration.** This checkpoint follows the [answer gate](step-5.md) and precedes Step 6. Work can proceed on the open Step 5 branches. The earlier gates and their stop rules still apply. The answer memo stays off.

## Brief

A visitor chooses a reading, changes one option, builds a version, and saves a snapshot. The website, Studio, and both SDKs must reopen the intended data when one consumer rolls back. The previous reader must find the same part, dataset, version, and file digest. A successful redirect alone cannot establish that.

The current targets are [APIs #859](https://github.com/DevelopmentFinanceObservatory/apis/pull/859) at `692530cce`, [Website #433](https://github.com/DevelopmentFinanceObservatory/website/pull/433) at `d356a18d`, [AI #501](https://github.com/DevelopmentFinanceObservatory/ai/pull/501) at `5b5c10f2` and [SDK #94](https://github.com/DevelopmentFinanceObservatory/sdk/pull/94) at `26928e55`. The website posts snapshots to [APIs #954](https://github.com/DevelopmentFinanceObservatory/apis/pull/954) at `2e07e25a`. Pin the actual merge candidates again before running the gate. The API integration branch at `726553bdb` includes two later Step 4 merges. The saved-reference and migration approval changes are separate.

## Checks that can fail

1. Compare the packaged contract and the approved differences with the fixtures used by each consumer. Check the original choice against an independent control. Apply the offered edit, describe the result, and check its rows and the unchanged parts. Report every mandatory case without evidence.
2. Restore a derived definition with an old input ID. Keep its canonical bytes. Build through the mapped target, advance the input head, and distinguish a following input from a fixed one. Repeat after withdrawal.
3. Save an edited snapshot, disable fallback storage, and read the original link through the previous supported website. Verify the bytes. Reopen a saved file in both SDKs. Restore an unchanged conversation, a continued one, and one created on v2. Account for all later turns and all held IDs.
4. Reconcile references written during the export. Prove that a late file copy cannot escape expiry or withdrawal. Count calls and bytes on a cold public tool read. During a database stall measure v1 response times, outstanding reservations, and time to release capacity after disconnect.
5. On the isolated environment, verify the deployed revisions, rollback permissions, queues, and recovery schedule. Run the default-off v1 comparison and roll back through the deploy workflow to the exact previous image, then restore the candidate. A database ledger check alone cannot prove this.

## Release and back-out

No new production setting. Keep the existing switches off in production. Revert each addition on its topic branch before integration. Keep compatible readers deployed for as long as a saved result needs them. Preserve the old stores and backups. Never restore an earlier conversation over a later turn.

The owner decides whether AI may defer its Step 5 promotion until release 11 and how held references remain usable. The Step 4 AI consumer still uses v1 Datasets. Keep that group available until the last dependent release and rollback window have passed, the zero-call week is complete, and installed SDK users have had notice. Keep the migration approvals ahead of their migrations. The Step 4 rollback floor and the previous production image need separate evidence.

## Implementation record, 17 December 2026

**Hold Step 6 writes.** All five drafts sit above open Step 5 branches. Retarget them to `v2` after the parent branches land and repeat the checks. The [Step 6 design](step-6.md) awaits owner review.

- [APIs #949](https://github.com/DevelopmentFinanceObservatory/apis/pull/949) at `a7a772f9c` checks the saved answers and contract copies. A separate replay checks selection, addition and removal against the stored definition and the graph results recorded for the page. A partial page can expose a wrong action but cannot establish completeness. The replay checks coverage years on provider and recipient pages even if v1 left them out. The page-level clear action needs separate evidence. All 234 replay and fixture tests passed.
- [APIs #950](https://github.com/DevelopmentFinanceObservatory/apis/pull/950) at `a6f7240b8` resolves a fixed version under its original or current dataset before consulting the pin map. The original definition still identifies the derived dataset. Reposting the definition, estimating and building it succeeded with and without a competing pin. Fixed nested inputs use the recorded versions to validate grouping columns, estimate rebuild cost and compute the rows. The direct and nested rebuilds returned the original version IDs. The restore change passed 221 offline tests before the historical rebuild fix.
- [APIs #951](https://github.com/DevelopmentFinanceObservatory/apis/pull/951) at `2ae8d7dd9` skips busy versions. A deferral alone logs a warning. A failure logs an error. Both exit 1. Run the command again until the lists are empty. All 53 retention tests passed on PostgreSQL 16, including a worker arriving while deletion holds the row. The four admin outcomes passed.
- [Website #440](https://github.com/DevelopmentFinanceObservatory/website/pull/440) at `15a51107` keeps incompatible identities out of a v1 resubmission. The 25 focused tests passed. The full suite also passed all 5,094 tests on PostgreSQL 16.
- [AI #510](https://github.com/DevelopmentFinanceObservatory/ai/pull/510) at `2d91a571` accepts slot edits and the role names the contract allows in a clear. All 1,515 focused tests passed. After clarifying the tool’s slot instructions, 43 tool and server tests passed. The projection preserves 230 frozen originals and 685 imports. The older v1 import sources come from `89f078c6`.
- At the earlier [SDK #94](https://github.com/DevelopmentFinanceObservatory/sdk/pull/94) revision `8db6518c`, 119 Python and 166 TypeScript checks passed. Each SDK opened local Parquet saved by the other and rejected a digest mismatch. Python also opened website CSV and XLSX bundles. The TypeScript file loader rejects ZIPs. The newer SDK revision below was checked for fixture drift.

## Evidence still missing

**Keep a reader that understands `version_parts` available for derived snapshots.** We passed API-generated payloads to both website readers offline. For base snapshots, the previous reader at `d9f2155e` with versions on can download an edited part at a sparse index. A derived dataset has no v1 query, so the API leaves it out of `parts`. The Step 4 reader returns 404 for that part. Adding the derived identity to `parts` would break the old page’s resubmission of every part. The current reader downloads the saved version with versions on or off. Verify the supported rollback reader and original links without fallback storage before enabling writes.

Two checks still fail on the parent branches. The website sends the query as the share title, so a query of 301 to 500 characters exceeds the API’s 300-character title limit. Two versions of one dataset also get a single download link that serves only the first version. Explicit `?part=` links reach both versions. Check both cases after the parent branches integrate. The website switch alone cannot prevent a direct live share request to the API.

Run the following command on a clean API checkout with the website dependencies installed. The producer revisions identify the expected manifest stamps. The checker regenerates all four projections.

```sh
python -m scripts.check_consumer_fixtures \
  --website ../website 15a51107 --sdk ../sdk 26928e55 --ai ../ai 2d91a571 \
  --check-producer website=4b7646b3 --check-producer sdk=4b7646b3 \
  --check-producer ai=2e07e25a
```

**The check exited 3.** All four fixture sets, both contract copies and the saved AI originals matched. No example exercised `name_readings_offered` or `sources_at_the_cap_panel`. Supply recorded cases or review the scope of each approval. The generator could not project 19 inputs. It left 47 hand-written answers unjudged. A deliberately incorrect producer stamp returned 1 for drift despite the same unused approvals.

The three API drafts combined cleanly with `v2` at `726553bdb`. The combined tree passed all 250 tests for derived builds, restores, late files and expiry on PostgreSQL 16. Separately, merging the Step 5 shares branch at `2e07e25a` into that same `v2` revision conflicts in `tests/apis/datasets/serving/builds/test_keeping_live.py`. Resolve the conflict in the parent stack and rerun the integration checks with the writer included.

Pause manual deletion and drain older jobs before running the updated worker and deletion tool together. Repeat the pause before rolling back either one. A database disconnect or worker termination during a remote copy can leave an orphan. A rebuild or lease reclaim during the copy can leave superseded files indefinitely if a citation keeps the version. The storage owner still needs to reconcile those objects, test recovery and schedule deletion retries.

The [seventh deployment attempt](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/50054663432/job/154407436139) passed the four probes, including Graph. The workflow recorded all v2 traffic on `dfo-v2-apis-00033-76s` at `726553bdb`, image `sha256:d505c13662c3c8f89aa27ddd5159cff7a5a889f7e5252747204ee4afd737b0ca`. This was the Step 4 baseline. Recover and verify the digest of the previous revision `dfo-v2-apis-00029-ts5` before using it as rollback evidence.

The deployment team still needs to check the queues, grants, recovery schedule, migration approvals, and exact rollback image on the isolated candidate. The consumer teams still need the original-link download without fallback, the late-reference scan, and the conversation recovery checks. Run the independent answer and row comparisons, the registered tool budget, and the mixed-load checks at the gate. The owner decisions above remain open. No switch changed.
