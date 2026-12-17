# Step 5½ · Reopen a saved result after rollback

Jorge Rivera claimed this work with Codex on 17 December 2026. **Five drafts await integration.** This checkpoint follows the [answer gate](step-5.md) and precedes Step 6. Work can proceed on the open Step 5 branches. The earlier gates and their stop rules still apply. The answer memo stays off.

## Brief

A visitor chooses a reading, changes one option, builds a version, and saves a snapshot. The website, Studio, and both SDKs must reopen the intended data when one consumer rolls back. The previous reader must find the same part, dataset, version, and file digest. A successful redirect alone cannot establish that.

Build on the reviewed heads of [apis #859](https://github.com/DevelopmentFinanceObservatory/apis/pull/859) at `f0e2219f3`, [website #433](https://github.com/DevelopmentFinanceObservatory/website/pull/433) at `ebae5255`, [AI #501](https://github.com/DevelopmentFinanceObservatory/ai/pull/501) at `5b5c10f2`, and [SDK #94](https://github.com/DevelopmentFinanceObservatory/sdk/pull/94) at `8db6518c`. Pin the actual merge candidates again before running the gate. The API integration branch at `726553bdb` includes two later Step 4 merges. The saved-reference and migration approval changes are separate.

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

**Hold Step 6 writes.** These drafts sit above the open Step 5 branches. Keep them separate from their parents until Step 5 lands, then retarget to `v2` and check the actual merge revisions. The [Step 6 brief](step-6.md) can proceed.

- [APIs #949](https://github.com/DevelopmentFinanceObservatory/apis/pull/949) checks the saved answers and the entity actions the website submits. The replay checks which country each item adds, removes, or selects. It checks that a toggle preserves the other members. The page-level clear action still needs separate evidence. The projection alone supplies no options pages.
- [APIs #950](https://github.com/DevelopmentFinanceObservatory/apis/pull/950) follows mapped inputs for admission, locking, builds, and freshness. A fixed input keeps its version. The original definition still identifies the derived dataset. All 18 focused PostgreSQL checks passed.
- [Website #440](https://github.com/DevelopmentFinanceObservatory/website/pull/440) stores the actual snapshot in both fields the two readers use. The current reader passed 71 tests. The previous reader at `d9f2155e` passed 12 with versions on, including an edited snapshot with a gap in its part indices and a newer bundle available. The file and digest matched. Earlier #433 snapshots still need a backfill or a reader that uses `version_parts`. The old interactive page still resubmits identities, which leaves derived datasets outside this proof.
- [AI #510](https://github.com/DevelopmentFinanceObservatory/ai/pull/510) accepts slot edits and refreshes the contract and examples. All 1,322 focused tests passed. The v1 comparison uses the recordings at `89f078c6` for the cases Studio replaced. It retains 230 originals and 685 imports.
- [SDK #94](https://github.com/DevelopmentFinanceObservatory/sdk/pull/94) at `8db6518c` passed 119 Python and 166 TypeScript checks against the contract from #859. Each SDK opened Parquet saved by the other and rejected a digest mismatch. Python also opened website CSV and XLSX bundles. The TypeScript file loader rejects ZIPs. These tests used local files.

## Evidence still missing

On a clean API checkout with the website dependencies installed, run the following command with the actual candidate commits in place of the heads.

```sh
python -m scripts.check_consumer_fixtures \
  --website ../website HEAD --sdk ../sdk HEAD --ai ../ai HEAD
```

At API `28b0ec7fd`, website `8f8c0bb6`, SDK `8db6518c`, and AI `e64643a6`, the projections, contract copies, and AI originals matched. **The command exited 1.** No consumer example exercised `asked_source_named`, `name_readings_offered`, or `sources_at_the_cap_panel`. Supply recorded cases or review the scope of each approval. The projection also reports 31 inputs it could not project and 47 valid hand-written answers it does not judge.

The three API drafts at `28b0ec7fd`, `f86049671`, and `dbc71c4b7` merged locally with `v2` at `726553bdb`. All 94 tests in the derived build, later file, and expiry suites passed on isolated PostgreSQL 16. The replay and projection suites passed 189 of 190 tests on the tooling branch. On #859 the search double lacks the edit checks that route 4 reads. In a separate local copy, adding only the replay and mount changes from `af1d3974e` to the combined tree passed all 190. Those two files belong to the Step 5 work in progress.

The wider local routes branch at `419edc848` also changes the contract digest to `556e738b`. Its contract projection reported that `manifest.json` and `equality.json` still named the previous digest. Refresh every consumer against the contract that actually lands, then repeat both checks.

[APIs #951](https://github.com/DevelopmentFinanceObservatory/apis/pull/951) checks the build and job before copying. The deletion pass skips a version while the worker holds its copy lock. The manual command reports deferred versions and exits 1. Run it again until the list is empty. The two retention suites passed 52 tests. With the final deletion report at `fc04e7b36`, the combined tree passed all 30 selected PostgreSQL checks and the three admin outcomes.

Pause manual deletion, let old workers and deletion runs finish, then use both updated images. Repeat the pause before rolling back either one. A database disconnect during a remote copy can release the lock too soon. A refresh and a new keep of the same version during a copy can also leave superseded files. The storage owner still needs to reconcile those objects, test recovery, and schedule deletion retries.

The [seventh deployment attempt](https://github.com/DevelopmentFinanceObservatory/apis/actions/runs/50054663432/job/154407436139) passed the four probes, including Graph. The workflow recorded all v2 traffic on `dfo-v2-apis-00033-76s` at `726553bdb`, image `sha256:d505c13662c3c8f89aa27ddd5159cff7a5a889f7e5252747204ee4afd737b0ca`. This was the Step 4 baseline. Recover and verify the digest of the previous revision `dfo-v2-apis-00029-ts5` before using it as rollback evidence.

The deployment team still needs to check the queues, grants, recovery schedule, migration approvals, and exact rollback image on the isolated candidate. The consumer teams still need the original-link download without fallback, the late-reference scan, and the conversation recovery checks. Run the independent answer and row comparisons, the registered tool budget, and the mixed-load checks at the gate. The owner decisions above remain open. No switch changed.
