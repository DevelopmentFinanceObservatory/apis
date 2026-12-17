# Step 5½ · Reopen a saved result after rollback

Jorge Rivera claimed this work with Codex on 17 December 2026. **In progress.** This checkpoint follows the [answer gate](step-5.md) and precedes Step 6. Work can proceed on the open Step 5 branches. The earlier gates and their stop rules still apply. The answer memo stays off.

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
