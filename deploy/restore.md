# Restore service without reviving withdrawn data

## Restore a database

After a database loss, stop new writes and isolate the replacement instance from public traffic and scheduled jobs. Record the last confirmed good time and the recovery point for each store. Restore Cloud SQL to a new instance using point-in-time recovery. Keep the previous instance available for investigation. The design targets four hours to recover and at most five minutes of lost writes. Record the actual times.

### Reconcile removals before opening reads

1. Check both stores' schema versions and runtime grants against the release image. Compare the restored rows with the previous instance's `datasets.withdrawal`, `datasets.withdrawal_ended`, `datasets.takedown_cause`, `datasets.dataset_block`, `datasets.withheld_rows`, `datasets.takedown_search`, `presentation.component_withdrawal`, and `presentation.component_subject` records. Include operator actions, owner withdrawals, and account deletions. Cross-check incident records, job executions, and API logs for component deletes and account deletions since each recovery point.
1. Keep affected reads closed if any record is incomplete. If a target version or component is missing, recover its identity and history from the previous instance or a later backup before replaying its removal. An absent row alone cannot prevent a later rebuild or import.
1. Restore or rebuild each missing replacement and verify its version ID before replaying a correction. Keep the original `--replaced-by` argument. A withdrawal recorded without a replacement cannot acquire one on a retry.
1. Reapply [takedowns](takedown.md), with their [wrong rows](takedown.md#4-name-the-wrong-rows), which set their dataset blocks again, [withdrawals](withdraw.md), and account deletions. Lift again each [block](takedown.md#correct-the-source-and-lift-the-block) the records show as lifted, and free again with `--reissue` each version that `datasets.takedown_cause` shows as freed for its `rows`. Verify the resulting records and [purges](purge.md). Reconcile kept objects against the pinned bucket. Never copy a withdrawn generation back over a tombstone.

### Isolate recovery work

Use a separate queue and worker for recovery. Set `DFO_TASKS_QUEUE`, `DFO_WORKER_URL`, and `DFO_WORKER_INVOKER_SERVICE_ACCOUNT` on the recovery job. If it uses `DFO_TASKS_BACKGROUND_QUEUE`, isolate that queue too. Bind the worker and job to the restored databases and to recovery copies of the working and pinned buckets. Verify the queue targets, invoker, and bucket permissions before starting. A copied job can still send retries to the live worker or write to the live pinned bucket. Removing the queue settings prevents recovery from starting.

Run `datasets-maintenance recover` with both store identities on the isolated target. Verify outstanding intents, hold releases, and daily counts. Check current and fixed drawings, citations, downloads, and an expanded page against recorded examples. Include a withdrawn example. Send the isolated target no component write during read verification. Once durable IDs exist, keep their readers and repair job available through any rollback. Resume writes and schedules only after the recovery owner accepts the evidence.

## Undo a recipe migration

Check the run ID and the saved pre-image. Strict readers refuse restored version 1 recipes. If `DATASETS_ANALYSIS_REFUSE_UNMIGRATED_RECIPES=true` or the analysis client requires version 2, restore compatible readers before reopening affected routes.

```sh
datasets-maintenance restore-recipes --run "$RUN_ID" --pair "$SPEC_ID@$CONTENT_VERSION"
```

Omitting the pair selects the entire run. Review `datasets_recipes_restored` and each refusal. Exit 1 requires investigation of missing pre-images, changed rows or replay keys held elsewhere. Preserve intervening writes. This command restores the sweep's recipe fields only. Keep readers for any newer recipes created by the analysis route.
