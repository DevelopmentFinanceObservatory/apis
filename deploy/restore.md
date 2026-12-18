# Restore service without reviving withdrawn data

## Restore a database

After a database loss, stop new writes and isolate the replacement instance from public traffic and scheduled jobs. Record the last confirmed good time and the recovery point for each store. Restore Cloud SQL to a new instance using point-in-time recovery. Keep the previous instance available for investigation. The design targets four hours to recover and at most five minutes of lost writes. Record the actual times.

Check the schema versions and runtime grants for Datasets, Presentation and the worker against the release image. Reconcile withdrawals and account deletions after the recovery point from the incident and job records before exposing any restored rows. If the record is incomplete, keep affected reads closed. Reapply [takedowns](takedown.md) and [withdrawals](withdraw.md) and check [purges](purge.md). Reconcile kept objects against the pinned bucket. Never copy a withdrawn generation back over a tombstone.

Run `datasets-maintenance recover` with both store identities on the isolated target. Verify outstanding intents, hold releases and daily counts. Check current and fixed drawings, citations, downloads and an expanded page against recorded examples. Include a withdrawn example. Keep `DFO_V2_COMPONENT_WRITES=false` during read verification. Once durable ids exist, keep their readers and repair job available through any rollback. Resume writes and schedules only after the recovery owner accepts the evidence.

## Undo a recipe migration

To undo a specific normalisation run, check the run id and the saved pre-image first.

```sh
datasets-maintenance restore-recipes --run "$RUN_ID" --pair "$SPEC_ID@$CONTENT_VERSION"
```

Omitting the pair selects the entire run. Review `datasets_recipes_restored` and each refusal. Exit 1 requires investigation of missing pre-images, changed rows or replay keys held elsewhere. Preserve intervening writes. This command restores the sweep's recipe fields only. Keep readers for any newer recipes created by the analysis route.
