# Take down a version and its derivatives

Use this when the data must stop being served, including in citations. To remove a single drawing, use [component withdrawal](withdraw.md). A takedown survives a rebuild of the same version. A different definition can produce another version of the same rows. Identify and assess those versions separately.

## Check the target

Record the incident, operator, environment, dataset, exact version and reason. Confirm the replacement version independently for a correction. Run the maintenance image as a dedicated operator with `roles/storage.objectAdmin` on both dataset buckets and access to both stores. Replacing an object with a tombstone requires create and delete permissions. Use a separate job with this service account, bind the purge secret there, and confirm the execution identity before starting. Leave the scheduled job’s permissions unchanged.

For component coverage, check `DFO_TAKEDOWN_COMPONENTS=true`, `DFO_EDGE_PURGE_DATASET_FILES=true` and the [website purge credentials](purge.md) before starting. Keep the token out of the command and logs.

## Preview the shares

```sh
datasets-maintenance admin takedown "$VERSION" --by "$OPERATOR" --reason "$REASON" --dry-run
```

The dry run writes nothing. Its `datasets_takedown_planned` line lists the versions the run would withdraw and counts the shares that show them, and the `datasets_takedown_shares` lines name the shares. `cards` lose stored cards, `whole` answer as withdrawn, and `slots` show the version in a slot. Read each `unnamed` share: it has a stored card that names no version, which the takedown cannot judge. Remove it with `datasets-maintenance take-down-share SHARE_ID` if it shows the withdrawn data.

A share read withholds the withdrawn data from the moment of the withdrawal, and the rows stay in the Presentation database. The words of a page are served as written, so an assistant's reply that quotes a withdrawn figure still quotes it. Read the messages of the named shares, and remove a share whose words must go.

## Run and verify

```sh
datasets-maintenance admin takedown "$VERSION" --by "$OPERATOR" --reason "$REASON"
```

For a correction add `--replaced-by "$REPLACEMENT"`. Retain the job execution id, arguments and `datasets_version_taken_down` record. Check descendants, revoked pairs, failed writes, affected components and pages, purge tags and the dataset tag count. Review any soft-deleted pinned objects under the incident's retention requirements.

Require exit 0 and `state=purged`. Confirm that the origin refuses reads of the original and derived versions, including downloads, with 410. Check the replacement link when present. A takedown withdraws the whole card, including a later clean revision, because earlier drawings remain addressable. To republish a clean drawing, verify its sources and create a new card. Expect 410 for public cards and for the owner of a private card. Other readers see 404 for private cards. Check the [withdrawal record](withdraw.md) for each affected ID. An expanded page must still open with the removed item represented by its id. Verify the [cached paths](purge.md) separately.

## Recover an interrupted run

Exit 3 means the final check still found a live object. Exit 1 can mean a refusal, a timeout or partial work, or shares that could not be read, which `shares_unread` names. Check `waited_on`, failed object writes and component or purge errors. Correct the cause and rerun with the original arguments. Recheck all affected ids, including those already withdrawn. A `not_covered` field or a skipped purge leaves the incident open.
