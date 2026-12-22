# Take down a version and its derivatives

Use this when the data must stop being served, including in citations. To remove a single drawing, use [component withdrawal](withdraw.md). A takedown survives a rebuild of the same version. A different definition can produce another version of the same rows. Identify and assess those versions separately.

## Check the target

Record the incident, operator, environment, dataset, exact version and reason. Confirm the replacement version independently for a correction. Run the maintenance image as a dedicated operator with `roles/storage.objectAdmin` on both dataset buckets and access to both stores. Replacing an object with a tombstone requires create and delete permissions. Use a separate job with this service account, bind the purge secret there, and confirm the execution identity before starting. Leave the scheduled job’s permissions unchanged.

For component coverage, check `DFO_TAKEDOWN_COMPONENTS=true`, `DFO_EDGE_PURGE_DATASET_FILES=true` and the [website purge credentials](purge.md) before starting. Keep the token out of the command and logs.

Confirm that the image that serves withholds withdrawn data from shares. An image an operator rolled back to may predate that. `x-dfo-commit` on any reply of the apis service names its commit, and this prints `protected` when it does, or when it has the code and predates the line:

```sh
git grep -q '^HONOURS = "withdrawn_versions_in_shares"$' "$SERVING" -- src || git merge-base --is-ancestor 9a682acbe "$SERVING" && echo protected
```

Without `protected`, dispatch the deploy of the branch tip first, then take the version down. If that deploy cannot run, take the version down anyway, from a job on the branch tip's image, and remove each share the preview names with `datasets-maintenance take-down-share SHARE_ID`, since the older image goes on serving their stored numbers.

## Preview the shares

```sh
datasets-maintenance admin takedown "$VERSION" --by "$OPERATOR" --reason "$REASON" --dry-run
```

The dry run writes nothing. Its `datasets_takedown_planned` line lists the versions the run would withdraw and counts the shares that show them, and the `datasets_takedown_shares` lines name the shares. `cards` lose stored cards, `whole` answer as withdrawn, `slots` show the version in a slot, and `text` show a notice in place of the assistant's words.

Two lists are served as before and need a person. Each `unnamed` share has a card the takedown cannot judge: a stored card that names no version, or an `ocv_` frame whose recipe is not stored. Each `computed` share shows an `ocv_` frame an analysis computed from the version. Read each one, and remove it with `datasets-maintenance take-down-share SHARE_ID` if it shows the withdrawn data. The run exits 4 while any is left. To leave some as they are, add `--accept-unnamed N` or `--accept-computed N` with the exact count the line gives. The flag accepts a count and not a list, and the `unnamed` shares are the same for every takedown until someone settles them, so read the ids on the `datasets_takedown_shares` lines of this run before you give it. The log names each accepted share.

On an image with this protection, a share read withholds the withdrawn data from the moment of the withdrawal, and the rows stay in the Presentation database. When a share loses a card, or once showed a replaced card on the version, a notice replaces each reply, activity summary and note the assistant wrote in it, each suggestion the person clicked, and the names of the steps that made cards. An answer that never made a card has no tie to a version, so its text stays and no list names it. What the person typed is served as written, their questions, notes and text cards and the titles they gave included. Read those in the named shares, and remove a share whose words must go.

## Run and verify

```sh
datasets-maintenance admin takedown "$VERSION" --by "$OPERATOR" --reason "$REASON"
```

For a correction add `--replaced-by "$REPLACEMENT"`. Retain the job execution id, arguments and `datasets_version_taken_down` record. Check descendants, revoked pairs, failed writes, affected components and pages, purge tags and the dataset tag count. Review any soft-deleted pinned objects under the incident's retention requirements.

Require exit 0 and `state=purged`. Confirm that the origin refuses reads of the original and derived versions, including downloads, with 410. Check the replacement link when present. A takedown withdraws the whole card, including a later clean revision, because earlier drawings remain addressable. To republish a clean drawing, verify its sources and create a new card. Expect 410 for public cards and for the owner of a private card. Other readers see 404 for private cards. Check the [withdrawal record](withdraw.md) for each affected ID. An expanded page must still open with the removed item represented by its id. Verify the [cached paths](purge.md) separately.

## Recover an interrupted run

Exit 4 means every version is purged and something is left for a person: components with component takedown off, or `unnamed` or `computed` shares. Exit 3 means the final check still found a live object. Exit 1 can mean a refusal, a timeout or partial work, or shares that could not be read, which `shares_unread` names. Check `waited_on`, failed object writes and component or purge errors. Correct the cause and rerun with the original arguments. Recheck all affected ids, including those already withdrawn. A `not_covered` field or a skipped purge leaves the incident open.
