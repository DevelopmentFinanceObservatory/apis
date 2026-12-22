# Take down a version and its derivatives

Use this when the data must stop being served, including in citations. To remove a single drawing, use [component withdrawal](withdraw.md). A takedown survives a rebuild of the same version. It also [blocks the dataset](#correct-the-source-and-lift-the-block) of each version it withdraws, so no later build publishes the same figures under another version id. No command reverses the withdrawal: it is kept for good, and deleting its rows brings back only part of what it hid. Other versions can hold the same values and stay served. The run [names them](#check-the-other-versions) and withdraws none of them.

## Check the target

Correct the graph first, then take down. While the graph holds the figures, a new question can reach them through another dataset, with another period or set of places, and a reader can make one after the takedown. The block covers the datasets of the versions withdrawn and those derived from them. The run [lists the other stored versions](#check-the-other-versions) that may hold the figures, and each one that does needs a takedown of its own. A dataset with no stored version is not covered, and neither is a build through `/api`. One dataset can also have two ids: a v1 `spec_` id and the id its definition resolves to. The block covers every id that the id map or a stored alias binds to the dataset, and the alias is stored the first time a build or a read resolves the v1 definition. An old id with neither, such as one whose definition now resolves to another id, asks the same question with no link to it, so its builds publish. Take the old ids from the incident record and check each one by hand.

Record the incident, operator, environment, dataset, exact version and reason. The `--reason` text is public: `/api` quotes it to anyone who asks for a v1 id of a withdrawn version. Keep names, contracts and other internal details in the incident record. The dry run repeats this in `reason_is_public`. Confirm the replacement version independently for a correction. Run the maintenance image as a dedicated operator with `roles/storage.objectAdmin` on both dataset buckets and access to both stores. Replacing an object with a tombstone requires create and delete permissions. Use a separate job with this service account, bind the purge secret there, and confirm the execution identity before starting. Leave the scheduled job’s permissions unchanged.

For component coverage, check `DFO_TAKEDOWN_COMPONENTS=true`, `DFO_EDGE_PURGE_DATASET_FILES=true` and the [website purge credentials](purge.md) before starting. Keep the token out of the command and logs.

Confirm that the image that serves withholds withdrawn data from shares and from the v1 card routes. An image an operator rolled back to may predate either. `x-dfo-commit` on any reply of the apis service names its commit, and this prints `protected` when it has both:

```sh
git grep -q '^HONOURS = "withdrawn_versions_in_shares"$' "$SERVING" -- src && git grep -q '^HONOURS = "withdrawn_versions_in_components"$' "$SERVING" -- src && echo protected
```

Without `protected`, dispatch the deploy of the branch tip first, then take the version down. If that deploy cannot run, take the version down anyway, from a job on the branch tip's image, and remove each share the preview names with `datasets-maintenance take-down-share SHARE_ID`, since the older image goes on serving their stored numbers. An image without the card protection also serves the version's numbers at `/api/presentation/components/{component_id}` until a newer image is deployed.

## Preview the shares

```sh
datasets-maintenance admin takedown "$VERSION" --by "$OPERATOR" --reason "$REASON" --dry-run
```

The dry run writes nothing. Its `datasets_takedown_planned` line lists the versions the run would withdraw and counts the shares that show them, and the `datasets_takedown_shares` lines name the shares. `cards` lose stored cards, `whole` answer as withdrawn, `slots` show the version in a slot, and `text` show a notice in place of the assistant's words.

Two lists are served as before and need a person. Each `unnamed` share has a card the takedown cannot judge: a stored card that names no version, or an `ocv_` frame whose recipe is not stored. Each `computed` share shows an `ocv_` frame an analysis computed from the version. The two lists differ from the rest because the run cannot tell what the share shows. An analysis that filters or renames the data repeats the withdrawn numbers, while a total may show none of them, so somebody has to look at each. Until then the share is still public, and anyone with its link reads the rows. Each `computed` share has a `datasets_takedown_share_still_public` line of its own, with its id, the frames it shows and the command that removes it. Read each share, and remove it with `datasets-maintenance take-down-share SHARE_ID` if it shows the withdrawn data. The run exits 4 while any is left. To leave some as they are, add `--accept-unnamed N` or `--accept-computed N` with the exact count the line gives. The flag accepts a count and not a list, and the `unnamed` shares are the same for every takedown until someone settles them, so read the ids on the `datasets_takedown_shares` lines of this run before you give it. The log names each accepted share.

On an image with this protection, a share read withholds the withdrawn data from the moment of the withdrawal, and the rows stay in the Presentation database. When a share loses a card, or once showed a replaced card on the version, a notice replaces each reply, activity summary and note the assistant wrote in it, each suggestion the person clicked, and the names of the steps that made cards. An answer that never made a card has no tie to a version, so its text stays and no list names it. What the person typed is served as written, their questions, notes and text cards and the titles they gave included. Read those in the named shares, and remove a share whose words must go.

The `datasets_takedown_old_cards` lines name the old cards (`cmp_`) that draw on the versions and are not withdrawn, and `old_cards` counts them. A card with a v2 component goes when that component is withdrawn. One with none goes when `datasets-maintenance admin map-components --drain` runs after the takedown. The count does not change the exit code. When the cards cannot be read, `old_cards_unread` names the error and the run exits 1.

## Check the other versions

The dry run and the run both search for other stored versions that may hold the same data. Each one gets a `datasets_takedown_other_version` line with its id (`other_version`), its dataset, the reason in `why`, and counts of the `shares`, `live_slots` and `components` that draw on it. The `datasets_takedown_other_version_draws` lines give their ids. A live slot reads `SHARE_ID:SLOT`.

| `why` | The version |
| --- | --- |
| `input` | is one the version taken down was built from. The run leaves it in place, and `still_served` is true until it expires |
| `same_dataset` | belongs to the same dataset, under its v2 id or a v1 id |
| `equal_rows` | belongs to another dataset and has equal rows |
| `derived` | is derived from, groups or cuts a version of the same dataset or with equal rows |
| `named_by_share` | has no stored row, but a share names it beside the dataset and may still hold its values |

`same_rows` is true when the rows equal those of a version being taken down, false when they differ, and null when a digest is missing. Versions whose rows differ can still share some of the withdrawn values, so check those too.

Read the counts on the run's own line before you rely on the list:

- `other_versions` is 0 only when every search ran to its end and found none. It is null when any part is missing, and the fields below say which. `other_versions_found` counts what was found either way.
- `other_versions_unread` names the error when the whole search failed.
- `other_version_draws_unread` means the versions are listed but what draws on them could not be read. This and `other_versions_unread` exit 1. Correct the cause and rerun.
- `other_versions_incomplete` names each search that did not finish, with `timed_out` after 20 seconds or the error. `equal_rows` looks for v2 versions with equal rows, `equal_frames` for v1 records and analysis frames with an equal frame digest, and `derived` for v2 versions derived from those listed. The takedown itself is done and the exit code does not change. Rerun when the database is quieter, and keep the incident open until the field is gone or the missing part is checked by hand.
- `other_versions_cut` is true when more were found than listed (`other_versions_listed`). Versions still drawn on come first. A version you take down leaves the list, so rerun to see the next ones.
- `other_versions_unsearched` names versions with no record of their dataset, so nothing was searched for them. Take the dataset from the incident record and check it by hand.
- `other_versions_no_rows_digest` names versions with no recorded digest, so equal rows under another dataset could not be found.

For each version listed, compare its values with the withdrawn ones and choose:

- If it must go, dry-run `admin takedown` on it, then take it down. Its own dry run names what that would reach.
- If the version is sound but a share still shows the withdrawn values, remove the share with `datasets-maintenance take-down-share SHARE_ID`.
- `admin takedown` refuses a version with no v2 row: one `named_by_share`, or a v1 version with no v2 version. Remove the shares it lists, and [withdraw](withdraw.md) its `comp_` components. A `cmp_` id has no v2 component yet, so run `datasets-maintenance admin map-components --drain` first and rerun the dry run for its `comp_` id.
- A line with `other_version` null and `drawn_by` `computed` names shares that show an analysis frame computed from a listed version. Read each one.
- If it can stay, record the reason with the incident. The exit code does not change for a version left in place.

A live slot on the withdrawn version can move to another version after the run. Rerun the same command once live cards have refreshed, and check the list again.

## Correct the source and lift the block

While a dataset is blocked, a request that would build it, build a dataset derived from it, or rebuild one of its versions answers 410 before any graph read, and queues no job. The code is `version_withdrawn`, and the answer names the version taken down, with no link to a replacement. When the request names the withdrawn version itself, to rebuild it or as a fixed input of a definition, and that version was replaced, the code is `version_replaced` and the answer links to the replacement.

Versions that were not withdrawn wait for the lift too when they need a build: one that lost a file, and an expired one that a reader cites. Their 410 then names the version taken down, which is another version than the one asked for.

A build that began before the takedown ends with the same refusal. Versions published before and not withdrawn are served until they expire. The run's `datasets_version_taken_down` line reports the state in four fields:

- `blocked_datasets` names the datasets that are blocked.
- `open_datasets` names those with no block that stands under any of their ids, because the takedown ran with `--source-corrected` or a block was lifted.
- `versions_without_dataset` names versions with no record of their dataset, so nothing could be blocked for them, and the line is a `WARNING`. Take the dataset from the incident record and check it by hand.
- `block_limits` states what a block does not cover.

`admin migrate-pins` and `admin backfill-cited-frames` import old frames, and a corrected source does not correct an old frame. So they refuse a frame of any dataset that has a block, one that stands or a lifted one, `--source-corrected` included. They report the pin or pair as `dataset_blocked` and go on with the rest, and exit 1 while one is left. Run either with `--dry-run` first. It writes one line for each, `datasets_pin_unmigrated` or `datasets_cited_frame_skipped`, with the pair in `subject_id` and `content_version`, its `dataset`, and `blocked_by`, which lists every version taken down that blocks it, each with its `dataset`, `version` and `block`, `stands` or `lifted`.

Compare the values of each frame with those of every version in `blocked_by`. If the frame holds none of them, name it on the next run, once per frame, by the `subject_id` and `content_version` of its line. The `dataset` and the versions in `blocked_by` are other ids, and the flag does not take them.

```sh
datasets-maintenance admin migrate-pins --accept-blocked "$SUBJECT_ID@$CONTENT_VERSION=$REASON"
```

`backfill-cited-frames` takes the same flag. An acceptance holds only for the versions that the last dry run listed. After another takedown, run `--dry-run` again and compare again before you repeat the command. Each frame taken gets a `datasets_blocked_import_accepted` line with the same `blocked_by`. An entry that matched no refused frame gets `datasets_blocked_import_accept_unmatched`: check its two ids. If the frame holds a withdrawn value, leave it out and settle what cites it.

The dry run lists the datasets it `would_block`. A repeat of the command leaves an existing block as it is, lifted or not.

If the source is corrected before the takedown, add `--source-corrected`. The datasets then stay open, and only a build that began before the takedown is refused. `--replaced-by` sends readers to another version and does not state that the source is corrected, so the block is set with it too.

Lift only once the corrected release is the one served. Builds keep what they read from the graph under the served release, so a build after an earlier lift can read the old figures again. Then preview the lift and apply it:

```sh
datasets-maintenance admin lift-block "$DATASET" --by "$OPERATOR" --reason "$REASON"
datasets-maintenance admin lift-block "$DATASET" --by "$OPERATOR" --reason "$REASON" --apply
```

The first command writes nothing. Its `datasets_block_lift_planned` line lists each block with the version it was set for, who set it and when, and the blocks that takedowns of this dataset put on derived datasets, which are lifted with it. `next_build` compares the sources the withdrawn version read with the release the job reads:

| `next_build` | A build now |
| --- | --- |
| `same_withdrawn_version` | makes the withdrawn version again and is refused, because every source has the same revision |
| `source_changed` | reads another revision of a source. This does not prove that the figures are gone, so check the graph |
| `not_known` | cannot be predicted: a source has no release revision, the version's row is gone, the dataset is derived, or no release could be read (`release_unread`) |

`still_refused_by` names a block on a dataset this one is derived from, which needs its own lift. After `--apply` the next request builds the dataset. The withdrawn versions keep answering 410. The command exits 1 when the dataset has no block.

A version withdrawn with no block on its dataset gets one when its takedown is run again.

## Run and verify

```sh
datasets-maintenance admin takedown "$VERSION" --by "$OPERATOR" --reason "$REASON"
```

For a correction add `--replaced-by "$REPLACEMENT"`. Retain the job execution id, arguments and `datasets_version_taken_down` record, with the `blocked_datasets` it names. Check descendants, revoked pairs, failed writes, affected components and pages, purge tags and the dataset tag count. Review any soft-deleted pinned objects under the incident's retention requirements.

Require exit 0 and `state=purged`. Confirm that the origin refuses reads of the original and derived versions, including downloads, with 410. Check the replacement link when present. A takedown withdraws the whole card, including a later clean revision, because earlier drawings remain addressable. A live share slot is the exception: one that showed the version before and shows a clean version now stays up, and its earlier revision gives no rows: the JSON read has no `payload` and the CSV read answers 410. To republish a clean drawing, verify its sources and create a new card. Expect 410 for public cards and for the owner of a private card. Other readers see 404 for private cards. Check the [withdrawal record](withdraw.md) for each affected ID. An expanded page must still open with the removed item represented by its id. Verify the [cached paths](purge.md) separately.

Check the website by hand for each share the run names. It keeps a card of an older share for 300 seconds, and serves the old copy once more to the first visitor after that. Wait 300 seconds after the run, open the share page and its embed twice each, and confirm that the second load shows no withdrawn number. A page nobody opens keeps its old copy until its next visit.

## Finish a takedown run with components off

A run that leaves anything undone ends with a `datasets_takedown_unfinished` line. `done` counts what the run did, and `not_done` counts what it left, the shares still public and the old cards included. `next` gives the steps, and `command` is the exact command to repeat. The line says nothing about what it did not count. While `DFO_TAKEDOWN_COMPONENTS` is off, every takedown is unfinished, even when no page shows the data. The components that draw on the version are not withdrawn, and copies cached at the edge are not purged. The run exits 4 while such a component is left. With none left it can exit 0, and the edge copies still need the repeat.

`admin withdraw` does nothing under that setting. It exits 1, and its `datasets_maintenance_failed` line has `hidden`, `not_done`, `next` and `command`. Nothing records the refusal, so keep the command with the incident.

`recover` names each takedown with components left on a `datasets_takedowns_unfinished` line, with the command that finishes it. The line is an `ERROR` once the withdrawal is more than 24 hours old, and the exit code of `recover` does not change. The command has no `--accept-unnamed` or `--accept-computed`, because no store keeps those counts: the run asks for them again and exits 4 until they are given. `recover` does not name a takedown with nothing left but one of these, so check the last line of the run for them:

- a skipped edge purge
- a page that draws on the version, since a takedown withdraws no page
- an old card with no v2 component
- a share that is still public

`unfinished_takedowns` on the `datasets_recovered` line reads `not checked` when the job has no Presentation database user or the search failed.

Turn components on, repeat each command, and require exit 0. Close the incident after that.

## Recover an interrupted run

Exit 4 means every version is purged and something is left for a person: components with component takedown off, or `unnamed` or `computed` shares. Exit 3 means the final check still found a live object. Exit 1 can mean a refusal, a timeout or partial work, shares or old cards that could not be read (`shares_unread`, `old_cards_unread`), or other versions or what draws on them that could not be read (`other_versions_unread`, `other_version_draws_unread`). Exit 1 comes before exits 3 and 4, so read `state` and `withdrawing` to learn whether the takedown itself finished: `state` is `purged` and `withdrawing` is empty when it did. Check `waited_on`, failed object writes and component or purge errors. Correct the cause and rerun with the original arguments. Recheck all affected ids, including those already withdrawn. A `not_covered` field, an `other_versions_incomplete` field or a skipped purge leaves the incident open.
