"""Datasets maintenance tasks, run as Cloud Run jobs under the runtime identity.

`datasets-maintenance <task>` runs one task and exits non-zero when it fails. Each task is a
subcommand registered in `main`.

`sweep` runs daily from Cloud Scheduler. It settles pin claims past their lease as
`sweep-export-claims` does, then sweeps both artefact tiers with the read-only
`reconciliation.sweep` at the current time, whatever the claims did, and writes one structured
`datasets_reconciliation_sweep` line per tier with its orphaned, missing, expired working and
unreferenced counts. Missing objects count only rows that should have bytes, so a working row
past `WORKING_TIER_RETENTION` counts as expired. For each non-empty orphaned, missing or
unreferenced leg the line also includes the sorted object names, digests for the unreferenced
leg, at most `SWEEP_NAMES_PER_LEG` of them, under `<leg>_sample`. The report repairs nothing. It
reads `DATASETS_ARTIFACT_BUCKET_WORKING`, `DATASETS_ARTIFACT_BUCKET_PINNED` and the runtime
database settings `dfo_apis.stores.database.provider.shared_pool` reads.

`reconcile-slot-holds` runs daily from Cloud Scheduler, and by hand before
`DFO_V2_LIVE_SLOT_PASS` goes on and after a roll forward (`dfo_apis.maintenance.slot_holds`). It
settles every live share slot's `hold` rows and builds the stale datasets only live shares read.

`sweep-export-claims` runs every five minutes from Cloud Scheduler. It settles each claim an
export or a pin left past its lease by itself (`retention_admission.sweep_copy_claims`), `held`
ones before `copying` ones, so a claim that fails leaves the rest settled. It starts no claim
whose worst case, a bucket read included, would run past `retention_admission.sweep_budget`, so
one run ends before the next. It writes one `datasets_copy_claims_swept` line with the settled,
failed and deferred counts, and exits non-zero when any failed or were deferred, so a backlog
alerts. Every settlement names the claim's generation, so a second run changes nothing. A refund
lands on the UTC day that spent the unit.

`admin purge --question TEXT` and `admin purge --dataset ID` delete matching
Search memo rows across versions. Only the count is logged. The daily
`age-operations` task removes expired rows even with memo lookup disabled.

`admin takedown cv_... --reason TEXT --serving COMMIT [--accept-other-image] [--replaced-by cv_...]
[--by NAME] [--dry-run] [--source-corrected] [--accept-unnamed N]
[--accept-standing ID]... [--accept-uncovered ID]... [--search-limit SECONDS]
[--withdraw-live-slots]` runs by hand. `--serving` is the full commit the apis service names in `x-dfo-commit`. The command exits 1
before it opens a store, in a dry run too, when that is not the commit of its own image, unless
`--accept-other-image` is given. It withdraws the v2 version and every
version derived from it, recursively, one transaction per version, with `replaced_by` on the
named version alone, marks stale each dataset whose latest version it withdrew, ends the
versions' unkept `hold` rows, and, for a version `admin migrate-pins` kept from a frame v1
pinned, writes the v1 revocation of the old pair (`dfo_apis.datasets.serving.builds.takedown`).
Each transaction first takes the lock every writer takes to register the object names it writes,
so no name is registered for a version after its withdrawal commits. A run cut short leaves the
versions it reached withdrawn. A rerun, or `recover`, withdraws the rest. It then writes a
tombstone, a zero-byte object marked `dfo-withdrawn`, under every name registered for each
version and every name a listing of its `{cv}/` prefix finds, in both buckets, over the object
where there is one, so an upload still in flight fails when it finalises. The stored withdrawal
is the decision: a rerun goes on when its `--replaced-by` equals the stored one, even when that
replacement was withdrawn since, and is refused naming the stored one otherwise. It writes one
`datasets_version_taken_down` line listing the versions it withdrew, those withdrawn before, the
datasets it marked stale and the v1 pairs it revoked, with the count of tombstones written, the
listings and writes that failed, the pinned objects a tombstone replaced, whose old generation
stays in soft delete until the operator removes it, and the run's `state`: `purged` only when it
exits 0 and every id of the takedown is closed, `withdrawing`, naming the versions with no purge
row, `public` or `freed` for an id that is not closed, `unfinished`, or `accepted` when it exits 0
with such an id accepted. A version has a purge row once a check after the tombstones finds every
registered and listed name a tombstone in both buckets. It exits 1 when a listing or a write failed, which a second run retries, 3 while a
version is `withdrawing`, 4 once all have one while anything else is left, and 0 when nothing
is. What is left can be a component, page or old card not withdrawn, copies at the edge not purged,
as in every run while `DFO_TAKEDOWN_COMPONENTS` is off, shares for a person to settle, a search cut
short, a version of either store that can hold the figures (`standing_versions`), which needs its
own takedown or, when it can be sound, `--accept-standing` with its id or that of its dataset, or
the v2 id of a v1 definition that cannot be worked out (`uncovered_in_v2`) and that
`--accept-uncovered` does not name. A second run of the same `cv_` and `--replaced-by` writes no row and tombstones only objects that
landed under its versions' prefixes since the first. A run for a withdrawn `cv_` whose version
row is gone tombstones the objects under its prefix and nothing else. It refuses before writing
anything, with one `datasets_maintenance_failed` line and exit 1, a `cv_` with neither a version
row nor a withdrawal, a rerun whose `--replaced-by` differs from the stored one, which the line
names, and, on the run that writes the withdrawal, a `--replaced-by` with no version row,
already withdrawn, or derived from the `cv_`. The identity that runs it needs
`storage.objects.create` and `storage.objects.delete` on both buckets, since writing over an
object needs the delete right. Components and pages drawn on the versions, and cached copies at
the edge, are left as they are, as the line says. `--by` names who took it down,
`datasets-maintenance` when not given.

`admin takedown DATASET@VERSION --reason TEXT --serving COMMIT` takes down a version behind `/api`
that v2 does not hold (`takedown.take_down_api`). In one transaction it revokes every version of
the dataset with its rows and what groups or cuts one, withdraws the ids v2 would give the rows (`refused_in_v2`),
and blocks the dataset, with `--by` as who set it. The v2 ids are those rows bind to the dataset and
those computed from its v1 definition (`identities.dataset_ids`), and `dataset_ids` lists each with
whether it is blocked or refuses the rows alone. It refuses `--replaced-by`, and a version whose rows a standing v2 version has, naming in `next` the
command for that one. It leaves the files in place. Both forms name the files of the `/api`
versions they revoke on `datasets_takedown_files_left` lines and count them as `api_files_left`.

The last line of a run that leaves anything undone, as every run does while
`DFO_TAKEDOWN_COMPONENTS` is off, is `datasets_takedown_unfinished`, with counts of what the run did
(`done`) and left (`not_done`), the steps to take (`next`) and the command to repeat (`command`).
`admin withdraw` withdraws nothing while components are off, exits 1 and says so on its
`datasets_maintenance_failed` line. Nothing records a refused `admin withdraw`.

Every run and dry run counts the v1 cards (`cmp_`) that draw on the versions and are not withdrawn as
`old_cards`, names them on `datasets_takedown_old_cards` lines, and exits 1 with `old_cards_unread`
when they cannot be read. A live chart that showed a version before and shows a clean one now is
not withdrawn. One that a component pass can still move to newer, clean data stays up as well
(`components_moving`). While `DFO_V2_COMPONENT_WRITES` is off no pass is scheduled, and a run
would withdraw it for good. The dry run counts such charts as `live_slots_unscheduled`, and the run
refuses before it writes anything, with one `datasets_maintenance_failed` line and exit 1, unless
`--withdraw-live-slots` accepts it. Either exits 1 with `live_slots_unread` when it cannot count
them, and the flag skips that check. `live_slots_lost` on the dry run counts the charts that no pass
can move, since their dataset has no clean newer version. A takedown always withdraws those.

A share keeps some cards in its stored payload. From the moment a withdrawal commits, each read
of a share leaves out what the payload shows of that version
(`dfo_apis.presentation.shares.withdrawn_cards`), so the takedown writes nothing to a share. It
counts the shares that show the versions it reached as `shares_affected`, and names them on
`datasets_takedown_shares` lines, each with `shown_in`: `cards` lose stored cards, `whole` answer
as withdrawn, `slots` show the version in a slot, and `text` show a notice in place of the
assistant's words, since they lost or replaced a card those words may quote, or lose the title
or note a person gave a card (`shares_text_withheld`). A card on an `ocv_` frame an analysis
computed from the version is withheld as one on the version is, and `computed`
(`shares_computed`) names the shares that show one. One list is served as before and left to a
person: `unnamed` (`shares_unnamed`), with a card that names no version or an `ocv_` frame whose
inputs are not recorded. A share with such a frame has a `datasets_takedown_share_still_public`
line with its frames and the command that removes it. An operator reads each `unnamed` share,
and runs `take-down-share` on it. The run exits 4 until none is left, or `--accept-unnamed`
names the exact count left as they are. When the shares cannot be read, the run exits 1 with
`shares_unread` naming the error, and a second run reads them again. `--dry-run` writes nothing,
makes the same checks and writes one `datasets_takedown_planned` line with the versions the run
would withdraw, the same counts and lines, and exits as the run would for those shares and versions.

Every run and dry run also searches for the other stored versions that may hold the same data
(`dfo_apis.stores.database.same_data`): other versions of the same dataset, versions of any dataset
with equal rows, versions derived from one of those, the inputs of the version taken down, and the
served versions of another dataset that read the same content from the same source, such as the same
table in another unit. The last are `same_content` in `standing_versions`, and no comparison of rows
clears one. It names each on a `datasets_takedown_other_version` line, and the shares, live slots and components
that still draw on it on `datasets_takedown_other_version_draws` lines. It withdraws none of them,
and one that can hold the figures is in `standing_versions` and gives exit 4 until it is taken down
or accepted. One proved to hold no withdrawn figure (`overlaps.compare`), by its own rows or, for a
v2 version made of others, by those of every base version under it, is counted in
`versions_compared_clean` and named in `versions_cleared`. A dry run gives the next command in
`command`: itself again while `versions_not_reached` is above 0, then the run. The run's own line
counts them: `other_versions` is 0 when every search ran to its end and found none, and null
otherwise. `other_versions_unread` and `other_version_draws_unread` name an error that exits 1. `other_versions_incomplete` names each
search that failed or ran out of time, and the run exits 4. `same_content` fails when the graph
release cannot be read (`release_unread`). `--search-limit` gives each more.
`other_versions_cut` is true when more were found than were listed.

A version of another dataset can hold the withdrawn rows beside others, and nothing recorded ties
the two. So the run also reads the rows it withdrew, before it overwrites them, and compares them
with the versions that public content shows and that share a variable with them or a page with a
version already named (`dfo_apis.maintenance.overlaps`). It names each on a
`datasets_takedown_overlap` line, as `overlaps` with the count of withdrawn rows in it, or as
`may_overlap` with why the comparison did not clear it, and what shows it on
`datasets_takedown_overlap_draws` lines. `overlaps_unread` names an error that exits 1.
`other_versions_searched` says what both searches cover, and `other_versions_result` reads
`the searches found nothing` only when both ran to their end and named nothing, every withdrawn row
was read and every share names its versions. It then also counts the public versions left out
because their records name other variables. It always says which version no run finds. `undo` on the line says how a version comes back: a lift
that names it, then a build that finds the same rows.

A takedown also blocks the dataset of each version it withdraws
(`dfo_apis.stores.database.dataset_blocks`), in the same transaction, since the source's next
change gives the withdrawn figures another `cv_`. Until `admin lift-block` lifts it, no build or
rebuild of the dataset, or of one derived from it, publishes, and a request for one
answers the `410` of the version taken down, through `/api` too. `--source-corrected` states that
the source no longer has the figures: the datasets stay open, and only a build that began before
the takedown is refused. Search still hides the figures of a dataset behind `/api` until a build of
it publishes a clean version: `figures_hidden_until_built` names each, on the dry run too.
`--replaced-by` alone does not say so. The line names `blocked_datasets`, `open_datasets`,
which have no block of their own that stands, though one on a dataset they are derived from still
refuses their builds, and `versions_without_dataset`, whose dataset no row names, so nothing was blocked for them and the
line is a `WARNING`, and says in `block_limits` what a block does not cover. The dry run names the
datasets it `would_block`, and in `would_revoke` the v1 versions of the same datasets that hold the
withdrawn rows, which the run revokes with their groupings (`takedown_closure.api_versions`) and names in
`revoked_pairs`. `versions_not_compared` counts those of `standing_versions` that could not be
compared. A rerun leaves every block as it is, a lifted one included, and every id that a lift
freed or a build issued again since. It names each with its state on a `datasets_takedown_not_closed`
line, with the commands that close them, and exits 4 until `--accept-standing` names each.
`--source-corrected` frees what is made from the version in the same run and accepts it, but no id
that is public already, that holds the rows of the version, or that a lift freed.
`not_closed_accepted` gives the option that accepted each. A run that names a version freed by a lift or
issued again is refused unless `--again` is given, and then closes it and blocks its dataset as a
first run does. That puts the source rows named for the version before back in force:
`rows_in_force_again` has, by version, those `rows`, the `datasets` blocked again, and the `reason`
the version was taken down for. The dry run has it too. `/api` quotes
the takedown's `--reason` to anyone who asks for a v1 id of the version, as the dry run says in
`reason_is_public`.

`admin migrate-pins` and `admin backfill-cited-frames` import no version of a dataset that has a
block, one that stands or a lifted one, since a corrected source does not correct an old frame. They
leave the pin or the pair as `dataset_blocked` and go on. Its line names the `dataset` and, in
`blocked_by`, every block of it: the `dataset` and `version` taken down, and whether the `block`
`stands` or was `lifted`. `--dry-run` writes the same line for each. `--accept-blocked
DATASET_ID@VERSION_ID=REASON`, repeated for each, takes the pair a line gives as `subject_id` and
`content_version`, once its values are compared with those of every version in `blocked_by`. It
writes a `datasets_blocked_import_accepted` `WARNING` line with the reason and the same
`blocked_by`, and refuses a block set after that line. An entry whose pair no block refused in the
run gets a `datasets_blocked_import_accept_unmatched` `WARNING` line. Both lines have `dry_run`.

`admin lift-block spec_... --reason TEXT [--by NAME] [--reissue VERSION] [--apply]` runs by hand, once the source is
corrected. It lifts every block of the dataset and those its takedowns put on datasets derived from
it, with those of the v2 ids its v1 definition imports to, or of the v1 dataset that imports to it,
and marks stale each of them whose latest version is withdrawn, so the next request builds.
`/api` marks nothing stale: a dataset whose head names a version taken down answers its `410` until
a `POST` more than a recheck window after its last build builds it again.
Without `--apply` it writes nothing. Its `datasets_block_lifted` line, or
`datasets_block_lift_planned`, gives for each block the version it was set for, by whom and when,
and `next_build`: `same_withdrawn_version` when the release the job reads gives every source the
revision the withdrawn version read, so a build makes that version again and is refused,
`source_changed` when a source has another revision, which does not prove that the figures are
gone, and `not_known` otherwise, as for a v1 version. `still_refused_by` names a block on a dataset it is derived from.
`rows_still_withheld` has, by version, the rows that `admin withhold-rows` named for one of these
versions and that a block of it on another dataset keeps in force, with those datasets in `blocked`.
The withdrawals stay. The lift frees each id that a takedown closed because it was made from a
version whose blocks are now all lifted, such as a cut of it. A version that was named, or an id
that holds the same rows, stays closed unless `--reissue` names it, as `cv_...` or
`DATASET@VERSION`, repeated for each. That also works once the blocks are lifted. `freed` lists the
ids free now, which answer `410` until a build issues them again, `blocked_by` those of them that a
block on the dataset it gives still refuses, and `stays_closed` the others with
why. A build issues a freed id again when it began reading after the lift and no version that its
rows were made from or cut from is withdrawn. One that cannot tell what they were made from is
refused, unless `--reissue` named the id. A lift that names the uncut rows
of a cut frees the cut with them. Cards in shares show a version issued again, and `take-down-share`
removes a share for good. Charts stay withdrawn when the takedown ran with
DFO_TAKEDOWN_COMPONENTS on. An id closed for its rows by the takedown of a version of another
dataset is freed by a lift of that dataset. A dataset with nothing to lift or free exits 1, as does a `--reissue` of a version that no
takedown of the dataset keeps closed.

`admin withhold-rows cv_... (--rows=ROWS... | --clear) --by NAME [--apply]` runs by hand after a
takedown (`dfo_apis.maintenance.withhold_rows`). A block stops the builds of what the dataset holds,
and a question with another place or year reads the same wrong source row in another dataset. Each
`--rows` names such rows, as `variable=ID;nodes=ID+ID;periods=FIRST..LAST;source=ID`, of which only
`variable` is required: a row matches when it has every one of the `nodes`, in any place or code
column, and a period in the range. Write each `--rows=ROWS` as one word, since `gcloud run jobs
execute` refuses an argument list in which one word, such as `--rows`, comes twice. `source` is
a provenance, the id of a declared dataset, or that of a composite, which stands for the table of
each of its components (`composites.can_be_from`). No build that reads one publishes, on `/v2` or `/api`, whatever
its dataset, and neither does a calculation over a stored version that has one. It answers the
`410` of the version taken down. This holds while a block of the version stands, so `admin
lift-block` ends it. A run replaces all the rows named for the version before, and `--clear` names
none. Its `datasets_rows_withheld` line, or `datasets_rows_withhold_planned` without `--apply`, has
`variables_not_read` and `sources_not_read`, those the version's own record does not name, and
`release_unread` when the graph release that tells the tables of a declared dataset could not be
read. A version with no block that stands exits 1. So does a run that takes longer than the 25
seconds a takedown has by default, its wait for the lock included: it wrote nothing, and its line
has the lock in `waited_on`.

`admin list-excluded-versions` runs by hand, once an exclusion of the origin registry is deployed
and before the takedowns (`dfo_apis.maintenance.excluded_versions`). It writes nothing to a store
and reads no graph. It judges every stored version of `/v2` and `/api` and writes one
`datasets_excluded_version_found` line for each with rows of an excluded series: its `version`, its
`dataset`, the `pairs` of variable and provenance, `computed_from`, `newest` and `withdrawn`, with
the `live_holds` of a `/v2` version by kind, or the `/v2` version a `/api` one is `kept_as`. Its
`judgement` is `excluded`, or `provenance_unknown` when the version records no provenance and may
be sound. A version it cannot judge has a `datasets_version_not_judged` line with the reasons. The
last line, `datasets_excluded_versions_listed`, has the totals. It exits 1 when a read failed or a
trace could not be read, and 0 otherwise.

`admin mark-stale --before INSTANT (--all | [--source ID] [--variable ID] [--shape FIELD=VALUE]
[--operation OP] [--empty]) [--apply COUNT]` runs by hand, once the rollout of a fix to the code that
builds versions has finished. It marks stale the heads whose build began before `INSTANT` that
match the options, and those that follow one of them through any number of derived datasets, so
that each is built again (`dfo_apis.maintenance.mark_stale`). `--source`, `--variable` and
`--operation` may each be repeated to match any of the values, and `--shape` to require every
field. A head must meet every kind of option given. `--empty` leaves only the heads stored with
no rows. Without `--apply` it only reads, in short read-only transactions with a statement time
limit, and writes a
`datasets_stale_marks_planned` line: `heads` to mark, of which `selected` match and `derived`
follow, `blocked`, the heads left out because a takedown block refuses their builds,
`blocked_stale`, the blocked heads served now that answer `410` once a dataset they follow is
marked, `withdrawn`, the heads left out because their latest version is withdrawn though no block
stands, `withdrawn_stale`, those of them that become stale with a dataset they follow,
`without_source`, the heads `--source` cannot select because their build recorded none,
`over_anonymous_rows`, the heads to mark over the anonymous row cap by their stored rows or
those of a dataset they follow, the `live_shares` and `live_components` whose datasets become stale, the `live_rebuilds`
the daily passes queue for them, and `backlog_max`, the count of live jobs at which a pass stops
queueing. A `datasets_empty_heads_counted` line then counts every current head stored with no
rows, whatever the options: the `total`, of which `growth_operation` have a growth step and
`growth_rate_base` are base datasets of `growthRate` variables and `growth_rate_unknown` base
datasets whose stat type is not recorded, the `unknown` heads that
record no row count, and the `withdrawn` ones, which no other count includes. Both lines hold counts and no ids. `--apply` takes that `heads` count, marks in batches and writes the same
line as `datasets_marked_stale` with `marked`, `locked`, the heads passed over because
another transaction had their rows, and `blocked_since_plan`, the heads left out because a
takedown blocked them after the count. It exits 1 when `locked` is above 0 or a statement ran past
its time limit, and the same command then marks the rest. It refuses, with exit 1, one
`datasets_maintenance_failed` line and no mark, when more heads than `COUNT` are to be marked,
`INSTANT` is in the future or no option selects heads. A run cut short keeps its committed
batches and the same command marks the rest. It reads the runtime database settings,
`DatasetsBuildSettings`, `DFO_V2_LIVE_SLOT_PASS`, `DFO_V2_KEEPING` and `DFO_V2_COMPONENT_WRITES`.

`admin delete-expired-pinned` runs by hand. It deletes the pinned objects of every v2 version
that `age-operations` marked at least `expiry.DELETE_AFTER_MARK` (24 hours) earlier and that is
still marked, not cited and without a live `hold` row (`dfo_apis.datasets.serving.builds.expiry`),
each under the version's row lock: every object under the version's `{cv}/` prefix in the
pinned bucket. It then clears the version's `kept_at` and mark, so its row stays as an unkept
version's does. A keep placed after the mark clears it, so the version is left alone. It writes
one `datasets_expired_pinned_deleted` line with the versions done, the count of objects
deleted, each failed listing or delete, and the busy versions it skipped in `deferred_versions`.
It exits 1 after any failure or deferral. Rerun it to finish the marked versions. The identity
that runs it needs `storage.objects.delete` on the pinned bucket. It reads the settings
`sweep` reads.

`admin load-id-map --bucket BUCKET --report OBJECT --report-sha256 HEX --snapshot OBJECT
--snapshot-sha256 HEX` runs by hand. It reads the report and the snapshot from `BUCKET`, the
working bucket the job's identity reads, and refuses an object that is absent (`unreadable`) or
whose bytes do not hash to its `HEX` (`digest_mismatch`), with exit 1 before the database opens
(`conversation_export.read_pinned_object`). It reduces an identity rehearsal
(`scripts/identity_pilot.py`'s report over the snapshot it rehearsed) to the bare v1 `spec_`
and `ops_` ids with one publishable target and no `held` reference, skipping references made
with a rendering option (`datasets.identities.id_map.reduce_outcomes`). For each `spec_` id, in
one transaction, it reads the old id's version 1 definition from `spec_registry`, imports it with
`import_v1.import_base` under the snapshot's taxonomy and aliases, refuses it unless the
import hashes to the target, registers the target and writes its dataset row
(`registry.store_v2_definition`), then writes the mapping to `datasets.id_map` with kind
`spec_v1` and its support. A refused mapping writes nothing, so every redirect reaches a stored
dataset, and a second run writes nothing. It writes one `datasets_id_map_loaded` line with the
`IdMapLoad` counts, and a `datasets_way_back_ended` warning once the store holds a version 2
definition. The load registers them whatever `DFO_V2_IDENTITY` says, and beside one no rollback to
an image from before `/v2` is possible. It exits 1 for a report or snapshot it cannot read, a report naming
another snapshot by SHA-256 (`snapshot_sha256`), two that name different releases, a snapshot whose cutover taxonomy or aliases differ from those the image
serves (refusal `rehearsal_taxonomy_differs`), or any refused mapping. It lists the old ids that
get no mapping because every reference to them has a rendering option or unknown options on
`datasets_id_map_no_bare_reference` lines, up to 1,000 a line. The load writes no `ops_` mapping. `admin prove-ops
--map` writes it in the run that proved it. An `ops_` id counts as `already_present` when the
map has that redirect, `conflicting` when it has another, and `unproven` when it has none.
A mapping replaces any set-aside record of its old id. Every old id with a `held` reference is
written to `datasets.held_id` with the importer's reason and the import digest of the rules
the image serves (`IdentityRules.import_digest`). It replaces a record made under another
taxonomy. An old id the map has is refused there as conflicting. Route 5's import form
answers a `datasets.held_id` record's reason whatever its digest. This load alone writes or replaces
`datasets.held_id` records.

`admin collect-identity-references --ai-bucket BUCKET --out PATH` runs by hand, before the
rehearsal `admin load-id-map` loads. It writes the apis part of the rehearsal's snapshot
(`dfo_apis.maintenance.identity_snapshot`), whose format `dfo_apis.maintenance.identity_parts`
defines, to a new local file or a new `gs://bucket/object`. The part lists each version 1 dataset
id and each `ops_` id the Datasets and Presentation databases and the mint and anchor records of
`ai`'s frame bucket `BUCKET` hold, under a random key, with no owner, title, token or text. It
reads each database in one read-only repeatable-read transaction and writes to neither. It accounts
for every column of both databases and searches each for ids, but for those of the two migration
tables when its role has no grant on them, and those whose type cannot hold an id. It writes
one `datasets_identity_references_collected` line with the count of each source, a `WARNING` when
a column's text holds an id or a version the part does not list. An id that only a cached answer holds is
counted under `cached_unextracted`, with no `WARNING`. It exits 1, leaving nothing at `PATH`,
when the rows read of a source differ from its count, a bucket object is no record, a
table is outside the `datasets` and `presentation` schemas, a column is not declared in
`dfo_apis.maintenance.identity_snapshot` or its role has no grant on it, or a read or the write fails.
A failure during the reads prints no database message, which can quote a stored value. It reads the runtime database settings of both
stores, and its identity needs object read and list on `BUCKET`.

`admin prove-ops --bucket BUCKET --snapshot OBJECT --snapshot-sha256 HEX [--dry-run | --map]
[--out PATH_OR_GS_URI]`
runs by hand, reading and refusing the snapshot as `admin load-id-map` does, after `admin load-id-map` and the
builds of the recipes' root heads. For each `ops_` reference of the snapshot made with no rendering option, it
proves every stored recipe of the id's frames (`analysis.builds.ops_proof`): the recipe must be
`Replayable`, each root's dataset must map to a version 2 dataset (its `spec_v1` mapping, or
itself) whose head is fresh under the release the process serves, the decompiled definition
must compile to the recipe's normal form (check 1), and the two trees, computed over the same
head versions, must give one output digest (check 2). It registers each proven definition and
writes one `datasets.ops_proof` row per normal form, building and publishing nothing, prints
the outcomes as a rehearsal report for `scripts/identity_pilot.py --ops-outcomes`, and writes
one `datasets_ops_proved` line with the count of each outcome, and the `datasets_way_back_ended`
warning `admin load-id-map` writes. No proof is reused from an
earlier run. `--map` also writes the `ops` mapping of each proven `ops_` id whose every reference
has no option or a rendering, kind `ops` and support
`rows_equal`, in a transaction that locks its recipes and confirms they are the ones the run
proved (`ops_proof.write_redirects`). It names what each write did, or `held`, in the
report's `redirects` and the line's counts, and exits 1 when a write is refused or a bare
`ops_` id is left unproven. `--dry-run` reads recipes and definitions only,
writes nothing, prints the definition of each dataset the replayable recipes read, and writes
one `datasets_ops_counted` line: the referenced `ops_` ids, how many
have a `Replayable` recipe, how many of those decompile, and the reasons of the rest. It reads
the settings `sweep` reads and the graph release settings.

`admin migrate-pins [--dry-run] [--accept-shortfall CODE]...
[--accept-blocked DATASET_ID@VERSION_ID=REASON]...` runs by hand when
Presentation switches to v2 ids, after `admin load-id-map`, and again for the pins v1 makes
after that. It keeps each version record with live `pin` or `presentation_draft` references as a v2
version (`dfo_apis.maintenance.pin_migration`): it writes the canonical Parquet and the CSV of
the pinned rows to the working bucket under `{cv}/kept/{sha}/`, then in one transaction per
pin the unkept version row with a file job for its xlsx and its bundle and a
`pinned_version_map` row from the v1 pair (old dataset, old `cv_`) to it, then keeps it with a
`hold` row for the principal or component that made each pin, copying the files to the pinned
bucket. `/v2` answers the old pair with a `308` to the kept version. The kept `cv_` is the one a v2 build of
the same rows mints, and the pinned rows must give the old `cv_` under one of the two rules v1 has
named versions by. A pin it cannot keep that
way writes nothing and goes on one `datasets_pin_unmigrated` `WARNING` line with its outcome and
evidence, and a pin whose migration raises is logged and counted as `error` while the run goes
on. It writes one `datasets_pins_migrated` line with the count of each outcome and the pins
found, completed and left, and exits 1 when a map row of the pair names another version, a keep
failed or a pin raised. It also exits 1 while a pin is left with no v2 home: every skip other
than `revoked`, `withdrawn` and `holder_gone`, a derived frame or rendering and an unmapped
dataset among them, when it reads no live pin (`no_pins`), and when it finds a pin
`dataset_unmapped` while the id map has no `spec_v1` row (`id_map_empty`). An
`--accept-shortfall` naming `dataset_unmapped`, `derived_frame` or `derived_rendering`
(`run_outcome.ACCEPTABLE_SHORTFALLS`) lets the run exit 0 with pins left under it, writes one
`datasets_maintenance_shortfall_accepted` `WARNING` line with what it covered, and makes the
summary line a `WARNING`. `objects_missing`, `rows_unproven`, `no_manifest_facts` and
`frame1_only` cannot be accepted, and neither can a refusal: a run that migrates no pin while
the flag covers one refuses as `nothing_proven`. `--dry-run` writes nothing and counts the same outcomes. A
rerun writes nothing for a pin already migrated. A Presentation component's v1 release of a pin
after the run ends its `hold` row on the kept version too. While a live v1 reference names the
old pair's canonical frame, `age-operations` does not mark the kept version for deletion. It
reads the two bucket settings, the
runtime database settings, Presentation's database settings and the served graph release. It
opens the release once, before the database, and with none to open it exits 1 with one
`datasets_maintenance_failed` line whose `reason` is `graph_release_unavailable`.

`admin backfill-cited-frames --ai-bucket BUCKET --conversation-export NAME --sha256 HEX
[--dry-run] [--accept DATASET_ID@VERSION_ID=REASON]... [--accept-shortfall CODE]...
[--accept-blocked DATASET_ID@VERSION_ID=REASON]...` runs by hand, after `admin migrate-pins`
(`dfo_apis.maintenance.cited_frames`). It first reads `ai`'s conversation
export `NAME` from `BUCKET` and refuses it, with exit 1, when its bytes do not hash to `HEX`, its
header's pair count differs from its lines, or it was generated more than 24 hours ago. It then
classes each pair of live pins, live references (card heads and live share slots) and the export as
`admin cited-frames-gate` does, acts on each pair it can repair, and classes that pair again. A pair
a live holder's pin cites is kept from the frame `ai`'s frame bucket `BUCKET` keeps under the same
pair once its rows mint the old `cv_`: its canonical Parquet and CSV are staged in the working
bucket under `{cv}/kept/{sha}/`, and it is kept as `migrate-pins` would, with the version row, a
file job for its xlsx and its bundle and a `pinned_version_map` row in one transaction, then a
`hold` row for each holder. Any other pair with no servable version is imported: its canonical
Parquet and CSV go to the working bucket under `{cv}/kept/{sha}/`, and one transaction writes an
unkept version row, its file jobs and a `pinned_version_map` row. Every pair with a servable version
that is not kept for its citers, an import included, is then kept from its stored objects: they are
copied to the pinned bucket, and the version takes a `hold` row for each pin holder and each live
reference's own holder, and for the `pin` holder `cited-frames` for a conversation or a reference
with no holder of its own, which no door releases. A v1 frame that a live share slot serves is
pinned on `/api`. A card head's holder is its component. A live share slot cites the pair it serves
under the slot's holder while the slot pass keeps the slot, and under `cited-frames` otherwise,
since a settle then ends every hold of that holder; a slot serving a frame other than its card's
also cites the card's frame under the card's component, since a read draws it `stale`. A slot's hold
is placed by settling the slot (`slot_pass.settle_slot`), under its lock, on the version it then
serves. It writes one `datasets_cited_frame_skipped` `WARNING` line per pair whose final class fails
the gate or whose action was refused, with the action, the class and the evidence, the accepted and
unmatched lines `admin cited-frames-gate` writes, then one `datasets_cited_frames_backfilled` line
with the count of each class and each action. An action that raises is logged and reported as
`error` while the run goes on. An `--accept` takes the gate's form and passes the same `v2_expired`
pairs. It exits 1 when any final class fails the gate and no `--accept` or `--accept-shortfall`
passes it, any action raised, an `--accept` passed no pair, or a refusal of the gate's stands
(`inventory_empty`, `id_map_empty`, `nothing_proven`). `--accept-shortfall` takes the list the gate
and `migrate-pins` take. `--dry-run` writes nothing and names the action each pair would take, and a
rerun writes nothing for a pair that passes. It reads `BUCKET` and writes nothing to it, so its
identity needs object read on that bucket. It opens the served graph release once at its start, and
with none to open it exits 1 as `admin migrate-pins` does.

`admin cited-frames-gate --ai-bucket BUCKET --conversation-export NAME --sha256 HEX
[--accept DATASET_ID@VERSION_ID=REASON]... [--accept-shortfall CODE]...` runs by hand after
`admin backfill-cited-frames`, before the cutover (`dfo_apis.maintenance.cited_gate`). It writes
nothing. It refuses the export
as the backfill does, then classes every pair of live pins, live references and the export: only
`kept` passes, a kept version with a live `hold` row of each holder its citers need, no
withdrawal, and its Parquet, CSV and codebook in the pinned bucket; `derived_frame`, `revoked`
and `holder_gone` are excluded by rule, and so are `requested_only` and
`never_served` when only the export lists the pair, and `aged_out` when no pin with a live holder
and no live share slot names it and neither its v1 record nor `BUCKET` has a frame of it. Any
other class fails, `imported`, `v2_version` and `kept_unheld`
among them until the backfill keeps the pair, and `v2_expired`, a version of its own dataset past
its expiry that no backfill restores. An `--accept` passes one `v2_expired` pair by name and
records the owner's reason; no other class can be accepted. It writes one
`datasets_cited_frame_failing` `WARNING` line per failing pair, one `datasets_cited_frame_accepted`
`WARNING` line per accepted pair with its reason, one `datasets_cited_frame_accept_unmatched`
`ERROR` line per `--accept` that matched no `v2_expired` pair, then one
`datasets_cited_frames_gate` line with the count of each class and the passed, excluded,
accepted, unmatched and failed totals. It exits 1 when an input cannot be read or an `--accept`
names a pair twice, when any pair fails or could not be judged, or when an `--accept` matched no
pair, since a stale list is an error, and 0 only with every pair passing, excluded or accepted.
It refuses,
with exit 1 after the summary line, an inventory with no pair (`inventory_empty`), a pair
classed `dataset_unmapped` while the id map has no `spec_v1` row (`id_map_empty`), and a run
that passes no pair while `--accept-shortfall` covers one (`nothing_proven`); no flag accepts a
refusal. A pair a live citer names whose dataset has no `spec_v1` mapping and no identity
version 2 registration fails as `dataset_unmapped` unless `--accept-shortfall dataset_unmapped`
is given. `--accept-shortfall` takes the list `migrate-pins` takes
(`run_outcome.ACCEPTABLE_SHORTFALLS`), so `objects_missing` and a pinned frame whose rows do
not mint the old `cv_` (`rows_unproven`) always fail. The run writes one
`datasets_maintenance_shortfall_accepted` `WARNING` line per accepted code, and the summary line
is a `WARNING` when one covered a pair.
An `--accept` not of the form `DATASET_ID@VERSION_ID=REASON` exits 2 as argparse does. It reads
the settings `backfill-cited-frames` reads.

`admin repair-definition-rows [--dry-run]` runs by hand
(`dfo_apis.maintenance.definition_repair`). It rewrites each identity version 2 definition row
whose canonical form hashes to its key to that form, deletes each row that defines no dataset,
counts the stored derived definitions the published derived schema refuses, and writes one
`datasets_definition_rows_repaired` line with the rows checked, rewritten and deleted, that
count and whether it was a dry run. Route 8 reads a row in another form as no row, and only an
answer naming the dataset rewrites it, so a dataset only a saved link names reads 404 until
the run. `--dry-run` writes nothing and counts the same. A second run rewrites and deletes
nothing.

`admin write-names [--dry-run]` runs by hand (`dfo_apis.maintenance.named_files`). It writes the
named Parquet, the CSV and the codebook of every unexpired v2 version that has no named Parquet,
working and kept copies alike, from its canonical Parquet and the names the graph and the code index
give, and replaces its xlsx and bundle jobs. It deletes no version and changes no id or row of data.
Each version commits alone, so a stopped run is started again. It writes one
`datasets_names_unwritten` `WARNING` line per version left as `unreadable`, `names_unread`,
`changed` or `failed`, then one `datasets_names_written` line with `working` and `kept`, the
versions without the file by the copy they are read from, `written`, the count of each reason and
`dry_run`. It exits 1 when a version is left under one of those four, for unreadable settings and
for a run that raised. A `withdrawn` version and one that `expired` during the run fail nothing.
`--dry-run` reads the canonical Parquet files and no graph, writes nothing and counts what a run
would write. It reads the graph, release and catalogue settings `backfill-warnings` reads and the
two buckets.

`recover` finishes the keeps of v2 versions (`dfo_apis.datasets.serving.builds.keeping`): each
version with a live `hold` row older than `KEEP_RETRY_AFTER` (10 minutes) and no `kept_at` has
its files copied to the pinned bucket and `kept_at` set, up to `keeping.RECOVER_BATCH` versions a
run. A version whose working object has gone ends its `hold` rows. It then recovers v2 jobs
(`dispatch.recover_jobs`) within one budget, `dispatch.RECOVER_JOBS_BUDGET` (two minutes), in
this order. First, up to `dispatch.RECOVER_JOBS_BATCH` jobs per queue whose lease lapsed or
whose task create was lost: a lapsed job is settled and dispatched again, and a lost create is dispatched
again under the same name. Second, up to as many queued jobs per queue left unclaimed for
`jobs.QUEUED_REDISPATCH_AFTER` (10 minutes), least recently asked first, and at most
`dispatch.RECOVER_JOBS_BATCH` lookups across both queues: it asks the queue
for each job's task, and only a task found gone moves its job to a new submission that is
dispatched. A lookup moves only the job's `updated_at`, so the next run starts with the jobs
this one did not reach, and the operation deadline keeps counting from the dispatch. A queue
that denies a lookup is asked nothing more in the run, goes on one
`datasets_task_lookups_denied` `ERROR` line, and fails the run, so a missing grant fails
loudly whatever the other lookups answered. Other failed lookups fail it, on
one `datasets_task_lookups_failed` `ERROR` line, only when every lookup of the run failed
and the run made more than one or one that did not time out;
otherwise each is a warning. A listing of one queue's jobs that the store cannot answer
leaves that queue's jobs of that step to the next run, goes on one
`datasets_job_listings_failed` `ERROR` line, and fails the run; the other queue's jobs are
still recovered. Reads and joins never look a task up, so this run is what
recovers a lost task. Each step has its own share of the budget, `dispatch.RECOVER_LOOKUPS_SHARE`
for the second and `dispatch.RECOVER_FILE_JOBS_SHARE` for the third, and time a step leaves
unspent passes to the next. A queue whose create or lookup times out gets no further call in that
step, and each Cloud Tasks call makes one attempt. Third, the file jobs of v2 versions: it restarts up to `dispatch.RECOVER_JOBS_BATCH` failed xlsx or bundle jobs, each
the newest of its file, failed with action `retry` after fewer than `jobs.JOB_MAX_ATTEMPTS`
attempts, and inserts a job for up to as many files of live versions that have no file job, or
whose newest job failed with action `retry` at that cap at least `jobs.FILE_RESTART_BACKOFF` (a
day) ago, and dispatches each. Once less than a second of the budget is left it starts no further
call, counts the file jobs it did not dispatch as skipped, and leaves the rest to the next run. Every job goes on the queue `dispatch.job_queue` names. v1 operations are
left alone. It reads the worker queue from `DFO_TASKS_QUEUE`, `DFO_WORKER_URL` and
`DFO_WORKER_INVOKER_SERVICE_ACCOUNT`, and the background queue from the optional
`DFO_TASKS_BACKGROUND_QUEUE`; looking up tasks needs `cloudtasks.tasks.get` on both. It then checks each withdrawal with no purge
row (`takedown.reconcile_withdrawn`) and writes no object, since its identity has no write
rights on either bucket: a version whose registered and listed names are all tombstones in
both buckets gets its purge row, named on one `datasets_withdrawals_purged` line, and the
others go on one `datasets_withdrawals_unpurged` line with their objects that are not
tombstones, for an `admin takedown` of each to tombstone. The line is a `WARNING` until a
version on it was withdrawn more than `upkeep.UNPURGED_ERROR_AFTER` (24 hours) ago, and then an
`ERROR` naming those versions as `overdue`. It lists again each version
purged in the last `takedown.RELIST_AFTER_PURGE` (24 hours): an object there that is not a
tombstone was written by a writer that registered nothing, an instance of an image older than
the write grants, and goes on one `datasets_withdrawn_objects_found` `ERROR` line with its
version and any listing that failed. A rerun of `admin takedown` for that version tombstones
it, with or without its version row. Last, it reads each v1 revocation of a pair `admin
migrate-pins` kept as a v2 version that has no withdrawal, and names each such version and its
pairs on one `datasets_revoked_pins_unwithdrawn` `ERROR` line: an `admin takedown` of the
version withdraws it. It also names each takedown whose components are not all withdrawn, with
the command that finishes it, on one `datasets_takedowns_unfinished` line: a `WARNING`, and an
`ERROR` once the withdrawal is more than 24 hours old, which leaves the exit code alone.
It deletes again each deleted account that still owns a component not withdrawn, or one whose
withdrawal is not released (`accounts.finish_deletions`).
`unfinished_takedowns` on the line below is `not checked` when the job has no Presentation
database user or the search raised. It writes one `datasets_recovered` line after every step, with the
finished, expired and failed keeps, the dispatched, failed and undispatched jobs, the restarted
and inserted file jobs, the task lookups made, failed and denied, whether the budget cut the
run short, and the steps that raised (`failed_steps`). It exits 1 when a keep failed again, a job's task create failed, the
check found an object under a purged version or failed to list or read, a withdrawal has been
`withdrawing` for more than 24 hours, completing the withdrawals failed, a revoked pair's
version has no withdrawal, an account deletion failed again (`failed_account_deletions` on the
`datasets_recovered` line), a component write could not be repaired, the legacy component
mapping failed (`failed_legacy_mapping` on the `datasets_recovered` line), or any step raised.
A step that raises writes one `datasets_maintenance_failed` `ERROR` line naming it, and the
steps after it still run. The deletions and the write repair read the
Presentation store wherever the job has its database user, component routes mounted or not.
dfo-infra's Cloud Scheduler runs it every five minutes
(`dispatch.RECOVER_PERIOD`) once `datasets_recover_schedule_enabled` is on.

`age-operations` runs daily. It first fails every abandoned row of `datasets.operation`
(`Operation.abandoned`) as retryable `internal_error`, so a row nobody polls leaves `pending` or
`running`. It then deletes `done` and `failed` rows last updated more than
`WORKING_TIER_RETENTION` ago, the window the capabilities document publishes as
`operation_retention_days`, then the refused sums analysis roots recorded
(`datasets.version_sum_refusal`) more than that window ago, which a later read folds again
(`version_store.delete_aged_sum_refusals`), then the files' last reads (`datasets.file_read`)
older than `move_facts_sweep.FILE_READ_RETENTION`, the move facts sweep's window and a day
(`version_store.delete_aged_file_reads`), and writes one `datasets_operations_aged` line with
the four counts. When failing the abandoned rows or deleting the rows, the refusals or the reads
fails, it writes the line with that count null, writes a `datasets_maintenance_failed` line
naming the step and exits 1. It then
deletes expired memo rows, and runs the v2 retention (`expiry.mark_expired`,
`expiry.delete_unused_definitions`, `expiry.delete_orphaned_registrations`): it marks each v2
version kept once whose `expires_at` has passed and that has no live `hold` row and no
withdrawal, for `admin delete-expired-pinned`, deletes the dataset row and version rows of every
v2 definition unused for 12 months and a day that nothing keeps, with the expired definition
rows of the memo, and deletes the object name registrations (`datasets.version_write`) of every
`cv_` with no version row and no withdrawal of it or an input, registered more than the working
bucket's 31-day lifecycle age (`expiry.WORKING_LIFECYCLE_AGE`) and a run's deadline ago, once the
attempt that registered each name lacks its job's claim. It writes one `datasets_v2_retention` line with the
marked versions, deleted definitions, deleted versions, deleted definition rows and deleted
registrations. Last, it reads again up to 100 of the lists of places that passed the cap 30 to
60 days ago (`capped_place_lists.recheck_place_lists`), which can take ten minutes, and writes one
`datasets_place_lists_rechecked` line with the rows it renewed and deleted, the reads that failed
and what stopped the pass early, a `WARNING` that leaves the exit code alone. Each step runs
whatever the others did: a step that raises writes a `datasets_maintenance_failed` line naming it,
the rest still run, and the task exits 1. It reads
the runtime database settings, `DATASETS_SDMX_BASE_URL`, `UN_GRAPH_BASE_URL` and
`DATASETS_OPERATION_DEADLINE_SECONDS`, whose default is the API's settings.

`backfill-frame1 [--dry-run | --verify]` runs once per environment, before the serving frame1
decode cap (`DATASETS_FRAME1_DECODE_MAX_BYTES`) takes effect there. It selects every version with
a frame1 copy that no canonical copy outlives (`_exposed_frame1`): a pinned copy with no pinned
canonical copy, or a working copy, within retention or past it with its object still in the
bucket, with no pinned canonical copy and no working one stored at or after it. A read prefers a
canonical frame only while one serves, so each such copy would serve its frame1 document, and
meet the cap, once the canonical copies beside it expire. A version whose frame Presentation's
card load reads as a frame1 document but would refuse as a canonical frame, one of more than
250,000 rows (`dfo_apis.presentation.frames.admission.frame_refusal`), is left unconverted with one
`WARNING` `datasets_frame1_backfill_unpresentable` line, judged on the rows its record states or,
for a version stating none, the rows its document has, since the card load prefers a
canonical copy and would stop drawing the card. For each other version it reads the frame
from the most durable such copy (`store_errors.read_stored_frame`), stores it as the canonical
frame, checks the stored frame reads back as the same frame, and copies it to the pinned tier
when that copy is pinned, or renews a working canonical copy stored before it. In one
transaction it links the canonical frame under `render.CANONICAL_FRAME_RENDERING`, copies every
`artifact_reference` row linked to the frame1 file under the version to it, so the sweep counts the
canonical frame referenced exactly as the frame1 was, and records the frame's hash as the
version's `frame_sha256` when it has none. It prices each document's decode from its
recorded size before it reads it, against the job's one-holder ledger
(`DatasetsBuildSettings.single_holder_bytes`, 3,341 MiB at the defaults), so it converts the
documents past the serving cap that the cap exists to retire, and leaves one past that budget
unread as `unconvertible`. It then records the frame hash of every other
version recording none whose canonical frame a read could serve, such as one an earlier run
converted, reading the frame only when its Parquet footer counts no more rows than a decode
within the same budget has (`_job_decode_rows`). Last it records the
statistical variables of every version whose trace counts no observations, whose statistical variables no read recorded,
and whose stored frame a read could serve, reading that frame's `stat_var` column within the
same row bound (`analysis_roots.frame_stat_vars`), so an analysis read takes them from records
and never reads the frame for them. It skips every version `--verify` lists as unhashable or
unreadable, below, with the same `WARNING` line, since no run changes them. Each version commits
independently, so a run cut short resumes where it stopped, and a second run finds nothing to do.
It writes one `datasets_frame1_backfill_failed` line, with `step` `convert`, `hash` or
`stat_vars`, per version it cannot convert, hash or record and one `datasets_frame1_backfilled`
line with the converted, unconvertible, unpresentable, hashed, statistical variables recorded, unhashable,
statistical variables unreadable and failed counts, exits 1 when any version failed or is unconvertible, so exits 0 whenever the verify
would pass, and reads the settings `sweep` reads and the Datasets build settings.
`--dry-run` changes nothing and writes one `datasets_frame1_backfill_planned` line with the count
of the versions it would convert, in all and per exposure (`pinned`, `working`, `aged`), the
total, median, 90th-percentile and largest size of their frame1 copies, the count of those it
would leave unpresentable (`unpresentable`), the count of the others it would hash (`hashless`) and would leave unread as unhashable (`unhashable`), and of
the versions whose statistical variables it would read and record (`stat_vars_unrecorded`) and would leave
unread (`stat_vars_unreadable`), each as the verify counts it. `--verify` changes nothing, writes one `ERROR`
`datasets_frame1_backfill_unconverted`, `datasets_frame1_backfill_hashless` or
`datasets_frame1_backfill_stat_vars_unrecorded` line per version still selected that a run can
convert, hash or record, one `ERROR` `datasets_frame1_backfill_unconvertible` line per version
whose decode passes the job's budget, which no read can serve and which is repaired by hand,
one `WARNING` `datasets_frame1_backfill_unpresentable` line per version a run leaves
unconverted for the card load, one `WARNING` `datasets_frame1_backfill_unhashable` or
`datasets_frame1_backfill_stat_vars_unreadable` line per version a run cannot hash or record,
because no stored copy a read could serve has its object in its bucket (`object_missing`) or its
record states more rows than the decode budget permits (`past_decode_bound`), and one
`datasets_frame1_backfill_verified` line with the same counts, `unpresentable`, `unhashable`
and `stat_vars_unreadable`, and exits 1 when any version a run can convert, hash or record remains,
or any is unconvertible.

`settle` runs on every deploy, after the services move to the new image. Between the migration
job and the service move the previous image can still write a pin reference with the raw
shared secret, so `settle` repeats the statements of migration 0026 that turn the secret into
its label (`SETTLE_STATEMENTS`). Each touches only a pin principal that is neither a label nor
an open caller's `ip:`, `user:` or `conversation:` key, so a repeat run changes nothing, and the
table lock blocks concurrent pins until the transaction finishes. It runs the statements in one transaction, then writes one
`datasets_settled` line counting the pin references still with a raw secret, the version rows with no facts, and
the version rows whose output profile, in the column or the body, still names the party-kind
enrichment `kind`. Insert triggers repair the previous image's version rows, also for a request
an old revision finishes after this task: migration 0030's fills the facts of a row written with
only `immutable_body`, and migration 0033's renames the enrichment `party_kind`. The facts count
is therefore above 0 only for a row whose body has neither `prepared_at` nor
`input_content_versions`, which `settle` leaves as it is, and the enrichment count only when
0033's trigger is missing. When any count is above 0 the line has `ERROR` severity and the task
exits 1. It reads only the runtime database settings.

`rewrite-warnings` runs on every deploy run whose target image serves, after `settle`. It
rewrites the stored warnings that name refs in an old format
(`dfo_apis.stores.dataset_records.warning_formats.rewrite_old_formats`), in the column and the body, each from its
value. It scans `datasets.version_record` on every run, a page of rows per transaction, so
a failure keeps the pages committed before it, and the next run, which scans from the start,
finds only the rows still with an old format. It leaves the member sentences, which
`backfill-warnings` rewrites, and any list the rewrite cannot parse, which stays as stored. It
writes one `datasets_warnings_rewritten` line once its last page has committed, counting the
rows it rewrote (`rewritten_warning_rows`), which does not set any exit code; the rows still with an
old format are counted by `backfill-warnings`, which runs after it (`legacy_warning_refs`).
When a page fails, the line is at `ERROR` with the rows its committed pages rewrote, and the
task fails. It reads only the runtime database settings.

`backfill-descriptions` runs on every deploy, after the services move and the code index they
run is recorded. It first fills the `continuations` of every published frame's version row
with none, recorded before versions stored them or by the previous image until the services
move, oldest first, as a publish derives them (`run_backfill_continuations`), with one
`datasets_continuations_backfill_failed` `ERROR` line per version it cannot fill, tried again on
the next run, and one `datasets_continuations_backfilled` line counting the versions filled,
failed and left for the next run. It then writes a description record
with basis `backfill` for every dataset and frame version row that has none: those made before
records existed, those the previous image writes until the services move, and those whose
stored record, of this image's schema version or an earlier one, fails validation, which it
replaces (`description_store.insert_description`). Collection versions are skipped, since a
record names only a `spec_` or `ops_` version. Versions recorded last come first, so the previous image's versions, whose artefacts every tier still has, are
described before older ones that may fail for want of them. It reads each
version's stored facts, its observation-group statistics artefact while a tier has it, else its body's
inline statistics, an `ops_` version's stored frame, and the image's code index
(`dfo_data_tools.indexes.code_index.model.shared.get_index`). Status counts come from the statistics through the fold a mint
uses, and a version's period count is unknown without a known grain. An `ops_` version whose
frame no tier has gets a record whose observation-group facts are unknown. Each record is inserted with
`ON CONFLICT DO NOTHING`, so a valid record a mint or publish wrote first stands and a second
run writes nothing. Versions that collapse no other come first, so a multi-contributor collapse is
derived from its base version's record (`backfill_record`), and from none when its base has
no record. A stored warning code whose fact cannot be stated, a `withheld_by_registry` or
`un_system_unavailable` warning with no `unserved_entities` or a `withheld_by_registry`
one including no `withheld_members`, or a choice,
conversion gap or projection the trace has no step for, is left out of the record, which
serves its steps as a gap when the code was a step, with one
`datasets_description_backfill_warning_unstated` line naming the version and code. A version it
cannot backfill is skipped with one `ERROR` line `datasets_description_backfill_failed` naming
it, with the traceback and saying whether the failure was transient, and is tried again on
the next run (`run_backfill_descriptions` gives the rule). It starts no version once
`BACKFILL_DESCRIPTIONS_BUDGET` has passed, so the run ends before the Job's timeout and the next
run continues from the versions still without a record. The run ends with one
`datasets_descriptions_backfilled` line counting the versions written, failed permanently,
failed transiently and left for the next run. It exits 1 when the store is unreachable, or when
it read no version and at least one failed for a cause a retry clears (`_clears_on_retry`).
It reads the settings `sweep` reads.

`check-families` runs on every deploy run whose target image serves. It writes one
`datasets_families_checked` line with `unplaced`, the sources the origin catalogue has data for
that no family of the working identity taxonomy lists, and exits 1 when there is one
(`family_coverage`). `scripts/identity_taxonomy.py` adds them. It reads `ORIGIN_CATALOGUE_URI`
and opens no store.

`backfill-warnings [--dry-run]` runs on every deploy run whose target image serves, after
`rewrite-warnings`. It rewrites each stored
`coverage_below_scope` member sentence that names members by ref into the counts and member
fields a mint writes, in the `warnings` column and in `immutable_body`, each from its stored
value, reading each row's members from the graph (`warning_backfill`), one row per transaction,
starting none once `BACKFILL_DESCRIPTIONS_BUDGET` has passed. It writes one
`datasets_warning_backfill_failed` line per row it leaves, at `ERROR` when a later run can get
past the failure and at `WARNING` when the row is refused for good, and one
`datasets_warnings_backfilled` line with the counts and the version rows still with a
warning in any old format (`legacy_warning_refs`). It stops at a store outage
(`_clears_on_retry`), and exits 1 when a row failed transiently, lost the compare, was left or
failed with a defect, which the next run selects again until the code is fixed.
A row refused for good is refused again on every run from what it stores, so it is reported each
time and does not set any exit code, as `legacy_warning_refs` does. A count of those rows that fails or
runs past five sixths of the store's socket bound, 25 s by default, leaves `legacy_warning_refs`
null, puts the line at `ERROR` with `count_error`, and does not set any exit code, since the rows are
already written. `--dry-run` writes nothing, adds one `datasets_warning_backfill_row` line per
row, and compares its split with the stored one on rows a mint already split. When no row
matches it opens no release and builds no client. It reads the runtime database settings,
`DatasetsSettings`, `DATASETS_GRAPH_TOKEN`, `DATASETS_SDMX_TIMEOUT_SECONDS`, the served graph
release and `ORIGIN_CATALOGUE_URI`.

`backfill-frame-summed` runs by hand once the deploy that applies migration 0038 has moved the
services to the new image, since the previous image records derived rows without `frame_summed`
until then. A later run is safe and fills any row the previous image wrote after an earlier one.
It fills `frame_summed` on each derived version row recorded without it whose record cannot say
what its frame has (`recorded_rendering.own_frame_mode`): a party-totals cut minted with a
groupby, which otherwise renders from its base frame alone. It reads the base version's stored
frame from any tier with its bytes, cuts it as the version's trace recorded
(`party_totals_left_out`, an entry without a `provenance` cutting its parties from the rows of
every dataset, `PartyTotalsCut.of_trace_entries`) and hashes the cut frame. A frame matches the version's recorded frame when its hash
equals the version's `frame_sha256`, or when the version minted from that hash
(`mint_version_from_digest`) is the row's `content_version`, which a derived version mints from
its frame hash alone, so a row recorded before versions stored the hash matches too. A match with the cut frame sets `frame_summed` false. Otherwise it collapses the cut frame by
each groupby the version's files record, under the served graph release's code index, and a
match with the collapsed frame sets it true. A row whose base frame no tier has, or which
neither frame matches, as after a code index change, stays NULL. Rows are read
`FRAME_SUMMED_PAGE` at a time, and the update matches rows with `frame_summed IS NULL`, so no
run changes a value already set. It writes one `datasets_frame_summed_backfill_failed` `ERROR`
line per version that fails and one `datasets_frame_summed_backfilled` line counting each
`FrameSummedOutcome` and the failures, exits 1 when any version failed, and reads the settings
`sweep` reads. No deploy runs it, since a row that stays NULL would be read and cut again on
every deploy.

`backfill-party-kind-coverage [--dry-run]` runs by hand once per environment after the services
move to an image whose output profile counts a party in `party_kind` coverage where every
layout fills its cells (`dfo_data_tools.materialise.output.profile`), with `--dry-run` first. A profile minted before
counted a party read for no dataset and on any axis, so the options document can misstate a
party column's kind coverage. For each version row with an output profile it reads the
version's stored frame from any tier with its bytes and counts each role column's
`party_kind` coverage again with the mint's fold under the served graph release's code index
(`profile.with_party_kind_coverage`). A row whose count differs gets the new count in its
`output_profile` column and in the `output_profile` of its `immutable_body`, written under the
version's link lock (`version_store.lock_version_links`) and only over the profile it was
counted from. The body's other keys and every other entry keep their place and value, and a new
entry takes its place by the profile's role columns. A missing ref is named by a label the
profile already lists, since the task reads no graph. A row whose frame no tier has stays as
it is. A second run changes nothing. It writes one `datasets_party_kind_backfill_failed`
`ERROR` line per version that fails and one `datasets_party_kind_backfilled` line counting each
`PartyKindOutcome`, the failures and whether it was a dry run, exits 1 when any version failed,
and reads the settings `sweep` reads. `--dry-run` reads and counts but writes nothing.

`backfill-reporters-combined [--dry-run]` runs by hand once per environment after the services
move to an image whose mint stores `reporters_combined`, with `--dry-run` first, and again after
a release that changes which datasets are declared `members_report_overlapping_accounts`. A
version minted before then states no `reporters_combined` warning, and a read serves the
warnings a version stores, so until the task runs its manifest and description state none. It
selects each raw version row whose warnings have `reporters_combined`, to count again under the
current policy, or no reporter warning and whose stored output profile counts two or more
`reporting_organisation` cells (`ColumnProfile.distinct`, which counts a null cell as a value),
so most rows are passed over with no read. A row with `reporters_summed` is never selected. Its verdict is the count of the
members of the served graph release's overlap policy that the `reporting_organisation` column of
its stored frame names, read for that column alone from any tier with its bytes
(`store_errors.stored_frame_distinct`), by the rule a mint counts by
(`reporter_counts.FramedReporters`, `named_reporters`). A party-totals cut folds nothing and
keeps every reporter cell, so a derived version recorded as one is counted as a raw version is.
A version recorded as a collapse (`frame_summed`) is never selected, and one recorded without
`frame_summed` whose record indicates it is a collapse, or cannot say, is left with no frame read and
counted under `derived_left`: a collapse's stored frame nulls the reporter cell of a total
adding two reporters, so it cannot give the verdict its mint stores, and a collapse whose stored
warnings have no reporter verdict states none until it is minted again. A row whose verdict
differs from its reporter warning gets the verdict in its place, added, restated or removed, in
its `warnings` column and in the `warnings` of its `immutable_body`, each written only over the
value it was read with, a NULL column read as no warning. A row whose frame no tier has, or
whose decode passes the job's one-holder ledger (`_job_budget_bytes`), judged on its recorded
rows, else its stored size before the fetch and its Parquet row count after it, or its frame1
document's size, before any cell is decoded, is left as it is with one `WARNING`
`datasets_reporters_combined_backfill_left` line naming the outcome. A row written states its
verdict, so a second run changes nothing. It writes one `datasets_reporters_combined_backfill_row`
line per row it changes, one `datasets_reporters_combined_backfill_failed` `ERROR` line per
version that fails, and one `datasets_reporters_combined_backfilled` line counting each
`ReportersCombinedOutcome`, `derived_left` among them, the failures and whether it was a dry
run, exits 1 when any version failed, and reads the settings `sweep` reads and the Datasets
build settings. `--dry-run` reads and counts but writes nothing. Run it as
`backfill-within-sets` is run below, with `--args=backfill-reporters-combined,--dry-run` and then
`--args=backfill-reporters-combined`, dev first.

`backfill-within-sets [--apply]` runs by hand once per environment, after a deploy of this
image has run `backfill-descriptions`. A record written before `DimensionFacts.within_set` treats a dimension restricted
to a set as open, so its title leaves the set out ("Gross ODA" where a fresh mint says "Gross ODA for
health and education"), and a computed version naming it as an input reads "X as a share of X".
The task selects every `spec_` record whose stored definition binds a slot to a set of two or
more codes while the record's dimension of that slot has neither `within` nor `within_set`
(`run_backfill_within_sets`), and writes one `datasets_within_set_backfill_planned` line per
record with its old and new titles and one `datasets_within_sets_backfilled` line with the
counts. Without `--apply` it writes nothing to the store. With it each line is
`datasets_within_set_backfill_filled` and the set is filled through `fill_late_fields` with
basis `backfill`, so a second run selects nothing. Titles and computed versions' descriptions
are composed on read, so they change once the record does. A card revision keeps the
description it was issued with. A Presentation instance that cached the frame keeps the old
record until it restarts. It exits 1 when any record failed, and reads the runtime database
settings and the served graph release's code index, as `backfill-descriptions` does.

To run it, execute the environment's maintenance job as the deploy workflow does, with the
`JOB_DATASETS_MAINTENANCE`, `REGION` and `PROJECT_ID` variables of the repository's `dev` or
production GitHub environment (`northamerica-northeast1` and `dev-fin-observatory` in dev,
`europe-west1` in production), once the job runs this image. The dry run:

    gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" \
      --project="$PROJECT_ID" --args=backfill-within-sets --wait

then read the `datasets_within_set_backfill_planned` lines in the execution's logs. The apply
is the same command with `--args=backfill-within-sets,--apply`, and a dry run after it reports
`selected=0`. Run dev first and compare its titles before prod.

`remint-card-descriptions [--apply]` runs by hand once per environment, after
`backfill-within-sets --apply` and a restart of the Presentation service. A card revision stores
the description it was issued with, so a card drawn from a record that lacked its set keeps the
old words: a title without the set, and "X as a share of X" in the `sources` labels, `cite.text`
and step text of a card drawn from a computed version over such a record. A Presentation
instance that cached a frame before the fill keeps composing new cards from the old record
until it restarts. The task selects each component whose head revision includes a description
and whose frame's version record, or one of the input records a computed version's record
names (`frame_store.input_versions`), has a set the backfill filled
(`DimensionFacts.within_set`, basis `backfill`), as `run_remint_card_descriptions` reads it. It reads no
time, so a card written from a cached record after the fill is selected too. It revises each
through the write path an owner's revise takes, with an empty patch and no write token
(`dfo_data_tools.assembler.pipeline.write.remint_component`), so the description is composed again from today's
records by the one description builder. A card already worded from today's records comes out
unchanged in everything a reader sees and writes nothing (`presentation_card_remint_unchanged`).
Without `--apply` each revision is minted in the write transaction and not appended, and each
card that would change gets one `presentation_card_remint_planned` line with its component id,
head revision, old and new `title`, `cite.text` and `about.measure.label`, and `changed`, the
payload members the revision changes (`dfo_data_tools.assembler.pipeline.write.changed_members`). An empty
`changed` means the payload is equal and the revision changes the stored intent or the observation-group
coordinates. With `--apply`
each line is `presentation_card_reminted` and names the new revision. A card in a composition
moves the composition's head with it, as any revise does. Older revisions keep their
descriptions, and a snapshot share keeps the frozen copy it took. A card whose v2 component is
withdrawn, as a takedown leaves it, is skipped (`presentation_card_remint_skipped`). One
`presentation_card_descriptions_reminted` line includes the counts, and the task exits 1 when
any card failed.

It reads both stores' runtime database settings, the served graph release and the origin
catalogue, and loads each selected card's frame as the Presentation service does
(`dfo_apis.presentation.reads.live.build_live_frame_store`), so it also needs the service's
`DATASETS_GRAPH_BASE_URL`, `DATASETS_SDMX_BASE_URL` and `ORIGIN_CATALOGUE_URI`, which the job
does not set. To run it:

1. Apply `backfill-within-sets`, then restart the Presentation service, so no instance composes
   from a record cached before the fill.
2. Run the dry run, passing the three settings with the values the apis service includes:

       gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" \
         --project="$PROJECT_ID" --args=remint-card-descriptions --wait \
         --update-env-vars="DATASETS_GRAPH_BASE_URL=$GRAPH,DATASETS_SDMX_BASE_URL=$SDMX,ORIGIN_CATALOGUE_URI=$CATALOGUE"

   and read the `presentation_card_remint_planned` lines.
3. Apply with the same command and `--args=remint-card-descriptions,--apply`.
4. Run the dry run again. It succeeds with `revised=0`. `selected` stays above zero,
   since every card over a filled record is selected and the revised ones are now no-ops.

Run dev first and compare its lines before prod.

`remint-card-descriptions --all [--apply]` selects every component whose head revision includes
a description, reading no record. Run it after a release that raises
`dfo_data_tools.description.words.vocabulary.COMPOSER_VERSION`, since a stored revision keeps the words it was issued
with until it is revised: once the new image serves the Presentation service, run steps 2 to 4
with `--args=remint-card-descriptions,--all` and then `--args=remint-card-descriptions,--all,--apply`.
A card the change leaves as it was writes nothing, so the second dry run reports `revised=0`
with `selected` equal to the number of described cards. Without `--all` the task keeps the
backfill selection above.

`diff-recipes --report PATH` runs by hand against an environment to check the analysis runner
against its stored frames. It computes every recipe in `datasets.frame_recipe` again on its root versions through
the analysis runner (`recipe_replay.replay_recipe`) and compares the result frame's `cv_` and
output digest with the stored frame's. It writes nothing to any store: roots are read only where
their version already has the frame or file (`recipe_replay.StoredRootSource`), nothing renders,
and nothing is published, pinned or recorded. Each recipe's stored frame, roots and computed
frame are read inside one reservation of the job's budget, the one-holder ledger it sizes from
its instance (`_job_budget_bytes`, `DatasetsBuildSettings.single_holder_bytes`, 3,341 MiB
at the defaults), through `_frame_permit`, and `record-recipe-golden` reads each case inside
one too. The task uses a separate ledger that admits one holder, and the task replays one recipe
at a time, so the reservation never waits: the task has one recipe's frames at a time
because it is serial. Every frame1 document it reads, the stored frame's and each root's, is
bounded by the largest one whose decode fits that budget (`config.frame1_decode_fitting`), so
a document past the serving decode cap still replays.
It writes one JSON line per recipe that is not
equal to `PATH` (default `recipe-diff.jsonl`), each `{spec_id, content_version, family, outcome,
read_options_roots, stored, computed, detail}`, and one `datasets_recipes_diffed` line with
the count of each outcome (`equal`, `rendering_unproven`, `differs`, `roots_unreadable`,
`over_ceiling`, `over_job_budget`, `frame_unreadable`, `unavailable`, as `recipe_replay`
defines them) per family (`compare`, `sum_of`, `other`) and in total, and in
`read_options_recipes` per outcome the recipes with a root whose `options`
`normalise-recipes` rewrote, which the replay reads by the `read_options` the sweep recorded,
the file its stored frame was computed from. It exits 1 when any recipe differs or could not be
computed now (`unavailable`: a store failure, backpressure or another failure a rerun can get
past), with that line at `ERROR` severity. A recipe past the job budget (`over_job_budget`, its
`detail` naming the bytes priced and the budget) fails every run alike, so it is counted and
fails nothing: with no failure the line is at `WARNING` severity while that count is above 0.
Read the count after each run. It reads the settings `sweep` reads and the Datasets build
settings.

`record-recipe-golden --out DIR [--limit N] [--max-bytes B] [--origin NAME]` writes up to `N`
(default 50) recipes whose roots and stored frame it can read, with those frames, into `DIR`, one
case directory each labelled `NAME` (default `dfo-dev`) (`recipe_golden.record_case`), skipping
a recipe whose frames together pass `B` bytes (default 2,000,000), one whose frame, roots or
root frames are missing from storage, and one whose roots pass the root-row cap or have a frame1
document past the decode bound. It reads the stores as `diff-recipes` does and writes only
under `DIR`, one `datasets_recipe_golden_skipped` line per recipe skipped past a bound, naming
its `spec_id`, `content_version` and `ceiling_kind`, and one `datasets_recipe_golden_recorded`
line counting the cases written and skipped, and the skipped by reason
(`recipe_golden.CaseOutcome`).

`normalise-recipes --runner-since INSTANT [--dry-run] [--survey] [--basis
SPEC_ID@CONTENT_VERSION[:PIN]=BASIS]... [--shared SPEC_ID@CONTENT_VERSION=true|false]...
[--accept SPEC_ID@CONTENT_VERSION]... [--allow-moved-periods]` runs by hand, once per
environment around the data-mcp release that reads a recipe's `schema_version`, with
`--dry-run` first (`deploy/README.md` gives the order).
It brings each row of `datasets.frame_recipe` whose recipe states `schema_version` 1, superseded
or not, to the canonical form `recipe_store.RECIPE_FORM` names, recomputes its
`normal_form_hash` and `replay_key` as the analysis route does, and writes the row with
`schema_version` 2, all in one Datasets transaction. A row already at 2 is not read. A row it
cannot bring to that form stays at 1, whole, as does one whose rewritten body would pass
`publish_models.MAX_RECIPE_BYTES`, the bound every other recipe write keeps (`over_size`). The row's columns have a derived frame's identity:
the render door compares them (`dfo_apis.presentation.doors.render`), card revisions record no
derived frame's hash, and a cached analysis answer naming other hashes is a miss that the next
request computes again (`analysis.stored_answer`). The run writes nothing in the Presentation
database. `INSTANT` is when the analysis route first wrote a recipe in the environment, with its
UTC offset. `--survey` reads instead and writes one `datasets_recipes_surveyed` line: the rows
and those at version 2, the newest `recorded_at` of a row with a root copied from a data-mcp
mint record (it includes `stat_var_count`), and how many rows with no such root were recorded
before `INSTANT`.

The rewrite judges each root copied from a data-mcp mint record that includes no
`rendering_shared`, from its options as stored, and writes the decision on it. The decision is
true on a root `_rendering_shared` finds and false on any other copy, a root whose version's
definition pins one `StatVar` among them, since every version of its spec has that `StatVar`
alone. A root that includes the member is not judged again. A root is marked true when its count
is not two or more, its dataset version is raw and has fewer than two contributing statistical variables by
its trace (`analysis_roots.recorded_contributors`) or cannot be read, and its frame pair does
not name its groupby (`_names_its_groupby`). Before data-mcp named a groupby in a pair, a summed
and an unsummed request over a version one `StatVar` contributes to reached one pair, and the
recipe copied the first request's record. Data-mcp's replay refuses a root marked true. A
version whose trace counts no observations marks its roots true: only its stored frame, which
the task does not read, names its contributors, and marking is the safe direction. A root the
runner recorded states its rendering and is never judged. The mark describes the root's reading,
which the normal form does not read, so it moves no hash.

It rewrites a root's request and leaves its reading as stored. The request is its `options`,
which the normal form reads with the dataset's `spec_id` and which a refresh mints from. The
reading is the `dataset` version, `frame`, any `enrichment_stamp` and `artifact_digest`: the
file the stored frame was computed from, which only a mint reads again. A root whose `options`
it rewrites gains `read_options` (`root_options.READ_OPTIONS`), the options it found, part of
its reading and read by no hash, so `diff-recipes` and `record-recipe-golden` still locate the
file its stored frame was computed from. A root already with `read_options` keeps them. A
restore puts back the body the run found, which has none. A root stating a `scope`
other than `{}` has it cleared to `{}`, as the runner records a root, only where the scope is a
fixed point of the root's spec: the registered definition of its `dataset.spec_id`, with the
scope applied as a mint applies it (`surgery.apply_scope_surgery`), hashes to that `spec_id`
again, so the spec identifies the scoped identity data-mcp served and the runner, which reads a root
by its dataset alone, reads the rows the scope kept. Any other scoped root, and one whose spec
is not registered, leaves its row as `scope_unverified`. The normal form reads a root's
`spec_id` and `options` alone, so clearing moves no hash. A root whose `options.columns` have
the legacy `kind` token, which the mint door refuses as `column_unknown`, gets the party kind,
class and whole columns in its place when the roles in its version's stored coverage include
a flow party role, a role on a flow axis as the mint door reads it
(`dfo_data_tools.materialise.reads.enrichment.is_party_role`), `origin` and `destination` among them, and none
otherwise. A flow root copied from a data-mcp mint record, one whose version has such a role,
gets the request data-mcp's former replay sent for it
(`data_mcp.frame_materialisation.replayed_mint_options`), since data-mcp replays recorded root
options as they are. That replay widened every flow root whatever its selection: a root keeps
its other columns and gains the type column of each flow party role its version has and the
three kind columns where it lacks them, a label-only selection and one recorded with no columns
alike, and a party-totals cut asking for kinds alone reads the three kind columns. That replay
added both `financingProvider_type` and `financingRecipient_type` even if the version had only
one role. That version then refused the other role's column as `column_unknown`, so the task adds
the sides the version has. Without the kind columns the runner's pooling verbs refuse
`place_levels_mixed`. A flow request that already has those columns stays as recorded. A root
on any other version keeps its columns, `kind` aside, where that replay added the kind columns
its frame cannot have. A root whose version cannot say its roles is rewritten as any other root
when its rewrite is the same on every role set it may use: no flow side, or any of the flow
party roles the mint door admits, the axis labels and every graph role the spec kit places on an
axis. Each root's options are then written as the analysis route writes a request
(`root_options.stated_options`): the frame-layout file stated where the options, left out,
`null` or `{}` included, leave a member of it out, columns sorted, listed once and dropped when
empty, and `groupby.by` sorted, every other member of options the route's request cannot say
kept as stored.

Roots that are then one root, alike in the members the route records, the options their frames
were read with and the file a copied root names (`recipe_store.root_merge_key`), so that every
file a read of either locates is still located, are made one, numbered by the first of them
(`recipe_store.merged_recipe`), as the analysis route merges them before it numbers a tree
(`analysis.merged_roots`). The merge moves the replay key, and the normal form too where an
anchor root list named two merged roots. A row at schema version 2 that lists one root twice is
left as it is. A run of its tree writes the merged recipe, which
`recipe_store.names_same_recipe` reads as the same recipe, so the run answers the stored row.

Every tree is rewritten to the canonical form the analysis route stores
(`recipe_store.canonical_recipe`): its `anchor_roots` on its top node alone, each `{"frame",
"root"}`, and its roots numbered as the route numbers them. A top node naming `anchor_roots`
keeps them. Otherwise the top node takes, along each rolling path, the anchor roots of the
nearest node below it that names them, else that path's rolling roots
(`dfo_analysis_engine.spec.rolling.anchor_roots_of`), and every inner `anchor_roots` is removed. A
tree over a derived root the route stored with that root's anchor roots on its node is hoisted
(`anchors_hoisted`), and where the roots its period is taken over change from the union the
engine read before (`periods_moved`), the stored frame was computed under another period: an
exact read of it (`latest: false`) refuses `rolling_anchor_unresolved` with detail
`literal_differs`, and a refresh on newer data computes the new period under a new pair. Both
follow from the engine's per-path rule whether or not the task has run, so a run counting any,
dry or real, stops before it writes with a `datasets_recipes_normalise_refused` line unless
`--allow-moved-periods` is given.

A unit an op-spec pins in `unit`, `left_unit`, `right_unit`, `numerator_unit` or
`denominator_unit` (`recipe_store.PIN_SLOTS`) with a constant-price side and no basis gets the
basis of the roots feeding that parameter: `left_unit` and `numerator_unit` the roots under
`frame_ref`, `right_unit` those under `right_frame_ref`, `denominator_unit` those under
`denominator_frame_ref`, each of the last two the roots under `frame_ref` when its slot is
unset, and `unit` every root under the op-spec. Each side of a composed unit takes that basis. A
root's basis is the one its mint deflated each observation group on, from the recipe and declared roles its
version stores per observation group (`dfo_apis.datasets.versions.manifests.manifest.stored_series_conversions`,
`dfo_data_tools.materialise.rates.recipes.deflation_basis`). Such a pin equals no rebuilt root's cell, so without the
basis the recipe refuses `unit_not_present` and its frame stops refreshing. The run reads every
root feeding a pin. Where the readable roots give several bases, or none, or a root's version
cannot tell, the pin is undetermined and its candidates are the bases its readable roots
deflated on, or every basis when they give none. A pin is named by its parameter, or where the
tree pins that parameter on several op-specs, by the parameter and the input slots from the top
node to its op-spec (`_pin_names`). `--basis SPEC_ID@CONTENT_VERSION:PIN=BASIS` gives one pin
one of its candidates, and `--basis SPEC_ID@CONTENT_VERSION=BASIS` gives the row's undetermined
pins one basis when it is a candidate of every one. `--shared` settles a `count_unrecorded` row:
it writes the mark given as `rendering_shared` on each of the row's roots, which the rewrite
then takes as copies of data-mcp mint records, and the summary counts the rows in
`shared_applied`. A root with `stat_var_count` or a `rendering_shared` mark is such a copy,
and a root the runner recorded includes neither. A flag naming a pair that has no version 1 row
(`pair_not_held`), a pair or a pin flags name twice, or a pair a `--basis` names both whole and
by pin (`pair_repeated`), a row the rewrite cannot read (`recipe_unreadable`), a `--basis`
naming a pin the recipe does not include (`pin_not_held`), one whose pins need none
(`basis_unneeded`), one outside its pin's candidates or, pair-wide, outside every undetermined
pin's (`basis_not_candidate`), or a `--shared` for a row that is no `count_unrecorded` row
(`shared_unneeded`) stops the run before it writes, with one
`datasets_recipes_normalise_refused` line listing each `--basis` in `bases_refused` and each
`--shared` in `shared_refused` (`FlagRefusal`).

`--accept SPEC_ID@CONTENT_VERSION` records the owner's acceptance that a row never replays. On a
row the run leaves at version 1 it writes the top-level member `frozen`
(`recipe_store.FROZEN_MARK`), with the row's first skip reason, in the same transaction; the
hashes read no such member and `schema_version` stays 1, so the row's columns stand. The row's
verdict is then frozen (`replay_verdict.FrozenReason.ACCEPTED`): the analysis route refuses to
compute it again with `recipe_frozen`, and the run's exit status leaves it out. The mark ends
every later analysis on the cards drawing the row's frame, so the row's skip line names
`card_heads`, the components whose head revision draws it, and `share_slots`, the slots of live
shares' latest revisions naming it, read from the Presentation database before the transaction
opens, each null when that database cannot answer. Every later run
still tries the row, and one that brings it to the canonical form, as once a `--basis` settles
its pin, writes version 2 without the mark. An `--accept` naming a pair that has no version 1
row, such as a version 2 row (`pair_not_held`), or a pair named twice (`pair_repeated`), stops
the run before it writes, listed in `accepts_refused` on the same refused line, and the task
exits 2. The accepts are judged once the run's write set is settled, so a row it planned to
write but left, as `replay_key_held`, takes its mark, and one naming a row it wrote
(`row_normalised`) rolls the whole transaction back, so the run writes nothing, with the same
line and exit status. `--survey` beside an `--accept`, which it would not apply, refuses each
as `survey_reads` on that line and exits 2.

The run reads the rows and every version record the rewrites read, then opens its transaction
and locks each row it would write. A row it finds at version 2 by then was written by another
run, and the run rolls back and stops with `swept_elsewhere`. A live row whose new replay key
another live row has is written beside a holder at version 2 that stores the same recipe and
gives its hashes, and retired (`superseded_at`), counted as `superseded`; it waits while the
holder is a version 1 row the run has still to write, and the run passes over the waiting rows
until a pass changes nothing. A superseded row claims no key, since the key's unique index
covers live rows alone. Each row is written under a savepoint: a live row the route stores after
the holder check, taking the same key, trips that index, and the run rolls back that row's write
alone and lists it as `replay_key_held` naming the row that took the key. A row is left at
version 1 for each reason that applies (`RecipeSkip`), counted under the first in this order:
`rolling_entry_invalid`, a stored tree whose rolling entries do not parse
(`dfo_analysis_engine.spec.recipe.check_rolling_entries`), the one reason such a row takes, naming
where in `at`; `unreproducible`, its stored hashes not reproduced by its recipe; `count_unrecorded`, a row
recorded before `INSTANT` whose roots have no `stat_var_count`, a data-mcp row from before the
count whose copies cannot be judged; `root_unresolved`, a root whose rewrite needs its version's
roles that it cannot rewrite (`RootCause`: `roles_unread` or `rendering_unparsed`);
`scope_unverified`, a root whose scope the run cannot clear; `anchor_undetermined`, a rolling
tree whose rolling roots the engine refuses; `basis_undetermined`, a pin no `--basis` settles
(`BasisCause`); `form_unreached`, a rewrite that still falls short of the canonical form
(`recipe_store.form_faults`), or a stored recipe the rewrite cannot read, such as a tree naming
a root index past its `roots` (`root_options.UNREADABLE_BODY`), which the run lists with the
class of what reading it raised in `error` and passes over; and `replay_key_held`, its new key
claimed by an incompatible live row or a row still waiting when a pass changes
nothing. Each such row gets one `datasets_recipe_normalise_skipped` line naming its `spec_id` and
`content_version`, `reason`, every reason in `reasons`, what settles it in `settle`, its
`verdict` as the run
leaves it (`replay_verdict`: `settleable`, or `frozen` with the reason in `frozen`), the
owner's mark in `accepted`, whichever rule its verdict follows, and the detail: `holder`, `unresolved_roots`, `unverified_scopes`,
`anchor_cause`, `pins`, each undetermined pin with its `pin` name, the `roots` feeding it, the
`unread_roots` whose version cannot tell, its `cause` and the `candidate_bases` a `--basis` may
give it, `faults`, `error` and `at`, with `replay_key` where the rewrite computes one. A row a reason
leaves does not take any `rendering_shared` mark either, so it is judged in the run that writes it.

It writes one `datasets_recipes_normalised` line: `recipes`, the rows read at version 1, and
each under one outcome, `normalised`, `superseded`, `unchanged` (the rewrite leaves its tree and
roots but for the marks) or a skip reason, so those counts add up to `recipes`; `current`, the
rows already at version 2; over the rows written, `kind_roots` and `kind_recipes`,
`widened_roots` and `widened_recipes` (the roots a flow root's legacy request gives the flow
enrichment other than for `kind`), `anchor_recipes`, `anchors_hoisted`, `judged_roots`,
`shared_roots`, `bases_applied` and `shared_applied`; the rows written with a root marked
true, which data-mcp's replay refuses (`frozen_recipes`), the cards whose latest revision draws
one (`frozen_cards`) and every revision drawing one (`frozen_revisions`), read from the
Presentation database by frame pair (`dfo_apis.presentation.store.revisions.count_drawing_cards`) before the
Datasets transaction opens, and null, with the class of the failure in `presentation_error`,
when that database cannot answer. `periods_moved` and `periods_moved_skipped`. Over the rows it
leaves, `left_settleable`, `left_frozen` and `accepted`, those with the owner's mark as the
run leaves them, written by it for an `--accept` or by an earlier run, and
`accepted_card_heads` and `accepted_share_slots`, the card heads and live share slots drawing
the rows this run marked, null when the Presentation database cannot answer; and `run_id`, the
run's id, null on a dry run. It exits 1 when it leaves any `settleable` row, one an operator may
still settle, and 0 when every row it leaves is frozen: a root the runner does not read, a root
marked `rendering_shared`, a body the runner cannot walk, or the owner's mark.
In the savepoint of each rewrite, an `--accept` mark included, the run writes the row's
pre-image to `datasets.frame_recipe_preimage`: the run's `run_id` and `run_at`, the pair, the
`schema_version` the old body states, the old body, hashes and `superseded_at` copied from the
row, and the columns the rewrite writes, under `swept_`. A rolled-back rewrite leaves the store unchanged. It writes no
pre-image, nor does a transaction that fails. `--dry-run` runs the same statements in one
transaction over a temporary copy of the rows the run reads, locking no stored row, and rolls it
back, so its lines are the real run's, its pre-images go with it, and a second real run reads
only the rows the first left. `diff-recipes` replays a recipe whose root options it rewrote,
`kind` included, on the files its roots' `read_options` name, those its stored frame was
computed from, and reports it as `roots_unreadable` once its version does not have one.
Once a pin includes `deflation_basis`, an image from before the basis refuses the recipe, since
its frame grammar knows no such member. It reads the runtime database settings of both stores.

`rekey-left-out-recipes [--dry-run]` runs by hand in each environment once every apis and worker
instance is on an image whose replay keys hash what each `leave_out` name covered
(`dfo_analysis_engine.spec.recipe.left_out_coverage`), with `--dry-run` first. A row stored under
the key without that coverage refuses a repeat write of its pair (`RecipeDiverges`). The task
reads every `datasets.frame_recipe` row at `schema_version` 2 and, for each whose tree leaves
members out, rewrites `replay_key`, in the column and the body, only where the body gives the
stored `normal_form_hash` and, without the coverage, the stored `replay_key`. A row under its
present key counts as `current`. A row whose new key a live row of the same recipe holds is
rewritten and retired (`superseded`). It leaves any other row, as `unreproducible` or
`replay_key_held`, with one `datasets_recipe_rekey_skipped` line. Every rewrite writes its row's
pre-image as `normalise-recipes` does, so `restore-recipes` undoes the run. It writes one
`datasets_recipes_rekeyed` line with `recipes`, the version 2 rows read, `leaving_out`, those
that leave members out, the count of each outcome, and `run_id`, null on a dry run, and exits 1
when it leaves any row. A version 2 row it cannot read, or one that changes under the run, stops
it with one `datasets_recipes_rekey_refused` line, nothing written and exit 1. `--dry-run` runs
the same statements over a temporary copy, as `normalise-recipes --dry-run` does. A second run
rewrites only rows an older image stored since. A rollback to such an image needs each run
restored first, and the next roll forward needs the task again (`deploy/README.md`). It reads the
runtime database settings.

`restore-recipes --run RUN_ID [--pair SPEC_ID@CONTENT_VERSION] [--force]` runs by hand to undo
a `normalise-recipes` or `rekey-left-out-recipes` run, every row it rewrote or marked for an `--accept`, or the one row
`--pair` names, in one Datasets transaction. It locks each row and puts back the `recipe`,
`normal_form_hash`, `replay_key` and `superseded_at` the run found, copied in the database from
the pre-image, so the row and its hashes are byte for byte the ones the run read. It restores a
row whose live columns are the ones the run wrote, leaves one already with the ones it found
(`already_restored`), so a second restore changes nothing, and refuses any other row as
`changed_since_run` unless `--force` is given, which restores it too (`forced`). A row whose
old replay key another live row has is tried again after the rest, pass after pass while a
pass restores a row, so a key the run moved from one row to another goes back whatever order
the rows come in; a row still blocked when a pass restores none, its key stored by a row outside
the run or by a row waiting on it in turn, is refused as `replay_key_held` naming the holder.
It writes one `datasets_recipe_restore_row_refused` line per refused row and one
`datasets_recipes_restored` line counting `preimages`, `restored`, `forced`, `already_restored`
and `refused`, and exits 1 when it refuses any row. A run id and pair with no pre-image get
one `datasets_recipes_restore_no_preimage` line (`preimage_not_held`) and exit 1. It undoes the
sweep's rewrites and accept marks only: a row the analysis route wrote at version 2 has no
pre-image and keeps version 2, so once the route has written one, no restore lets data-mcp or
the dfo-ai harness roll back below the release that replays version 2. It reads the runtime
database settings `sweep` reads.

`list-frame-references [--accept SPEC_ID@CONTENT_VERSION=DISPOSITION]... [--out PATH]` runs by
hand, around `normalise-recipes` (`deploy/README.md` gives the two points). It reads both
runtime databases and writes neither. It lists every live reference to a frame pair, reading
the Presentation database in one REPEATABLE READ transaction so the list is one instant's:
each card's latest revision
drawing one (`stored_intent -> 'frame_ref'`, `dfo_apis.presentation.store.revisions.frame_heads`), and each
slot naming one in the latest revision of each share whose mode is `live` and that is not taken
down (`share_slot`, `dfo_apis.presentation.store.shares.live_share_frames`). It gives each reference the
first disposition that applies, in this order (`FrameReferenceDisposition`, judged by
`frame_disposition`), permanent ones before settleable ones. A pair is derived when its
`spec_id` starts `ops_`, the prefix of an op-spec hash id, and its stored recipe takes a verdict
(`replay_verdict`); any other pair is a dataset's, served with no recipe. Whether the card load
reads a pair's stored frame now is the load's rule
(`dfo_apis.presentation.frames.locate.drawable_frame`), for both kinds. `artifact_missing` is a pair
nothing restores: no version row has a dataset pair, it or its base version is revoked under
its id or a served id bound to it, its id is quarantined, or the load refuses its frame and its
recipe is `Frozen`. `recipe_missing` is a derived pair apis has no recipe for, and may have no
version of, which a publish from the bucket restores both of.
`recipe_frozen` is a derived pair whose frame loads and whose recipe is `Frozen`, so its card
keeps that frame. `recipe_unmigrated` is a derived pair whose recipe is `Settleable`, which
`normalise-recipes` may still settle. `artifact_expired` is a pair whose frame the load refuses
now, as past working retention, and that a refresh restores: a dataset refresh renders it again
and a derived replay computes it again. Every other pair is `served`. A frame the load's rule finds
loads only once a metadata read finds its object in its bucket, which downloads nothing, so a
link whose object the bucket deleted counts as a frame the load refuses. The run closes the
Presentation snapshot before it judges any pair, so the transaction waits on no dataset store
or Cloud Storage read. It judges each distinct pair once, and reads each distinct object once,
`DATASETS_FRAME_REFERENCE_OBJECT_CHECKS` reads at a time (default 16).

It writes one JSON line per reference to stdout, to a new local file `PATH` names, or to a new
object a `gs://bucket/object` `PATH` names, with exactly the keys `kind` (`card` or `share`),
`id`, `revision`, `slot` (shares alone), `spec_id`, `content_version` and `disposition`, then
one `{"totals": {...}, "references": N}` line counting every disposition, zeros included. The
run writes each reference to a scratch file as it reads it, writes the lines in that order to a
second scratch file once every pair is judged, and copies that file to the target, so a failed
run writes nothing there and memory grows with the distinct pairs, not the list. One `datasets_frame_references_listed` line goes
to stderr with the counts, the accepts that matched a reference in `accepted` and those that
matched none in `accepts_unmatched`. It exits 0 when every reference is `served` or accepted,
and 1 otherwise. An `--accept` names one pair and the one disposition the owner accepted it in,
so it covers every reference drawing that pair while the pair takes that disposition, and a
pair that takes another, or any other pair, fails the run. An acceptance names the pair, not
the card, so a card the owner edits after accepting keeps its acceptance while it draws the
same pair in the same state. It exits 2 on any failure, with one
`datasets_maintenance_failed` line on stderr with `error_type`, the exception class, and the
traceback: an `--accept` not of the form `SPEC_ID@CONTENT_VERSION=DISPOSITION`, naming
`served` or naming a pair twice, a `PATH` naming an existing file or no `gs://` object, a
missing setting, a store failure, an object read or a write that fails, or a defect. A `gs://`
object is streamed up in 8 MiB chunks, written with the runtime identity's credentials and only when no object has its name, so a run
never overwrites an earlier list. An object found at the name stands as the write when its
CRC32C is the list's, since the client retries an upload whose first attempt may have landed;
any other exits 2. The summary line, written before the upload, still counts the run. On Cloud
Run stdout reaches only the logs, so the runbook writes the list to the working bucket the Job
names in `DATASETS_ARTIFACT_BUCKET_WORKING`, under `maintenance/`: the runtime identity may
create objects there, the bucket's 31-day age rule removes the list, and the reconciliation
sweep lists only `sha256:` names, so the list is never counted as an orphan. It reads the
runtime database settings of both stores.

`reference-gate` is the check a deploy that turns on strict recipe reads waits on, run as the
one fixed command of its job, whose identity can read both databases and the artefact
buckets and write none of them (`deploy/README.md` names the job and its grants). It accepts no
arguments. It reads its exceptions from `REFERENCE_GATE_ACCEPTS`, which the job's definition
sets: `SPEC_ID@CONTENT_VERSION=DISPOSITION` entries separated by U+0020 spaces, tabs and
newlines, `\r\n` read as a newline, with `#` comment lines, each read as `list-frame-references`
reads an `--accept`. A list past Cloud
Run's 32 KiB cap on one variable's value goes in an object `REFERENCE_GATE_ACCEPTS_URI` names as
`gs://bucket/object#GENERATION`, with the same text, so the list changes only when the job's
definition names another generation. The gate accepts what either source names and logs one
`datasets_reference_gate_accepts` line counting each source's entries and naming the object's
generation and SHA-256. An object it cannot read, a URI that pins no generation, an entry
outside the id grammar or pairing ids of two families, or a character the grammar does not permit
exits 2 before it judges anything. Anywhere in the text, comment lines included, that is a
`\r` outside `\r\n`, a control character other than tab and newline, a format character such
as the byte order mark or U+202E, a line or paragraph separator, or a space other than U+0020. It runs that listing to stdout with them, then
reads every stored recipe row not at schema version 2 and judges it (`replay_verdict`): a
`Settleable` row is one no sweep has settled, a version 1 row written since the last sweep or
one the sweep left, and each such row an exception does not name as `recipe_unmigrated` gets one
`datasets_reference_gate_unswept` line naming its pair. One `datasets_reference_gate` line
counts `unswept`, `unswept_accepted` and `unswept_refused` and states `references_passed`. It
exits 0 when the listing passes and no unswept row is refused, 1 otherwise, and 2 on any
failure as the listing does, a malformed exception among them.

`take-down-share SHARE_ID` runs by hand to take a share down for its owner, as for the ids the
website's `share_cleanup` table has. It takes the share down as the owner's delete with its
write token does (`ShareStore.delete_share`) and does not need any token. It writes one
`presentation_share_taken_down` line, or `presentation_share_take_down_not_found` when no share
is up at the id, as for one taken down already, and exits 0 for both, so a re-run changes
nothing. An id that is not a share id gets one `presentation_share_take_down_refused` `ERROR`
line and exits 1 without opening the store. It reads the Presentation store's runtime database
settings.

`render-ahead` runs daily from the maintenance Job's schedule, and by hand after a deploy or a
graph release that changes the code index or `versions.RENDER_FORMAT`, either of which leaves
every recorded groupby sum and party-totals cut behind (`render_ahead`). For each dataset whose links an analysis root read
within `DATASETS_RENDER_AHEAD_READ_WINDOW_SECONDS`, read latest first, it renders from the
dataset's head the renderings read in that window that the head does not record under the
serving stamp, at most `DATASETS_RENDER_AHEAD_PER_HEAD` per dataset and
`DATASETS_RENDER_AHEAD_MAX` in all, starting none after `RENDER_AHEAD_BUDGET`. It writes one
`datasets_render_ahead_run` line with the counts and exits 1 when a render failed or the store
is unreachable. A second run renders nothing. A dataset whose head moves during the run is
passed over. It builds the worker's dependencies (`operations.worker_app`), so it runs only
where the worker's rendering settings are set: `DFO_PUBLIC_SITE_URL` and
`DFO_SITE_DATASET_LINKS`, which enter every rendition token, `DATASETS_GRAPH_BASE_URL`,
`DATASETS_SDMX_BASE_URL`, `UN_GRAPH_BASE_URL`, the served graph release and
`ORIGIN_CATALOGUE_URI`, beside the buckets and the database. The maintenance Job includes them
and the worker's 6 GiB.

Each task builds only what it uses from the environment the Job sets, so none reads a setting
of the API surfaces, such as `DFO_PUBLIC_SITE_URL`. `remint-card-descriptions` and
`render-ahead` are the exceptions: the first loads frames as the Presentation service does, and
its execution passes the service's graph and catalogue settings, and the second renders as the
worker does.
"""

from __future__ import annotations

import argparse
import functools
import re
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from dfo_apis.datasets.serving.builds.takedown import API_VERSION, TAKEDOWN_TIME_LIMIT, VERSION_ID
from dfo_apis.maintenance.cited_frames import backfill_cited_frames_command
from dfo_apis.maintenance.cited_gate import AcceptEntry, cited_frames_gate_command
from dfo_apis.maintenance.definition_repair import repair_definition_rows_command
from dfo_apis.maintenance.descriptions import (
    backfill_descriptions,
    backfill_warnings,
    backfill_within_sets,
    remint_card_descriptions,
)
from dfo_apis.maintenance.excluded_versions import list_excluded_versions_command
from dfo_apis.maintenance.family_coverage import check_families
from dfo_apis.maintenance.frame1_backfill import backfill_frame1
from dfo_apis.maintenance.frame_facts_backfills import (
    backfill_frame_summed,
    backfill_party_kind_coverage,
    backfill_reporters_combined,
)
from dfo_apis.maintenance.identity_snapshot import collect_identity_references_command
from dfo_apis.maintenance.mark_stale import mark_stale_command
from dfo_apis.maintenance.named_files import write_names_command
from dfo_apis.maintenance.pin_migration import migrate_pins_command
from dfo_apis.maintenance.prove_ops import prove_ops_command
from dfo_apis.maintenance.recipes.golden import DEFAULT_MAX_BYTES
from dfo_apis.maintenance.recipes.restore import (
    accept_flag,
    basis_flag,
    normalise_recipes,
    pair_flag,
    rekey_left_out_recipes,
    restore_recipes,
    runner_since,
    shared_flag,
)
from dfo_apis.maintenance.recipes.upgrades import diff_recipes, record_recipe_golden
from dfo_apis.maintenance.references import (
    FrameReferenceDisposition,
    erase_taken_down_shares,
    list_frame_references,
    reference_citers,
    reference_gate,
    take_down_share,
)
from dfo_apis.maintenance.render_ahead import render_ahead_command
from dfo_apis.maintenance.run_outcome import ACCEPTABLE_SHORTFALLS
from dfo_apis.maintenance.slot_holds import reconcile_slot_holds_command
from dfo_apis.maintenance.upkeep import (
    age_operations,
    check_old_shares,
    delete_expired_pinned_command,
    lift_block_command,
    load_id_map_command,
    map_components_command,
    purge_memo,
    recover_command,
    refresh_live_components_command,
    rewrite_warnings,
    settle,
    sweep_command,
    sweep_copy_claims_command,
    takedown_command,
    withdraw_component_command,
)
from dfo_apis.maintenance.withhold_rows import named_rows, withhold_rows_command
from dfo_apis.presentation.store.v2_component_reads import COMPONENT_ID
from dfo_apis.stores.database.same_data import SEARCH_LIMIT
from dfo_apis.stores.specs.definition import SHAPE_FIELDS
from dfo_apis.stores.specs.derived import OPERATIONS
from dfo_data_tools.platform.telemetry.job_output import job_entry, job_step


def _count(value: str) -> int:
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError(f"{value} is below 0")
    return count


def _seconds(value: str) -> int:
    seconds = int(value)
    if seconds < 1:
        raise argparse.ArgumentTypeError(f"{value} is below 1")
    return seconds


def _version_id(value: str) -> str:
    if VERSION_ID.fullmatch(value) is None:
        raise argparse.ArgumentTypeError(f"{value!r} is not a cv_ id")
    return value


_ANALYSIS_VERSION = re.compile(r"ops_[0-9a-f]{6,64}@ocv_[0-9a-f]{6,64}")


def _taken_version(value: str) -> str:
    """The version an `admin takedown` names. An analysis passes, since the run refuses it with the
    versions it was computed from."""
    if not any(each.fullmatch(value) for each in (VERSION_ID, API_VERSION, _ANALYSIS_VERSION)):
        raise argparse.ArgumentTypeError(f"{value!r} is neither a cv_ id nor spec_...@cv_...")
    return value


_STANDING_NAME = re.compile(
    r"(?:spec_[0-9a-f]{32}|ops_[0-9a-f]{6,64})(?:@(?:cv_[0-9a-f]{32}|ocv_[0-9a-f]{6,64}))?"
    r"|cv_[0-9a-f]{32}|ocv_[0-9a-f]{6,64}"
)


def _standing_name(value: str) -> str:
    """An `admin takedown --accept-standing` value: a version by the name a run gives it, an
    analysis (`ops_...@ocv_...`) and a version with no record included, or the dataset of several."""
    if _STANDING_NAME.fullmatch(value) is None:
        raise argparse.ArgumentTypeError(
            f"{value!r} is no name that `standing_versions` gives, and no dataset id"
        )
    return value


def cited_accept_flag(value: str) -> AcceptEntry:
    """A `DATASET_ID@VERSION_ID=REASON` flag: `cited-frames-gate --accept`, or `--accept-blocked`."""
    pair, _, reason = value.partition("=")
    dataset_id, _, version_id = pair.partition("@")
    if not dataset_id or not version_id or not reason.strip():
        raise argparse.ArgumentTypeError(f"{value!r} is not DATASET_ID@VERSION_ID=REASON")
    return dataset_id, version_id, reason.strip()


def _instant(value: str) -> datetime:
    """An ISO 8601 instant with its offset from UTC."""
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None:
        raise argparse.ArgumentTypeError(f"{value} has no UTC offset, such as Z")
    return instant


def _shape_field(value: str) -> tuple[str, str]:
    name, _, wanted = value.partition("=")
    if name not in SHAPE_FIELDS.values() or not wanted:
        raise argparse.ArgumentTypeError(
            f"{value!r} is not FIELD=VALUE with FIELD one of {', '.join(SHAPE_FIELDS.values())}"
        )
    return name, wanted


def _accepts_blocked(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--accept-blocked",
        action="append",
        type=cited_accept_flag,
        metavar="DATASET_ID@VERSION_ID=REASON",
        help="take one old frame of a dataset a takedown blocked, named by the subject_id and "
        "content_version of its line, once its values are compared with every withdrawn version",
    )


def _dataset_id(value: str) -> str:
    if re.fullmatch(r"spec_[0-9a-f]{32}", value) is None:
        raise argparse.ArgumentTypeError(f"{value!r} is not a spec_ id")
    return value


def _words(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("it must not be blank")
    return value


def _component_id(value: str) -> str:
    if COMPONENT_ID.fullmatch(value) is None:
        raise argparse.ArgumentTypeError(f"{value!r} is not a comp_ id")
    return value


def _pinned_inputs(parser: argparse.ArgumentParser, *names: str) -> None:
    """Add `--bucket BUCKET`, then `--NAME OBJECT` and `--NAME-sha256 HEX` for each of `names`:
    an object of the bucket the command reads and the SHA-256 of its bytes
    (`conversation_export.read_pinned_object`)."""
    parser.add_argument(
        "--bucket",
        required=True,
        metavar="BUCKET",
        help="the bucket the inputs are in: the working bucket "
        "(DATASETS_ARTIFACT_BUCKET_WORKING), which the maintenance job's identity reads",
    )
    for name in names:
        _pinned_input(parser, name)


def _pinned_input(parser: argparse.ArgumentParser, name: str) -> None:
    parser.add_argument(f"--{name}", required=True, metavar="OBJECT", help=f"the {name} object")
    parser.add_argument(
        f"--{name}-sha256",
        required=True,
        metavar="HEX",
        help=f"the SHA-256 of the {name}'s bytes; other bytes are refused as digest_mismatch",
    )


def build_parser() -> argparse.ArgumentParser:
    """The command line of `datasets-maintenance`: each command's flags, and as its `run`
    default the function it calls with them."""
    parser = argparse.ArgumentParser(prog="datasets-maintenance")
    tasks = parser.add_subparsers(dest="task", required=True)
    tasks.add_parser(
        "sweep", help="report orphaned and missing artifact objects per tier"
    ).set_defaults(run=sweep_command)
    tasks.add_parser(
        "sweep-export-claims",
        help="settle the pin claims of exports and pins past their lease, refunding where no copy stands",
    ).set_defaults(run=sweep_copy_claims_command)
    tasks.add_parser(
        "recover",
        help="finish the keeps of v2 versions whose hold rows waited ten minutes with no kept_at, "
        "and start and recover v2 jobs",
    ).set_defaults(run=recover_command)
    tasks.add_parser(
        "reconcile-slot-holds",
        help="bring every live share slot's hold rows in line with its share, and build the "
        "stale datasets only live shares read",
    ).set_defaults(run=reconcile_slot_holds_command)
    tasks.add_parser(
        "age-operations",
        help="fail abandoned operations and delete done and failed ones past their retention",
    ).set_defaults(run=age_operations)
    tasks.add_parser(
        "refresh-live-components", help="enqueue stale v2 live datasets without v1 slots"
    ).set_defaults(run=refresh_live_components_command)
    admin = tasks.add_parser(
        "admin",
        help="maintain the Search memo and the id map, migrate pins, back-fill cited frames, "
        "and take versions down",
    )
    admin_tasks = admin.add_subparsers(required=True)
    purge = admin_tasks.add_parser("purge", help="remove stored answers and readings")
    target = purge.add_mutually_exclusive_group(required=True)
    target.add_argument("--question")
    target.add_argument("--dataset")
    purge.set_defaults(run=purge_memo)
    mapper = admin_tasks.add_parser(
        "map-components", help="map v1 cards and shares to v2 components"
    )
    mapper.add_argument("--after", default="", help="resume after this old id")
    mapper.add_argument("--limit", type=int, default=500, help="maximum old ids per batch")
    mapper.add_argument(
        "--owner-export",
        metavar="PATH_OR_GS_URI",
        help="a JSON object mapping share ids to their website owners, in a file or a gs:// object",
    )
    mapper.add_argument(
        "--follow",
        metavar="PATH_OR_GS_URI",
        help="a JSON object mapping slots of live shares (SHARE:SLOT) to the /v2 datasets they follow",
    )
    mapper.add_argument("--drain", action="store_true", help="visit all remaining batches")
    mapper.add_argument(
        "--dry-run",
        action="store_true",
        help="list and count what would map, get an intent or stay on v1, and write nothing",
    )
    mapper.set_defaults(run=map_components_command)
    old_shares = admin_tasks.add_parser(
        "check-old-shares",
        help="check that every row of the website's old share table is held here; writes nothing",
    )
    old_shares.add_argument(
        "listing",
        metavar="PATH_OR_GS_URI",
        help="the website's JSON object of each old share's id and creation date",
    )
    old_shares.set_defaults(run=check_old_shares)
    takedown = admin_tasks.add_parser(
        "takedown",
        help="withdraw a v2 version and every version derived from it, and tombstone their files; "
        "or, given as DATASET@VERSION, a version behind `/api` with every one of its dataset that "
        "has its rows. An analysis, `ops_...@ocv_...`, is refused with the versions it was computed "
        "from, which close it",
    )
    takedown.add_argument("version", type=_taken_version, metavar="cv_... | DATASET@VERSION")
    takedown.add_argument(
        "--reason",
        required=True,
        help="why; `/api` quotes it to anyone who asks for a v1 id of the version",
    )
    takedown.add_argument(
        "--serving",
        required=True,
        metavar="COMMIT",
        help="the full commit the apis service names in `x-dfo-commit`; the run refuses when this "
        "image is another one",
    )
    takedown.add_argument(
        "--accept-other-image",
        action="store_true",
        help="run although this image is not the one that serves",
    )
    takedown.add_argument("--replaced-by", type=_version_id, metavar="cv_...")
    takedown.add_argument("--by", default="datasets-maintenance")
    takedown.add_argument("--dry-run", action="store_true")
    takedown.add_argument(
        "--source-corrected",
        action="store_true",
        help="the source no longer has the withdrawn figures, so block no dataset",
    )
    takedown.add_argument(
        "--again",
        action="store_true",
        help="take down a version that a lift freed or a build issued again since an earlier "
        "takedown, and put the rows named for it back in force; without this the run refuses one",
    )
    takedown.add_argument(
        "--time-limit",
        type=_seconds,
        default=int(TAKEDOWN_TIME_LIMIT.total_seconds()),
        metavar="SECONDS",
        help="how long the withdrawal may take, while new versions of every dataset wait",
    )
    takedown.add_argument("--accept-unnamed", type=_count, default=0, metavar="N")
    takedown.add_argument(
        "--accept-standing",
        action="append",
        default=[],
        type=_standing_name,
        metavar="VERSION | DATASET@VERSION | DATASET",
        help="a version of `standing_versions` that you have read and leave up, by the id the run "
        "prints, or a dataset id for every such version of it, without the entry that is "
        "`not_searched:digest`; repeat it for each. One that holds the figures for certain is not "
        "accepted. An id of `not_closed` is accepted by its own name alone",
    )
    takedown.add_argument(
        "--accept-uncovered",
        action="append",
        default=[],
        type=_dataset_id,
        metavar="spec_...",
        help="an id of `uncovered_in_v2` whose versions on /v2 you have read, every one; repeat it for each",
    )
    takedown.add_argument(
        "--search-limit",
        type=_seconds,
        metavar="SECONDS",
        help="how long each search for other versions may take, "
        f"{int(SEARCH_LIMIT.total_seconds())} when not given; give more when "
        "`other_versions_incomplete` says `timed_out`",
    )
    takedown.add_argument(
        "--withdraw-live-slots",
        action="store_true",
        help="withdraw for good the live charts no component pass is scheduled to move",
    )
    takedown.set_defaults(run=takedown_command)
    mark = admin_tasks.add_parser(
        "mark-stale",
        help="mark v2 heads built before an instant, and the heads that follow them, to be "
        "built again; counts them unless --apply is given",
    )
    mark.add_argument(
        "--before",
        type=_instant,
        required=True,
        metavar="INSTANT",
        help="when the rollout of the fix finished, such as 2026-12-22T10:00:00Z",
    )
    mark.add_argument("--source", action="append", default=[], help="a source the build read")
    mark.add_argument("--variable", action="append", default=[], help="a StatVar id")
    mark.add_argument(
        "--shape", action="append", default=[], type=_shape_field, metavar="FIELD=VALUE"
    )
    mark.add_argument(
        "--operation",
        action="append",
        default=[],
        choices=OPERATIONS,
        help="a step of a derived dataset",
    )
    mark.add_argument(
        "--empty", action="store_true", help="only heads whose stored version has no rows"
    )
    mark.add_argument("--all", action="store_true", dest="every", help="select every head")
    mark.add_argument(
        "--apply", type=_count, metavar="COUNT", help="mark, unless more than COUNT are to be"
    )
    mark.set_defaults(run=mark_stale_command)
    lift = admin_tasks.add_parser("lift-block", help="let a dataset a takedown blocked build again")
    lift.add_argument("dataset", type=_dataset_id, metavar="spec_...")
    lift.add_argument("--reason", required=True, type=_words, help="why; stored, not served")
    lift.add_argument("--by", default="datasets-maintenance", type=_words)
    lift.add_argument(
        "--reissue",
        action="append",
        default=[],
        type=_taken_version,
        metavar="cv_... | DATASET@VERSION",
        help="a version taken down, or one closed because it holds the same rows, that a build may "
        "issue again; repeat it for each",
    )
    lift.add_argument("--apply", action="store_true", help="lift it; without this, a dry run")
    lift.set_defaults(run=lift_block_command)
    withhold = admin_tasks.add_parser(
        "withhold-rows", help="name the wrong source rows of a version taken down"
    )
    withhold.add_argument("version", type=_version_id, metavar="cv_...")
    named = withhold.add_mutually_exclusive_group(required=True)
    named.add_argument(
        "--rows",
        action="append",
        default=[],
        type=named_rows,
        metavar="variable=ID;nodes=ID+ID;periods=FIRST..LAST;source=ID",
        help="rows that no build may read. Repeat it for each, since a run replaces them all, and "
        "write each as one word, --rows=..., since the job refuses a word that comes twice",
    )
    named.add_argument("--clear", action="store_true", help="name none")
    withhold.add_argument("--by", required=True, type=_words)
    withhold.add_argument("--apply", action="store_true", help="store it; without this, a dry run")
    withhold.set_defaults(run=withhold_rows_command)
    withdraw = admin_tasks.add_parser("withdraw", help="withdraw a v2 component")
    withdraw.add_argument("component_id", type=_component_id, metavar="comp_...")
    withdraw.add_argument("--reason", required=True)
    withdraw.add_argument("--by", required=True)
    withdraw.add_argument(
        "--erase-text",
        action="store_true",
        help="also erase, for good, the title, text and choices of every revision of it and of the "
        "version 1 card it came from",
    )
    withdraw.set_defaults(run=withdraw_component_command)
    erase_shares = admin_tasks.add_parser(
        "erase-taken-down-shares",
        help="erase, for good, the title and payload of every version 1 share already taken down, "
        "and the /v2 copies of those with no owner",
    )
    erase_shares.add_argument(
        "--apply", action="store_true", help="erase them; without this, count them"
    )
    erase_shares.set_defaults(run=erase_taken_down_shares)
    admin_tasks.add_parser(
        "list-excluded-versions",
        help="list the stored versions with rows of a series the origin registry excludes; "
        "writes nothing to a store",
    ).set_defaults(run=list_excluded_versions_command)
    admin_tasks.add_parser(
        "delete-expired-pinned",
        help="delete the pinned objects of v2 versions marked a day ago that nothing keeps",
    ).set_defaults(run=delete_expired_pinned_command)
    load_id_map = admin_tasks.add_parser(
        "load-id-map",
        help="load an identity rehearsal's publishable spec_ mappings into the id map; an "
        "ops_ id counts as already_present when prove-ops --map wrote its redirect, else "
        "unproven, and the load writes no ops_ mapping; registers version 2 definitions whatever "
        "DFO_V2_IDENTITY says, after which no image from before /v2 can be rolled back to",
    )
    _pinned_inputs(load_id_map, "report", "snapshot")
    load_id_map.set_defaults(run=load_id_map_command)
    collect = admin_tasks.add_parser(
        "collect-identity-references",
        help="write the version 1 references both databases and ai's frame bucket store, as the "
        "apis part of an identity rehearsal's snapshot; writes to no database",
    )
    collect.add_argument("--ai-bucket", required=True, metavar="BUCKET")
    collect.add_argument(
        "--out", required=True, metavar="PATH_OR_GS_URI", help="a new file or gs:// object"
    )
    collect.set_defaults(run=collect_identity_references_command)
    prove_ops = admin_tasks.add_parser(
        "prove-ops",
        help="prove that the legacy ops_ recipes a rehearsal snapshot references compute "
        "version 2 datasets, storing a proof per normal form; with --map, write each proven "
        "ops_ id's redirect in the same run; builds and publishes nothing; registers version 2 "
        "definitions as load-id-map does, except with --dry-run",
    )
    _pinned_inputs(prove_ops, "snapshot")
    prove_mode = prove_ops.add_mutually_exclusive_group()
    prove_mode.add_argument("--dry-run", action="store_true")
    prove_mode.add_argument("--map", dest="map_redirects", action="store_true")
    prove_ops.add_argument(
        "--out",
        metavar="PATH_OR_GS_URI",
        help="write the report to this new local file or new gs://bucket/object in place of stdout",
    )
    prove_ops.set_defaults(run=prove_ops_command)
    migrate_pins = admin_tasks.add_parser(
        "migrate-pins",
        help="keep every live pin as a v2 version in place, with a hold and a pinned map row; "
        "run when Presentation switches to v2 ids, and again for the pins v1 makes after that",
    )
    migrate_pins.add_argument("--dry-run", action="store_true")
    migrate_pins.add_argument(
        "--accept-shortfall",
        action="append",
        dest="accept_shortfalls",
        choices=sorted(ACCEPTABLE_SHORTFALLS),
        help="exit 0 with pins left under this outcome; the run names the count",
    )
    _accepts_blocked(migrate_pins)
    migrate_pins.set_defaults(run=migrate_pins_command)
    cited_frames = admin_tasks.add_parser(
        "backfill-cited-frames",
        help="keep each cited frame as a held kept version, from its stored objects or ai's "
        "copy; exit 1 while a cited pair is not kept",
    )
    cited_frames.add_argument("--ai-bucket", required=True, metavar="BUCKET")
    cited_frames.add_argument("--conversation-export", required=True, metavar="NAME")
    cited_frames.add_argument("--sha256", required=True, metavar="HEX")
    cited_frames.add_argument("--dry-run", action="store_true")
    cited_frames.add_argument(
        "--accept",
        action="append",
        dest="accepts",
        type=cited_accept_flag,
        metavar="DATASET_ID@VERSION_ID=REASON",
        help="leave one v2_expired pair out of the failures, as cited-frames-gate does",
    )
    cited_frames.add_argument(
        "--accept-shortfall",
        action="append",
        dest="accept_shortfalls",
        choices=sorted(ACCEPTABLE_SHORTFALLS),
        help="pass the pairs left under this class, as cited-frames-gate does",
    )
    _accepts_blocked(cited_frames)
    cited_frames.set_defaults(
        run=functools.partial(backfill_cited_frames_command, inventory=reference_citers)
    )
    cited_gate = admin_tasks.add_parser(
        "cited-frames-gate",
        help="check that every pair a pin, a live reference or a conversation cites is a held "
        "kept version or excluded by rule; exit 1 otherwise; writes nothing",
    )
    cited_gate.add_argument("--ai-bucket", required=True, metavar="BUCKET")
    cited_gate.add_argument("--conversation-export", required=True, metavar="NAME")
    cited_gate.add_argument("--sha256", required=True, metavar="HEX")
    cited_gate.add_argument(
        "--accept",
        action="append",
        dest="accepts",
        type=cited_accept_flag,
        metavar="DATASET_ID@VERSION_ID=REASON",
        help="pass one v2_expired pair by name, recording the reason; an entry that matches "
        "no v2_expired pair fails the gate",
    )
    cited_gate.add_argument(
        "--accept-shortfall",
        action="append",
        dest="accept_shortfalls",
        choices=sorted(ACCEPTABLE_SHORTFALLS),
        help="pass every pair left under this class; the run names the count",
    )
    cited_gate.set_defaults(
        run=functools.partial(cited_frames_gate_command, references=reference_citers)
    )
    repair_rows = admin_tasks.add_parser(
        "repair-definition-rows",
        help="make the identity version 2 definition rows canonical and delete those that "
        "define no dataset",
    )
    repair_rows.add_argument("--dry-run", action="store_true")
    repair_rows.set_defaults(run=repair_definition_rows_command)
    names = admin_tasks.add_parser(
        "write-names",
        help="write the named Parquet, the CSV and the codebook of every stored v2 version that "
        "has no named Parquet; a rerun goes on with what is left",
    )
    names.add_argument("--dry-run", action="store_true")
    names.set_defaults(run=write_names_command)
    frame1 = tasks.add_parser(
        "backfill-frame1",
        help="link a canonical frame for every version a frame1 copy could serve once its "
        "canonical copies expire",
    )
    frame1_mode = frame1.add_mutually_exclusive_group()
    frame1_mode.add_argument("--dry-run", action="store_true")
    frame1_mode.add_argument("--verify", action="store_true")
    frame1.set_defaults(run=backfill_frame1)
    tasks.add_parser(
        "settle", help="label raw pin principals and count version rows holding no facts"
    ).set_defaults(run=settle)
    tasks.add_parser(
        "rewrite-warnings",
        help="rewrite stored warnings in an old format",
    ).set_defaults(run=rewrite_warnings)
    tasks.add_parser(
        "check-families",
        help="fail when a source with data is in no family of the identity taxonomy",
    ).set_defaults(run=check_families)
    tasks.add_parser(
        "backfill-descriptions",
        help="write a description record for every version made before records existed",
    ).set_defaults(run=backfill_descriptions)
    warnings = tasks.add_parser(
        "backfill-warnings",
        help="rewrite stored member sentences into the counts and fields a mint writes",
    )
    warnings.add_argument("--dry-run", action="store_true")
    warnings.set_defaults(run=backfill_warnings)
    within_sets = tasks.add_parser(
        "backfill-within-sets",
        help="list, or with --apply fill, the sets records made before sets were recorded lack",
    )
    within_sets.add_argument("--apply", action="store_true")
    within_sets.set_defaults(run=backfill_within_sets)
    remint = tasks.add_parser(
        "remint-card-descriptions",
        help=(
            "list, or with --apply revise, the cards described before backfill-within-sets, "
            "or with --all every described card"
        ),
    )
    remint.add_argument("--apply", action="store_true")
    remint.add_argument("--all", action="store_true", dest="every")
    remint.set_defaults(run=remint_card_descriptions)
    tasks.add_parser(
        "backfill-frame-summed",
        help="record whether each derived version recorded without it stores its collapse",
    ).set_defaults(run=backfill_frame_summed)
    party_kind = tasks.add_parser(
        "backfill-party-kind-coverage",
        help="count each output profile's party_kind coverage again for each row's dataset",
    )
    party_kind.add_argument("--dry-run", action="store_true")
    party_kind.set_defaults(run=backfill_party_kind_coverage)
    reporters = tasks.add_parser(
        "backfill-reporters-combined",
        help="warn reporters_combined on each version recorded before versions counted reporters",
    )
    reporters.add_argument("--dry-run", action="store_true")
    reporters.set_defaults(run=backfill_reporters_combined)
    diff = tasks.add_parser(
        "diff-recipes",
        help="compute every stored recipe again on its own roots and compare its output",
    )
    diff.add_argument("--report", type=Path, default=Path("recipe-diff.jsonl"))
    diff.set_defaults(run=diff_recipes)
    golden = tasks.add_parser(
        "record-recipe-golden",
        help="write readable recipes with their root and output frames as golden cases",
    )
    golden.add_argument("--out", type=Path, required=True)
    golden.add_argument("--limit", type=int, default=50)
    golden.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    golden.add_argument("--origin", default="dfo-dev")
    golden.set_defaults(run=record_recipe_golden)
    normalise = tasks.add_parser(
        "normalise-recipes",
        help=(
            "bring each stored recipe at schema version 1 to the canonical form and mark it "
            "version 2, in one transaction: replace the legacy kind token with the kind columns "
            "its roles take, give legacy flow roots data-mcp's former request, sort root "
            "options, clear scopes their roots' specs already apply, place anchor roots on the "
            "top node, name pinned units' deflation basis, mark mint-record roots whose "
            "rendering may be shared, and retire a recipe a version 2 row already holds"
        ),
    )
    normalise.add_argument("--dry-run", action="store_true")
    normalise.add_argument(
        "--survey",
        action="store_true",
        help="count the rows copied from data-mcp mint records and the rows from before the count",
    )
    normalise.add_argument(
        "--runner-since",
        type=runner_since,
        required=True,
        help="when the analysis route first wrote a recipe here, with its UTC offset",
    )
    normalise.add_argument(
        "--basis",
        type=basis_flag,
        action="append",
        default=[],
        metavar="SPEC_ID@CONTENT_VERSION[:PIN]=BASIS",
        help=(
            "the deflation basis of a pin its roots cannot settle, or with no PIN, of every "
            "such pin of the row"
        ),
    )
    normalise.add_argument(
        "--shared",
        type=shared_flag,
        action="append",
        default=[],
        metavar="SPEC_ID@CONTENT_VERSION=true|false",
        help=(
            "the rendering_shared mark of the roots of a row recorded before --runner-since "
            "whose roots carry no stat_var_count"
        ),
    )
    normalise.add_argument(
        "--accept",
        type=accept_flag,
        action="append",
        default=[],
        metavar="SPEC_ID@CONTENT_VERSION",
        help=(
            "mark a row the run leaves at schema version 1 as accepted by its owner, so its "
            "replay refuses recipe_frozen for good and the run's exit status leaves it out"
        ),
    )
    normalise.add_argument(
        "--allow-moved-periods",
        action="store_true",
        help=(
            "rewrite recipes though hoisting a tree's anchor roots changes the roots its latest "
            "period is taken over, leaving its stored frame under another period"
        ),
    )
    normalise.set_defaults(run=normalise_recipes)
    rekey = tasks.add_parser(
        "rekey-left-out-recipes",
        help=(
            "give each version 2 recipe that leaves members out the replay key naming what they "
            "covered"
        ),
    )
    rekey.add_argument("--dry-run", action="store_true")
    rekey.set_defaults(run=rekey_left_out_recipes)
    restore = tasks.add_parser(
        "restore-recipes",
        help=(
            "put back the recipe rows one normalise-recipes or rekey-left-out-recipes run "
            "rewrote, or one of them, from the pre-images it wrote"
        ),
    )
    restore.add_argument(
        "--run",
        dest="run_id",
        required=True,
        help=(
            "the run_id of the datasets_recipes_normalised or datasets_recipes_rekeyed line of "
            "the run to restore"
        ),
    )
    restore.add_argument(
        "--pair",
        type=pair_flag,
        default=None,
        metavar="SPEC_ID@CONTENT_VERSION",
        help="restore this row of the run alone",
    )
    restore.add_argument(
        "--force",
        action="store_true",
        help="restore a row though it changed since the run",
    )
    restore.set_defaults(run=restore_recipes)
    tasks.add_parser(
        "render-ahead",
        help="render from each dataset's head the sums and cuts analysis roots read recently",
    ).set_defaults(run=render_ahead_command)
    references = tasks.add_parser(
        "list-frame-references",
        help=(
            "list every card and live share slot drawing a frame, with what each finds of the "
            "frame's file and recipe, and exit 1 unless each is served or accepted"
        ),
    )
    # The task reads both values itself, so a bad one exits 2 with its failure line.
    references.add_argument(
        "--accept",
        action="append",
        default=[],
        metavar="SPEC_ID@CONTENT_VERSION=DISPOSITION",
        help=(
            "a frame pair whose references do not fail the run while the pair takes this "
            "disposition, keyed on the pair so an edited card keeps its acceptance, one of "
            f"{', '.join(d.value for d in FrameReferenceDisposition if d.value != 'served')}; "
            "repeat per pair"
        ),
    )
    references.add_argument(
        "--out",
        default=None,
        metavar="PATH_OR_GS_URI",
        help="write the lines to this new local file or new gs://bucket/object in place of stdout",
    )
    references.set_defaults(run=list_frame_references)
    # No argument: the job runs this task alone and reads its exceptions from its
    # definition, so an execution without overrides can run nothing else.
    tasks.add_parser(
        "reference-gate",
        help=(
            "list-frame-references with the exceptions REFERENCE_GATE_ACCEPTS and the object "
            "REFERENCE_GATE_ACCEPTS_URI names hold, then "
            "refuse any recipe row no sweep has settled; reads both databases, writes nothing"
        ),
    ).set_defaults(run=reference_gate)
    take_down = tasks.add_parser(
        "take-down-share", help="take a share down as its owner's delete does, with no token"
    )
    take_down.add_argument("share_id")
    take_down.set_defaults(run=take_down_share)
    return parser


@job_entry
def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    options = {key: value for key, value in vars(args).items() if key not in ("task", "run")}
    given = sys.argv[1:] if argv is None else argv
    with job_step(" ".join(given[: 2 if args.task == "admin" else 1])):
        return args.run(**options)


if __name__ == "__main__":
    sys.exit(main())
