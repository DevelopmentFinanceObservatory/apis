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

`sweep-export-claims` runs every five minutes from Cloud Scheduler. It settles each claim an
export or a pin left past its lease by itself (`retention_admission.sweep_copy_claims`), `held`
ones before `copying` ones, so a claim that fails leaves the rest settled. It starts no claim
whose worst case, a bucket read included, would run past `retention_admission.sweep_budget`, so
one run ends before the next. It writes one `datasets_copy_claims_swept` line with the settled,
failed and deferred counts, and exits non-zero when any failed or were deferred, so a backlog
alerts. Every settlement names the claim's generation, so a second run changes nothing. A refund
lands on the UTC day that spent the unit.

`age-operations` runs daily. It first fails every abandoned row of `datasets.operation`
(`Operation.abandoned`) as retryable `internal_error`, so a row nobody polls leaves `pending` or
`running`. It then deletes `done` and `failed` rows last updated more than
`WORKING_TIER_RETENTION` ago, the window the capabilities document publishes as
`operation_retention_days`, then the refused sums analysis roots recorded
(`datasets.version_sum_refusal`) more than that window ago, which a later read folds again
(`version_store.delete_aged_sum_refusals`), then the files' last reads (`datasets.file_read`)
older than `move_facts_sweep.FILE_READ_RETENTION`, the move facts sweep's window and a day
(`version_store.delete_aged_file_reads`), and writes one `datasets_operations_aged` line with
the four counts. When deleting the refusals or the reads fails it writes the line with that
count null, writes a `datasets_maintenance_failed` line naming the step and exits 1. It reads
the runtime database settings and `DATASETS_OPERATION_DEADLINE_SECONDS`, whose default is the
API's settings.

`backfill-frame1 [--dry-run | --verify]` runs once per environment, before the serving frame1
decode cap (`DATASETS_FRAME1_DECODE_MAX_BYTES`) takes effect there. It selects every version with
a frame1 copy that no canonical copy outlives (`_exposed_frame1`): a pinned copy with no pinned
canonical copy, or a working copy, within retention or past it with its object still in the
bucket, with no pinned canonical copy and no working one stored at or after it. A read prefers a
canonical frame only while one serves, so each such copy would serve its frame1 document, and
meet the cap, once the canonical copies beside it expire. A version whose frame Presentation's
card load reads as a frame1 document but would refuse as a canonical frame, one of more than
250,000 rows (`presentation_store.frame_store.frame_refusal`), is left unconverted with one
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
descriptions, and a snapshot share keeps the frozen copy it took. One
`presentation_card_descriptions_reminted` line includes the counts, and the task exits 1 when
any card failed.

It reads both stores' runtime database settings, the served graph release and the origin
catalogue, and loads each selected card's frame as the Presentation service does
(`presentation_api.live.build_live_frame_store`), so it also needs the service's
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
the render door compares them (`presentation_api.doors.render`), card revisions record no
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
Presentation database by frame pair (`presentation_store.store.count_drawing_cards`) before the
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

`restore-recipes --run RUN_ID [--pair SPEC_ID@CONTENT_VERSION] [--force]` runs by hand to undo
a `normalise-recipes` run, every row it rewrote or marked for an `--accept`, or the one row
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
drawing one (`stored_intent -> 'frame_ref'`, `presentation_store.store.frame_heads`), and each
slot naming one in the latest revision of each share whose mode is `live` and that is not taken
down (`share_slot`, `presentation_store.shares.live_share_frames`). It gives each reference the
first disposition that applies, in this order (`FrameReferenceDisposition`, judged by
`frame_disposition`), permanent ones before settleable ones. A pair is derived when its
`spec_id` starts `ops_`, the prefix of an op-spec hash id, and its stored recipe takes a verdict
(`replay_verdict`); any other pair is a dataset's, served with no recipe. Whether the card load
reads a pair's stored frame now is the load's rule
(`presentation_store.frame_store.drawable_frame`), for both kinds. `artifact_missing` is a pair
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
create objects there, the bucket's 30-day age rule removes the list, and the reconciliation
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
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from functools import cache, partial
from itertools import permutations
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TextIO, cast, get_args
from uuid import uuid4

import pg8000.exceptions
import pyarrow as pa
import pyarrow.parquet as pq
import rfc8785
from dfo_frame_grammar import Frame, frame_sha256
from dfo_frame_grammar.grammar import (
    ComposedUnit,
    DeflationBasis,
    UnitCell,
    UnitRequest,
    unit_cell_from_json,
    unit_cell_to_json,
)
from dfo_spec_kit.identity import IdentityError
from google.api_core.exceptions import RetryError, ServerError, TooManyRequests
from google.auth.exceptions import TransportError
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_analysis_engine.kernel.columnar import named_reporters
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.spec.op_spec import ParameterInvalid
from dfo_analysis_engine.spec.recipe import check_rolling_entries, derived_nodes
from dfo_analysis_engine.spec.rolling import rolling_roots
from dfo_analysis_engine.vocabulary.place_type import type_column
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.allowance import LiveAllowanceLedger
from dfo_apis.datasets.admission.ledger import ByteLedger, CallerClass, Reservation
from dfo_apis.datasets.admission.retention_admission import sweep_copy_claims
from dfo_apis.datasets.analysis.recipes.forms import (
    FROZEN_MARK,
    LEGACY_KIND_COLUMN,
    MINT_RECORD_KEY,
    PIN_SLOTS,
    RECIPE_FORM,
    RENDERING_SHARED,
    FormFault,
    NormalisedRecipe,
    RecipeRecord,
    canonical_recipe,
    constant_without_basis,
    form_faults,
    form_refusal,
    merged_recipe,
    recipe_hashes,
    side_without_basis,
    states_scope,
)
from dfo_apis.datasets.analysis.recipes.replay_verdict import (
    Frozen,
    Replayable,
    Settleable,
    replay_verdict,
    walks_tree,
)
from dfo_apis.datasets.analysis.recipes.root_options import (
    READ_OPTIONS,
    UNREADABLE_BODY,
    canonical_options,
    sorted_options,
)
from dfo_apis.datasets.analysis.recipes.store import (
    LiveRecipeStore,
)
from dfo_apis.datasets.analysis.roots.plans import (
    frame_stat_vars,
    stat_vars_frame,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisTooLarge,
    FrameUnavailable,
    RecipeFrozen,
    RecipeNotMigrated,
)
from dfo_apis.datasets.doors.worker.app import _live_deps_factory
from dfo_apis.datasets.frames.default_enrichment import KIND_COLUMNS, coverage_roles
from dfo_apis.datasets.frames.frame_name import frame_version_for
from dfo_apis.datasets.frames.party_totals import TRACE_KEY as PARTY_TOTALS_TRACE_KEY
from dfo_apis.datasets.frames.party_totals import PartyTotalsCut, cut_frame
from dfo_apis.datasets.identities.surgery import apply_scope_surgery
from dfo_apis.datasets.render.recorded_rendering import (
    derived_version_sums,
    own_frame_mode,
    recorded_mintings,
)
from dfo_apis.datasets.render.reporter_counts import overlap_policy_key, overlapping_reporters
from dfo_apis.datasets.render.reshape import (
    CANONICAL_FRAME_RENDERING,
    FoldPastCeiling,
    FrameMode,
    entity_roles,
    groupby_collapse_sha256,
    is_canonical_frame_rendering,
    is_statistics_rendering,
    member_coverage,
    refuse_past_fold_ceiling,
    render_and_store_canonical_frame,
    reporter_warnings,
    stored_frame_location,
)
from dfo_apis.datasets.runtime.config import (
    DEFAULT_OPERATION_DEADLINE_SECONDS,
    DatasetsBuildSettings,
    DatasetsConfigError,
    DatasetsSettings,
    Frame1DecodeSettings,
    check_pool_covers_holders,
    frame1_decode_fitting,
    refuse_ledger_past_memory,
    stored_render_rows_fitting,
)
from dfo_apis.datasets.serving.heads.render_ahead import (
    RenderedAhead,
    heads_read_since,
    render_ahead,
)
from dfo_apis.datasets.serving.operations.move_facts_sweep import FILE_READ_RETENTION
from dfo_apis.datasets.serving.operations.store import (
    Clock,
    delete_terminal_operations,
    fail_abandoned_operations,
    utc_now,
)
from dfo_apis.datasets.serving.reads.frame_rendering import DefinitionDeps
from dfo_apis.datasets.serving.reads.serve import refs_from_resolved_stat_vars
from dfo_apis.datasets.versions.manifests.contributors import (
    recorded_contributors,
)
from dfo_apis.datasets.versions.manifests.description_record import (
    backfill_record,
    computed_inputs,
    stored_unit_request,
    unrecorded_sets,
)
from dfo_apis.datasets.versions.manifests.manifest import (
    provenance_refs_of,
    stored_series_conversions,
)
from dfo_apis.datasets.versions.manifests.version_descriptions import mint_title
from dfo_apis.datasets.versions.storage.description_store import (
    fill_late_fields,
    insert_description,
    read_description,
    validated_record,
)
from dfo_apis.datasets.versions.storage.version_store import (
    LiveVersionLister,
    LiveVersionRecordWriter,
    delete_aged_file_reads,
    delete_aged_sum_refusals,
    lock_version_links,
    rendering_key,
)
from dfo_apis.datasets.wire.codes.snapshot import SpecNotFound
from dfo_apis.datasets.wire.models.manifest import CoverageModel
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, MintOptions, Scope
from dfo_apis.datasets.wire.models.publish import MAX_RECIPE_BYTES, recipe_body_bytes
from dfo_apis.datasets.wire.records.lineage_continuations import (
    derived_continuations,
    lineage_inputs,
)
from dfo_apis.datasets.wire.records.subject_ids import served_subject_ids
from dfo_apis.datasets.wire.records.versions import ArtifactRecord
from dfo_apis.datasets.wire.refusals.store_errors import (
    DatasetsStoreUnavailable,
    StoredFrameUnreadable,
    read_stored_frame,
    stored_frame_distinct,
    stored_frame_row_count,
)
from dfo_apis.datasets.wire.warnings import REPORTER_CODES, REPORTERS_SUMMED, with_verdict_in_place
from dfo_apis.maintenance.recipes.golden import DEFAULT_MAX_BYTES, CaseOutcome, record_case
from dfo_apis.maintenance.recipes.replay import (
    ReplayOutcome,
    StoredRootSource,
    replay_recipe,
)
from dfo_apis.maintenance.reconciliation import sweep
from dfo_apis.maintenance.warning_backfill import (
    Readers,
    emit_nothing_backfilled,
    run_backfill_warnings,
    select_rows,
)
from dfo_apis.stores.artifacts.errors import (
    ArtifactIntegrityError,
    ArtifactInventoryError,
    ArtifactNotFoundError,
    ArtifactStoreError,
)
from dfo_apis.stores.artifacts.inventory import (
    LiveArtifactInventory,
)
from dfo_apis.stores.artifacts.store import (
    ArtifactStore,
    LiveArtifactStore,
    RenewingArtifactStore,
    Tier,
)
from dfo_apis.stores.database.connection import default_is_broken
from dfo_apis.stores.database.errors import DatasetStoreError, PoolTimeoutError
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    WORKING_TIER_RETENTION,
    FrameLineage,
    LiveSnapshotReader,
    ManifestFacts,
    SnapshotNotFound,
    SnapshotRevoked,
    StoredArtifactLocation,
    StoredVersion,
    VersionFactsMissing,
    VersionState,
    read_servable_version,
    select_servable_locations,
    working_tier_expired,
)
from dfo_apis.stores.dataset_records.warning_formats import rewrite_old_formats
from dfo_apis.stores.specs.errors import IdentityQuarantined
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import LiveSpecReader, SpecReader
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.description.records.facts import (
    SCHEMA_VERSION,
    DescriptionRecord,
    VariableFacts,
)
from dfo_data_tools.description.records.stored import (
    CONTENT_VERSION_PATTERN,
    VERSION_ID_PATTERN,
    same_version_family,
)
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import build_graph_client
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from dfo_data_tools.materialise.frames.content_version import mint_version_from_digest
from dfo_data_tools.materialise.frames.statistics import (
    SERIES_STATISTICS_SCHEMA,
    SeriesFigures,
    SeriesStatisticsSink,
)
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    FRAME1_MEDIA_TYPE,
    frame_entity_columns,
)
from dfo_data_tools.materialise.output.profile import OutputProfile, with_party_kind_coverage
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError
from dfo_data_tools.materialise.rates.recipe_bodies import RECIPE_BODIES
from dfo_data_tools.materialise.rates.recipes import deflation_basis
from dfo_data_tools.materialise.reads.enrichment import is_party_role
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.continued_series import (
    ContinuedSeries,
    continued_series_of_trace,
)
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.vocabulary.columns import REPORTING_ORGANISATION_COLUMN
from dfo_data_tools.platform.vocabulary.roles import AXIS_LABELS, ROLE_AXES
from dfo_data_tools.platform.wire.caller import CALLER_KEY_DIGEST_LENGTH, CALLER_KEY_PREFIXES
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, store_failure_is_permanent
from dfo_data_tools.release.serving.service import get_release_service

if TYPE_CHECKING:
    from dfo_data_tools.assembler.core.ports import (
        FrameStore,
        ReleaseRegistry,
        RevisionStore,
        VocabularySource,
    )
    from presentation_store import ShareStore
    from presentation_store.frame_store import DescriptionReader, RowsPastBound
    from presentation_store.store import DrawnCards


class MaintenanceSettings(BaseSettings):
    """The two artifact buckets, read under the API's own `DATASETS_` names."""

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    artifact_bucket_working: str = Field(min_length=1)
    artifact_bucket_pinned: str = Field(min_length=1)


SWEEP_NAMES_PER_LEG = 20
"""The most object names, or digests, a sweep line carries for one leg."""


def run_copy_claim_sweep(
    *, store: DatasetStore, artifact_store: ArtifactStore, now: Clock = utc_now
) -> int:
    """Settle the pin claims past their lease (`retention_admission.sweep_copy_claims`), emit
    the counts and return how many failed or were left for the next run, so a backlog fails the
    task."""
    settled, failed, deferred = sweep_copy_claims(
        allowances=LiveAllowanceLedger(store=store, limits={}),
        artifacts=artifact_store,
        now=now(),
    )
    emit(
        "datasets_copy_claims_swept",
        settled_claims=settled,
        failed_claims=failed,
        deferred_claims=deferred,
    )
    return failed + deferred


def run_sweep(*, store: DatasetStore, artifact_store: ArtifactStore, now: Clock = utc_now) -> int:
    """Settle expired pin claims, then sweep both tiers whatever that did, emit one line per
    tier with each leg's count and, for each non-empty leg, its first `SWEEP_NAMES_PER_LEG`
    names in sorted order, and return how many claims failed or were left."""
    try:
        failed = run_copy_claim_sweep(store=store, artifact_store=artifact_store, now=now)
    except Exception as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task="sweep", error=str(exc))
        failed = 1
    for report in sweep(store=store, artifact_store=artifact_store, now=now()):
        legs = {
            "orphaned_objects": report.orphaned_objects,
            "missing_objects": report.missing_objects,
            "unreferenced_pinned_digests": report.unreferenced_pinned_digests,
        }
        emit(
            "datasets_reconciliation_sweep",
            tier=report.tier.value,
            expired_working_locations=len(report.expired_working_locations),
            **{leg: len(names) for leg, names in legs.items()},
            **{
                f"{leg}_sample": sorted(names)[:SWEEP_NAMES_PER_LEG]
                for leg, names in legs.items()
                if names
            },
        )
    return failed


def _sweep() -> int:
    return _run_over_artifacts("sweep", run_sweep)


def _sweep_copy_claims() -> int:
    return _run_over_artifacts("sweep-export-claims", run_copy_claim_sweep)


def _run_over_artifacts(task: str, run: Callable[..., int | None]) -> int:
    """Run `run` over the runtime store and both artefact buckets, closing the pool after.
    Exits 1 when `run` returns a non-zero failure count."""
    try:
        settings = MaintenanceSettings()
    except ValidationError as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task=task, error=str(exc))
        return 1
    store = LiveDatasetStore(connections=shared_pool())
    try:
        failures = run(
            store=store,
            artifact_store=LiveArtifactStore(
                buckets={
                    Tier.working: settings.artifact_bucket_working,
                    Tier.pinned: settings.artifact_bucket_pinned,
                },
                inventory=LiveArtifactInventory(store=store),
            ),
        )
    finally:
        close_shared_pool()
    return 1 if failures else 0


class OperationAgeingSettings(BaseSettings):
    """The operation deadline, read under the name the API and the worker read it by."""

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    operation_deadline_seconds: int = Field(default=DEFAULT_OPERATION_DEADLINE_SECONDS, ge=1)


def run_age_operations(
    *, store: DatasetStore, deadline: timedelta, now: Clock | None = None
) -> int:
    """Fail abandoned operations, delete terminal ones and recorded sum refusals past the
    published retention and file reads past `FILE_READ_RETENTION`, and emit the four counts.
    A failed refusal or read delete is logged, its count emitted as `None` beside the others,
    and returned as one failure. Operations are judged on the database's clock, which `now`
    replaces in a test."""
    failed = fail_abandoned_operations(store=store, deadline=deadline, now=now)
    deleted = delete_terminal_operations(store=store, older_than=WORKING_TIER_RETENTION, now=now)
    refusals: int | None = None
    try:
        refusals = delete_aged_sum_refusals(
            store=store,
            older_than=WORKING_TIER_RETENTION,
            now=now if now is not None else utc_now,
        )
    except DatasetsStoreUnavailable as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="age-operations",
            step="delete_aged_sum_refusals",
            error=str(exc),
        )
    reads: int | None = None
    try:
        reads = delete_aged_file_reads(
            store=store,
            older_than=FILE_READ_RETENTION,
            now=now if now is not None else utc_now,
        )
    except DatasetsStoreUnavailable as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="age-operations",
            step="delete_aged_file_reads",
            error=str(exc),
        )
    emit(
        "datasets_operations_aged",
        failed_abandoned_operations=failed,
        deleted_operations=deleted,
        deleted_sum_refusals=refusals,
        deleted_file_reads=reads,
    )
    return 0 if refusals is not None and reads is not None else 1


def _age_operations() -> int:
    try:
        settings = OperationAgeingSettings()
    except ValidationError as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task="age-operations", error=str(exc))
        return 1
    try:
        return run_age_operations(
            store=LiveDatasetStore(connections=shared_pool()),
            deadline=timedelta(seconds=settings.operation_deadline_seconds),
        )
    finally:
        close_shared_pool()


_LABELLED = "'^({})$'".format(
    "|".join(
        (
            "secret-sha256:[0-9a-f]{16}",
            *(
                f"{prefix}[0-9a-f]{{{CALLER_KEY_DIGEST_LENGTH}}}"
                for prefix in CALLER_KEY_PREFIXES.values()
            ),
        )
    )
)
"""Every principal the pin door writes, as a POSIX pattern: a `Principal.label` or a caller key
of any kind in `dfo_data_tools.platform.wire.caller.CALLER_KEY_PREFIXES` (an address's `ip:` key, a vouched
account's `user:` value or a vouched `conversation:` value), so a new caller kind is left alone
without an edit here. A pin principal it does not match is the raw secret the image before
migration 0026 stored."""

SETTLE_STATEMENTS: tuple[str, ...] = (
    "LOCK TABLE datasets.artifact_reference IN SHARE ROW EXCLUSIVE MODE",
    f"""UPDATE datasets.artifact_reference AS labelled
SET created_at = LEAST(labelled.created_at, raw.created_at),
    removed_at = CASE
        WHEN labelled.removed_at IS NULL OR raw.removed_at IS NULL THEN NULL
        ELSE GREATEST(labelled.removed_at, raw.removed_at)
    END
FROM datasets.artifact_reference AS raw
WHERE raw.reference_kind = 'pin'
  AND raw.principal !~ {_LABELLED}
  AND labelled.principal
      = 'secret-sha256:' || left(encode(sha256(convert_to(raw.principal, 'UTF8')), 'hex'), 16)
  AND labelled.artifact_digest = raw.artifact_digest
  AND labelled.subject_id = raw.subject_id
  AND labelled.content_version = raw.content_version
  AND labelled.reference_kind = raw.reference_kind""",
    f"""DELETE FROM datasets.artifact_reference AS raw
USING datasets.artifact_reference AS labelled
WHERE raw.reference_kind = 'pin'
  AND raw.principal !~ {_LABELLED}
  AND labelled.principal
      = 'secret-sha256:' || left(encode(sha256(convert_to(raw.principal, 'UTF8')), 'hex'), 16)
  AND labelled.artifact_digest = raw.artifact_digest
  AND labelled.subject_id = raw.subject_id
  AND labelled.content_version = raw.content_version
  AND labelled.reference_kind = raw.reference_kind""",
    f"""UPDATE datasets.artifact_reference
SET principal = 'secret-sha256:' || left(encode(sha256(convert_to(principal, 'UTF8')), 'hex'), 16)
WHERE reference_kind = 'pin'
  AND principal !~ {_LABELLED}""",
)
"""The statements of `0026_artifact_reference_principal_label.sql`, which the migration
explains, matching only a principal `_LABELLED` does not, so an open caller's `ip:`, `user:` or
`conversation:` key and a second run are left alone. The lock queues pins until the transaction
ends: a pin landing between
the fold and the rewrite would otherwise make the rewrite collide with its row, or leave a raw
row the count reports."""


def run_settle(*, store: DatasetStore) -> int:
    """Run `SETTLE_STATEMENTS` in one transaction, emit the pin references with a raw
    secret, the version rows with no facts and the version rows whose output profile still
    names the enrichment `kind`, at `ERROR` when any exists, and return their number."""
    with store.transaction() as tx:
        for statement in SETTLE_STATEMENTS:
            tx.execute(statement)
        factless = _count(
            tx,
            "SELECT count(*) AS count FROM datasets.version_record "
            "WHERE prepared_at IS NULL AND input_content_versions IS NULL",
        )
        raw = _count(
            tx,
            "SELECT count(*) AS count FROM datasets.artifact_reference "
            f"WHERE reference_kind = 'pin' AND principal !~ {_LABELLED}",
        )
        legacy_party_kind = _count(
            tx,
            "SELECT count(*) AS count FROM datasets.version_record "
            "WHERE output_profile -> 'enrichments' @> '[{\"field\": \"kind\"}]' "
            "OR immutable_body -> 'output_profile' -> 'enrichments' "
            '@> \'[{"field": "kind"}]\'',
        )
    unsettled = factless + raw + legacy_party_kind
    emit(
        "datasets_settled",
        severity="ERROR" if unsettled else "INFO",
        factless_versions=factless,
        raw_pin_principals=raw,
        legacy_party_kind_profiles=legacy_party_kind,
    )
    return unsettled


def run_rewrite_warnings(*, store: DatasetStore) -> None:
    """Rewrite the stored warnings in an old format (`warning_formats.rewrite_old_formats`) and
    emit one `datasets_warnings_rewritten` line counting the rows its committed pages rewrote,
    each page's count added once it has committed. When a page raises, the line is at `ERROR`
    and counts only the committed pages, and the exception propagates."""
    rewritten = 0
    try:
        for page in rewrite_old_formats(store):
            rewritten += page
    except Exception:
        emit("datasets_warnings_rewritten", severity="ERROR", rewritten_warning_rows=rewritten)
        raise
    emit("datasets_warnings_rewritten", severity="INFO", rewritten_warning_rows=rewritten)


def _count(tx: Transaction, sql: str) -> int:
    row = tx.fetch_one(sql)
    # `count(*)` without `GROUP BY` returns exactly one row.
    assert row is not None
    return int(cast(int, row["count"]))


def _settle() -> int:
    try:
        unsettled = run_settle(store=LiveDatasetStore(connections=shared_pool()))
    finally:
        close_shared_pool()
    return 1 if unsettled else 0


def _rewrite_warnings() -> int:
    try:
        run_rewrite_warnings(store=LiveDatasetStore(connections=shared_pool()))
    finally:
        close_shared_pool()
    return 0


def _frame1_only_versions(store: DatasetStore) -> list[tuple[str, str]]:
    """`(subject_id, content_version)` of every version linking a frame1 document and no
    canonical frame with a pinned location, in order. A pinned canonical frame outlives every
    copy, so these are the versions `_exposed_frame1` reads the locations of."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT DISTINCT va.subject_id AS subject_id, va.content_version AS content_version "
            "FROM datasets.version_artifact va "
            "WHERE va.media_type = %s AND NOT EXISTS ("
            "SELECT 1 FROM datasets.version_artifact frame "
            "JOIN datasets.artifact_location pinned "
            "ON pinned.artifact_digest = frame.artifact_digest AND pinned.tier = 'pinned' "
            "WHERE frame.subject_id = va.subject_id "
            "AND frame.content_version = va.content_version "
            "AND frame.rendering_key = %s) "
            "ORDER BY va.subject_id, va.content_version",
            (FRAME1_MEDIA_TYPE, rendering_key(CANONICAL_FRAME_RENDERING)),
        )
    return [(str(row["subject_id"]), str(row["content_version"])) for row in rows]


class Frame1Exposure(StrEnum):
    """Which copy of a version's frame1 document could serve once no canonical copy does
    (`_exposed_frame1`), the most durable first."""

    pinned = "pinned"
    """A pinned copy, which serves for good."""
    working = "working"
    """A working copy within retention."""
    aged = "aged"
    """A working copy past retention whose object is still in the bucket, which a read renews
    (`doors.files._renew`) and then serves for another retention period."""


def _outlives(canonical: StoredArtifactLocation, frame1: StoredArtifactLocation) -> bool:
    """Whether the canonical copy `canonical` stays servable at least as long as the frame1 copy
    `frame1`. A pinned copy serves for good. A working copy serves until its retention ends, so
    it outlives only a working frame1 copy stored no later than it."""
    if canonical.tier == Tier.pinned:
        return True
    return frame1.tier == Tier.working and canonical.stored_at >= frame1.stored_at


def _exposed_frame1(
    locations: Sequence[StoredArtifactLocation],
    *,
    now: datetime,
    working_objects: Callable[[], frozenset[str]],
) -> tuple[Frame1Exposure, StoredArtifactLocation] | None:
    """The most durable frame1 copy among a version's `locations` that no canonical copy
    outlives (`_outlives`), and its `Frame1Exposure`, or `None` when every frame1 copy that
    could serve has such a canonical copy. A read prefers a canonical frame to a frame1
    document only while both serve, so an exposed copy serves a frame1 document, and meets the
    decode cap, once the canonical copies beside it expire. A working copy past retention counts
    only while `working_objects`, the working bucket's object names, has its object."""
    canonical = [
        location for location in locations if is_canonical_frame_rendering(location.rendering)
    ]
    exposed = [
        location
        for location in locations
        if location.media_type == FRAME1_MEDIA_TYPE
        and not any(_outlives(copy, location) for copy in canonical)
    ]
    pinned = next((location for location in exposed if location.tier == Tier.pinned), None)
    if pinned is not None:
        return Frame1Exposure.pinned, pinned
    working = [location for location in exposed if location.tier == Tier.working]
    live = next(
        (location for location in working if not working_tier_expired(location.stored_at, now=now)),
        None,
    )
    if live is not None:
        return Frame1Exposure.working, live
    aged = next(
        (
            location
            for location in working
            if _could_serve(location, now=now, working_objects=working_objects)
        ),
        None,
    )
    return None if aged is None else (Frame1Exposure.aged, aged)


def _could_serve(
    location: StoredArtifactLocation,
    *,
    now: datetime,
    working_objects: Callable[[], frozenset[str]],
) -> bool:
    """Whether a read could still serve the copy at `location`: a pinned copy, a working copy
    within retention, or one past it whose object `working_objects`, the working bucket's
    object names, is still valid. A read renews it (`doors.files._renew`)."""
    if location.tier == Tier.pinned or not working_tier_expired(location.stored_at, now=now):
        return True
    return location.object_name in working_objects()


def _bucket_listings(artifact_store: ArtifactStore) -> Callable[[Tier], frozenset[str]]:
    """Each tier's object names (`ArtifactStore.list`), listed once, on first ask."""
    listed = {tier: cache(partial(artifact_store.list, tier=tier)) for tier in Tier}
    return lambda tier: listed[tier]()


def _frame1_exposures(
    store: DatasetStore, *, now: datetime, objects: Callable[[Tier], frozenset[str]]
) -> Iterator[tuple[str, str, Frame1Exposure, StoredArtifactLocation]]:
    """`(subject_id, content_version, exposure, location)` of every version with a frame1 copy
    no canonical copy outlives (`_exposed_frame1`), in order. The working bucket's listing
    (`objects`) is read only when a version's sole exposed copies are past retention. A version
    a run has converted is left out, so a rerun selects nothing for it."""
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    working_objects = partial(objects, Tier.working)
    for subject_id, content_version in _frame1_only_versions(store):
        exposed = _exposed_frame1(
            reader.read_artifact_locations(subject_id, content_version),
            now=now,
            working_objects=working_objects,
        )
        if exposed is not None:
            yield subject_id, content_version, *exposed


def _hashless_versions(store: DatasetStore) -> list[tuple[str, str]]:
    """`(subject_id, content_version)` of every version recording no `frame_sha256` that links
    a canonical frame, in order."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT v.subject_id AS subject_id, v.content_version AS content_version "
            "FROM datasets.version_record v "
            "WHERE v.frame_sha256 IS NULL AND EXISTS ("
            "SELECT 1 FROM datasets.version_artifact frame "
            "WHERE frame.subject_id = v.subject_id "
            "AND frame.content_version = v.content_version "
            "AND frame.rendering_key = %s) "
            "ORDER BY v.subject_id, v.content_version",
            (rendering_key(CANONICAL_FRAME_RENDERING),),
        )
    return [(str(row["subject_id"]), str(row["content_version"])) for row in rows]


def _hashless_frames(
    store: DatasetStore,
    *,
    now: datetime,
    objects: Callable[[Tier], frozenset[str]],
    leaving: frozenset[tuple[str, str]] = frozenset(),
) -> Iterator[tuple[str, str, list[StoredArtifactLocation]]]:
    """`(subject_id, content_version, copies)` of every version recording no `frame_sha256`
    with a canonical copy a read could still serve (`_could_serve`), in order, but those in
    `leaving`. `copies` are those canonical copies, pinned first, then the newest working copy
    first. A version whose canonical copies are all gone has no frame a read decodes, so it
    is left out. The working bucket's listing (`objects`) is read only when a version's copies
    are all past retention."""
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    working_objects = partial(objects, Tier.working)
    for subject_id, content_version in _hashless_versions(store):
        if (subject_id, content_version) in leaving:
            continue
        canonical = sorted(
            (
                location
                for location in reader.read_artifact_locations(subject_id, content_version)
                if is_canonical_frame_rendering(location.rendering)
            ),
            key=lambda location: (location.tier != Tier.pinned, -location.stored_at.timestamp()),
        )
        live = [
            location
            for location in canonical
            if location.tier == Tier.pinned or not working_tier_expired(location.stored_at, now=now)
        ]
        copies = live or [
            location
            for location in canonical
            if _could_serve(location, now=now, working_objects=working_objects)
        ]
        if copies:
            yield subject_id, content_version, copies


def _stat_vars_unrecorded(
    store: DatasetStore, *, now: datetime
) -> Iterator[tuple[str, str, StoredArtifactLocation, int | None]]:
    """`(subject_id, content_version, location, rows)` of every version whose analysis read
    would count its statistical variables from its stored frame, in order: one whose trace counts no
    observations, that records no statistical variables (`datasets.version_stat_vars`), and whose stored
    frame a read could serve, at `location` (`analysis_roots.stat_vars_frame`). `rows` are the
    rows the version records, or `None` if unknown. Read one version's trace at a time,
    with at most one active reservation."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT v.subject_id AS subject_id, v.content_version AS content_version "
            "FROM datasets.version_record v "
            "WHERE v.trace IS NOT NULL AND NOT EXISTS ("
            "SELECT 1 FROM datasets.version_stat_vars s "
            "WHERE s.subject_id = v.subject_id AND s.content_version = v.content_version) "
            "ORDER BY v.subject_id, v.content_version"
        )
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    for row in rows:
        subject_id, content_version = str(row["subject_id"]), str(row["content_version"])
        with store.transaction() as tx:
            facts = tx.fetch_one(
                "SELECT trace, coverage FROM datasets.version_record "
                "WHERE subject_id = %s AND content_version = %s",
                (subject_id, content_version),
            )
        if facts is None:
            continue
        location = stat_vars_frame(
            cast("Mapping[str, Any]", facts["trace"]),
            reader.read_artifact_locations(subject_id, content_version),
            now=now,
        )
        if location is not None:
            rows = cast("Mapping[str, object]", facts["coverage"] or {}).get("rows")
            yield (
                subject_id,
                content_version,
                location,
                rows if isinstance(rows, int) else None,
            )


def _canonical_frame_sha256(
    copies: Sequence[StoredArtifactLocation], *, artifact_store: ArtifactStore, max_rows: int
) -> str:
    """The frame hash (`dfo_frame_grammar.frame_sha256`, as a publish computes it) of the
    canonical frame the first of `copies` whose object reads has. The frame's rows are read
    from its Parquet footer first, and a frame past `max_rows`, the most rows a decode within
    the job's budget has (`_job_decode_rows`), is refused before any cell is decoded.

    Raises:
        ArtifactNotFoundError, ArtifactIntegrityError: No copy's object reads, as the last
            copy's read raised.
        OverCeilingError: `rows`, past `max_rows`.
        StoredFrameUnreadable: The bytes do not decode as a canonical frame.
    """
    unread: ArtifactStoreError | None = None
    for copy in copies:
        try:
            data = artifact_store.get(artifact_digest=copy.artifact_digest, tier=Tier(copy.tier))
        except (ArtifactNotFoundError, ArtifactIntegrityError) as exc:
            unread = exc
            continue
        rows = stored_frame_row_count(data, media_type=copy.media_type, digest=copy.artifact_digest)
        if rows is not None and rows > max_rows:
            raise OverCeilingError(
                f"canonical frame {copy.artifact_digest} holds {rows} rows, past the "
                f"{max_rows} a decode within the job's budget holds",
                ceiling_kind="rows",
                count=rows,
                cap=max_rows,
            )
        frame = read_stored_frame(data, media_type=copy.media_type, digest=copy.artifact_digest)
        del data
        return frame_sha256(frame)
    assert unread is not None, "no canonical copy to read"
    raise unread


def _job_decode_rows(budget: int) -> int:
    """The most rows of a canonical frame whose decode fits `budget`, the job's one-holder
    ledger (`_job_budget_bytes`), as a render that folds none has them
    (`config.stored_render_rows_fitting`)."""
    return stored_render_rows_fitting(budget, folds=False, fold_max_rows=0)


def _job_budget_bytes() -> int:
    """The budget of the one-holder ledger a maintenance job sizes from its memory, as
    `render-ahead` and the operations worker build it
    (`config.DatasetsBuildSettings.single_holder_bytes`): the most one serial holder can reserve
    within the job's instance, well past the flat charge a serving read decodes within.

    Raises:
        DatasetsConfigError: A Datasets setting does not load, or `worker_groupby_fold_max_rows`
            is set below `async_max_rows` (`DatasetsBuildSettings.one_holder_fold_max_rows`).
        ValueError: `DFO_PUBLIC_SITE_URL`, which the settings read, does not load.
    """
    return DatasetsBuildSettings.from_env().single_holder_bytes


def _check_one_holder(build: DatasetsBuildSettings, *, task: str) -> None:
    """Refuse `task`'s start where its one-holder ledger refuses: a worker fold ceiling below
    `async_max_rows` (`DatasetsBuildSettings.one_holder_fold_max_rows`), or a ledger that,
    beside the idle process, passes the container's memory limit
    (`config.refuse_ledger_past_memory`). A limit that is unknown logs one
    `datasets_memory_limit_unknown` line.

    Raises:
        DatasetsConfigError: Either refuses."""
    if refuse_ledger_past_memory(build) is None:
        emit(
            "datasets_memory_limit_unknown",
            severity="WARNING",
            task=task,
            ledger_bytes=build.single_holder_bytes,
            idle_bytes=build.process_idle_bytes,
        )


def _configured_job_budget(task: str) -> int | None:
    """`_job_budget_bytes`, checked for `task`'s start (`_check_one_holder`), or `None` with one
    `ERROR` `datasets_maintenance_failed` line naming `task` when a setting it reads does not
    load or the check refuses."""
    try:
        build = DatasetsBuildSettings.from_env()
        _check_one_holder(build, task=task)
    except (DatasetsConfigError, ValueError) as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task=task, error=str(exc))
        return None
    return build.single_holder_bytes


def _unconvertible(location: StoredArtifactLocation, *, budget: int) -> bool:
    """Whether the decode of the frame1 document at `location` (`pricing.frame1_decode_bytes`)
    passes `budget`, the job's one-holder ledger (`_job_budget_bytes`), so no run converts it
    and no serving read, whose decode bound is smaller, reads it."""
    return pricing.frame1_decode_bytes(location) > budget


def _emit_unconvertible(
    subject_id: str,
    content_version: str,
    exposure: Frame1Exposure,
    location: StoredArtifactLocation,
    *,
    budget: int,
) -> None:
    """Emit one `ERROR` `datasets_frame1_backfill_unconvertible` line naming a version whose
    frame1 document no run decodes within `budget`. No read can serve that version once the
    decode cap applies, so it blocks the deploy until it is repaired by hand."""
    emit(
        "datasets_frame1_backfill_unconvertible",
        severity="ERROR",
        subject_id=subject_id,
        content_version=content_version,
        exposure=exposure.value,
        artifact_digest=location.artifact_digest,
        size_bytes=location.size_bytes,
        decode_bytes=pricing.frame1_decode_bytes(location),
        budget_bytes=budget,
    )


def _card_load_frame1_max_bytes() -> int:
    """The frame1 decode cap Presentation's card load reads a frame1 document within
    (`presentation_api.config.PresentationSettings`), read from the environment."""
    return Frame1DecodeSettings.from_env().frame1_decode_max_bytes


def _unpresentable(
    location: StoredArtifactLocation, *, rows: int | None, frame1_max_bytes: int
) -> RowsPastBound | None:
    """Why Presentation's card load would refuse a canonical copy of `rows` rows of the frame1
    document at `location` while it reads the document itself, or `None` when it would not: the
    load prefers a canonical copy, so linking that copy would turn a card that loads into one
    that does not (`presentation_store.frame_store.frame_refusal`). A document the load refuses
    on its `frame1_max_bytes` gains nothing from staying unconverted, and `None` rows judge
    nothing."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from presentation_store.frame_store import RowsPastBound, frame_refusal

    if rows is None:
        return None
    if (
        frame_refusal(
            location.media_type, size_bytes=location.size_bytes, frame1_max_bytes=frame1_max_bytes
        )
        is not None
    ):
        return None
    refusal = frame_refusal(CANONICAL_FRAME_MEDIA_TYPE, rows=rows)
    return refusal if isinstance(refusal, RowsPastBound) else None


def _exposure_unpresentable(
    reader: LiveSnapshotReader,
    location: StoredArtifactLocation,
    *,
    subject_id: str,
    content_version: str,
    artifact_store: ArtifactStore,
    frame1_max_bytes: int,
) -> RowsPastBound | None:
    """`_unpresentable` of the version's exposed frame1 copy at `location`, at the rows its
    record states, or, for a version stating none such as a published frame, the rows of the
    document itself, read and decoded. A document that does not read is left to the run, which
    fails on it."""
    rows = _recorded_rows(reader, subject_id, content_version)
    if rows is None:
        try:
            rows = read_stored_frame(
                artifact_store.get(
                    artifact_digest=location.artifact_digest, tier=Tier(location.tier)
                ),
                media_type=FRAME1_MEDIA_TYPE,
                digest=location.artifact_digest,
            ).table.num_rows
        except (ArtifactStoreError, StoredFrameUnreadable):
            return None
    return _unpresentable(location, rows=rows, frame1_max_bytes=frame1_max_bytes)


def _warn_unpresentable(
    subject_id: str,
    content_version: str,
    exposure: Frame1Exposure,
    location: StoredArtifactLocation,
    refusal: RowsPastBound,
) -> None:
    """Emit one `WARNING` `datasets_frame1_backfill_unpresentable` line naming a version left
    unconverted because Presentation's card load would refuse its canonical copy
    (`_unpresentable`). Its frame1 copy keeps serving."""
    emit(
        "datasets_frame1_backfill_unpresentable",
        severity="WARNING",
        subject_id=subject_id,
        content_version=content_version,
        exposure=exposure.value,
        artifact_digest=location.artifact_digest,
        rows=refusal.rows,
        max_rows=refusal.max_rows,
    )


def _nearest_rank(sizes: Sequence[int], percent: int) -> int:
    """The nearest-rank `percent` percentile of the sorted, non-empty `sizes`."""
    return sizes[-(-len(sizes) * percent // 100) - 1]


def _exposure_counts(exposures: Iterable[Frame1Exposure]) -> dict[str, int]:
    """How many of `exposures` each `Frame1Exposure` is, zeros included."""
    tally = Counter(exposures)
    return {exposure.value: tally[exposure] for exposure in Frame1Exposure}


def _emit_frame1_plan(
    planned: list[tuple[Frame1Exposure, int]],
    *,
    unconvertible: int,
    unpresentable: int,
    hashless: int,
    unhashable: int,
    stat_vars_unrecorded: int,
    stat_vars_unreadable: int,
) -> None:
    """Emit the count, the count per `Frame1Exposure` and the size distribution of the frame1
    copies a run would convert, `planned` with each one's exposure and recorded size, the
    count of `unconvertible` and `unpresentable` versions it would leave unconverted, of `hashless` versions it would hash and not convert and of `unhashable` ones it would
    leave unread, and the count of versions whose statistical variables it would read and record
    (`stat_vars_unrecorded`) and would leave unread (`stat_vars_unreadable`)."""
    sizes = sorted(size for _, size in planned)
    emit(
        "datasets_frame1_backfill_planned",
        versions=len(sizes),
        **_exposure_counts(exposure for exposure, _ in planned),
        unconvertible=unconvertible,
        unpresentable=unpresentable,
        hashless=hashless,
        unhashable=unhashable,
        stat_vars_unrecorded=stat_vars_unrecorded,
        stat_vars_unreadable=stat_vars_unreadable,
        total_bytes=sum(sizes),
        p50_bytes=_nearest_rank(sizes, 50) if sizes else None,
        p90_bytes=_nearest_rank(sizes, 90) if sizes else None,
        max_bytes=sizes[-1] if sizes else None,
    )


class Unreadable(StrEnum):
    """Why a backfill cannot compute a missing frame hash (`_unhashable`) or record
    missing statistical variables (`_stat_vars_unreadable`)."""

    object_missing = "object_missing"
    """No stored copy a read could serve has its object in its bucket."""
    past_decode_bound = "past_decode_bound"
    """The version records more rows than a decode within the job's budget holds."""


def _unhashable(
    copies: Sequence[StoredArtifactLocation],
    *,
    rows: int | None,
    max_rows: int,
    objects: Callable[[Tier], frozenset[str]],
) -> Unreadable | None:
    """Why a run cannot hash the version whose canonical `copies` `_hashless_frames` lists,
    from records and bucket listings alone, or `None` when it can: no copy has its object in
    its tier's listing (`objects`), or the `rows` the version records pass `max_rows`, which
    `_canonical_frame_sha256` refuses before it decodes. A version recording no rows is left
    to the run."""
    if not any(copy.object_name in objects(Tier(copy.tier)) for copy in copies):
        return Unreadable.object_missing
    if rows is not None and rows > max_rows:
        return Unreadable.past_decode_bound
    return None


def _recorded_rows(reader: LiveSnapshotReader, subject_id: str, content_version: str) -> int | None:
    """The rows the version's record states its frame has, `None` when it states none."""
    version = reader.read_version(subject_id, content_version)
    if version is None or not isinstance(version.facts, ManifestFacts):
        return None
    rows = version.facts.coverage.get("rows")
    return rows if isinstance(rows, int) else None


def _warn_unreadable(
    event: str,
    *,
    subject_id: str,
    content_version: str,
    artifact_digest: str,
    reason: Unreadable,
    rows: int | None,
    max_rows: int,
) -> None:
    """Emit one `WARNING` `event` line naming a version no run can hash or record statistical variables
    for, and why (`Unreadable`)."""
    emit(
        event,
        severity="WARNING",
        subject_id=subject_id,
        content_version=content_version,
        artifact_digest=artifact_digest,
        reason=reason.value,
        rows=rows,
        max_rows=max_rows,
    )


def _verify_frame1(
    store: DatasetStore,
    *,
    artifact_store: ArtifactStore,
    now: datetime,
    max_rows: int,
    budget: int,
) -> int:
    """Emit one `datasets_frame1_backfill_unconverted` `ERROR` line per version with a frame1
    copy no canonical copy outlives whose decode fits `budget`, one
    `datasets_frame1_backfill_unconvertible` `ERROR` line per such version whose decode does
    not (`_unconvertible`), one `datasets_frame1_backfill_unpresentable` `WARNING` line per
    such version a run leaves unconverted for the card load (`_exposure_unpresentable`), which
    reads the frame1 document of a version recording no rows, one `datasets_frame1_backfill_hashless` `ERROR` line per
    other version a run would hash (`_hashless_frames`) and can, one
    `datasets_frame1_backfill_unhashable` `WARNING` line per such version it cannot, naming why
    (`_unhashable`), the statistical variables lines (`_verify_stat_vars`), and one
    `datasets_frame1_backfill_verified` line with the count of the first in all and per
    `Frame1Exposure`, of the unconvertible ones as `unconvertible`, of the unpresentable ones
    as `unpresentable`, of the second as
    `hashless`, of the third as `unhashable`, and of the versions whose statistical variables a run can and
    cannot record as `stat_vars_unrecorded` and `stat_vars_unreadable`. Return the count of the
    versions a run can convert, hash or record statistical variables for, and of the unconvertible ones: no
    read can serve an unconvertible version once the decode cap applies, so it fails the
    verify until it is repaired by hand. No run changes the unpresentable, unhashable and
    unreadable ones, and a read still serves them, so they never fail it."""
    exposures: list[Frame1Exposure] = []
    exposed: set[tuple[str, str]] = set()
    unconvertible = unpresentable = 0
    objects = _bucket_listings(artifact_store)
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    frame1_max_bytes = _card_load_frame1_max_bytes()
    for subject_id, content_version, exposure, location in _frame1_exposures(
        store, now=now, objects=objects
    ):
        if _unconvertible(location, budget=budget):
            unconvertible += 1
            _emit_unconvertible(subject_id, content_version, exposure, location, budget=budget)
            continue
        refusal = _exposure_unpresentable(
            reader,
            location,
            subject_id=subject_id,
            content_version=content_version,
            artifact_store=artifact_store,
            frame1_max_bytes=frame1_max_bytes,
        )
        if refusal is not None:
            unpresentable += 1
            _warn_unpresentable(subject_id, content_version, exposure, location, refusal)
            continue
        exposures.append(exposure)
        exposed.add((subject_id, content_version))
        emit(
            "datasets_frame1_backfill_unconverted",
            severity="ERROR",
            subject_id=subject_id,
            content_version=content_version,
            exposure=exposure.value,
            artifact_digest=location.artifact_digest,
            size_bytes=location.size_bytes,
        )
    hashless = unhashable = 0
    for subject_id, content_version, copies in _hashless_frames(
        store, now=now, objects=objects, leaving=frozenset(exposed)
    ):
        rows = _recorded_rows(reader, subject_id, content_version)
        reason = _unhashable(copies, rows=rows, max_rows=max_rows, objects=objects)
        if reason is not None:
            unhashable += 1
            _warn_unreadable(
                "datasets_frame1_backfill_unhashable",
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=copies[0].artifact_digest,
                reason=reason,
                rows=rows,
                max_rows=max_rows,
            )
            continue
        hashless += 1
        emit(
            "datasets_frame1_backfill_hashless",
            severity="ERROR",
            subject_id=subject_id,
            content_version=content_version,
            artifact_digest=copies[0].artifact_digest,
        )
    unrecorded, unreadable = _verify_stat_vars(store, now=now, max_rows=max_rows, objects=objects)
    remaining = len(exposures) + unconvertible + hashless + unrecorded
    emit(
        "datasets_frame1_backfill_verified",
        severity="ERROR" if remaining else "INFO",
        versions=len(exposures),
        **_exposure_counts(exposures),
        unconvertible=unconvertible,
        unpresentable=unpresentable,
        hashless=hashless,
        unhashable=unhashable,
        stat_vars_unrecorded=unrecorded,
        stat_vars_unreadable=unreadable,
    )
    return remaining


def _stat_vars_unreadable(
    location: StoredArtifactLocation,
    *,
    rows: int | None,
    max_rows: int,
    objects: Callable[[Tier], frozenset[str]],
) -> Unreadable | None:
    """Why a run cannot record the statistical variables of the version whose stored frame is at
    `location`, from records and bucket listings alone, or `None` when it can: the frame has
    no object in its tier's listing (`objects`), or the `rows` the version records pass
    `max_rows`, which the run leaves unread (`_record_stat_vars`). A version recording no rows
    is left to the run."""
    if location.object_name not in objects(Tier(location.tier)):
        return Unreadable.object_missing
    if rows is not None and rows > max_rows:
        return Unreadable.past_decode_bound
    return None


def _verify_stat_vars(
    store: DatasetStore,
    *,
    now: datetime,
    max_rows: int,
    objects: Callable[[Tier], frozenset[str]],
) -> tuple[int, int]:
    """Emit one `datasets_frame1_backfill_stat_vars_unrecorded` `ERROR` line per version whose
    statistical variables a run would record (`_stat_vars_unrecorded`) and can, and one
    `datasets_frame1_backfill_stat_vars_unreadable` `WARNING` line per such version it cannot,
    naming why (`_stat_vars_unreadable`), and return the count of each."""
    unrecorded = unreadable = 0
    for subject_id, content_version, location, rows in _stat_vars_unrecorded(store, now=now):
        reason = _stat_vars_unreadable(location, rows=rows, max_rows=max_rows, objects=objects)
        if reason is not None:
            unreadable += 1
            _warn_unreadable(
                "datasets_frame1_backfill_stat_vars_unreadable",
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=location.artifact_digest,
                reason=reason,
                rows=rows,
                max_rows=max_rows,
            )
            continue
        unrecorded += 1
        emit(
            "datasets_frame1_backfill_stat_vars_unrecorded",
            severity="ERROR",
            subject_id=subject_id,
            content_version=content_version,
            artifact_digest=location.artifact_digest,
            rows=rows,
        )
    return unrecorded, unreadable


def _stored_canonical_frame(
    frame: Frame, *, subject_id: str, content_version: str, artifact_store: ArtifactStore
) -> ArtifactRecord:
    """Store `frame`, read from a frame1 document, as the version's canonical frame, and check
    that the stored frame reads back as `frame`, so a conversion never changes content. The
    frame is compared, not the document's digest: a document that predates a column the frame
    contains has a different digest from the frame's frame1 bytes.

    Raises:
        ValueError: The stored canonical frame reads back as another frame.
    """
    record = render_and_store_canonical_frame(
        frame_chunks=(frame,),
        subject_id=subject_id,
        content_version=content_version,
        artifact_store=artifact_store,
    )
    stored = read_stored_frame(
        artifact_store.get(artifact_digest=record.artifact_digest, tier=Tier.working),
        media_type=record.media_type,
        digest=record.artifact_digest,
    )
    if stored != frame:
        raise ValueError(f"canonical frame {record.artifact_digest} reads back as another frame")
    return record


def _plan_frame1(
    store: DatasetStore,
    *,
    artifact_store: ArtifactStore,
    now: datetime,
    max_rows: int,
    budget: int,
) -> None:
    """Emit what a run would do (`_emit_frame1_plan`), counting the versions a run would
    convert or leave unconvertible (`_unconvertible`) or unpresentable
    (`_exposure_unpresentable`), hash or leave unhashable
    (`_unhashable`), and record statistical variables for or leave unreadable (`_stat_vars_unreadable`), as
    the verify does, on one listing of each bucket."""
    objects = _bucket_listings(artifact_store)
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    frame1_max_bytes = _card_load_frame1_max_bytes()
    planned: list[tuple[str, str, Frame1Exposure, StoredArtifactLocation]] = []
    unconvertible = unpresentable = 0
    for exposed in _frame1_exposures(store, now=now, objects=objects):
        subject_id, content_version, _, location = exposed
        if _unconvertible(location, budget=budget):
            unconvertible += 1
        elif _exposure_unpresentable(
            reader,
            location,
            subject_id=subject_id,
            content_version=content_version,
            artifact_store=artifact_store,
            frame1_max_bytes=frame1_max_bytes,
        ):
            unpresentable += 1
        else:
            planned.append(exposed)
    hashless = unhashable = 0
    for subject_id, content_version, copies in _hashless_frames(
        store,
        now=now,
        objects=objects,
        leaving=frozenset(
            (subject_id, content_version) for subject_id, content_version, *_ in planned
        ),
    ):
        rows = _recorded_rows(reader, subject_id, content_version)
        if _unhashable(copies, rows=rows, max_rows=max_rows, objects=objects) is None:
            hashless += 1
        else:
            unhashable += 1
    unrecorded = unreadable = 0
    for *_, location, rows in _stat_vars_unrecorded(store, now=now):
        if _stat_vars_unreadable(location, rows=rows, max_rows=max_rows, objects=objects) is None:
            unrecorded += 1
        else:
            unreadable += 1
    _emit_frame1_plan(
        [(exposure, location.size_bytes) for _, _, exposure, location in planned],
        unconvertible=unconvertible,
        unpresentable=unpresentable,
        hashless=hashless,
        unhashable=unhashable,
        stat_vars_unrecorded=unrecorded,
        stat_vars_unreadable=unreadable,
    )


def _working_writer(
    artifact_store: ArtifactStore, *, frame1: StoredArtifactLocation, now: datetime
) -> ArtifactStore:
    """The store a working canonical copy outliving the working frame1 copy `frame1` is
    written through. Bytes already in the working tier deduplicate and keep their `stored_at`,
    so a renewing view (`RenewingArtifactStore.renewing`) judges retention as far ahead as
    `frame1` has left, and renews a canonical copy stored before `frame1`."""
    if not isinstance(artifact_store, RenewingArtifactStore):
        return artifact_store
    left = frame1.stored_at + WORKING_TIER_RETENTION - now
    return artifact_store.renewing(within=max(left, timedelta(0)))


def run_backfill_frame1(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    dry_run: bool = False,
    verify: bool = False,
    max_rows: int | None = None,
    budget_bytes: int | None = None,
    now: Clock = utc_now,
) -> int:
    """Give every version with a frame1 copy no canonical copy outlives (`_frame1_exposures`)
    a canonical frame that does, emit the counts, and return the number of versions it could
    not convert. The frame is read from that frame1 copy and its canonical frame is stored in
    the working tier, then copied to the pinned tier when the copy is pinned, or written
    through `_working_writer` when it is not, so the new copy outlives it. In one transaction
    the canonical frame is linked, given the references of the frame1 document it replaces,
    and its hash (`dfo_frame_grammar.frame_sha256`, as a publish computes it) recorded as the
    version's `frame_sha256` when the version has none. A version that fails, its document
    unreadable included, emits `datasets_frame1_backfill_failed` naming it, and the run goes on
    to the next. Each version commits independently, so a run cut short resumes from the versions
    still unconverted. Each document's decode is priced from its recorded size
    (`pricing.frame1_decode_bytes`) before it is read, against `budget_bytes`, the budget of
    the job's one-holder ledger (`_job_budget_bytes` unless given), so a document past the
    serving decode cap converts while its decode fits the job's memory. A document past the
    budget is left unread with the verify's `ERROR` `datasets_frame1_backfill_unconvertible`
    line, counted `unconvertible` and returned with the failures, since no run converts it and
    no read serves it. A version whose canonical copy Presentation's card load would refuse
    while it reads the frame1 document (`_unpresentable`) is left unconverted, judged on the
    rows its record states before the document is read and on the rows the document has
    once it is, with the verify's `WARNING` `datasets_frame1_backfill_unpresentable` line, and
    counted `unpresentable`, since its frame1 copy keeps serving.

    It then records the frame hash of every version still recording none whose canonical frame
    a read could serve (`_hashless_frames`), a version converted before conversions recorded
    it among them, read from its canonical frame within `max_rows`, the rows a decode within
    the budget has (`_job_decode_rows`) unless given (`_canonical_frame_sha256`), with the same guard. A version the verify lists as
    unhashable (`_unhashable`) is left unread with the verify's `WARNING`
    `datasets_frame1_backfill_unhashable` line, since no run changes it. A version that fails
    emits `datasets_frame1_backfill_failed` with `step` `hash`, those of the conversion
    with `convert`, and `datasets_frame1_backfilled` counts the `hashed` and `unhashable`
    versions beside the `converted` and `unconvertible` ones.

    Last it records the statistical variables of every version whose analysis read would count them from
    its stored frame (`_stat_vars_unrecorded`): a version whose trace counts no observations,
    with no statistical variables recorded and a stored frame a read could serve. It reads that frame's
    `stat_var` column (`analysis_roots.frame_stat_vars`) and records the statistical variables as the read
    would (`VersionLister.record_frame_stat_vars`), so serving reads them from records and
    never from the frame. A version the verify lists as unreadable (`_stat_vars_unreadable`:
    its frame's object is not in its bucket, or it records more rows than `max_rows`) is left
    unread with the verify's `WARNING` `datasets_frame1_backfill_stat_vars_unreadable` line,
    and a canonical frame past `max_rows` is refused on its Parquet row count before any cell
    is decoded. A version that fails, its bytes gone after the listing included, emits
    `datasets_frame1_backfill_failed` with `step` `stat_vars`, and
    `datasets_frame1_backfilled` counts the `stat_vars_recorded` and `stat_vars_unreadable`.
    It returns the failed and unconvertible versions, so a run exits 0 whenever its verify
    would.

    With `dry_run` it writes nothing and emits `datasets_frame1_backfill_planned`
    (`_plan_frame1`): the count of the versions it would convert, in all and per
    `Frame1Exposure`, the total, median, 90th-percentile and largest recorded size of their
    frame1 copies, the count of the other versions it would hash (`hashless`) and would leave
    unhashable (`unhashable`), and of the versions whose statistical variables it would read and record
    (`stat_vars_unrecorded`) and would leave unreadable (`stat_vars_unreadable`), with the
    `unpresentable` count, so its counts are the verify's. With `verify` it writes nothing and returns the count of
    the versions a run can still convert, hash or record statistical variables for (`_verify_frame1`),
    within `max_rows` as the run reads, so the job fails while any remain."""
    budget = _job_budget_bytes() if budget_bytes is None else budget_bytes
    rows = _job_decode_rows(budget) if max_rows is None else max_rows
    if verify:
        return _verify_frame1(
            store, artifact_store=artifact_store, now=now(), max_rows=rows, budget=budget
        )
    if dry_run:
        _plan_frame1(store, artifact_store=artifact_store, now=now(), max_rows=rows, budget=budget)
        return 0
    writer = LiveVersionRecordWriter(store=store)
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    frame1_max_bytes = _card_load_frame1_max_bytes()
    converted = unconvertible = unpresentable = failed = 0
    for subject_id, content_version, exposure, location in _frame1_exposures(
        store, now=now(), objects=_bucket_listings(artifact_store)
    ):
        digest = location.artifact_digest
        if _unconvertible(location, budget=budget):
            unconvertible += 1
            _emit_unconvertible(subject_id, content_version, exposure, location, budget=budget)
            continue
        refusal = _unpresentable(
            location,
            rows=_recorded_rows(reader, subject_id, content_version),
            frame1_max_bytes=frame1_max_bytes,
        )
        if refusal is not None:
            unpresentable += 1
            _warn_unpresentable(subject_id, content_version, exposure, location, refusal)
            continue
        try:
            frame = read_stored_frame(
                artifact_store.get(artifact_digest=digest, tier=Tier(location.tier)),
                media_type=FRAME1_MEDIA_TYPE,
                digest=digest,
            )
            refusal = _unpresentable(
                location, rows=frame.table.num_rows, frame1_max_bytes=frame1_max_bytes
            )
            if refusal is not None:
                unpresentable += 1
                _warn_unpresentable(subject_id, content_version, exposure, location, refusal)
                continue
            record = _stored_canonical_frame(
                frame,
                subject_id=subject_id,
                content_version=content_version,
                artifact_store=(
                    artifact_store
                    if exposure == Frame1Exposure.pinned
                    else _working_writer(artifact_store, frame1=location, now=now())
                ),
            )
            if exposure == Frame1Exposure.pinned:
                artifact_store.copy(
                    record.artifact_digest, from_tier=Tier.working, to_tier=Tier.pinned
                )
            writer.record_replacement_artifact(
                subject_id=subject_id,
                content_version=content_version,
                artifact=ArtifactRecord(
                    artifact_digest=record.artifact_digest,
                    rendering=record.rendering,
                    media_type=record.media_type,
                ),
                replaces=digest,
                frame_sha256=frame_sha256(frame),
            )
        except (
            ArtifactStoreError,
            DatasetsStoreUnavailable,
            StoredFrameUnreadable,
            ValueError,
        ) as exc:
            failed += 1
            emit(
                "datasets_frame1_backfill_failed",
                severity="ERROR",
                step="convert",
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=digest,
                error=f"{type(exc).__name__}: {exc}",
            )
            continue
        converted += 1
    # Listed after the conversions, so the canonical copies they stored are in the listing.
    objects = _bucket_listings(artifact_store)
    hashed = unhashable = 0
    for subject_id, content_version, copies in _hashless_frames(store, now=now(), objects=objects):
        version_rows = _recorded_rows(reader, subject_id, content_version)
        reason = _unhashable(copies, rows=version_rows, max_rows=rows, objects=objects)
        if reason is not None:
            unhashable += 1
            _warn_unreadable(
                "datasets_frame1_backfill_unhashable",
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=copies[0].artifact_digest,
                reason=reason,
                rows=version_rows,
                max_rows=rows,
            )
            continue
        try:
            writer.record_frame_sha256(
                subject_id=subject_id,
                content_version=content_version,
                frame_sha256=_canonical_frame_sha256(
                    copies, artifact_store=artifact_store, max_rows=rows
                ),
            )
        except (
            ArtifactStoreError,
            DatasetsStoreUnavailable,
            OverCeilingError,
            StoredFrameUnreadable,
        ) as exc:
            failed += 1
            emit(
                "datasets_frame1_backfill_failed",
                severity="ERROR",
                step="hash",
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=copies[0].artifact_digest,
                error=f"{type(exc).__name__}: {exc}",
            )
            continue
        hashed += 1
    recorded, unreadable, stat_vars_failed = _record_stat_vars(
        store, artifact_store=artifact_store, now=now, max_rows=rows, objects=objects
    )
    failed += stat_vars_failed
    emit(
        "datasets_frame1_backfilled",
        converted=converted,
        unconvertible=unconvertible,
        unpresentable=unpresentable,
        hashed=hashed,
        stat_vars_recorded=recorded,
        unhashable=unhashable,
        stat_vars_unreadable=unreadable,
        failed=failed,
    )
    return failed + unconvertible


def _record_stat_vars(
    store: DatasetStore,
    *,
    artifact_store: ArtifactStore,
    now: Clock,
    max_rows: int,
    objects: Callable[[Tier], frozenset[str]],
) -> tuple[int, int, int]:
    """Record the statistical variables of every version `_stat_vars_unrecorded` names, read from its
    stored frame (`analysis_roots.frame_stat_vars`), and return how many it recorded, how many
    it left unread and how many failed. A version whose statistical variables the verify lists as
    unreadable (`_stat_vars_unreadable`: its frame's object is not in `objects`, or it records
    more rows than `max_rows`) is left unread with the verify's `WARNING`
    `datasets_frame1_backfill_stat_vars_unreadable` line, and each failure is logged as one
    `datasets_frame1_backfill_failed` `ERROR` line with `step` `stat_vars`."""
    lister = LiveVersionLister(store=store)
    recorded = unreadable = failed = 0
    for subject_id, content_version, location, rows in _stat_vars_unrecorded(store, now=now()):
        reason = _stat_vars_unreadable(location, rows=rows, max_rows=max_rows, objects=objects)
        if reason is not None:
            unreadable += 1
            _warn_unreadable(
                "datasets_frame1_backfill_stat_vars_unreadable",
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=location.artifact_digest,
                reason=reason,
                rows=rows,
                max_rows=max_rows,
            )
            continue
        try:
            stat_vars = frame_stat_vars(location, artifact_store=artifact_store, max_rows=max_rows)
            if stat_vars is not None:
                lister.record_frame_stat_vars(
                    subject_id, content_version, stat_vars=stat_vars, recorded_at=now()
                )
        except (
            ArtifactStoreError,
            DatasetsStoreUnavailable,
            OverCeilingError,
            StoredFrameUnreadable,
        ) as exc:
            error = f"{type(exc).__name__}: {exc}"
        else:
            if stat_vars is not None:
                recorded += 1
                continue
            error = "the stored frame's bytes are gone"
        failed += 1
        emit(
            "datasets_frame1_backfill_failed",
            severity="ERROR",
            step="stat_vars",
            subject_id=subject_id,
            content_version=content_version,
            artifact_digest=location.artifact_digest,
            error=error,
        )
    return recorded, unreadable, failed


def _backfill_frame1(dry_run: bool, verify: bool) -> int:
    budget = _configured_job_budget("backfill-frame1")
    if budget is None:
        return 1
    return _run_over_artifacts(
        "backfill-frame1",
        partial(run_backfill_frame1, dry_run=dry_run, verify=verify, budget_bytes=budget),
    )


# The datasets maintenance Job's timeout is 3600 seconds. A backfill starts no version after
# this long, leaving the rest of the hour to the version in hand.
BACKFILL_DESCRIPTIONS_BUDGET = timedelta(minutes=45)


def _clears_on_retry(exc: BaseException) -> bool:
    """Whether a later run can get past `exc`. Only these can: the store unreachable (a broken
    connection, `default_is_broken`), its pool exhausted, a SQLSTATE `store_failure_is_permanent`
    treats as transient, the artefact inventory's lookup failing in the store
    (`ArtifactInventoryError`, which wraps only a store failure), and the artefact store's
    transport failing, timing out or answering 429 or 5xx. Anything else, such as an object
    whose bytes hash to a different digest, is permanent."""
    if default_is_broken(exc) or isinstance(exc, PoolTimeoutError | ArtifactInventoryError):
        return True
    if isinstance(exc, DatasetsStoreUnavailable):
        return not store_failure_is_permanent(exc.sqlstate)
    if isinstance(exc, pg8000.exceptions.DatabaseError):
        sqlstate = extract_sqlstate(exc)
        return sqlstate is not None and not store_failure_is_permanent(sqlstate)
    return isinstance(exc, ServerError | TooManyRequests | RetryError | TransportError)


# Description rows checked for validity per query of `_invalid_record_versions`.
_RECORD_SCAN_PAGE = 500


def _unrecorded_versions(store: DatasetStore) -> list[tuple[str, str, datetime]]:
    """`(subject_id, content_version, recorded_at)` of every dataset or frame version row that
    has no description record, or one that fails validation, those that collapse no other
    version first, each group recorded last first."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT v.subject_id AS subject_id, v.content_version AS content_version, "
            "v.recorded_at AS recorded_at, v.base_content_version AS base_content_version "
            "FROM datasets.version_record v "
            "WHERE v.subject_kind = 'spec' AND NOT EXISTS ("
            "SELECT 1 FROM datasets.description_record d "
            "WHERE d.subject_id = v.subject_id AND d.content_version = v.content_version)"
        )
    versions = [*rows, *_invalid_record_versions(store)]
    versions.sort(key=lambda row: (str(row["subject_id"]), str(row["content_version"])))
    versions.sort(key=lambda row: cast(datetime, row["recorded_at"]), reverse=True)
    versions.sort(key=lambda row: row["base_content_version"] is not None)
    return [
        (str(row["subject_id"]), str(row["content_version"]), cast(datetime, row["recorded_at"]))
        for row in versions
    ]


def _invalid_record_versions(store: DatasetStore) -> list[Mapping[str, object]]:
    """The version rows whose description record, of this image's schema version or an
    earlier one, fails validation, each logged by `validated_record`, read
    `_RECORD_SCAN_PAGE` records at a time. A record of a later schema version is a later
    image's, which this image leaves alone."""
    invalid: list[Mapping[str, object]] = []
    after = ("", "")
    while True:
        with store.transaction() as tx:
            page = tx.fetch_all(
                "SELECT d.subject_id AS subject_id, d.content_version AS content_version, "
                "d.schema_version AS schema_version, d.record AS record, "
                "v.recorded_at AS recorded_at, "
                "v.base_content_version AS base_content_version "
                "FROM datasets.description_record d JOIN datasets.version_record v "
                "ON v.subject_id = d.subject_id AND v.content_version = d.content_version "
                "WHERE (d.subject_id, d.content_version) > (%s, %s) "
                "AND d.schema_version <= %s "
                "ORDER BY d.subject_id, d.content_version LIMIT %s",
                (*after, SCHEMA_VERSION, _RECORD_SCAN_PAGE),
            )
        invalid.extend(
            row
            for row in page
            if validated_record(
                row["record"],
                schema_version=cast(int, row["schema_version"]),
                id=str(row["subject_id"]),
                content_version=str(row["content_version"]),
            )
            is None
        )
        if len(page) < _RECORD_SCAN_PAGE:
            return invalid
        after = (str(page[-1]["subject_id"]), str(page[-1]["content_version"]))


def _held_bytes(
    artifact_store: ArtifactStore, location: StoredArtifactLocation | None
) -> bytes | None:
    """The bytes at `location`, or `None` when there is none or its object is gone. Any other
    artefact store failure raises, so a passing outage stays distinguishable from missing data."""
    if location is None:
        return None
    try:
        return artifact_store.get(
            artifact_digest=location.artifact_digest, tier=Tier(location.tier)
        )
    except ArtifactNotFoundError:
        return None


def _statistics_figures(data: bytes, *, continuing: Sequence[ContinuedSeries]) -> SeriesFigures:
    sink = SeriesStatisticsSink(continuing=continuing)
    sink.write(pq.read_table(pa.BufferReader(data), schema=SERIES_STATISTICS_SCHEMA))
    return sink.finish().figures


def _inline_statistics_figures(
    store: DatasetStore,
    *,
    subject_id: str,
    content_version: str,
    continuing: Sequence[ContinuedSeries],
) -> SeriesFigures | None:
    """Counts from the per-group `statistics` list a body stored before the
    statistics artefact existed, or `None` when the body has no such list."""
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, content_version),
        )
    body = None if row is None else row["immutable_body"]
    entries = body.get("statistics") if isinstance(body, Mapping) else None
    if not isinstance(entries, list):
        return None
    sink = SeriesStatisticsSink(continuing=continuing)
    sink.write(
        pa.Table.from_pylist(
            [_statistics_row(cast("Mapping[str, object]", entry)) for entry in entries],
            schema=SERIES_STATISTICS_SCHEMA,
        )
    )
    return sink.finish().figures


def _statistics_row(entry: Mapping[str, object]) -> dict[str, object]:
    """One inline statistics entry as a `series-statistics/1` row."""
    points = {
        name: cast("Mapping[str, object]", entry[name])
        for name in ("first", "latest", "minimum", "maximum")
    }
    change = cast("Mapping[str, object] | None", entry.get("change")) or {}
    return {
        "stat_var": entry["stat_var"],
        "entities": entry["entities"],
        "facet": json.dumps(entry["facet"], sort_keys=True, separators=(",", ":")),
        "observations": entry["observations"],
        **{f"{name}_value": point["value"] for name, point in points.items()},
        **{f"{name}_period": point["period"] for name, point in points.items()},
        "change_absolute": change.get("absolute"),
        "change_percent": change.get("percent"),
    }


def _stored_frame(
    artifact_store: ArtifactStore, servable: Sequence[StoredArtifactLocation]
) -> Frame | None:
    """The version's stored frame, its canonical frame or its frame1 document, while a tier
    has it."""
    location = stored_frame_location(servable)
    data = _held_bytes(artifact_store, location)
    if location is None or data is None:
        return None
    return read_stored_frame(data, media_type=location.media_type, digest=location.artifact_digest)


def run_backfill_continuations(*, store: DatasetStore, deadline: datetime, now: Clock) -> None:
    """Fill `continuations` on every published frame's version row with none, oldest
    first, starting none once `deadline` has passed, and emit the counts.

    Each version's continuations derive as its publish derives them
    (`lineage_continuations.derived_continuations`): from the versions its record's `retrieve`
    steps name, else from those its stored lineage lists. An older version is filled before the
    versions computed from it, which then take its entries as stored. The update has the row
    to `continuations IS NULL`, so a second run, or a row a publish filled meanwhile, changes
    nothing. A version that fails is logged with its traceback and tried again on the next run.
    """
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version FROM datasets.version_record "
            "WHERE input_content_versions IS NOT NULL AND continuations IS NULL "
            "ORDER BY recorded_at, subject_id, content_version"
        )
    filled = failed = remaining = 0
    for position, row in enumerate(rows):
        if now() >= deadline:
            remaining = len(rows) - position
            break
        subject_id, content_version = str(row["subject_id"]), str(row["content_version"])
        try:
            version = reader.read_version(subject_id, content_version)
            if version is None or not isinstance(version.facts, FrameLineage):
                continue
            with store.transaction() as tx:
                record = read_description(tx, id=subject_id, content_version=content_version)
            steps = None if record is None else record.steps
            entries = derived_continuations(
                lineage_inputs(
                    steps_inputs=None if steps is None else computed_inputs(steps),
                    lineage=version.facts,
                ),
                reader=reader,
            )
            with store.transaction() as tx:
                tx.execute(
                    "UPDATE datasets.version_record SET continuations = %s "
                    "WHERE subject_id = %s AND content_version = %s AND continuations IS NULL",
                    (json.dumps(entries), subject_id, content_version),
                )
        except Exception as exc:
            # One version that fails is skipped. The run continues with the others.
            failed += 1
            emit(
                "datasets_continuations_backfill_failed",
                severity="ERROR",
                subject_id=subject_id,
                content_version=content_version,
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )
            continue
        filled += 1
    emit("datasets_continuations_backfilled", filled=filled, failed=failed, remaining=remaining)


def run_backfill_descriptions(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    code_index: CodeIndex,
    now: Clock = utc_now,
    budget: timedelta = BACKFILL_DESCRIPTIONS_BUDGET,
) -> int:
    """Write a backfilled description record for every version with none, starting none
    once `budget` has passed, emit the counts, and return the number of versions that failed
    transiently when it read none, else 0.

    A version fails transiently when a later run can get past its failure (`_clears_on_retry`):
    the store or the artefact store unreachable, timing out or overloaded. Every other failure
    is permanent: building its record raises, or a stored row or object it reads is damaged.
    Each failure is logged with its traceback, and the
    version is skipped and tried again on the next run. Only a run that read no version and
    met a transient failure exits non-zero, so an outage fails it and versions that can never be
    described do not. A collapse whose base has no record, as when the base failed earlier in
    the run, is logged with both content versions and counted as a permanent failure, so a
    later run derives it from the base's record."""
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    deadline = now() + budget
    run_backfill_continuations(store=store, deadline=deadline, now=now)
    versions = _unrecorded_versions(store)
    backfilled = failed = transient = read = remaining = 0
    for position, (subject_id, content_version, recorded_at) in enumerate(versions):
        if now() >= deadline:
            remaining = len(versions) - position
            break
        try:
            state = reader.read_version_state(subject_id, content_version)
            if state is None:
                read += 1
                continue
            base = _base_record(store, state.version)
            if state.version.base_content_version is not None and base is None:
                failed += 1
                emit(
                    "datasets_description_backfill_base_unrecorded",
                    severity="ERROR",
                    subject_id=subject_id,
                    content_version=content_version,
                    base_content_version=state.version.base_content_version,
                )
                continue
            backfilled_at = now()
            servable = select_servable_locations(state.locations, now=backfilled_at)
            statistics = frame = None
            if isinstance(state.version.facts, FrameLineage):
                frame = _stored_frame(artifact_store, servable)
            else:
                data = _held_bytes(
                    artifact_store,
                    next((loc for loc in servable if is_statistics_rendering(loc.rendering)), None),
                )
                continuing = continued_series_of_trace(state.version.facts.trace)
                statistics = (
                    _statistics_figures(data, continuing=continuing)
                    if data is not None
                    else _inline_statistics_figures(
                        store,
                        subject_id=subject_id,
                        content_version=content_version,
                        continuing=continuing,
                    )
                )
            record, unstated_warnings = backfill_record(
                state.version,
                statistics=statistics,
                frame=frame,
                code_index=code_index,
                recorded_at=recorded_at,
                backfilled_at=backfilled_at,
                base=base,
                summed=_version_sums(state),
            )
            with store.transaction() as tx:
                written = insert_description(tx, record, recorded_at=backfilled_at)
        except Exception as exc:
            # One version that fails is skipped. The run continues so every other version is
            # backfilled.
            failed += 1
            outage = _clears_on_retry(exc)
            if outage:
                transient += 1
            emit(
                "datasets_description_backfill_failed",
                severity="ERROR",
                subject_id=subject_id,
                content_version=content_version,
                transient=outage,
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )
            continue
        read += 1
        if not written:
            continue
        backfilled += 1
        for code in unstated_warnings:
            emit(
                "datasets_description_backfill_warning_unstated",
                severity="WARNING",
                subject_id=subject_id,
                content_version=content_version,
                warning_code=code,
            )
    emit(
        "datasets_descriptions_backfilled",
        backfilled=backfilled,
        failed=failed,
        transient=transient,
        remaining=remaining,
        code_index=code_index.stamp.content_hash,
    )
    return 0 if read else transient


def _version_sums(state: VersionState) -> bool:
    """Whether the version in `state` sums its definition's variables, as a backfilled
    record states it: a published frame always, a derived version as the frames that serve it
    read its frame (`recorded_rendering.own_frame_mode`), and one whose record cannot say
    as the files linked under it read (`recorded_rendering.derived_version_sums`)."""
    version = state.version
    if isinstance(version.facts, FrameLineage) or version.base_content_version is None:
        return True
    renderings = [location.rendering for location in state.locations]
    mode = own_frame_mode(version, renderings=renderings)
    if mode is not None:
        return mode is FrameMode.SUMMED
    return derived_version_sums(version.facts.trace, renderings)


def _base_record(store: DatasetStore, version: StoredVersion) -> DescriptionRecord | None:
    """The record of the version `version` collapses, `None` when it collapses none or its
    base has no record."""
    if version.base_content_version is None:
        return None
    with store.transaction() as tx:
        return read_description(
            tx, id=version.subject_id, content_version=version.base_content_version
        )


def _backfill_descriptions() -> int:
    # The run reads one code index, the served graph release's.
    with bound_served_release(get_release_service()):
        return _run_over_artifacts(
            "backfill-descriptions", partial(run_backfill_descriptions, code_index=get_index())
        )


class WarningBackfillSettings(BaseSettings):
    """The graph token and SDMX timeout a mint reads with, under the API's own names.
    `DatasetsBuildSettings` holds both but also reads `DFO_PUBLIC_SITE_URL`, which the job does
    not set."""

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    graph_token: str = ""
    sdmx_timeout_seconds: int = Field(default=90, ge=1)


def _backfill_warnings(dry_run: bool) -> int:
    """Run `warning_backfill.run_backfill_warnings` over the rows it rewrites, and with
    `dry_run` the rows in the new format. With none it opens no release and builds no client."""
    deadline = utc_now() + BACKFILL_DESCRIPTIONS_BUDGET
    try:
        backfill = WarningBackfillSettings()
    except ValidationError as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="backfill-warnings",
            error=str(exc),
        )
        return 1
    store = LiveDatasetStore(connections=shared_pool())
    try:
        rows = select_rows(store, new_format=dry_run)
        if not rows:
            emit_nothing_backfilled(store, dry_run=dry_run)
            return 0
        try:
            settings = DatasetsSettings.from_env()
        except DatasetsConfigError as exc:
            emit(
                "datasets_maintenance_failed",
                severity="ERROR",
                task="backfill-warnings",
                error=str(exc),
            )
            return 1
        with ExitStack() as stack:
            stack.enter_context(bound_served_release(get_release_service()))
            stack.enter_context(bound_catalogue(get_catalogue_service().snapshot()))
            graph = build_graph_client(
                base_url=settings.graph_base_url,
                token=backfill.graph_token,
                un_base_url=settings.un_graph_base_url,
                un_availability=SdmxClient(
                    base_url=settings.un_graph_base_url, timeout=backfill.sdmx_timeout_seconds
                ),
                **settings.graph_cache_options(),
            )
            stack.callback(graph.close)
            sdmx = SdmxClient(
                base_url=settings.sdmx_base_url,
                token=backfill.graph_token,
                timeout=backfill.sdmx_timeout_seconds,
            )
            stack.callback(sdmx.close)
            unfinished = run_backfill_warnings(
                rows,
                store=store,
                readers=Readers(
                    graph=graph,
                    availability=sdmx,
                    code_index=get_index(),
                    coverage=get_coverage_service().snapshot().index,
                ),
                dry_run=dry_run,
                deadline=deadline,
                now=utc_now,
                clears_on_retry=_clears_on_retry,
            )
    finally:
        close_shared_pool()
    return 1 if unfinished else 0


def run_backfill_within_sets(
    *, store: DatasetStore, code_index: CodeIndex, apply: bool = False, now: Clock = utc_now
) -> int:
    """Fill `within_set` on every stored `spec_` record whose definition binds a set its
    dimension does not include, emit one line per record with its title before and after, and
    the counts, and return how many records failed.

    A record is selected when a slot of its version's stored definition is bound to a set of
    two or more codes, the record has that slot's dimension, and the dimension has neither
    `within` nor `within_set` (`description_record.unrecorded_sets`), which marks a record written before
    sets were recorded. The set is read from the definition as a mint reads it, and each title
    is the one a mint composes (`version_descriptions.mint_title`), over today's code index and
    the labels the record has. Without `apply` the run writes nothing. With it each record
    is filled through `description_store.fill_late_fields`, with basis `backfill`, and a
    record with a title composed at mint (`evidence.title`) takes the new one with it. A
    filled record has its set, so a second run selects nothing. A record of a later schema
    version, or one failing validation, is left to `backfill-descriptions`.

    A summed collapse made before sets were recorded summed the set's dimension away, which
    no fill restores. Each is logged as `datasets_within_set_backfill_dropped` and counted.
    """
    selected = filled = dropped = failed = 0
    after = ("", "")
    while True:
        with store.transaction() as tx:
            page = tx.fetch_all(
                "SELECT d.subject_id AS subject_id, d.content_version AS content_version, "
                "d.schema_version AS schema_version, d.record AS record, "
                "v.definition AS definition "
                "FROM datasets.description_record d JOIN datasets.version_record v "
                "ON v.subject_id = d.subject_id AND v.content_version = d.content_version "
                "WHERE v.subject_kind = 'spec' AND v.definition IS NOT NULL "
                "AND (d.subject_id, d.content_version) > (%s, %s) "
                "AND d.schema_version <= %s "
                "ORDER BY d.subject_id, d.content_version LIMIT %s",
                (*after, SCHEMA_VERSION, _RECORD_SCAN_PAGE),
            )
        for row in page:
            subject_id, content_version = str(row["subject_id"]), str(row["content_version"])
            try:
                record = validated_record(
                    row["record"],
                    schema_version=cast(int, row["schema_version"]),
                    id=subject_id,
                    content_version=content_version,
                )
                if record is None:
                    continue
                found = unrecorded_sets(
                    record,
                    definition=cast("Mapping[str, object]", row["definition"]),
                    code_index=code_index,
                )
                if found.dropped:
                    dropped += 1
                    emit(
                        "datasets_within_set_backfill_dropped",
                        severity="WARNING",
                        subject_id=subject_id,
                        content_version=content_version,
                        properties=found.dropped,
                    )
                if not found.fills:
                    continue
                selected += 1
                old_title = _mint_title(record, code_index)
                new_title = _mint_title(_with_sets(record, found.fills), code_index)
                if apply:
                    with store.transaction() as tx:
                        written = fill_late_fields(
                            tx,
                            id=subject_id,
                            content_version=content_version,
                            values={
                                f"variables.dimensions.{position}.within_set": [*refs]
                                for position, refs in found.fills.items()
                            },
                            arrived=now(),
                            basis="backfill",
                            derived=(
                                {"evidence.title": new_title}
                                if record.evidence.title is not None and new_title is not None
                                else None
                            ),
                        )
                    if not written:
                        # A concurrent filler won. Its run reports the record.
                        continue
                    filled += 1
            except Exception as exc:
                # One record that fails is skipped and the run continues with the others.
                failed += 1
                emit(
                    "datasets_within_set_backfill_failed",
                    severity="ERROR",
                    subject_id=subject_id,
                    content_version=content_version,
                    error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                )
                continue
            emit(
                "datasets_within_set_backfill_filled"
                if apply
                else "datasets_within_set_backfill_planned",
                subject_id=subject_id,
                content_version=content_version,
                old_title=old_title,
                new_title=new_title,
            )
        if len(page) < _RECORD_SCAN_PAGE:
            break
        after = (str(page[-1]["subject_id"]), str(page[-1]["content_version"]))
    emit(
        "datasets_within_sets_backfilled",
        severity="ERROR" if failed else "INFO",
        applied=apply,
        selected=selected,
        filled=filled,
        dropped=dropped,
        failed=failed,
        code_index=code_index.stamp.content_hash,
    )
    return failed


def _with_sets(record: DescriptionRecord, fills: Mapping[int, list[str]]) -> DescriptionRecord:
    """`record` with each dimension at a position in `fills` narrowed to its set."""
    variables = cast("VariableFacts", record.variables)
    dimensions = [
        dimension.model_copy(update={"within_set": fills[position]})
        if position in fills
        else dimension
        for position, dimension in enumerate(variables.dimensions or ())
    ]
    return record.model_copy(
        update={"variables": variables.model_copy(update={"dimensions": dimensions})}
    )


def _mint_title(record: DescriptionRecord, code_index: CodeIndex) -> str | None:
    """The title a mint composes for `record`, using labels from the record and `dfo_data_tools.indexes.code_index`."""
    untitled = record.model_copy(
        update={"evidence": record.evidence.model_copy(update={"title": None})}
    )
    labels = {label.ref: label.label for label in record.evidence.labels or ()}
    return mint_title(untitled, labels=labels, code_index=code_index)


def _backfill_within_sets(apply: bool) -> int:
    # The run reads one code index, the served graph release's.
    with bound_served_release(get_release_service()):
        store = LiveDatasetStore(connections=shared_pool())
        try:
            failed = run_backfill_within_sets(store=store, code_index=get_index(), apply=apply)
        finally:
            close_shared_pool()
    return 1 if failed else 0


_WITHIN_SET_FIELD = re.compile(r"variables\.dimensions\.\d+\.within_set")
"""The late field `run_backfill_within_sets` fills."""


def _sets_filled(records: Iterable[DescriptionRecord]) -> bool:
    """Whether `run_backfill_within_sets` filled a set in any of `records`."""
    return any(
        late.basis == "backfill" and _WITHIN_SET_FIELD.fullmatch(late.field)
        for record in records
        for late in record.late_fields
    )


def run_remint_card_descriptions(
    *,
    presentation: DatasetStore,
    revision_store: RevisionStore,
    frame_store: FrameStore,
    release_registry: ReleaseRegistry,
    vocabulary_source: VocabularySource,
    descriptions: DescriptionReader,
    apply: bool = False,
    every: bool = False,
) -> int:
    """Revise each card whose head revision includes a description and is composed from a record
    `run_backfill_within_sets` filled a set in, or with `every` each card whose head includes a
    description, emit one line per card and the counts, and return how many cards failed.

    Without `every`, a card is selected when its head revision includes a description and the record of the
    version its frame names, or of an input that record names
    (`presentation_store.frame_store.input_versions`), has a `within_set` late field with
    basis `backfill`. These are the records the frame store composes its description from. Selection
    reads no time, since a Presentation instance that cached a record before the fill keeps
    composing from it until it restarts, so a card written after the fill can still include the
    old words. Each is revised through `dfo_data_tools.assembler.pipeline.write.remint_component`, an owner's revise
    with an empty patch. Without `apply` the revision is minted and not appended. A card whose
    revision is unchanged in everything a reader sees is a no-op, logged as
    `presentation_card_remint_unchanged`, so a card already worded from today's records,
    including one this task revised, stays selected and writes nothing. `every` selects each
    described head without reading a record, for a run after the composer's words change
    (`dfo_data_tools.description.words.vocabulary.COMPOSER_VERSION`), and relies on that no-op for the cards the
    change leaves as they were. Heads are read a page at a time (`described_heads`).
    """
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_data_tools.assembler.pipeline.write import changed_members, remint_component
    from presentation_store.frame_store import input_versions
    from presentation_store.store import described_heads

    filled: dict[tuple[str, str], bool] = {}

    def frame_filled(spec_id: str, content_version: str) -> bool:
        key = (spec_id, content_version)
        if key not in filled:
            record = descriptions.read_description(id=spec_id, content_version=content_version)
            records = [] if record is None else [record]
            if record is not None and (versions := input_versions(record)):
                records += descriptions.read_descriptions(versions=versions).values()
            filled[key] = _sets_filled(records)
        return filled[key]

    selected = revised = unchanged = failed = 0
    for head in described_heads(presentation):
        try:
            if not every and not frame_filled(head.spec_id, head.content_version):
                continue
            selected += 1
            old = revision_store.read_revision(
                component_id=head.component_id, revision=head.revision
            )
            reply = remint_component(
                component_id=head.component_id,
                frame_store=frame_store,
                revision_store=revision_store,
                release_registry=release_registry,
                vocabulary_source=vocabulary_source,
                apply=apply,
            )
        except Exception as exc:
            # One card that fails is skipped and the run continues with the others.
            failed += 1
            emit(
                "presentation_card_remint_failed",
                severity="ERROR",
                component_id=head.component_id,
                revision=head.revision,
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )
            continue
        if reply.revision == head.revision:
            unchanged += 1
            emit(
                "presentation_card_remint_unchanged",
                component_id=head.component_id,
                revision=head.revision,
            )
            continue
        revised += 1
        old_payload = old.resolved_payload if old is not None else {}
        old_words = _card_words(old_payload)
        new_words = _card_words(reply.resolved_payload)
        emit(
            "presentation_card_reminted" if apply else "presentation_card_remint_planned",
            component_id=head.component_id,
            revision=head.revision,
            new_revision=reply.revision,
            changed=list(changed_members(reply.resolved_payload, old_payload)),
            **{f"old_{name}": word for name, word in old_words.items()},
            **{f"new_{name}": word for name, word in new_words.items()},
        )
    emit(
        "presentation_card_descriptions_reminted",
        severity="ERROR" if failed else "INFO",
        applied=apply,
        selected=selected,
        revised=revised,
        unchanged=unchanged,
        failed=failed,
    )
    return failed


def _card_words(payload: Mapping[str, object]) -> dict[str, str | None]:
    """The `title`, `cite.text` and `about.measure.label` of the description `payload`
    includes."""
    description = cast("Mapping[str, Any]", payload.get("description") or {})
    measure = (description.get("about") or {}).get("measure") or {}
    return {
        "title": description.get("title"),
        "cite": (description.get("cite") or {}).get("text"),
        "measure": measure.get("label"),
    }


def _remint_card_descriptions(apply: bool, every: bool) -> int:
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
    from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
    from presentation_api.config import PresentationSettings
    from presentation_api.live import build_live_frame_store
    from presentation_api.vocabulary import LiveVocabularySource
    from presentation_store import LivePresentationStore
    from presentation_store import provider as presentation_provider

    # Each card's frame loads as the Presentation service loads it, under one catalogue
    # snapshot and the served graph release.
    with (
        bound_catalogue(get_catalogue_service().snapshot()),
        bound_served_release(get_release_service()),
    ):
        # The datasets pool is borrowed twice, once by the frame store and once for the
        # description reads, so each borrow has its `close_shared_pool()` below.
        live = build_live_frame_store(settings=PresentationSettings.from_env(), allowances=None)
        try:
            datasets = LiveDatasetStore(connections=shared_pool())
            presentation = LiveDatasetStore(connections=presentation_provider.shared_pool())
            try:
                failed = run_remint_card_descriptions(
                    presentation=presentation,
                    revision_store=LivePresentationStore(store=presentation),
                    frame_store=live.frame_store,
                    release_registry=BakedReleaseRegistry(),
                    vocabulary_source=LiveVocabularySource(),
                    descriptions=LiveDescriptionStore(store=datasets),
                    apply=apply,
                    every=every,
                )
            finally:
                presentation_provider.close_shared_pool()
                close_shared_pool()
        finally:
            live.graph.close()
            close_shared_pool()
    return 1 if failed else 0


class FrameSummedOutcome(StrEnum):
    """Outcome for a derived version missing `frame_summed`. The backfill writes to the
    row only for `SUMMED` or `CUT`."""

    SUMMED = "summed"
    """The version's frame is its recorded groupby's collapse of the cut (`_is_own_frame`)."""
    CUT = "cut"
    """The version's frame is its base frame less its recorded cut (`_is_own_frame`)."""
    UNMATCHED = "unmatched"
    """Neither frame is the version's own, as when the code index changed since the mint."""
    BASE_FRAME_GONE = "base_frame_gone"
    """No tier holds the bytes of the base version's stored frame."""
    OWN_FRAME_KNOWN = "own_frame_known"
    """The record already says what the version's own frame holds
    (`recorded_rendering.own_frame_mode`), so the row is left alone."""
    PAST_FOLD_CEILING = "past_fold_ceiling"
    """The cut frame is not the version's own, and the base frame a recorded groupby would be
    tried on holds more rows than the job folds, its fold ceiling, by its recorded count or its
    decoded rows, so no collapse is tried (`_matched_frame_summed`)."""


FRAME_SUMMED_PAGE = 100
"""Derived version rows `run_backfill_frame_summed` reads per query."""


def _derived_versions_without_frame_summed(
    store: DatasetStore, *, after: tuple[str, str]
) -> list[tuple[str, str]]:
    """`(subject_id, content_version)` of up to `FRAME_SUMMED_PAGE` derived version rows
    with no `frame_summed`, past `after` in key order."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version FROM datasets.version_record "
            "WHERE base_content_version IS NOT NULL AND frame_summed IS NULL "
            "AND (subject_id, content_version) > (%s, %s) "
            "ORDER BY subject_id, content_version LIMIT %s",
            (*after, FRAME_SUMMED_PAGE),
        )
    return [(str(row["subject_id"]), str(row["content_version"])) for row in rows]


def _is_own_frame(version: StoredVersion, *, frame_sha256: str) -> bool:
    """Whether the frame hashing to `frame_sha256` matches the derived `version`'s stored frame. The hash it
    records, or the hash its `content_version` was minted from, alone."""
    if version.frame_sha256 is not None and frame_sha256 == version.frame_sha256:
        return True
    return mint_version_from_digest(frame_sha256) == version.content_version


def _matched_frame_summed(
    version: StoredVersion,
    *,
    renderings: Sequence[Mapping[str, object]],
    base_frame: Frame,
    code_index: CodeIndex,
    recorded_rows: int | None,
    fold_max_rows: int,
) -> FrameSummedOutcome:
    """Match `version`'s frame (`_is_own_frame`) against `base_frame` less the party cut its
    trace records (`CUT`), else against a groupby its files record collapsing the cut frame
    (`SUMMED`), else `UNMATCHED`. The cut replays the trace's entries, so a party classified
    otherwise since the mint cuts as it did then. The collapse reads `dfo_data_tools.indexes.code_index`.

    A cut matches without a fold, regardless of the base frame contents. The collapse folds
    beside the whole base frame, and the job's ledger prices one frame of up to `fold_max_rows`
    rows, its fold ceiling: a base whose rows, the more of `recorded_rows`, its record's count,
    and its decoded rows, pass the ceiling is tried for no collapse (`PAST_FOLD_CEILING`) and
    logs one `datasets_frame_summed_past_fold_ceiling` line. Measured locally, the collapse of
    a 2,000,000-row base cut to 1,999,500 rows, one group a row, peaks at 2,126 to 2,167 MiB
    above idle, within the 3,341 MiB `single_holder_bytes` has at the defaults."""
    # Only a dataset version identifies a base.
    assert isinstance(version.facts, ManifestFacts)
    trace = version.facts.trace
    entity_columns = entity_roles(frame_entity_columns(base_frame.columns))
    cut = cut_frame(
        lambda: iter((base_frame,)),
        PartyTotalsCut.of_trace_entries(
            cast("list[Mapping[str, object]]", trace[PARTY_TOTALS_TRACE_KEY])
        ),
        role_columns=entity_columns,
    )
    if _is_own_frame(version, frame_sha256=cut.frame_sha256):
        return FrameSummedOutcome.CUT
    groupbys: list[GroupbyOptions] = []
    for minting in recorded_mintings(renderings):
        if minting.groupby is not None and minting.groupby not in groupbys:
            groupbys.append(minting.groupby)
    held = max(recorded_rows or 0, base_frame.num_rows)
    if groupbys and _past_fold_ceiling(version, rows=held, fold_max_rows=fold_max_rows):
        return FrameSummedOutcome.PAST_FOLD_CEILING
    for groupby in groupbys:
        try:
            collapsed = groupby_collapse_sha256(
                cut.frame_chunks,
                options=MintOptions(groupby=groupby, without_party_totals=True),
                code_index=code_index,
                entity_columns=entity_columns,
                resolved_stat_var_refs=refs_from_resolved_stat_vars(
                    cast("list[Mapping[str, object]]", trace.get("resolved_stat_vars", []))
                ),
                provenance_refs=provenance_refs_of(
                    cast("list[Mapping[str, object]]", trace.get("facets", []))
                ),
                subject_id=version.subject_id,
                member_coverage=member_coverage(
                    get_coverage_service().current,
                    identity=cast(
                        "Mapping[str, object]", version.facts.definition.get("identity", {})
                    ),
                    code_index=code_index,
                ),
            )
        except RollupNotSummableError:
            # Under `dfo_data_tools.indexes.code_index` the groupby does not sum this frame.
            continue
        if collapsed is not None and _is_own_frame(version, frame_sha256=collapsed):
            return FrameSummedOutcome.SUMMED
    return FrameSummedOutcome.UNMATCHED


def _recorded_frame_rows(version: StoredVersion) -> int | None:
    """The frame rows `version`'s record counts (`coverage.rows`), `None` where it counts
    none."""
    if not isinstance(version.facts, ManifestFacts):
        return None
    rows = version.facts.coverage.get("rows")
    return rows if isinstance(rows, int) else None


def _past_fold_ceiling(version: StoredVersion, *, rows: int, fold_max_rows: int) -> bool:
    """Whether a base frame of `rows` rows passes `fold_max_rows`, logging one
    `datasets_frame_summed_past_fold_ceiling` line for derived `version` when it does."""
    try:
        refuse_past_fold_ceiling(rows, cap=fold_max_rows)
    except FoldPastCeiling:
        emit(
            "datasets_frame_summed_past_fold_ceiling",
            severity="WARNING",
            subject_id=version.subject_id,
            content_version=version.content_version,
            rows=rows,
            cap=fold_max_rows,
        )
        return True
    return False


def _backfill_frame_summed_of(
    subject_id: str,
    content_version: str,
    *,
    store: DatasetStore,
    reader: LiveSnapshotReader,
    artifact_store: ArtifactStore,
    code_index: CodeIndex,
    fold_max_rows: int,
) -> FrameSummedOutcome | None:
    """Set `frame_summed` on one derived version row when its frame hash matches
    (`_matched_frame_summed`, which bounds the collapse by `fold_max_rows`), and return the
    outcome, `None` for a row missing from the records. The base frame is decoded whole: within the
    raw-fetch guard, about 3,000,000 rows at about 160 bytes a row, it fits beside the idle
    process."""
    state = reader.read_version_state(subject_id, content_version)
    if state is None:
        return None
    version = state.version
    renderings = [location.rendering for location in state.locations]
    if own_frame_mode(version, renderings=renderings) is not None:
        return FrameSummedOutcome.OWN_FRAME_KNOWN
    assert version.base_content_version is not None
    base = reader.read_version_state(subject_id, version.base_content_version)
    recorded = _recorded_frame_rows(base.version) if base is not None else None
    base_frame = _stored_frame(
        artifact_store,
        reader.read_artifact_locations(subject_id, version.base_content_version),
    )
    if base_frame is None:
        return FrameSummedOutcome.BASE_FRAME_GONE
    outcome = _matched_frame_summed(
        version,
        renderings=renderings,
        base_frame=base_frame,
        code_index=code_index,
        recorded_rows=recorded,
        fold_max_rows=fold_max_rows,
    )
    if outcome in (FrameSummedOutcome.SUMMED, FrameSummedOutcome.CUT):
        with store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.version_record SET frame_summed = %s "
                "WHERE subject_id = %s AND content_version = %s AND frame_summed IS NULL",
                (outcome is FrameSummedOutcome.SUMMED, subject_id, content_version),
            )
    return outcome


def run_backfill_frame_summed(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    code_index: CodeIndex,
    fold_max_rows: int,
) -> int:
    """Set `frame_summed` on every derived version row with none whose frame hash a re-cut
    of its base frame, or a collapse of that cut, reproduces, emit the count of each
    `FrameSummedOutcome`, and return the number of versions that failed.

    Rows are read `FRAME_SUMMED_PAGE` at a time in key order. The update matches the row only under
    `frame_summed IS NULL`, so a second run, or a row the previous image left, changes no value
    already set. A version that fails is logged with its traceback and left NULL. A version
    whose cut does not match, and whose base frame, by its recorded count or its decoded rows,
    has more than `fold_max_rows` rows, the job's fold ceiling, is tried for no collapse,
    logged and left NULL (`PAST_FOLD_CEILING`)."""
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    counts = dict.fromkeys(FrameSummedOutcome, 0)
    failed = 0
    after = ("", "")
    while True:
        page = _derived_versions_without_frame_summed(store, after=after)
        for subject_id, content_version in page:
            try:
                outcome = _backfill_frame_summed_of(
                    subject_id,
                    content_version,
                    store=store,
                    reader=reader,
                    artifact_store=artifact_store,
                    code_index=code_index,
                    fold_max_rows=fold_max_rows,
                )
            except Exception as exc:
                # A version that fails is skipped and the run continues with the others.
                failed += 1
                emit(
                    "datasets_frame_summed_backfill_failed",
                    severity="ERROR",
                    subject_id=subject_id,
                    content_version=content_version,
                    error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                )
                continue
            if outcome is not None:
                counts[outcome] += 1
        if len(page) < FRAME_SUMMED_PAGE:
            break
        after = page[-1]
    emit(
        "datasets_frame_summed_backfilled",
        **{outcome.value: count for outcome, count in counts.items()},
        failed=failed,
        code_index=code_index.stamp.content_hash,
    )
    return failed


def _backfill_frame_summed() -> int:
    try:
        build = DatasetsBuildSettings.from_env()
        _check_one_holder(build, task="backfill-frame-summed")
    except (DatasetsConfigError, ValueError) as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="backfill-frame-summed",
            error=str(exc),
        )
        return 1
    # The run reads one code index, the served graph release's.
    with bound_served_release(get_release_service()):
        return _run_over_artifacts(
            "backfill-frame-summed",
            partial(
                run_backfill_frame_summed,
                code_index=get_index(),
                fold_max_rows=build.one_holder_fold_max_rows(),
            ),
        )


class PartyKindOutcome(StrEnum):
    """Outcome of backfilling party-kind coverage for a version with an output profile."""

    REFRESHED = "refreshed"
    """The profile's `party_kind` coverage differed from the per-row count and was rewritten,
    or would be on a dry run."""
    UNCHANGED = "unchanged"
    """The profile already holds the per-row count."""
    FRAME_GONE = "frame_gone"
    """No tier holds the bytes of the version's stored frame, so the row is left alone."""
    CHANGED_UNDER_RUN = "changed_under_run"
    """The row's profile changed between the read and the write, so the row is left alone."""
    COPIES_DIFFER = "copies_differ"
    """The row's `output_profile` column and the `output_profile` of its `immutable_body`
    differ, so no copy is counted from and the row is left alone. No trigger keeps the two
    equal after insert, so this needs a hand repair. The run logs it at `ERROR` and exits 1."""


PARTY_KIND_PAGE = 100
"""Version rows `run_backfill_party_kind_coverage` reads per query."""


def _versions_with_profile(store: DatasetStore, *, after: tuple[str, str]) -> list[tuple[str, str]]:
    """`(subject_id, content_version)` of up to `PARTY_KIND_PAGE` version rows with an
    output profile, past `after` in key order."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version FROM datasets.version_record "
            "WHERE output_profile IS NOT NULL "
            "AND (subject_id, content_version) > (%s, %s) "
            "ORDER BY subject_id, content_version LIMIT %s",
            (*after, PARTY_KIND_PAGE),
        )
    return [(str(row["subject_id"]), str(row["content_version"])) for row in rows]


def _stored_profile(
    tx: Transaction, subject_id: str, content_version: str
) -> tuple[dict[str, object], object] | None:
    """The `output_profile` column of one version row and the `output_profile` of its
    `immutable_body`, `None` for a row missing from the records or with no profile."""
    row = tx.fetch_one(
        "SELECT output_profile, immutable_body -> 'output_profile' AS body_profile "
        "FROM datasets.version_record WHERE subject_id = %s AND content_version = %s",
        (subject_id, content_version),
    )
    if row is None or row["output_profile"] is None:
        return None
    return cast("dict[str, object]", row["output_profile"]), row["body_profile"]


def _backfill_party_kind_of(
    subject_id: str,
    content_version: str,
    *,
    store: DatasetStore,
    reader: LiveSnapshotReader,
    artifact_store: ArtifactStore,
    parties: Mapping[str, PartyRow],
    dry_run: bool,
) -> PartyKindOutcome | None:
    """Count one version's `party_kind` coverage again from its stored frame
    (`profile.with_party_kind_coverage`) and, unless `dry_run`, write it to the row's
    `output_profile` column and to the `output_profile` of its `immutable_body` while the row
    still has the profile it was counted from. The update compares the stored profile with
    it, so a profile any writer changed meanwhile stays. The write takes the version's link
    lock (`version_store.lock_version_links`), as the coverage fill does, and sets the body's
    `output_profile` key alone, so it keeps every other writer's change to the body. Both
    copies are compared, as `warning_backfill` compares its two, and a row whose copies
    differ is refused (`PartyKindOutcome.COPIES_DIFFER`). A new entry takes its place by the
    profile's role columns. `None` for a row missing from the records."""
    with store.transaction() as tx:
        stored = _stored_profile(tx, subject_id, content_version)
    if stored is None:
        return None
    profile_json, body_profile = stored
    if body_profile != profile_json:
        return PartyKindOutcome.COPIES_DIFFER
    frame = _stored_frame(
        artifact_store, reader.read_artifact_locations(subject_id, content_version)
    )
    if frame is None:
        return PartyKindOutcome.FRAME_GONE
    refreshed = with_party_kind_coverage(
        OutputProfile.from_json(profile_json),
        lambda: iter((frame,)),
        parties=parties,
    ).to_json()
    if OutputProfile.from_json(refreshed) == OutputProfile.from_json(profile_json):
        return PartyKindOutcome.UNCHANGED
    if dry_run:
        return PartyKindOutcome.REFRESHED
    with store.transaction() as tx:
        lock_version_links(tx, subject_id=subject_id, content_version=content_version)
        written = tx.fetch_one(
            "UPDATE datasets.version_record SET output_profile = %s::jsonb, "
            "immutable_body = jsonb_set(immutable_body, '{output_profile}', %s::jsonb, false) "
            "WHERE subject_id = %s AND content_version = %s AND output_profile = %s::jsonb "
            "AND immutable_body -> 'output_profile' = %s::jsonb "
            "RETURNING subject_id",
            (
                json.dumps(refreshed),
                json.dumps(refreshed),
                subject_id,
                content_version,
                json.dumps(profile_json),
                json.dumps(profile_json),
            ),
        )
    return PartyKindOutcome.REFRESHED if written is not None else PartyKindOutcome.CHANGED_UNDER_RUN


def run_backfill_party_kind_coverage(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    parties: Mapping[str, PartyRow],
    dry_run: bool,
) -> int:
    """Count the `party_kind` coverage of every version row's output profile again with the
    rule and fold a mint counts it by (`profile.with_party_kind_coverage`), rewrite the rows
    that differ unless `dry_run`, emit the count of each `PartyKindOutcome`, and return the
    number of versions that failed or whose two profile copies differ.

    Rows are read `PARTY_KIND_PAGE` at a time in key order. A row already with the count is
    left alone, so a second run changes nothing. A version that fails is logged with its
    traceback and left as it is, and one whose copies differ is logged at `ERROR`
    (`datasets_party_kind_backfill_copies_differ`) and left as it is."""
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    counts = dict.fromkeys(PartyKindOutcome, 0)
    failed = 0
    after = ("", "")
    while True:
        page = _versions_with_profile(store, after=after)
        for subject_id, content_version in page:
            try:
                outcome = _backfill_party_kind_of(
                    subject_id,
                    content_version,
                    store=store,
                    reader=reader,
                    artifact_store=artifact_store,
                    parties=parties,
                    dry_run=dry_run,
                )
            except Exception as exc:
                # A version that fails is skipped and the run continues with the others.
                failed += 1
                emit(
                    "datasets_party_kind_backfill_failed",
                    severity="ERROR",
                    subject_id=subject_id,
                    content_version=content_version,
                    error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                )
                continue
            if outcome is PartyKindOutcome.COPIES_DIFFER:
                emit(
                    "datasets_party_kind_backfill_copies_differ",
                    severity="ERROR",
                    subject_id=subject_id,
                    content_version=content_version,
                )
            if outcome is not None:
                counts[outcome] += 1
        if len(page) < PARTY_KIND_PAGE:
            break
        after = page[-1]
    emit(
        "datasets_party_kind_backfilled",
        **{outcome.value: count for outcome, count in counts.items()},
        failed=failed,
        dry_run=dry_run,
    )
    return failed + counts[PartyKindOutcome.COPIES_DIFFER]


def _backfill_party_kind_coverage(dry_run: bool) -> int:
    # The run reads one code index, the served graph release's.
    with bound_served_release(get_release_service()):
        return _run_over_artifacts(
            "backfill-party-kind-coverage",
            partial(run_backfill_party_kind_coverage, parties=get_index().parties, dry_run=dry_run),
        )


class ReportersCombinedOutcome(StrEnum):
    """What `run_backfill_reporters_combined` found for one version row it selected
    (`_reporter_candidates`)."""

    ADDED = "added"
    """The row held no reporter warning and its frame's verdict is one, which the row gets, or
    would on a dry run."""
    RESTATED = "restated"
    """The row's reporter warning differs from its frame's verdict under the current policy,
    which replaces it, or would on a dry run."""
    REMOVED = "removed"
    """The row's reporter warning no longer holds under the current policy, so it is removed,
    or would be on a dry run."""
    UNCHANGED = "unchanged"
    """The row already states its verdict, none included: read from its frame, or, for a row
    holding no reporter warning whose output profile counts fewer than two reporters, known
    with no read. The row takes the policy stamp alone."""
    FRAME_GONE = "frame_gone"
    """No tier holds the bytes of the frame the verdict is counted from, so the row is left as
    it is."""
    PAST_DECODE_BUDGET = "past_decode_budget"
    """The frame's decode passes the job's bound, so it is not read and the row is left as it
    is."""
    DERIVED_LEFT = "derived_left"
    """A collapse, or a derived version whose record cannot say whether it is one, left as it
    is with no frame read: a collapse's stored frame nulls the reporter cell of a total adding
    two reporters, so it cannot give the verdict its mint stores, and a collapse whose stored
    warnings hold no reporter verdict states none until it is minted again."""
    CHANGED_UNDER_RUN = "changed_under_run"
    """The row's warnings changed between the read and the write, so the row is left as it
    is."""


_LEFT = frozenset(
    {
        ReportersCombinedOutcome.FRAME_GONE,
        ReportersCombinedOutcome.PAST_DECODE_BUDGET,
    }
)
"""The outcomes that leave a row whose frame the run meant to read, each logged as a
`WARNING`."""

_SKIPPED = frozenset(
    {
        ReportersCombinedOutcome.DERIVED_LEFT,
    }
)
"""The outcomes that leave a row the run does not count, each logged as `INFO` with its
reason."""

_WRITTEN = frozenset(
    {
        ReportersCombinedOutcome.ADDED,
        ReportersCombinedOutcome.RESTATED,
        ReportersCombinedOutcome.REMOVED,
    }
)
"""The outcomes that change a row's reporter warning."""


REPORTERS_COMBINED_PAGE = 100
"""Version rows `run_backfill_reporters_combined` reads per query."""


@dataclass(frozen=True)
class _ReporterCandidate:
    """A version row `run_backfill_reporters_combined` selected: its key, whether it is a
    derived version, its `warnings` column as read, empty where the column is NULL
    (`warnings_null`), the `warnings` of its `immutable_body`, `None` where the body has none,
    and its output profile."""

    subject_id: str
    content_version: str
    derived: bool
    warnings: list[Mapping[str, object]]
    warnings_null: bool
    body_warnings: list[Mapping[str, object]] | None
    profile: Mapping[str, object]


@dataclass
class _Transfer:
    """The bytes of the stored frames a run fetches, by their recorded size, and the rows it
    reads of them, by their Parquet row count or, for a frame1 document, its recorded rows."""

    frame_bytes: int = 0
    frame_rows: int = 0


def _profile_counts_reporters(profile: Mapping[str, object]) -> bool:
    """Whether an output profile counts two or more distinct `reporting_organisation` cells. A
    null cell counts as a value, so the profile selects a row and the frame gives the count."""
    columns = cast("Sequence[Mapping[str, object]]", profile.get("columns") or ())
    return any(
        column.get("name") == REPORTING_ORGANISATION_COLUMN
        and isinstance(column.get("distinct"), int)
        and cast(int, column["distinct"]) >= 2
        for column in columns
    )


def _reporter_candidates(
    store: DatasetStore, *, policy_key: str, after: tuple[str, str]
) -> tuple[list[_ReporterCandidate], tuple[str, str] | None]:
    """Up to `REPORTERS_COMBINED_PAGE` dataset version rows with an output profile whose
    reporter verdict was counted under no policy or another than `policy_key`
    (`datasets.version_record.reporter_policy_key`), past `after` in key order, and the key of
    the page's last row, `None` on the last page. A row stamped with `policy_key` already
    states the verdict a fresh mint stores, so it is not read. Nor are the rows no count of a
    stored frame can give a verdict for, which stay unstamped and so would be read again on
    every run: a derived version recorded as a collapse (`frame_summed`), and a row whose
    `warnings` have `reporters_summed`."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version, base_content_version, output_profile, "
            "warnings, immutable_body -> 'warnings' AS body_warnings "
            "FROM datasets.version_record "
            "WHERE output_profile IS NOT NULL AND trace IS NOT NULL "
            "AND (reporter_policy_key IS NULL OR reporter_policy_key <> %s) "
            "AND (base_content_version IS NULL OR frame_summed IS NOT TRUE) "
            "AND NOT (COALESCE(warnings, '[]'::jsonb) @> %s::jsonb) "
            "AND (subject_id, content_version) > (%s, %s) "
            "ORDER BY subject_id, content_version LIMIT %s",
            (
                policy_key,
                json.dumps([{"code": REPORTERS_SUMMED}]),
                *after,
                REPORTERS_COMBINED_PAGE,
            ),
        )
    candidates = [
        _ReporterCandidate(
            subject_id=str(row["subject_id"]),
            content_version=str(row["content_version"]),
            derived=row["base_content_version"] is not None,
            warnings=cast("list[Mapping[str, object]]", row["warnings"] or []),
            warnings_null=row["warnings"] is None,
            body_warnings=cast("list[Mapping[str, object]] | None", row["body_warnings"]),
            profile=cast("Mapping[str, object]", row["output_profile"]),
        )
        for row in rows
    ]
    last = rows[-1] if len(rows) == REPORTERS_COMBINED_PAGE else None
    return candidates, None if last is None else (
        str(last["subject_id"]),
        str(last["content_version"]),
    )


def _frame_reporters(
    location: StoredArtifactLocation,
    *,
    artifact_store: ArtifactStore,
    overlapping: frozenset[str],
    budget: int,
    recorded_rows: int | None,
    transfer: _Transfer,
) -> int | ReportersCombinedOutcome:
    """How many members of `overlapping` the `reporting_organisation` column of the stored frame
    at `location` names (`named_reporters`), or why it is not read, adding what it fetches and
    reads to `transfer`. The artefact store serves whole objects, so the frame's bytes are
    fetched whole and that column alone is decoded (`store_errors.stored_frame_distinct`). A
    frame1 document whose decode passes `budget` (`pricing.frame1_decode_bytes`), or a canonical
    frame whose recorded or Parquet row count passes the rows a decode within `budget` has
    (`_job_decode_rows`), is `PAST_DECODE_BUDGET`, judged before any cell is decoded. A
    canonical frame whose record counts no rows is judged first by its recorded size, before
    its bytes are fetched: the store serves no part of an object, so its Parquet row count is
    read only from bytes already reserved, and an object larger than `budget` has more than the
    ledger whatever its rows."""
    max_rows = _job_decode_rows(budget)
    if location.media_type == FRAME1_MEDIA_TYPE:
        if _unconvertible(location, budget=budget):
            return ReportersCombinedOutcome.PAST_DECODE_BUDGET
    elif (recorded_rows is not None and recorded_rows > max_rows) or (
        recorded_rows is None and location.size_bytes > budget
    ):
        return ReportersCombinedOutcome.PAST_DECODE_BUDGET
    data = _held_bytes(artifact_store, location)
    if data is None:
        return ReportersCombinedOutcome.FRAME_GONE
    transfer.frame_bytes += location.size_bytes
    rows = stored_frame_row_count(
        data, media_type=location.media_type, digest=location.artifact_digest
    )
    if rows is not None and rows > max_rows:
        return ReportersCombinedOutcome.PAST_DECODE_BUDGET
    transfer.frame_rows += rows if rows is not None else recorded_rows or 0
    cells = stored_frame_distinct(
        data,
        media_type=location.media_type,
        digest=location.artifact_digest,
        column=REPORTING_ORGANISATION_COLUMN,
    )
    return len(named_reporters(pa.array(cells, pa.string()), overlapping))


def _verdict(
    candidate: _ReporterCandidate,
    *,
    reader: LiveSnapshotReader,
    artifact_store: ArtifactStore,
    overlapping: frozenset[str],
    budget: int,
    transfer: _Transfer,
) -> list[MaterialisationWarning] | ReportersCombinedOutcome:
    """The reporter warning a fresh mint of `candidate`'s frame stores under `overlapping`, a
    raw version's or a party-totals cut's: the count of the version's stored frame
    (`_frame_reporters`), as the mint's tap counts it (`reporter_counts.FramedReporters`); or
    why it is not counted."""
    subject_id, content_version = candidate.subject_id, candidate.content_version
    state = reader.read_version_state(subject_id, content_version)
    if state is None:
        return ReportersCombinedOutcome.FRAME_GONE
    location = stored_frame_location(reader.read_artifact_locations(subject_id, content_version))
    if location is None:
        return ReportersCombinedOutcome.FRAME_GONE
    counted = _frame_reporters(
        location,
        artifact_store=artifact_store,
        overlapping=overlapping,
        budget=budget,
        recorded_rows=_recorded_frame_rows(state.version),
        transfer=transfer,
    )
    if isinstance(counted, ReportersCombinedOutcome):
        return counted
    return reporter_warnings(summed=0, framed=counted)


def _skipped(
    candidate: _ReporterCandidate, *, reader: LiveSnapshotReader
) -> ReportersCombinedOutcome | None:
    """Why the run does not count `candidate`, or `None` when it counts it. A derived version
    is counted only as a party-totals cut (`FrameMode.CUT`), which folds nothing and keeps
    every reporter cell. A version recorded with no `frame_summed` whose record indicates it is a
    collapse, or cannot say, is `DERIVED_LEFT`. The selection passes over every version
    recorded as a collapse and every row with `reporters_summed` (`_reporter_candidates`)."""
    if candidate.derived:
        renderings = [
            location.rendering
            for location in reader.read_artifact_locations(
                candidate.subject_id, candidate.content_version
            )
        ]
        state = reader.read_version_state(candidate.subject_id, candidate.content_version)
        if (
            state is None
            or own_frame_mode(state.version, renderings=renderings) is not FrameMode.CUT
        ):
            return ReportersCombinedOutcome.DERIVED_LEFT
    return None


def _backfill_reporters_combined_of(
    candidate: _ReporterCandidate,
    *,
    store: DatasetStore,
    reader: LiveSnapshotReader,
    artifact_store: ArtifactStore,
    overlapping: frozenset[str],
    budget: int,
    dry_run: bool,
    transfer: _Transfer,
) -> ReportersCombinedOutcome:
    """Count the reporter warning a fresh mint of one candidate's frame stores (`_verdict`)
    and, unless `dry_run`, stamp the row with the key of `overlapping`
    (`reporter_counts.overlap_policy_key`), replacing the stored warning only when the verdict differs. It writes the replacement to the row's `warnings` column and to the `warnings` of
    its `immutable_body`. The write is limited to the warnings the row was read with, so a row
    any writer changed meanwhile stays (`CHANGED_UNDER_RUN`). A body with no `warnings` is
    left as it is. A row with no reporter warning whose output profile counts fewer than
    two reporters has no verdict, known with no read, and takes the stamp alone. A row the run
    does not count (`_skipped`) is left as it is, with no stamp."""
    skipped = _skipped(candidate, reader=reader)
    if skipped is not None:
        return skipped
    held = [w for w in candidate.warnings if w.get("code") in REPORTER_CODES]
    if not held and not _profile_counts_reporters(candidate.profile):
        verdict: list[MaterialisationWarning] | ReportersCombinedOutcome = []
    else:
        verdict = _verdict(
            candidate,
            reader=reader,
            artifact_store=artifact_store,
            overlapping=overlapping,
            budget=budget,
            transfer=transfer,
        )
    if isinstance(verdict, ReportersCombinedOutcome):
        return verdict
    outcome = (
        ReportersCombinedOutcome.UNCHANGED
        if [dict(w) for w in held] == [dict(w) for w in verdict]
        else ReportersCombinedOutcome.ADDED
        if not held
        else ReportersCombinedOutcome.RESTATED
        if verdict
        else ReportersCombinedOutcome.REMOVED
    )
    if dry_run:
        return outcome
    assignments = ["reporter_policy_key = %s"]
    values: list[object] = [overlap_policy_key(overlapping)]
    condition = ["warnings IS NULL" if candidate.warnings_null else "warnings = %s::jsonb"]
    read: list[object] = [] if candidate.warnings_null else [json.dumps(candidate.warnings)]
    if outcome is not ReportersCombinedOutcome.UNCHANGED:
        assignments.append("warnings = %s::jsonb")
        values.append(json.dumps(with_verdict_in_place(candidate.warnings, verdict)))
        if candidate.body_warnings is not None:
            assignments.append(
                "immutable_body = jsonb_set(immutable_body, '{warnings}', %s::jsonb)"
            )
            condition.append("immutable_body -> 'warnings' = %s::jsonb")
            values.append(json.dumps(with_verdict_in_place(candidate.body_warnings, verdict)))
            read.append(json.dumps(candidate.body_warnings))
    with store.transaction() as tx:
        written = tx.fetch_one(
            f"UPDATE datasets.version_record SET {', '.join(assignments)} "
            "WHERE subject_id = %s AND content_version = %s "
            f"AND {' AND '.join(condition)} RETURNING subject_id",
            (*values, candidate.subject_id, candidate.content_version, *read),
        )
    return outcome if written is not None else ReportersCombinedOutcome.CHANGED_UNDER_RUN


def run_backfill_reporters_combined(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    overlapping: frozenset[str],
    budget: int,
    dry_run: bool,
) -> int:
    """Give every raw dataset version row, and every party-totals cut, the reporter warning a
    fresh mint of its frame stores under `overlapping`, the served overlap policy
    (`dfo_data_tools.indexes.code_index.views.members.overlapping_reporters`), and that policy's stamp
    (`datasets.version_record.reporter_policy_key`), unless `dry_run`; emit the count of each
    `ReportersCombinedOutcome`, with the bytes of the stored frames the run fetches and the
    rows it reads of them, and return the number of versions that failed.

    Only rows whose stamp is missing or names another policy are read
    (`_reporter_candidates`), `REPORTERS_COMBINED_PAGE` at a time in key order, so a run after
    the overlap policy changes reads exactly the rows counted under the old one, and a second
    run reads none. Update the warning only when the verdict differs, and stamp the row.
    A row with `reporters_combined`, or neither reporter warning and a stored
    output profile counting two or more reporters, is counted from its stored frame; a row
    with neither and a profile counting fewer has no verdict and takes the stamp with no
    read. A row with `reporters_summed` and a version recorded as a collapse are never
    selected, so a later run passes them with no read. A derived version recorded without
    `frame_summed` and not known to be a party-totals cut is left unstamped with one `INFO`
    `datasets_reporters_combined_backfill_skipped` line naming the reason: a collapse's stored
    frame cannot give its verdict, so a collapse whose stored warnings have no reporter verdict
    states none until it is minted again. A row
    whose frame no tier has or whose decode passes `budget`, the job's one-holder ledger, is
    left as it is with one `WARNING` `datasets_reporters_combined_backfill_left` line naming
    the outcome. A version that fails is logged with its traceback and left as it is."""
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    policy_key = overlap_policy_key(overlapping)
    counts = dict.fromkeys(ReportersCombinedOutcome, 0)
    transfer = _Transfer()
    failed = 0
    after: tuple[str, str] | None = ("", "")
    while after is not None:
        candidates, after = _reporter_candidates(store, policy_key=policy_key, after=after)
        for candidate in candidates:
            try:
                outcome = _backfill_reporters_combined_of(
                    candidate,
                    store=store,
                    reader=reader,
                    artifact_store=artifact_store,
                    overlapping=overlapping,
                    budget=budget,
                    dry_run=dry_run,
                    transfer=transfer,
                )
            except Exception as exc:
                # A version that fails is skipped and the run continues with the others.
                failed += 1
                emit(
                    "datasets_reporters_combined_backfill_failed",
                    severity="ERROR",
                    subject_id=candidate.subject_id,
                    content_version=candidate.content_version,
                    error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                )
                continue
            counts[outcome] += 1
            if outcome in _LEFT:
                emit(
                    "datasets_reporters_combined_backfill_left",
                    severity="WARNING",
                    subject_id=candidate.subject_id,
                    content_version=candidate.content_version,
                    outcome=outcome.value,
                )
            elif outcome in _SKIPPED:
                emit(
                    "datasets_reporters_combined_backfill_skipped",
                    severity="INFO",
                    subject_id=candidate.subject_id,
                    content_version=candidate.content_version,
                    reason=outcome.value,
                )
            elif outcome in _WRITTEN:
                emit(
                    "datasets_reporters_combined_backfill_row",
                    subject_id=candidate.subject_id,
                    content_version=candidate.content_version,
                    outcome=outcome.value,
                    dry_run=dry_run,
                )
    emit(
        "datasets_reporters_combined_backfilled",
        **{outcome.value: count for outcome, count in counts.items()},
        frame_bytes=transfer.frame_bytes,
        frame_rows=transfer.frame_rows,
        policy_key=policy_key,
        failed=failed,
        dry_run=dry_run,
    )
    return failed


def _backfill_reporters_combined(dry_run: bool) -> int:
    try:
        build = DatasetsBuildSettings.from_env()
        _check_one_holder(build, task="backfill-reporters-combined")
    except (DatasetsConfigError, ValueError) as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="backfill-reporters-combined",
            error=str(exc),
        )
        return 1
    # The run reads one code index, the served graph release's.
    with bound_served_release(get_release_service()):
        code_index = get_index()
        return _run_over_artifacts(
            "backfill-reporters-combined",
            partial(
                run_backfill_reporters_combined,
                overlapping=overlapping_reporters(code_index),
                budget=build.single_holder_bytes,
                dry_run=dry_run,
            ),
        )


def stored_recipe_pairs(store: DatasetStore) -> list[tuple[str, str]]:
    """`(spec_id, content_version)` of every frame with a recipe, oldest recipe first."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version FROM datasets.frame_recipe "
            "ORDER BY recorded_at, subject_id, content_version"
        )
    return [(str(row["subject_id"]), str(row["content_version"])) for row in rows]


def _replay_source(
    store: DatasetStore, *, artifact_store: ArtifactStore, now: Clock, frame1_max_bytes: int
) -> StoredRootSource:
    return StoredRootSource(
        snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW),
        artifact_store=artifact_store,
        recipes=LiveRecipeStore(store=store),
        now=now,
        frame1_max_bytes=frame1_max_bytes,
    )


def _frame_permit(budget: int) -> Callable[[], Reservation]:
    """The reservation a maintenance run has in each phase of one recipe that loads frames,
    reading and writing no record under it (`recipe_replay.replay_recipe`,
    `recipe_golden.record_case`): the whole of a ledger of the task's that admits one
    holder, `budget` bytes (`_job_budget_bytes`, `pricing.serial`). The task replays one
    recipe at a time, so the reservation never waits and bounds no memory: the task has one
    recipe's frames at a time because it is serial."""
    ledger = ByteLedger.single(budget)

    def permit() -> Reservation:
        price = pricing.serial(ledger)
        reservation = ledger.reserve(price.bytes, caller=CallerClass.outside, timeout=None)
        if reservation is None:
            raise RuntimeError("a wait with no timeout ended with no reservation")
        reservation.kind = price.kind.value
        return reservation

    return permit


def run_diff_recipes(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    report: TextIO,
    budget_bytes: int | None = None,
    now: Clock = utc_now,
) -> int:
    """Replay every stored recipe, one at a time, each inside `_frame_permit` of `budget_bytes`
    (`_job_budget_bytes` unless given), its frame1 reads bounded by the largest document whose
    decode fits it (`config.frame1_decode_fitting`), write each one that is not equal to
    `report` and emit the count of each outcome (`equal`, `differs`, `roots_unreadable`,
    `over_ceiling`, `over_job_budget`, `frame_unreadable`, `unavailable`). Return how many
    differ or could not be computed now (`unavailable`), the line's severity `ERROR` when any
    did, since a run that compared nothing for want of a store proves nothing, else `WARNING`
    when any recipe is past the job budget, which no rerun changes."""
    counts = {family: dict.fromkeys(ReplayOutcome, 0) for family in ("compare", "sum_of", "other")}
    relocated = dict.fromkeys(ReplayOutcome, 0)
    budget = _job_budget_bytes() if budget_bytes is None else budget_bytes
    frame1_max_bytes = frame1_decode_fitting(budget)
    permit = _frame_permit(budget)
    recipes = LiveRecipeStore(store=store)
    for spec_id, content_version in stored_recipe_pairs(store):
        record = recipes.read_recipe(spec_id=spec_id, content_version=content_version)
        if record is None:
            continue
        replay = replay_recipe(
            spec_id=spec_id,
            content_version=content_version,
            recipe=record.body,
            source=_replay_source(
                store, artifact_store=artifact_store, now=now, frame1_max_bytes=frame1_max_bytes
            ),
            permit=permit,
            budget_bytes=budget,
        )
        counts[replay.family][replay.outcome] += 1
        relocated[replay.outcome] += replay.read_options_roots > 0
        if replay.outcome is not ReplayOutcome.EQUAL:
            report.write(json.dumps(replay.as_json(), sort_keys=True) + "\n")
    totals = {outcome: sum(by[outcome] for by in counts.values()) for outcome in ReplayOutcome}
    failures = totals[ReplayOutcome.DIFFERS] + totals[ReplayOutcome.UNAVAILABLE]
    if failures:
        severity = "ERROR"
    elif totals[ReplayOutcome.OVER_JOB_BUDGET]:
        severity = "WARNING"
    else:
        severity = "INFO"
    emit(
        "datasets_recipes_diffed",
        severity=severity,
        **{outcome.value: count for outcome, count in totals.items()},
        families={
            family: {outcome.value: count for outcome, count in by.items()}
            for family, by in counts.items()
        },
        read_options_recipes={outcome.value: count for outcome, count in relocated.items()},
    )
    return failures


def _diff_recipes(report: Path) -> int:
    budget = _configured_job_budget("diff-recipes")
    if budget is None:
        return 1
    with report.open("w", encoding="utf-8") as sink:
        return _run_over_artifacts(
            "diff-recipes", partial(run_diff_recipes, report=sink, budget_bytes=budget)
        )


def run_record_recipe_golden(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    out: Path,
    limit: int,
    max_bytes: int,
    origin: str,
    budget_bytes: int | None = None,
    now: Clock = utc_now,
) -> None:
    """Write up to `limit` readable recipes with their frames under `out`, one case each,
    labelled `origin`, one at a time, each inside `_frame_permit` of `budget_bytes`
    (`_job_budget_bytes` unless given), its frame1 reads bounded as `run_diff_recipes` bounds
    them."""
    outcomes = dict.fromkeys(CaseOutcome, 0)
    budget = _job_budget_bytes() if budget_bytes is None else budget_bytes
    frame1_max_bytes = frame1_decode_fitting(budget)
    permit = _frame_permit(budget)
    for spec_id, content_version in stored_recipe_pairs(store):
        if outcomes[CaseOutcome.WRITTEN] >= limit:
            break
        try:
            outcome = record_case(
                spec_id=spec_id,
                content_version=content_version,
                source=_replay_source(
                    store, artifact_store=artifact_store, now=now, frame1_max_bytes=frame1_max_bytes
                ),
                out=out / f"{spec_id}-{content_version}",
                origin=origin,
                max_bytes=max_bytes,
                permit=permit,
            )
        except (FrameUnavailable, RecipeFrozen, RecipeNotMigrated):
            # A root it cannot read, or a recipe whose verdict refuses a run storing nothing.
            outcome = CaseOutcome.NOT_HELD
        except (AnalysisTooLarge, OverCeilingError) as bounded:
            emit(
                "datasets_recipe_golden_skipped",
                spec_id=spec_id,
                content_version=content_version,
                ceiling_kind=bounded.ceiling_kind,
            )
            outcome = CaseOutcome.OVER_CEILING
        outcomes[outcome] += 1
    written = outcomes.pop(CaseOutcome.WRITTEN)
    emit(
        "datasets_recipe_golden_recorded",
        written=written,
        skipped=sum(outcomes.values()),
        skipped_by={outcome.value: count for outcome, count in outcomes.items()},
    )


def _record_recipe_golden(out: Path, limit: int, max_bytes: int, origin: str) -> int:
    budget = _configured_job_budget("record-recipe-golden")
    if budget is None:
        return 1
    return _run_over_artifacts(
        "record-recipe-golden",
        partial(
            run_record_recipe_golden,
            out=out,
            limit=limit,
            max_bytes=max_bytes,
            origin=origin,
            budget_bytes=budget,
        ),
    )


class RecipeSkip(StrEnum):
    """Why `normalise-recipes` leaves a row at schema version 1, in the order a row with several
    takes its outcome."""

    # A corrupt recipe (`dfo_analysis_engine.spec.recipe.check_rolling_entries`): a rolling entry
    # or predicate list that does not parse, or a tree node without the object the walk reads.
    ROLLING_ENTRY_INVALID = "rolling_entry_invalid"
    # The stored hashes differ from those the analysis route computes from the stored recipe,
    # as for a tree whose frames different engine builds computed.
    UNREPRODUCIBLE = "unreproducible"
    # A row recorded before the runner first wrote whose roots have no `stat_var_count`: a
    # data-mcp row from before the count, whose copied roots the run cannot judge.
    COUNT_UNRECORDED = "count_unrecorded"
    # A root whose rewrite needs its version's roles, for the legacy `kind` column or a request
    # data-mcp's former replay widened, that the run cannot rewrite (`RootCause`).
    ROOT_UNRESOLVED = "root_unresolved"
    # A root states a scope the run cannot clear: the registered definition of its
    # `dataset.spec_id`, with the scope applied, does not hash to that `spec_id`, or no such
    # definition is registered (`_scope_fixed_point`).
    SCOPE_UNVERIFIED = "scope_unverified"
    # A rolling tree naming no `anchor_roots` whose rolling roots the engine cannot give
    # (`AnchorCause`).
    ANCHOR_UNDETERMINED = "anchor_undetermined"
    # A pin of a constant-price unit without its basis whose readable roots do not give any basis or
    # several, or one of whose roots' stored versions cannot tell (`_root_bases`), with no
    # `--basis` settling it (`_UndeterminedPin`).
    BASIS_UNDETERMINED = "basis_undetermined"
    # The rewritten recipe still falls short of the canonical form (`recipe_store.form_faults`),
    # or the stored recipe is no recipe the rewrite reads (`root_options.UNREADABLE_BODY`).
    FORM_UNREACHED = "form_unreached"
    # The rewritten body passes `publish_models.MAX_RECIPE_BYTES`, as a body at the bound does
    # once a pin gains its basis.
    OVER_SIZE = "over_size"
    # Another frame's live recipe has the replay key the rewritten recipe computes, and is
    # neither a schema version 2 row of the same recipe nor a row the run moves off the key.
    REPLAY_KEY_HELD = "replay_key_held"


class WriteSkip(StrEnum):
    """Why a write keeps a body stating version 1 as sent where `normalise-recipes` would bring
    its row to version 2 only under a flag (`normalised_record`)."""

    # The rewrite's anchor hoist changes the roots its latest period is taken over
    # (`_Plan.periods_moved`), which the run writes only under `--allow-moved-periods`.
    PERIODS_MOVED = "periods_moved"


# What settles each skip, named on its line.
_SETTLES: Mapping[RecipeSkip, str] = {
    RecipeSkip.UNREPRODUCIBLE: "correct the row's hashes or body by hand",
    RecipeSkip.COUNT_UNRECORDED: "pass --shared SPEC_ID@CONTENT_VERSION=true|false",
    RecipeSkip.ROOT_UNRESOLVED: (
        "record each unresolved root version's coverage, or rewrite its options by hand"
    ),
    RecipeSkip.SCOPE_UNVERIFIED: "pass --accept SPEC_ID@CONTENT_VERSION",
    RecipeSkip.ANCHOR_UNDETERMINED: "correct the tree's rolling predicates by hand",
    RecipeSkip.BASIS_UNDETERMINED: (
        "pass --basis SPEC_ID@CONTENT_VERSION:PIN=BASIS for each pin, one of its "
        "candidate_bases, or SPEC_ID@CONTENT_VERSION=BASIS when one basis fits every pin"
    ),
    RecipeSkip.FORM_UNREACHED: "bring the recipe to the canonical form by hand",
    RecipeSkip.OVER_SIZE: "shorten the recipe by hand to fit MAX_RECIPE_BYTES once rewritten",
    RecipeSkip.REPLAY_KEY_HELD: "release the key from this row or the holder, then run again",
    RecipeSkip.ROLLING_ENTRY_INVALID: "correct the tree's rolling entries by hand",
}


class RootCause(StrEnum):
    """Why a root whose rewrite needs its version's roles keeps its options
    (`RecipeSkip.ROOT_UNRESOLVED`)."""

    # Its version is missing as a mint result, has no facts, or stores coverage that does not
    # validate, so it cannot say the roles its rewritten columns follow.
    ROLES_UNREAD = "roles_unread"
    # Its options state a member the analysis route's request does not write, or a rendering
    # `root_options.RootRendering` refuses (`root_options.canonical_options`).
    RENDERING_UNPARSED = "rendering_unparsed"


class AnchorCause(StrEnum):
    """Why a rolling tree naming no `anchor_roots` gets none
    (`RecipeSkip.ANCHOR_UNDETERMINED`)."""

    # The engine refuses to give the roots its rolling periods are taken over
    # (`dfo_analysis_engine.spec.rolling.rolling_roots`), as for a predicate that is no object.
    ROLLING_ROOTS_REFUSED = "rolling_roots_refused"


class BasisCause(StrEnum):
    """Why a pin's roots give it no one deflation basis (`RecipeSkip.BASIS_UNDETERMINED`)."""

    # A root's version, or the base version of a derived one, is missing as a mint result or its
    # row has no facts.
    ROOT_UNREAD = "root_unread"
    # A root asks constant prices and stores no per-group conversion record.
    NO_SERIES_RECORD = "no_series_record"
    # A root's record identifies a recipe this build lacks.
    UNKNOWN_RECIPE = "unknown_recipe"
    # The root data have no single deflator role declared by the recipe.
    NO_SINGLE_DEFLATOR_ROLE = "no_single_deflator_role"
    # No root converted at constant prices.
    NO_BASIS = "no_basis"
    # The roots deflated on more than one basis.
    SEVERAL_BASES = "several_bases"


class FlagRefusal(StrEnum):
    """Why `normalise-recipes` refuses a `--basis`, `--shared` or `--accept` before it writes."""

    # The pair has no recipe at schema version 1.
    PAIR_NOT_HELD = "pair_not_held"
    # The flag identifies the pair, or one pin, more than once, or a `--basis` names the pair both
    # whole and by pin.
    PAIR_REPEATED = "pair_repeated"
    # The `--basis` names a pin the pair's recipe does not list (`_pin_names`).
    PIN_NOT_HELD = "pin_not_held"
    # The pair's recipe is no recipe the rewrite reads, so no flag settles it.
    RECIPE_UNREADABLE = "recipe_unreadable"
    # The pair's pins lack no basis the run cannot give from their roots.
    BASIS_UNNEEDED = "basis_unneeded"
    # The basis given is none of the pin's candidates (`_UndeterminedPin.candidates`), or for
    # the pair-wide form, of every undetermined pin's.
    BASIS_NOT_CANDIDATE = "basis_not_candidate"
    # The pair's row is no `count_unrecorded` row, so the run judges its copies itself.
    SHARED_UNNEEDED = "shared_unneeded"
    # The run brings the pair's row to the canonical form, so `--accept` does not leave any row to mark.
    ROW_NORMALISED = "row_normalised"
    # `--survey` reads and writes nothing, so an `--accept` beside it marks no row.
    SURVEY_READS = "survey_reads"


type _RootRoles = Callable[[str, str], tuple[str, ...] | None]
"""The role columns of a root version's frame (`_root_roles`), by its `spec_id` and
`content_version`, or `None` when its stored version cannot say."""


def _kind_roots(recipe: Mapping[str, Any]) -> int:
    """How many of `recipe`'s roots name `LEGACY_KIND_COLUMN` among their `options.columns`."""
    return sum(
        LEGACY_KIND_COLUMN in ((root.get("options") or {}).get("columns") or ())
        for root in recipe["roots"]
    )


# The party kind tokens a recorded selection may include, the legacy one among them.
_KIND_TOKENS = frozenset({LEGACY_KIND_COLUMN, *KIND_COLUMNS})


def _party_roles(roles: Collection[str]) -> list[str]:
    """The roles of `roles` that are parties of a flow, sorted, by the mint door's test
    (`dfo_data_tools.materialise.reads.enrichment.is_party_role`): a role on a flow axis, `origin` and
    `destination` among them."""
    return sorted(role for role in roles if is_party_role(role))


def _upgraded_columns(options: Mapping[str, Any], *, roles: Collection[str]) -> list[str]:
    """The columns data-mcp's former replay sent for a copied root of `options` on a version
    whose frame has `roles` (`data_mcp.frame_materialisation.replayed_mint_options`), a flow
    root being one whose roles have a flow party role (`_party_roles`). That replay widened
    every flow root whatever its selection, a label-only one or one already complete
    included, and this does the same. It differs where that replay's request was refused: the
    type columns are those of the flow party roles the version has, where the replay added
    `financingProvider_type` and `financingRecipient_type` whatever it had, and a non-flow
    root does not take any kind columns, which its version's frame cannot have.

    On a flow root a cut asking for kinds alone (`without_party_totals`) reads the three kind
    columns, and any other request keeps its columns but the kind tokens and adds the type
    column of each flow party role among `roles` and the three kind columns where it lacks
    them. On any other root the legacy `kind` token gives way to the kinds its roles take,
    none."""
    columns = list(options.get("columns") or ())
    if not (parties := _party_roles(roles)):
        return [column for column in columns if column != LEGACY_KIND_COLUMN]
    if options.get("without_party_totals") and columns and set(columns) <= _KIND_TOKENS:
        return list(KIND_COLUMNS)
    selected = [column for column in columns if column not in _KIND_TOKENS]
    additions = (*(type_column(role) for role in parties), *KIND_COLUMNS)
    return [*selected, *(column for column in additions if column not in selected)]


# The role sets a version whose roles the run cannot read may have, for the outcome of its
# rewrite: none on a flow axis, or any one of the flow party roles the mint door admits
# (`dfo_data_tools.materialise.reads.enrichment.is_party_role`): the axis labels and every graph role the spec kit
# places on an axis (`dfo_data_tools.platform.vocabulary.roles.ROLE_AXES`), a closed set. The rewrite adds each present
# party role's type column and the kind columns, so a set of several adds what its members add
# alone, and the single roles cover every set.
_UNREAD_ROLE_SETS: tuple[tuple[str, ...], ...] = (
    (),
    *((role,) for role in sorted({*AXIS_LABELS, *ROLE_AXES})),
)


def _reads_roles(options: Mapping[str, Any]) -> bool:
    """Whether `options` needs the version's roles to upgrade its columns. This is true if
    `_upgraded_columns` changes the set of declared columns for any possible role set
    (`_UNREAD_ROLE_SETS`). The legacy `kind` token changes on every role set."""
    stated = set(options.get("columns") or ())
    return any(
        set(_upgraded_columns(options, roles=roles)) != stated for roles in _UNREAD_ROLE_SETS
    )


def _kind_replaced(options: Mapping[str, Any], *, roles: Collection[str]) -> list[str]:
    """The columns of a root of `options` other than a mint-record copy, on a version whose
    frame has `roles`, with the legacy `kind` token replaced by the kind columns those roles
    take: all three when one is a flow party role (`_party_roles`), none otherwise."""
    columns = [column for column in options.get("columns") or () if column != LEGACY_KIND_COLUMN]
    if not _party_roles(roles):
        return columns
    return [*columns, *(column for column in KIND_COLUMNS if column not in columns)]


def _with_canonical_roots(
    recipe: Mapping[str, Any], *, root_roles: _RootRoles
) -> tuple[dict[str, Any] | None, list[tuple[str, RootCause]], int]:
    """`recipe` with each root's request rewritten as the analysis route writes it today
    (`root_options.stated_options`), or `None` when every root's already is; the
    `spec_id@content_version` of each root it cannot rewrite, with the cause; and how many
    roots naming no `kind` it widens.

    A copied mint record (`_is_copy`) takes the columns data-mcp's former replay sent for it
    (`_upgraded_columns`), whatever its selection, decided by the roles its version's stored
    coverage lists. The legacy `kind` token gives way, and a flow root gains the type column
    of each flow party role its version has and the three kind columns where it lacks them,
    since data-mcp now replays recorded root options as they are.
    Any other request keeps its columns, and a root the runner recorded naming `kind` has it
    replaced by the kind columns its roles take (`_kind_replaced`). A root's request is its
    `options`.
    its reading, the `dataset` version, `frame`, any `enrichment_stamp` and `artifact_digest`,
    and its `scope` stay as stored, since only a mint reads a version again and the normal form
    reads only `spec_id` and `options`, and a root whose `options` it rewrites records the
    options it found in `READ_OPTIONS`, which an archived replay reads its file by
    (`recipe_replay.StoredRootSource`). Any other root whose options the route's request cannot
    say has its columns sorted and listed once and its `groupby.by` sorted, its other members
    as stored (`root_options.sorted_options`). A root whose version cannot say its roles is
    rewritten so when its outcome is the same on every role set it may use (`_reads_roles`).
    A root whose rewrite needs its version's roles when the version cannot say them, or whose
    upgraded options the route's request cannot say, is not rewritten."""
    roots: list[Mapping[str, Any]] = []
    unresolved: list[tuple[str, RootCause]] = []
    widened = 0
    for root in recipe["roots"]:
        # Options left out or `null` read as `{}`, as the runner reads them
        # (`root_options.record_rendering`).
        options = root.get("options")
        if options is None:
            options = {}
        # data-mcp's former replay widened every mint record a recipe copied, and nothing
        # else: the runner reads its roots as they state their rendering.
        widens = _is_copy(root)
        if widens or LEGACY_KIND_COLUMN in (options.get("columns") or ()):
            dataset = root["dataset"]
            spec_id, content_version = str(dataset["spec_id"]), str(dataset["content_version"])
            roles = root_roles(spec_id, content_version)
            if roles is None and (not widens or _reads_roles(options)):
                unresolved.append((f"{spec_id}@{content_version}", RootCause.ROLES_UNREAD))
                roots.append(root)
                continue
            columns = (
                _upgraded_columns(options, roles=roles or ())
                if widens
                else _kind_replaced(options, roles=roles or ())
            )
            stated = set(options.get("columns") or ())
            canonical = canonical_options({**options, "columns": columns})
            if canonical is None and (LEGACY_KIND_COLUMN in stated or set(columns) != stated):
                unresolved.append((f"{spec_id}@{content_version}", RootCause.RENDERING_UNPARSED))
                roots.append(root)
                continue
            widened += LEGACY_KIND_COLUMN not in stated and not set(columns) <= stated
        else:
            canonical = canonical_options(options)
        if canonical is None:
            canonical = sorted_options(options)
        if canonical == options:
            roots.append(root)
        else:
            # The options it found, unless the root already records those it was read with.
            roots.append({READ_OPTIONS: options, **root, "options": canonical})
    if not unresolved and roots == recipe["roots"]:
        return None, [], 0
    return {**recipe, "roots": roots}, unresolved, widened


@dataclass(frozen=True)
class _Anchoring:
    """What the anchor rewrite makes of a stored recipe: `recipe`, the recipe itself when it
    changes nothing; `cause`, why the engine does not give any anchor roots; `filled`, whether a rolling tree
    naming none gets them; `hoisted`, whether a node below the top names anchor roots the
    rewrite moves to the top; and
    `periods_moved`, whether the roots its latest period is taken over change from those the
    engine read before it placed anchor roots on the top node alone."""

    recipe: Mapping[str, Any]
    cause: AnchorCause | None = None
    filled: bool = False
    hoisted: bool = False
    periods_moved: bool = False


def _with_anchor_roots(recipe: Mapping[str, Any]) -> _Anchoring:
    """`recipe` in the canonical form the analysis route stores
    (`recipe_store.canonical_recipe`): its anchor roots on its top node alone, those of a
    rolling tree naming none derived, those below the top hoisted along each rolling path and
    removed, and its roots numbered as the route numbers them. With the cause, `recipe` itself
    when the engine refuses to give them."""
    tree = cast(Mapping[str, Any], recipe["tree"])
    try:
        canonical = canonical_recipe(recipe)
        before = _former_period_roots(tree)
    except AnalysisRefused:
        return _Anchoring(recipe=recipe, cause=AnchorCause.ROLLING_ROOTS_REFUSED)
    if canonical is recipe:
        return _Anchoring(recipe=recipe)
    roots = cast(Sequence[Mapping[str, Any]], recipe["roots"])
    # A top node's empty `anchor_roots` names none, as `anchor_roots_of` reads it.
    named = [
        node
        for node in derived_nodes(tree)
        if node.get(_ANCHOR_ROOTS) or (_ANCHOR_ROOTS in node and node is not tree)
    ]
    # The period roots compared as the root records they name, since the rewrite renumbers.
    after = {
        _root_key(canonical["roots"][node["root"]])
        for node in canonical["tree"].get(_ANCHOR_ROOTS, ())
    }
    return _Anchoring(
        recipe=canonical,
        filled=not named and _ANCHOR_ROOTS in canonical["tree"],
        # An empty `anchor_roots` below the top is removed, but names no root to hoist.
        hoisted=any(node is not tree and node[_ANCHOR_ROOTS] for node in named),
        periods_moved=bool(named) and {_root_key(roots[index]) for index in before} != after,
    )


def _root_key(root: Mapping[str, Any]) -> str:
    """The root record `root` as one comparable string."""
    return rfc8785.dumps(root).decode()


def _former_period_roots(tree: Mapping[str, Any]) -> set[int]:
    """The roots the engine took `tree`'s latest period over before it read the top node's
    anchor roots alone: those every node names, else the rolling roots."""
    nodes = list(derived_nodes(tree))
    # A tree with no rolling op-spec does not take any period, as `anchor_roots_of` reads it, so its
    # predicates are never read here.
    if not any(
        isinstance(node["op_spec"].get("parameters", {}).get(_ROLLING), Mapping) for node in nodes
    ):
        return set()
    named = [root for node in nodes for root in node.get(_ANCHOR_ROOTS, ())]
    return {node["root"] for node in named or rolling_roots(tree)}


_ANCHOR_ROOTS = "anchor_roots"
_ROLLING = "rolling"

# The longest `by` whose every order data-mcp may have named a frame by
# (`data_mcp.frame_materialisation.named_groupbys`).
_MAX_PERMUTED_BY = 4


type _RawSingle = Callable[[str, str], bool]
"""Whether a root's dataset version is raw and holds fewer than two contributing StatVars, or
cannot be read (`_raw_single`), by its `spec_id` and `content_version`."""


def _rendering_shared(root: Mapping[str, Any], *, raw_single: _RawSingle) -> bool:
    """Whether `root`, as stored, is a mint-record copy whose options may be those of another
    request that reached its frame pair first: it includes `stat_var_count`, that count is not
    two or more, its dataset version is raw with fewer than two contributing statistical variables or cannot
    be read (`raw_single`), and its pair does not name its groupby (`_names_its_groupby`).

    Before data-mcp named a groupby in a frame's pair, a summed and an unsummed request over a
    version one `StatVar` contributes to reached one pair, and the mint record copied into the
    recipe is the first request's. Once a second `StatVar` contributes, the two renderings
    differ, and only such a root's frame says which it was. A runner record states its
    rendering and is never marked."""
    if MINT_RECORD_KEY not in root:
        return False
    count = root[MINT_RECORD_KEY]
    if isinstance(count, int) and count >= 2:
        return False
    dataset = root["dataset"]
    if not raw_single(str(dataset["spec_id"]), str(dataset["content_version"])):
        return False
    return not _names_its_groupby(root)


def _names_its_groupby(root: Mapping[str, Any]) -> bool:
    """Whether `root`'s frame pair is one data-mcp named with its options' groupby in the
    preimage (`common.materialisation.frame_name.frame_ref_for`): `frame_ref_under` with no
    render format and no sum rule, with `by` in the sorted order, the recorded order or, for a
    `by` of at most `_MAX_PERMUTED_BY` axes, any order, and with or without the root's
    `artifact_digest`.

    The root is read as stored, before the task rewrites its options. A sha256 match names the
    pair's preimage, so a match is never a coincidence; a root whose pair matches none is read
    as naming no groupby, which marks it shared, as is a root missing its `options` or `frame`."""
    options, stored_frame = root.get("options"), root.get("frame")
    if not isinstance(options, Mapping) or not isinstance(stored_frame, Mapping):
        return False
    groupby = options.get("groupby")
    if not isinstance(groupby, Mapping) or stored_frame == root.get("dataset"):
        return False
    by = groupby.get("by")
    if not isinstance(by, list) or not all(isinstance(axis, str) for axis in by):
        return False
    orders = dict.fromkeys(
        (
            tuple(sorted(by)),
            tuple(by),
            *(permutations(by) if len(by) <= _MAX_PERMUTED_BY else ()),
        )
    )
    dataset = root["dataset"]
    digests = dict.fromkeys((None, root.get("artifact_digest")))
    frame = {
        "spec_id": stored_frame.get("spec_id"),
        "content_version": stored_frame.get("content_version"),
    }
    columns = list(options.get("columns") or ())
    return any(
        _data_mcp_frame(
            spec_id=str(dataset["spec_id"]),
            content_version=str(dataset["content_version"]),
            columns=columns,
            groupby={**groupby, "by": list(order)},
            without_party_totals=options.get("without_party_totals") is True,
            enrichment_stamp=root.get("enrichment_stamp"),
            artifact_digest=digest,
        )
        == frame
        for order in orders
        for digest in digests
    )


def _data_mcp_frame(
    *,
    spec_id: str,
    content_version: str,
    columns: Sequence[str],
    groupby: Mapping[str, Any],
    without_party_totals: bool,
    enrichment_stamp: str | None,
    artifact_digest: str | None,
) -> dict[str, str]:
    """The pair data-mcp names a frame of these options by
    (`common.materialisation.frame_name.frame_ref_for` with `keep_by_order`):
    `frame_name.frame_version_for` with `groupby.by` in the order given, and an
    `artifact_digest` member when one is given."""
    return {
        "spec_id": spec_id,
        "content_version": frame_version_for(
            content_version=content_version,
            columns=columns,
            groupby=groupby,
            without_party_totals=without_party_totals,
            enrichment_stamp=enrichment_stamp,
            artifact_digest=artifact_digest,
            keep_by_order=True,
        ),
    }


def _raw_single(snapshots: LiveSnapshotReader, spec_id: str, content_version: str) -> bool:
    """Whether the dataset version `spec_id`, `content_version` is raw (no
    `base_content_version`), has fewer than two contributing statistical variables, as
    `analysis_roots.LiveRootSource` reads them from its trace (`recorded_contributors`), and
    could include another variable. Its definition does not pin one `StatVar` (`_pins_one_stat_var`). A
    version missing as a mint result counts as one, as does one whose row has no facts
    (`VersionFactsMissing`), and so does one whose trace counts no observations, since only its
    stored frame, which this task does not read, then names its contributors."""
    try:
        version = snapshots.read_version(spec_id, content_version)
    except VersionFactsMissing:
        return True
    if version is None:
        return True
    if version.base_content_version is not None:
        return False
    if not isinstance(version.facts, ManifestFacts):
        return True
    if _pins_one_stat_var(version.facts.definition):
        return False
    trace = version.facts.trace
    if (contributors := recorded_contributors(trace)) is not None:
        return len(contributors) < 2
    return True


def _pins_one_stat_var(definition: Mapping[str, object]) -> bool:
    """Whether the stored `definition` pins its one `StatVar`: its identity's `shape` is the
    pinned arm (`kind` `stat_var`), which resolves to that `StatVar` alone
    (`adapter.resolve_definition_members`). A `spec_id` is the hash of its identity, so every
    version of the spec has that `StatVar` and no other, and a summed and an unsummed read of
    it are one rendering for good. A composite cannot pin a `StatVar`
    (`dfo_data_tools.indexes.code_index.model.composites.component_identities`)."""
    identity = definition.get("identity")
    shape = identity.get("shape") if isinstance(identity, Mapping) else None
    return isinstance(shape, Mapping) and shape.get("kind") == "stat_var"


def _with_rendering_marks(
    recipe: Mapping[str, Any], *, raw_single: _RawSingle
) -> tuple[Mapping[str, Any], int, int]:
    """`recipe` with `RENDERING_SHARED` written on each mint-record copy (it includes
    `stat_var_count`) that has no such member, judged from the root as stored
    (`_rendering_shared`); how many it marks true, and how many it judges. A root that
    includes the member was judged by an earlier run, from the options stored at that time, so a
    second run reads the first's decision."""
    roots: list[Mapping[str, Any]] = []
    shared = judged = 0
    for root in recipe["roots"]:
        if MINT_RECORD_KEY in root and RENDERING_SHARED not in root:
            mark = _rendering_shared(root, raw_single=raw_single)
            root = {**root, RENDERING_SHARED: mark}
            shared += mark
            judged += 1
        roots.append(root)
    return (recipe if not judged else {**recipe, "roots": roots}), shared, judged


def _root_roles(
    snapshots: LiveSnapshotReader, spec_id: str, content_version: str
) -> tuple[str, ...] | None:
    """The role columns of the frame of the root version `spec_id`, `content_version`, from the
    coverage its version stores (`default_enrichment.coverage_roles`), or `None` when the
    version is missing as a mint result, its row has no facts (`VersionFactsMissing`), or its
    coverage does not validate."""
    try:
        version = snapshots.read_version(spec_id, content_version)
    except VersionFactsMissing:
        return None
    if version is None or not isinstance(version.facts, ManifestFacts):
        return None
    try:
        coverage = CoverageModel.model_validate(version.facts.coverage)
    except ValidationError:
        return None
    return coverage_roles(coverage)


type _ScopeVerified = Callable[[str, str], bool]
"""Whether a root's recorded scope, as its sorted JSON, is a fixed point of the registered
definition of the root's `dataset.spec_id` (`_scope_fixed_point`), by that `spec_id`."""


def _scope_fixed_point(specs: SpecReader, spec_id: str, scope: str) -> bool:
    """Whether the scope `scope`, a root's recorded `scope` as JSON, leaves the registered
    definition of `spec_id` as it is: that definition with the scope applied as a mint applies
    it (`surgery.apply_scope_surgery`) hashes to `spec_id` again. data-mcp records a scoped
    root's `dataset.spec_id` as the identity the mint served after applying the scope, which
    such a definition is, so the root's spec identifies the scoped definition and the runner,
    which reads the spec alone, reads the rows the scope kept. False when no definition is
    registered under `spec_id`, it is quarantined, or the scope is no mint scope
    (`mint_models.Scope`)."""
    try:
        parsed = Scope.model_validate_json(scope)
        stored = specs.read_definition(spec_id)
        if stored is None:
            return False
        scoped = apply_scope_surgery(stored.identity, scope=parsed)
        return recompute_identity(scoped).spec_id == spec_id
    except (ValidationError, IdentityError, IdentityQuarantined):
        return False


def _with_cleared_scopes(
    recipe: Mapping[str, Any], *, scope_verified: _ScopeVerified
) -> tuple[Mapping[str, Any], tuple[str, ...]]:
    """`recipe` with the `scope` of each root that states one (`recipe_store.states_scope`)
    cleared to `{}`, as the analysis runner records a root, where the scope is a fixed point of
    its spec (`scope_verified`), and the `spec_id@content_version` of each root whose scope is
    not, left as stored. The normal form reads a root's `spec_id` and `options` alone, so
    clearing moves no hash."""
    roots: list[Mapping[str, Any]] = []
    unverified: list[str] = []
    for root in recipe["roots"]:
        if not states_scope(root):
            roots.append(root)
            continue
        dataset = root["dataset"]
        spec_id = str(dataset["spec_id"])
        scope = root["scope"]
        if isinstance(scope, Mapping) and scope_verified(
            spec_id, json.dumps(scope, sort_keys=True)
        ):
            roots.append({**root, "scope": {}})
        else:
            unverified.append(f"{spec_id}@{dataset['content_version']}")
            roots.append(root)
    if roots == recipe["roots"]:
        return recipe, tuple(unverified)
    return {**recipe, "roots": roots}, tuple(unverified)


def run_normalise_recipes(
    *,
    datasets: DatasetStore,
    presentation: DatasetStore,
    runner_since: datetime,
    dry_run: bool = False,
    allow_moved_periods: bool = False,
    bases: Sequence[tuple[str, str | None, DeflationBasis]] = (),
    shared: Sequence[tuple[str, bool]] = (),
    accepts: Sequence[str] = (),
    now: Clock = utc_now,
) -> int:
    """Bring every stored recipe at schema version 1 to the canonical form `RECIPE_FORM` names
    (`_normalised_recipe`), with its two hashes recomputed and `schema_version` 2, in one
    Datasets transaction, and return how many rows it leaves at version 1 whose verdict is
    `Settleable` (`replay_verdict.replay_verdict`): rows an operator can still settle. A row it
    leaves `Frozen`, whose roots the runner does not read or whose owner accepted it, is not
    counted. `accepts` names, by `spec_id@content_version`, each row the owner accepts as never
    replaying: the run writes `recipe_store.FROZEN_MARK` on it, with its first skip reason,
    when the run leaves it at version 1, judged once its write set is settled. An `--accept`
    naming a pair with no version 1 row, or a pair twice, stops the run before it writes, and
    one naming a row the run wrote rolls its transaction back whole. Both raise `AcceptRefused`.
    `runner_since` is when the analysis route first wrote a recipe: a row recorded before it
    whose roots have no `stat_var_count` is a data-mcp row from before the count. `bases`
    gives the deflation basis of a pin whose roots cannot give it, by its row's
    `spec_id@content_version` and the pin's name (`_pin_names`), or with no name, of every
    such pin of the row when it is a candidate of each, and `shared` the `RENDERING_SHARED` mark of a `count_unrecorded`
    row's roots. A flag the run cannot apply, or a pair named twice, stops it before it
    writes.

    The run reads the rows and everything their rewrites read before its transaction, then
    locks each row it would write, writes it, and retires (`superseded_at`) a live row whose
    new replay key a version 2 row of the same recipe uses. A row whose new key another
    unswept row has waits for that row, and the run passes over the waiting rows until a
    pass changes nothing. A row still waiting has `replay_key_held`. Each write runs under a
    savepoint, so a live row the route stores with the same key after the holder check leaves
    assigned only to that row (`_write_upgrade`). A row the rewrite cannot read takes
    `form_unreached` and the run continues. With `dry_run` the same statements run over a
    temporary copy of the rows the run reads (`_dry_copy`) and the transaction rolls back, so
    its lines are the real run's and it locks no stored row.

    Each row takes one outcome, so the summary's `normalised`, `superseded`, `unchanged` and
    skip counts add up to its `recipes`, the rows read at version 1. A row's skip line names
    every reason that applies in `reasons`, what settles it in `settle`, its `verdict` as the
    run leaves it, and the detail of its reasons: `holder`, `unresolved_roots`,
    `unverified_scopes`, `anchor_cause`, `pins` (each undetermined pin with
    its `pin` name, `roots`, `unread_roots`, `cause` and `candidate_bases`), `faults`, and
    `error`, the class of what reading an unreadable recipe raised. `replay_key` is the key the rewrite
    computes, left out when the run computes none.

    The summary also counts, over the rows written, the roots and recipes whose `kind` it
    rewrites (`kind_roots`, `kind_recipes`), the other roots and their recipes it gives the
    flow enrichment (`widened_roots`, `widened_recipes`), the recipes it gives `anchor_roots`
    (`anchor_recipes`) and those whose inner `anchor_roots` it hoists (`anchors_hoisted`), the
    mint-record copies it judges (`judged_roots`) and marks shared (`shared_roots`), the rows
    whose pins a `--basis` settled (`bases_applied`) and whose roots a `--shared` marked
    (`shared_applied`), the rows with a root marked shared
    (`frozen_recipes`), the cards whose latest revision draws one (`frozen_cards`) and every
    revision drawing one (`frozen_revisions`), these two read before the transaction opens and
    null when the Presentation database cannot answer. `periods_moved` counts the rows the run
    would write whose hoist changes the roots their latest period is taken over, which stop the
    run, dry or real, before it writes unless `allow_moved_periods`, and
    `periods_moved_skipped` those it leaves. `current` counts the rows already at version 2, which the run does not read.

    Each rewrite writes its row's pre-image under the run's `run_id`, which the summary names
    and `run_restore_recipes` reads, and a dry run names none."""
    form = json.dumps(RECIPE_FORM)
    with datasets.transaction() as tx:
        counted = tx.fetch_one(
            "SELECT count(*) AS current FROM datasets.frame_recipe "
            "WHERE recipe -> 'schema_version' = %s::jsonb",
            (form,),
        )
        unswept = tx.fetch_all(
            "SELECT subject_id, content_version, normal_form_hash, replay_key, recipe, "
            "recorded_at FROM datasets.frame_recipe "
            "WHERE (recipe -> 'schema_version' = %s::jsonb) IS NOT TRUE "
            "ORDER BY recorded_at, subject_id, content_version",
            (form,),
        )
    current = cast(int, cast(Mapping[str, Any], counted)["current"])
    snapshots = LiveSnapshotReader(store=datasets, facts_stamp=EVERY_FACTS_ROW)
    root_bases = cache(partial(_root_bases, snapshots))
    root_roles = cache(partial(_root_roles, snapshots))
    raw_single = cache(partial(_raw_single, snapshots))
    scope_verified = cache(partial(_scope_fixed_point, LiveSpecReader(store=datasets)))
    given: dict[str, dict[str | None, DeflationBasis]] = {}
    for pair, pin, basis in bases:
        given.setdefault(pair, {})[pin] = basis
    marks = dict(shared)
    plans = [
        _rolling_entry_invalid(row)
        or _planned(
            row,
            runner_since=runner_since,
            root_bases=root_bases,
            root_roles=root_roles,
            raw_single=raw_single,
            scope_verified=scope_verified,
            bases=given.get(f"{row['subject_id']}@{row['content_version']}"),
            shared=marks.get(f"{row['subject_id']}@{row['content_version']}"),
        )
        for row in unswept
    ]
    refused = {
        key: value
        for key, value in (
            ("bases_refused", _bases_refused(bases, plans)),
            ("shared_refused", _shared_refused(shared, plans)),
            ("accepts_refused", _accepts_refused(accepts, plans)),
        )
        if value
    }
    if refused:
        emit(
            "datasets_recipes_normalise_refused",
            severity="ERROR",
            dry_run=dry_run,
            recipes=len(unswept),
            **refused,
        )
        if "accepts_refused" in refused:
            raise AcceptRefused
        return 1
    # A row whose anchor hoist changes the roots its latest period is taken over has op-spec
    # literals resolved under the former roots. Where the period over the new roots differs,
    # an exact read (`latest` false) of its frame refuses `literal_differs` and a refresh on
    # newer data computes the new period under a new pair, so the owner reads the count before
    # allowing the run. A card can draw a superseded row as a live one, so both count.
    periods_moved = sum(plan.upgraded is not None and plan.periods_moved for plan in plans)
    periods_moved_skipped = sum(plan.upgraded is None and plan.periods_moved for plan in plans)
    # A dry run refuses as the real run would, so its lines are the real run's.
    if periods_moved and not allow_moved_periods:
        emit(
            "datasets_recipes_normalise_refused",
            severity="ERROR",
            dry_run=dry_run,
            recipes=len(unswept),
            periods_moved=periods_moved,
            periods_moved_skipped=periods_moved_skipped,
        )
        return 1
    # One Presentation failure leaves every card count unknown: `accepted_draws` is `None`
    # exactly when `presentation_error` names the failure.
    drawn, presentation_error = _drawing_cards(presentation, plans)
    accepted_draws: dict[str, _Draws] | None = None
    if presentation_error is None:
        accepted_draws, presentation_error = _accepted_draws(presentation, accepts)
    run = _Run(run_id=uuid4().hex, run_at=now())
    try:
        with datasets.transaction() as tx:
            tables = _dry_copy(tx, plans, accepts=frozenset(accepts)) if dry_run else _STORED
            swept = _upgrade_rows(
                tx, plans, accepts=frozenset(accepts), run=run, now=now, tables=tables
            )
            if dry_run:
                raise _RolledBack(swept)
    except _RolledBack as rolled:
        swept = rolled.swept
    except _AcceptsRefused as normalised:
        # The transaction rolled back whole, so the run wrote nothing.
        emit(
            "datasets_recipes_normalise_refused",
            severity="ERROR",
            dry_run=dry_run,
            recipes=len(unswept),
            accepts_refused=normalised.refused,
        )
        raise AcceptRefused from None
    except _SweptElsewhere as elsewhere:
        # Another run wrote a row this one planned. This run's transaction rolled back whole.
        emit(
            "datasets_recipes_normalise_refused",
            severity="ERROR",
            dry_run=dry_run,
            recipes=len(unswept),
            swept_elsewhere=elsewhere.pair,
        )
        return 1
    for skip in swept.skips:
        _emit_skip(skip, draws=accepted_draws)
    outcomes: dict[str, int] = dict.fromkeys(("normalised", "superseded", "unchanged"), 0)
    counts: dict[str, int] = dict.fromkeys(
        (
            "kind_roots",
            "kind_recipes",
            "widened_roots",
            "widened_recipes",
            "anchor_recipes",
            "anchors_hoisted",
            "judged_roots",
            "shared_roots",
            "bases_applied",
            "shared_applied",
            "frozen_recipes",
        ),
        0,
    )
    frozen_cards = frozen_revisions = 0
    for plan, superseded in swept.written:
        found = cast(_Normalised, plan.found)
        outcome = "superseded" if superseded else "normalised" if found.rewritten else "unchanged"
        outcomes[outcome] += 1
        if roots_of_kind := _kind_roots(plan.stored):
            counts["kind_roots"] += roots_of_kind
            counts["kind_recipes"] += 1
        if found.widened:
            counts["widened_roots"] += found.widened
            counts["widened_recipes"] += 1
        counts["anchor_recipes"] += found.anchoring.filled
        counts["anchors_hoisted"] += found.anchoring.hoisted
        counts["judged_roots"] += found.judged
        counts["shared_roots"] += found.shared
        counts["bases_applied"] += found.basis_used
        counts["shared_applied"] += plan.shared_used
        if (cards := drawn.get(plan.pair)) is not None:
            counts["frozen_recipes"] += 1
            frozen_cards += cards.heads
            frozen_revisions += cards.revisions
    skipped = dict.fromkeys(RecipeSkip, 0)
    for skip in swept.skips:
        skipped[skip.reasons[0]] += 1
    settleable = sum(isinstance(skip.verdict, Settleable) for skip in swept.skips)
    emit(
        "datasets_recipes_normalised",
        severity="WARNING" if swept.skips else "INFO",
        dry_run=dry_run,
        # The id `restore-recipes --run` takes. A dry run does not keep any pre-image to restore.
        run_id=None if dry_run else run.run_id,
        recipes=len(unswept),
        current=current,
        **outcomes,
        **counts,
        # The card counts are unknown when the Presentation database could not be read.
        frozen_cards=None if presentation_error else frozen_cards,
        frozen_revisions=None if presentation_error else frozen_revisions,
        **({} if presentation_error is None else {"presentation_error": presentation_error}),
        periods_moved=periods_moved,
        periods_moved_skipped=periods_moved_skipped,
        **{reason.value: count for reason, count in skipped.items()},
        left_settleable=settleable,
        left_frozen=len(swept.skips) - settleable,
        accepted=sum(skip.accepted is not None for skip in swept.skips),
        # What the accepts this run wrote end: unknown when Presentation could not be read.
        **_accepted_totals(swept.skips, accepted_draws),
    )
    return settleable


_PRESENTATION_FAILURES: tuple[type[Exception], ...] = (
    DatasetStoreError,
    pg8000.exceptions.Error,
    OSError,
)
"""What reading the Presentation database raises when it cannot answer: a connection the pool
cannot give (`DatasetStoreError`), a query the database refuses (`pg8000.exceptions.Error`), or
a socket that fails (`OSError`)."""


def _drawing_cards(
    presentation: DatasetStore, plans: Sequence[_Plan]
) -> tuple[dict[str, DrawnCards], str | None]:
    """The cards drawing each row the run would write with a root marked shared, by pair
    (`presentation_store.store.count_drawing_cards`), read before the run's transaction opens
    so a Presentation failure never follows a commit, and `None`. When the Presentation
    database cannot answer, every such row with no cards counted and the class of the failure,
    so the summary still counts the frozen rows and states their cards unknown."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from presentation_store.store import DrawnCards as Drawn
    from presentation_store.store import count_drawing_cards

    drawn: dict[str, DrawnCards] = {}
    for plan in plans:
        if plan.upgraded is None or not _holds_shared_root(plan.upgraded):
            continue
        try:
            drawn[plan.pair] = count_drawing_cards(
                presentation, spec_id=plan.spec_id, content_version=plan.content_version
            )
        except _PRESENTATION_FAILURES as exc:
            # The run writes nothing in Presentation, so its counts are reported unknown.
            return {
                plan.pair: Drawn(heads=0, revisions=0)
                for plan in plans
                if plan.upgraded is not None and _holds_shared_root(plan.upgraded)
            }, type(exc).__name__
    return drawn, None


@dataclass(frozen=True)
class _Draws:
    """What draws one frame: `card_heads`, the components whose head revision draws it
    (`presentation_store.store.count_drawing_cards`), and `share_slots`, the slots of live
    shares' latest revisions naming it (`presentation_store.shares.live_share_frames`)."""

    card_heads: int
    share_slots: int


def _accepted_draws(
    presentation: DatasetStore, accepts: Sequence[str]
) -> tuple[dict[str, _Draws] | None, str | None]:
    """The card heads and live share slots drawing each pair `accepts` names, by pair, read
    before the run's transaction opens so a Presentation failure never follows a commit, and
    `None`. An acceptance ends every later analysis on those cards, so the run reports them.
    `None` and the class of the failure when Presentation cannot answer. Empty when nothing is
    accepted, which reads nothing."""
    if not accepts:
        return {}, None
    # Presentation is another surface's store, so its modules load for this task alone.
    from presentation_store.shares import live_share_frames
    from presentation_store.store import count_drawing_cards

    try:
        with presentation.transaction() as tx:
            slots = Counter(
                f"{slot.spec_id}@{slot.content_version}" for slot in live_share_frames(tx)
            )
        draws: dict[str, _Draws] = {}
        for pair in accepts:
            spec_id, _, content_version = pair.partition("@")
            cards = count_drawing_cards(
                presentation, spec_id=spec_id, content_version=content_version
            )
            draws[pair] = _Draws(card_heads=cards.heads, share_slots=slots[pair])
    except _PRESENTATION_FAILURES as exc:
        # The run writes nothing in Presentation, so its counts are reported unknown.
        return None, type(exc).__name__
    return draws, None


def _accepted_totals(
    skips: Sequence[_Skip], draws: Mapping[str, _Draws] | None
) -> dict[str, int | None]:
    """The summary's `accepted_card_heads` and `accepted_share_slots`: the card heads and live
    share slots drawing the rows this run marked, each `None` when Presentation could not say."""
    marked = [skip.plan.pair for skip in skips if skip.written is not None]
    if draws is None:
        return {"accepted_card_heads": None, "accepted_share_slots": None}
    return {
        "accepted_card_heads": sum(draws[pair].card_heads for pair in marked),
        "accepted_share_slots": sum(draws[pair].share_slots for pair in marked),
    }


def _holds_copied_root(recipe: object) -> bool:
    """Whether a root of the stored recipe `recipe` was copied from a data-mcp mint record: it
    includes `stat_var_count`."""
    roots = recipe.get("roots") if isinstance(recipe, Mapping) else None
    if not isinstance(roots, list):
        return False
    return any(isinstance(root, Mapping) and MINT_RECORD_KEY in root for root in roots)


def _form_of(recipe: object) -> object:
    """The `schema_version` a stored recipe body states."""
    return recipe.get("schema_version") if isinstance(recipe, Mapping) else None


@dataclass(frozen=True)
class _Plan:
    """A stored row at schema version 1 and what the rewrite makes of it, read before the run's
    transaction: `found`, the rewrite, `None` when the stored recipe is no recipe the rewrite
    reads, and `error`, the class of what reading it raised; `reasons`, the applicable skip
    reasons except `replay_key_held`; `faults`, how a rewrite that reached no other reason falls
    short of the canonical form; `upgraded`, the body the run writes, at `RECIPE_FORM` with its
    new hashes, `None` when a reason leaves the row as it is; `shared_used`, whether a
    `--shared` settled its `count_unrecorded`; and `at`, where a `rolling_entry_invalid` row's
    tree does not parse."""

    spec_id: str
    content_version: str
    stored: Mapping[str, Any]
    found: _Normalised | None
    reasons: tuple[RecipeSkip, ...]
    faults: tuple[FormFault, ...]
    upgraded: dict[str, Any] | None
    error: str | None = None
    shared_used: bool = False
    at: str | None = None

    @property
    def pair(self) -> str:
        return f"{self.spec_id}@{self.content_version}"

    @property
    def periods_moved(self) -> bool:
        """Whether the rewrite's anchor hoist changes the roots its latest period is taken
        over."""
        return self.found is not None and self.found.anchoring.periods_moved


def _rolling_entry_invalid(row: Mapping[str, Any]) -> _Plan | None:
    """The plan of a stored row whose tree's rolling entries do not parse
    (`check_rolling_entries`): `rolling_entry_invalid` alone, naming where, and no rewrite.
    `None` for any other row, which `_planned` plans. A row whose recipe is no tree the runner
    walks (`replay_verdict.walks_tree`) is among them and stays `form_unreached`."""
    stored = row["recipe"]
    if not walks_tree(stored):
        return None
    try:
        check_rolling_entries(stored.get("tree"))
    except ParameterInvalid as exc:
        return _Plan(
            spec_id=str(row["subject_id"]),
            content_version=str(row["content_version"]),
            stored=stored,
            found=None,
            reasons=(RecipeSkip.ROLLING_ENTRY_INVALID,),
            faults=(),
            upgraded=None,
            at=exc.at,
        )
    return None


def _planned(
    row: Mapping[str, Any],
    *,
    runner_since: datetime,
    root_bases: _RootBases,
    root_roles: _RootRoles,
    raw_single: _RawSingle,
    scope_verified: _ScopeVerified,
    bases: _PinBases | None = None,
    shared: bool | None = None,
) -> _Plan:
    """`row` and its rewrite (`_normalised_recipe`), with the reasons that leave it at schema
    version 1 and, where none does, the body the run writes. `shared` is the `--shared` given
    for the row: a `count_unrecorded` row it names has its roots marked so and taken as copies
    of data-mcp mint records. A stored recipe the rewrite cannot read takes `form_unreached`,
    with the class of what reading it raised, so one malformed row leaves the others to run.
    The body the run writes drops any owner's mark (`recipe_store.FROZEN_MARK`), so acceptance
    lets a row proceed as soon as it settles."""
    stored = cast(Mapping[str, Any], row["recipe"])
    copied = _holds_copied_root(stored)
    uncounted = not copied and cast(datetime, row["recorded_at"]) < runner_since
    shared_used = uncounted and shared is not None
    error: str | None = None
    found: _Normalised | None = None
    try:
        source = stored if shared is None or not shared_used else _marked_shared(stored, shared)
        found = _normalised_recipe(
            source,
            root_bases=root_bases,
            root_roles=root_roles,
            raw_single=raw_single,
            scope_verified=scope_verified,
            bases=bases,
        )
    except UNREADABLE_BODY as exc:
        error = type(exc).__name__
    reasons: list[RecipeSkip] = []
    try:
        reproduced = recipe_hashes(stored) == (row["normal_form_hash"], row["replay_key"])
    except UNREADABLE_BODY:
        reproduced = False
    if not reproduced:
        reasons.append(RecipeSkip.UNREPRODUCIBLE)
    if uncounted and not shared_used:
        reasons.append(RecipeSkip.COUNT_UNRECORDED)
    if found is not None and found.unresolved:
        reasons.append(RecipeSkip.ROOT_UNRESOLVED)
    if found is not None and found.unverified:
        reasons.append(RecipeSkip.SCOPE_UNVERIFIED)
    if found is not None and found.anchor_cause is not None:
        reasons.append(RecipeSkip.ANCHOR_UNDETERMINED)
    if found is not None and found.undetermined:
        reasons.append(RecipeSkip.BASIS_UNDETERMINED)
    faults: list[FormFault] = []
    upgraded: dict[str, Any] | None = None
    if found is None:
        reasons.append(RecipeSkip.FORM_UNREACHED)
    elif not reasons:
        kept = {key: value for key, value in found.recipe.items() if key != FROZEN_MARK}
        body = {**kept, "schema_version": RECIPE_FORM}
        faults = form_faults(body)
        if faults:
            reasons.append(RecipeSkip.FORM_UNREACHED)
        else:
            # The stored hashes reproduce and the form test passed, so the hashes read the body.
            normal_hash, key = recipe_hashes(body)
            upgraded = {**body, "normal_form_hash": normal_hash, "replay_key": key}
            if recipe_body_bytes(upgraded) > MAX_RECIPE_BYTES:
                reasons.append(RecipeSkip.OVER_SIZE)
                upgraded = None
    return _Plan(
        spec_id=str(row["subject_id"]),
        content_version=str(row["content_version"]),
        stored=stored,
        found=found,
        reasons=tuple(reasons),
        faults=tuple(faults),
        upgraded=upgraded,
        error=error,
        shared_used=shared_used,
    )


def normalised_record(
    record: RecipeRecord, *, snapshots: LiveSnapshotReader, specs: SpecReader
) -> NormalisedRecipe:
    """`record` as `normalise-recipes` would write it: a body stating schema version 1 brought
    to the canonical form `RECIPE_FORM` names by the sweep's rewrite (`_planned`), with
    each rewritten root's former options in `READ_OPTIONS`, its hashes recomputed and version
    2 stated, reading root versions through `snapshots` and the registered definitions a
    scoped root's scope is proved against through `specs`. A body stating `RECIPE_FORM` is
    returned as it is once it passes `form_refusal`.

    A body the sweep would leave at version 1 is returned as sent, with the `RecipeSkip`
    values that leave it there in `NormalisedRecipe.skipped`, since no flag settles it at
    write time: the sweep reads its row as one written after `--runner-since`, so a root
    copied from a mint record must include `stat_var_count`. A body whose rewrite hoists anchor
    roots that change the roots its latest period is taken over, which the sweep writes only
    under `--allow-moved-periods`, is returned as sent with `WriteSkip.PERIODS_MOVED`. A later
    `normalise-recipes` run brings such a row to version 2 once it can settle it.

    Raises:
        RecipeFormRefused: The body states `RECIPE_FORM` outside the canonical form or under
            hashes it does not give.
    """
    body = cast(Mapping[str, Any], record.body)
    if _form_of(body) == RECIPE_FORM:
        if (refused := form_refusal(record)) is not None:
            raise refused
        return NormalisedRecipe(record=record)
    row = {
        "subject_id": record.spec_id,
        "content_version": record.content_version,
        "normal_form_hash": record.normal_form_hash,
        "replay_key": record.replay_key,
        "recipe": body,
        "recorded_at": _WRITTEN_NOW,
    }
    plan = _rolling_entry_invalid(row) or _planned(
        row,
        runner_since=_WRITTEN_NOW,
        root_bases=cache(partial(_root_bases, snapshots)),
        root_roles=cache(partial(_root_roles, snapshots)),
        raw_single=cache(partial(_raw_single, snapshots)),
        scope_verified=cache(partial(_scope_fixed_point, specs)),
    )
    if plan.upgraded is None:
        return NormalisedRecipe(record=record, skipped=tuple(plan.reasons))
    if plan.periods_moved:
        return NormalisedRecipe(record=record, skipped=(WriteSkip.PERIODS_MOVED,))
    return NormalisedRecipe(
        record=RecipeRecord(
            spec_id=record.spec_id,
            content_version=record.content_version,
            normal_form_hash=plan.upgraded["normal_form_hash"],
            replay_key=plan.upgraded["replay_key"],
            body=plan.upgraded,
        )
    )


# The time `normalised_record` gives a written recipe's row: any time not before
# `--runner-since`, so a root copied from a mint record is judged by its `stat_var_count`.
_WRITTEN_NOW = datetime.min.replace(tzinfo=UTC)


def _marked_shared(recipe: Mapping[str, Any], shared: bool) -> Mapping[str, Any]:
    """`recipe` with `RENDERING_SHARED` written as `shared` on each of its roots, as a
    `--shared` gives a `count_unrecorded` row's copies."""
    return {**recipe, "roots": [{**root, RENDERING_SHARED: shared} for root in recipe["roots"]]}


def _is_copy(root: Mapping[str, Any]) -> bool:
    """Whether `root` was copied from a data-mcp mint record: it includes `stat_var_count`, or
    a `RENDERING_SHARED` mark, which only a copy is given. The runner records its roots
    with neither."""
    return MINT_RECORD_KEY in root or RENDERING_SHARED in root


def _repeated(flags: Sequence[tuple[str, object]]) -> set[str]:
    """The pairs `flags` name more than once."""
    seen: set[str] = set()
    repeated: set[str] = set()
    for pair, _ in flags:
        (repeated if pair in seen else seen).add(pair)
    return repeated


def _bases_refused(
    bases: Sequence[tuple[str, str | None, DeflationBasis]], plans: Sequence[_Plan]
) -> list[dict[str, str]]:
    """Each `--basis` the run refuses, with its `FlagRefusal`: one naming a pin or a pair more
    than once, or a pair both whole and by pin; a pair that has no recipe at schema version
    1, or one the rewrite cannot read; a pin absent from its recipe; one that settles no pin;
    and one that is none of a pin's candidates, or for the pair-wide form, of every pin's
    its roots cannot settle."""
    by_pair = {plan.pair: plan for plan in plans}
    keys = [(pair, pin) for pair, pin, _ in bases]
    whole = {pair for pair, pin in keys if pin is None}
    named = {pair for pair, pin in keys if pin is not None}
    repeated = {key for key in keys if keys.count(key) > 1} | {
        key for key in keys if key[0] in whole & named
    }
    refused: list[dict[str, str]] = []
    for pair, pin, basis in bases:
        plan = by_pair.get(pair)
        found = None if plan is None else plan.found
        if (pair, pin) in repeated:
            reason = FlagRefusal.PAIR_REPEATED
        elif plan is None:
            reason = FlagRefusal.PAIR_NOT_HELD
        elif found is None:
            reason = FlagRefusal.RECIPE_UNREADABLE
        elif pin is not None and pin not in found.pins:
            reason = FlagRefusal.PIN_NOT_HELD
        elif (pin is not None and pin in found.applied) or (pin is None and found.wide_used):
            continue
        elif (pin is None and found.undetermined) or any(
            left.pin == pin for left in found.undetermined
        ):
            reason = FlagRefusal.BASIS_NOT_CANDIDATE
        else:
            reason = FlagRefusal.BASIS_UNNEEDED
        refused.append(
            {"pair": pair, **({} if pin is None else {"pin": pin}), "basis": basis}
            | {"reason": reason.value}
        )
    return refused


def _shared_refused(
    shared: Sequence[tuple[str, bool]], plans: Sequence[_Plan]
) -> list[dict[str, str | bool]]:
    """Each `--shared` the run refuses, with its `FlagRefusal`: one naming a pair more than
    once, a pair that has no recipe at schema version 1 or one the rewrite cannot read, and
    one whose row is no `count_unrecorded` row."""
    by_pair = {plan.pair: plan for plan in plans}
    repeated = _repeated(shared)
    refused: list[dict[str, str | bool]] = []
    for pair, value in shared:
        plan = by_pair.get(pair)
        if pair in repeated:
            reason = FlagRefusal.PAIR_REPEATED
        elif plan is None:
            reason = FlagRefusal.PAIR_NOT_HELD
        elif plan.found is None:
            reason = FlagRefusal.RECIPE_UNREADABLE
        elif not plan.shared_used:
            reason = FlagRefusal.SHARED_UNNEEDED
        else:
            continue
        refused.append({"pair": pair, "shared": value, "reason": reason.value})
    return refused


class AcceptRefused(Exception):
    """`run_normalise_recipes` refused an `--accept` before it wrote, on its
    `datasets_recipes_normalise_refused` line: the task exits 2."""


def _accepts_refused(accepts: Sequence[str], plans: Sequence[_Plan]) -> list[dict[str, str]]:
    """Each `--accept` the run refuses before its transaction, with its `FlagRefusal`: one
    naming a pair more than once, and a pair that has no recipe at schema version 1. One whose
    row the run writes is refused once the write set is settled (`_AcceptsRefused`), since a
    row the run plans to write may still be left, as `replay_key_held`, and a pair whose stored
    recipe is no JSON object, which has no body to mark."""
    held = {plan.pair: plan for plan in plans}
    repeated = _repeated([(pair, None) for pair in accepts])
    refused: list[dict[str, str]] = []
    for pair in accepts:
        if pair in repeated:
            reason = FlagRefusal.PAIR_REPEATED
        elif pair not in held:
            reason = FlagRefusal.PAIR_NOT_HELD
        elif not isinstance(held[pair].stored, Mapping):
            reason = FlagRefusal.RECIPE_UNREADABLE
        else:
            continue
        refused.append({"pair": pair, "reason": reason.value})
    return refused


class _AcceptsRefused(Exception):
    """An `--accept` names a row the run's transaction wrote at `RECIPE_FORM`, which does not leave a
    row to mark (`FlagRefusal.ROW_NORMALISED`): the transaction rolls back whole, including each
    such `--accept` as `_accepts_refused` lists one."""

    def __init__(self, refused: list[dict[str, str]]) -> None:
        super().__init__("row_normalised")
        self.refused = refused


@dataclass(frozen=True)
class _Skip:
    """A row the run leaves at schema version 1, its reasons in `RecipeSkip` order, the holder
    of the key it would take, and `written`, the mark the run wrote on it for an `--accept`
    (`recipe_store.FROZEN_MARK`), else `None`."""

    plan: _Plan
    reasons: tuple[RecipeSkip, ...]
    holder: str | None = None
    written: str | None = None

    @property
    def body(self) -> Mapping[str, Any]:
        """The row's recipe as the run leaves it, the mark it wrote included."""
        body = self.plan.stored
        return body if self.written is None else {**body, FROZEN_MARK: self.written}

    @property
    def accepted(self) -> str | None:
        """The owner's mark the row has as the run leaves it, written by this run or an
        earlier one, else `None`. A mark that is no string leaves the body unreadable, and a
        body that is no JSON object has no mark."""
        body = self.body
        if not isinstance(body, Mapping):
            return None
        mark = body.get(FROZEN_MARK)
        return mark if isinstance(mark, str) else None

    @property
    def verdict(self) -> Settleable | Frozen:
        """The verdict of the row as the run leaves it (`replay_verdict.replay_verdict`), the
        mark it wrote included. A row left at version 1 is never `Replayable`."""
        verdict = replay_verdict(self.body)
        assert not isinstance(verdict, Replayable)
        return verdict


@dataclass(frozen=True)
class _Swept:
    """What one transaction of the run did: each row it wrote, with whether it retired it, and
    each row it left, both in table order."""

    written: list[tuple[_Plan, bool]]
    skips: list[_Skip]


class _RolledBack(Exception):
    """A dry run's transaction, rolled back once it has swept, including what it did."""

    def __init__(self, swept: _Swept) -> None:
        super().__init__("dry run")
        self.swept = swept


@dataclass(frozen=True)
class _Run:
    """The id and start of one run of `normalise-recipes`, which each pre-image it writes
    includes."""

    run_id: str
    run_at: datetime


class _SweptElsewhere(Exception):
    """A row the run planned has schema version 2, or is missing, when the run locks
    it: another run wrote it."""

    def __init__(self, pair: str) -> None:
        super().__init__(pair)
        self.pair = pair


def _in_passes[T, B](items: Sequence[T], attempt: Callable[[T], B | None]) -> list[tuple[T, B]]:
    """Call `attempt` on each of `items`, in order, and again on each it returned a blocker for,
    pass after pass while a pass settles at least one item, and return each item still blocked
    when a pass settles none, with the blocker its last attempt returned.

    A row waiting on a replay key assigned to another row of the same task settles once that row moves
    off the key, whichever of the two comes first in `items`. Rows that wait on each other in a
    cycle never settle, and each is returned with the row it waits on."""
    waiting = list(items)
    while True:
        blocked = [(item, blocker) for item in waiting if (blocker := attempt(item)) is not None]
        if len(blocked) == len(waiting):
            return blocked
        waiting = [item for item, _ in blocked]


@dataclass(frozen=True)
class _SweepTables:
    """The recipe table a run writes and the table its pre-images go to."""

    recipes: str
    preimages: str


_STORED = _SweepTables(recipes="datasets.frame_recipe", preimages="datasets.frame_recipe_preimage")
"""The tables a real run writes."""

_DRY = _SweepTables(recipes="sweep_frame_recipe", preimages="sweep_frame_recipe_preimage")
"""The temporary tables a dry run writes, which `_dry_copy` creates."""

_RECIPE_ROW = (
    "subject_id, content_version, normal_form_hash, replay_key, recipe, recorded_at, superseded_at"
)


def _dry_copy(tx: Transaction, plans: Sequence[_Plan], *, accepts: frozenset[str]) -> _SweepTables:
    """Create `_DRY`'s temporary tables in `tx`, with the recipe table's primary key and partial
    unique index on live replay keys, copy into them every row a run of `plans` marking the
    rows `accepts` names reads, and return them.

    A run reads the row of each plan it would write or mark and the live holder of each replay
    key it would give, and moves keys only onto keys of that set, so the copy answers every statement
    of the run as the stored table would when the copy was taken. Plain reads do not take any row
    locks, so a dry run has none on `datasets.frame_recipe` and does not keep any recipe write
    waiting. The tables are dropped when the dry run's transaction rolls back.
    """
    tx.execute(
        f"CREATE TEMPORARY TABLE {_DRY.recipes} ("
        "subject_id text NOT NULL, content_version text NOT NULL, "
        "normal_form_hash text NOT NULL, replay_key text NOT NULL, recipe jsonb NOT NULL, "
        "recorded_at timestamptz NOT NULL, superseded_at timestamptz, "
        "PRIMARY KEY (subject_id, content_version))",
        (),
    )
    tx.execute(
        f"CREATE UNIQUE INDEX {_DRY.recipes}_replay_key_idx "
        f"ON {_DRY.recipes} (replay_key) WHERE superseded_at IS NULL",
        (),
    )
    tx.execute(
        f"CREATE TEMPORARY TABLE {_DRY.preimages} ("
        "run_id text NOT NULL, run_at timestamptz NOT NULL, subject_id text NOT NULL, "
        "content_version text NOT NULL, schema_version integer, recipe jsonb NOT NULL, "
        "normal_form_hash text NOT NULL, replay_key text NOT NULL, "
        "superseded_at timestamptz, swept_recipe jsonb NOT NULL, "
        "swept_normal_form_hash text NOT NULL, swept_replay_key text NOT NULL, "
        "swept_superseded_at timestamptz, PRIMARY KEY (run_id, subject_id, content_version))",
        (),
    )
    for plan in plans:
        if plan.upgraded is None and plan.pair not in accepts:
            continue
        tx.execute(
            f"INSERT INTO {_DRY.recipes} ({_RECIPE_ROW}) SELECT {_RECIPE_ROW} "
            f"FROM {_STORED.recipes} WHERE subject_id = %s AND content_version = %s "
            "ON CONFLICT DO NOTHING",
            (plan.spec_id, plan.content_version),
        )
        if plan.upgraded is not None:
            _copy_holders(tx, _DRY, plan.upgraded["replay_key"])
    return _DRY


def _copy_holders(tx: Transaction, tables: _SweepTables, replay_key: str) -> None:
    """Copy into a dry run's `tables` the live stored row with `replay_key` when the copy
    has no row of its pair, so a row the analysis route stores while the dry run reads is met
    as the real run meets it. A real run's `tables` are the stored ones, and do not need any copy."""
    if tables == _STORED:
        return
    tx.execute(
        f"INSERT INTO {tables.recipes} ({_RECIPE_ROW}) SELECT {_RECIPE_ROW} "
        f"FROM {_STORED.recipes} WHERE replay_key = %s AND superseded_at IS NULL "
        "ON CONFLICT DO NOTHING",
        (replay_key,),
    )


def _upgrade_rows(
    tx: Transaction,
    plans: Sequence[_Plan],
    *,
    accepts: frozenset[str],
    run: _Run,
    now: Clock,
    tables: _SweepTables,
) -> _Swept:
    """Write each planned row that has no skip reason in `tables` through `tx`, as
    `run_normalise_recipes` describes, with its pre-image under `run` (`_write_upgrade`), write
    the owner's mark on each row `accepts` names that it leaves, with its pre-image too
    (`_accepted`), and return what it wrote and left.

    Raises:
        _SweptElsewhere: A row it would write or mark has a schema version other than 1.
        _AcceptsRefused: `accepts` names a row it wrote.
    """
    order = {plan.pair: index for index, plan in enumerate(plans)}
    skips = [_Skip(plan, plan.reasons) for plan in plans if plan.upgraded is None]
    pending = [plan for plan in plans if plan.upgraded is not None]
    live: dict[str, bool] = {}
    for plan in pending:
        # The lock has the row against a second run until this transaction ends.
        row = tx.fetch_one(
            f"SELECT recipe, superseded_at FROM {tables.recipes} "
            "WHERE subject_id = %s AND content_version = %s FOR UPDATE",
            (plan.spec_id, plan.content_version),
        )
        if row is None or _form_of(row["recipe"]) == RECIPE_FORM:
            raise _SweptElsewhere(plan.pair)
        live[plan.pair] = row["superseded_at"] is None
    written: list[tuple[_Plan, bool]] = []
    remaining = {plan.pair for plan in pending}

    def upgrade(plan: _Plan) -> str | None:
        upgraded = cast(dict[str, Any], plan.upgraded)
        _copy_holders(tx, tables, upgraded["replay_key"])
        # The replay key's unique index covers live rows alone, so a superseded row claims no
        # key and is written beside any holder.
        held = (
            tx.fetch_one(
                "SELECT subject_id, content_version, normal_form_hash, replay_key, recipe "
                f"FROM {tables.recipes} WHERE replay_key = %s AND superseded_at IS NULL "
                "AND NOT (subject_id = %s AND content_version = %s)",
                (upgraded["replay_key"], plan.spec_id, plan.content_version),
            )
            if live[plan.pair]
            else None
        )
        holder = None if held is None else f"{held['subject_id']}@{held['content_version']}"
        if held is not None and not _is_current_twin(held, upgraded) and holder in remaining:
            # An unswept row has the key. It may move off it later in this pass.
            return holder
        remaining.discard(plan.pair)
        if held is None or _is_current_twin(held, upgraded):
            taker = _write_upgrade(
                tx, plan, superseding=held is not None, run=run, now=now, tables=tables
            )
            if taker is None:
                written.append((plan, held is not None))
            else:
                # A live row the route wrote after the holder check took the key first.
                skips.append(_Skip(plan, (RecipeSkip.REPLAY_KEY_HELD,), holder=taker.holder))
        else:
            skips.append(_Skip(plan, (RecipeSkip.REPLAY_KEY_HELD,), holder=holder))
        return None

    skips.extend(
        _Skip(plan, (RecipeSkip.REPLAY_KEY_HELD,), holder=holder)
        for plan, holder in _in_passes(pending, upgrade)
    )
    written.sort(key=lambda item: order[item[0].pair])
    # The accepts are judged once the write set is settled, so a row the run planned to write
    # but left, as `replay_key_held`, takes its mark.
    if normalised := [
        {"pair": plan.pair, "reason": FlagRefusal.ROW_NORMALISED.value}
        for plan, _ in written
        if plan.pair in accepts
    ]:
        raise _AcceptsRefused(normalised)
    skips = [
        _accepted(tx, skip, run=run, tables=tables) if skip.plan.pair in accepts else skip
        for skip in skips
    ]
    skips.sort(key=lambda skip: order[skip.plan.pair])
    return _Swept(written=written, skips=skips)


def _accepted(tx: Transaction, skip: _Skip, *, run: _Run, tables: _SweepTables) -> _Skip:
    """Write the owner's mark (`recipe_store.FROZEN_MARK`) on `skip`'s row, which the run
    leaves at schema version 1, with its first skip reason, with the row's pre-image under
    `run` (`_write_preimage`), and return the skip with the mark it wrote. The mark is written
    on the row as locked, so the body keeps its other fields, and its hashes and
    `superseded_at` stay, so a restore of the run takes the mark off and leaves the rest.

    Raises:
        _SweptElsewhere: The row has a schema version other than 1.
    """
    plan = skip.plan
    pair = (plan.spec_id, plan.content_version)
    row = tx.fetch_one(
        f"SELECT recipe, normal_form_hash, replay_key FROM {tables.recipes} "
        "WHERE subject_id = %s AND content_version = %s FOR UPDATE",
        pair,
    )
    if row is None or _form_of(row["recipe"]) == RECIPE_FORM:
        raise _SweptElsewhere(plan.pair)
    mark = skip.reasons[0].value
    marked = {**cast(Mapping[str, Any], row["recipe"]), FROZEN_MARK: mark}
    # The mark leaves the replay key as it is, so no unique index can refuse it and the
    # savepoint only keeps the row and its pre-image together.
    tx.execute("SAVEPOINT recipe_upgrade", ())
    _write_preimage(
        tx,
        run=run,
        pair=pair,
        stated=_form_of(row["recipe"]),
        swept=(marked, row["normal_form_hash"], row["replay_key"]),
        retired_at=None,
        tables=tables,
    )
    tx.execute(
        f"UPDATE {tables.recipes} SET recipe = %s WHERE subject_id = %s AND content_version = %s",
        (marked, *pair),
    )
    tx.execute("RELEASE SAVEPOINT recipe_upgrade", ())
    return replace(skip, written=mark)


def _is_current_twin(held: Mapping[str, Any], upgraded: Mapping[str, Any]) -> bool:
    """Whether the live row `held` is a schema version 2 row of the recipe `upgraded`: its body
    states `RECIPE_FORM` and gives its hashes, which are `upgraded`'s."""
    body = held["recipe"]
    if _form_of(body) != RECIPE_FORM:
        return False
    hashes = (held["normal_form_hash"], held["replay_key"])
    try:
        return hashes == recipe_hashes(cast(Mapping[str, Any], body)) == recipe_hashes(upgraded)
    except UNREADABLE_BODY:
        return False


_UNIQUE_VIOLATION = "23505"
"""The SQLSTATE of a write a unique index refuses."""


@dataclass(frozen=True)
class _KeyTaken:
    """A live row took the replay key a write would give its row: `holder`, its
    `spec_id@content_version`, `None` when it does not have the key by the time the run
    reads it."""

    holder: str | None


def _write_upgrade(
    tx: Transaction,
    plan: _Plan,
    *,
    superseding: bool,
    run: _Run,
    now: Clock,
    tables: _SweepTables,
) -> _KeyTaken | None:
    """Write `plan`'s upgraded body and hashes on its row, retiring it when `superseding`, with
    the row's pre-image under `run`, and return `None`; or, when a live row has taken its new
    replay key since the run looked, leave `plan`'s row as it was and name that row
    (`_KeyTaken`).

    The pre-image (`datasets.frame_recipe_preimage`) copies the row's old body, hashes and
    `superseded_at` in the database, so `restore-recipes` puts back what the row had, and
    records what the rewrite writes, so a restore can tell a row changed since. The route keeps
    writing while the run does, and a row it inserts after the run's holder check, or commits
    while the update waits on it, trips the key's unique index. Both statements run under a
    savepoint, so that refusal rolls back this row and its pre-image alone and the run includes
    on.
    """
    upgraded = cast(dict[str, Any], plan.upgraded)
    retired_at = now() if superseding else None
    pair = (plan.spec_id, plan.content_version)
    _copy_holders(tx, tables, upgraded["replay_key"])
    tx.execute("SAVEPOINT recipe_upgrade", ())
    try:
        _write_preimage(
            tx,
            run=run,
            pair=pair,
            stated=_form_of(plan.stored),
            swept=(upgraded, upgraded["normal_form_hash"], upgraded["replay_key"]),
            retired_at=retired_at,
            tables=tables,
        )
        tx.execute(
            f"UPDATE {tables.recipes} "
            "SET normal_form_hash = %s, replay_key = %s, recipe = %s, "
            "superseded_at = COALESCE(superseded_at, %s) "
            "WHERE subject_id = %s AND content_version = %s",
            (
                upgraded["normal_form_hash"],
                upgraded["replay_key"],
                upgraded,
                retired_at,
                *pair,
            ),
        )
    except Exception as exc:
        if extract_sqlstate(exc) != _UNIQUE_VIOLATION:
            raise
        tx.execute("ROLLBACK TO SAVEPOINT recipe_upgrade", ())
        taker = tx.fetch_one(
            f"SELECT subject_id, content_version FROM {tables.recipes} "
            "WHERE replay_key = %s AND superseded_at IS NULL "
            "AND NOT (subject_id = %s AND content_version = %s)",
            (upgraded["replay_key"], plan.spec_id, plan.content_version),
        )
        return _KeyTaken(
            None if taker is None else f"{taker['subject_id']}@{taker['content_version']}"
        )
    tx.execute("RELEASE SAVEPOINT recipe_upgrade", ())
    return None


def _write_preimage(
    tx: Transaction,
    *,
    run: _Run,
    pair: tuple[str, str],
    stated: object,
    swept: tuple[Mapping[str, Any], object, object],
    retired_at: datetime | None,
    tables: _SweepTables,
) -> None:
    """Write the pre-image of `pair`'s row under `run` to `tables.preimages`
    (`datasets.frame_recipe_preimage` on a real run), before the run rewrites it: the
    `schema_version` the old body states (`stated`, null when it states no integer), the row's
    body, hashes and `superseded_at` copied in the database, and what the rewrite writes, `swept` (the body, `normal_form_hash` and `replay_key`) and
    the `superseded_at` it leaves, either the row's stored value or `retired_at`. Every rewrite of a run goes
    through it, so `restore-recipes` puts back each one."""
    body, normal_form_hash, replay_key = swept
    tx.execute(
        f"INSERT INTO {tables.preimages} "
        "(run_id, run_at, subject_id, content_version, schema_version, recipe, "
        "normal_form_hash, replay_key, superseded_at, swept_recipe, swept_normal_form_hash, "
        "swept_replay_key, swept_superseded_at) "
        "SELECT %s, %s, subject_id, content_version, CAST(%s AS integer), recipe, "
        "normal_form_hash, replay_key, superseded_at, %s, %s, %s, "
        "COALESCE(superseded_at, %s) "
        f"FROM {tables.recipes} WHERE subject_id = %s AND content_version = %s",
        (
            run.run_id,
            run.run_at,
            stated if type(stated) is int else None,
            body,
            normal_form_hash,
            replay_key,
            retired_at,
            *pair,
        ),
    )


def _emit_skip(skip: _Skip, *, draws: Mapping[str, _Draws] | None) -> None:
    """One `datasets_recipe_normalise_skipped` line for `skip`, naming for a row this run marked
    the card heads and live share slots drawing it (`draws`, `None` when unknown)."""
    plan, found = skip.plan, skip.plan.found
    undetermined = () if found is None else found.undetermined
    detail: dict[str, Any] = {}
    if plan.upgraded is not None:
        detail["replay_key"] = plan.upgraded["replay_key"]
    if skip.holder is not None:
        detail["holder"] = skip.holder
    if plan.error is not None:
        detail["error"] = plan.error
    if plan.at is not None:
        detail["at"] = plan.at
    if found is not None and found.unresolved:
        detail["unresolved_roots"] = [
            {"root": root, "cause": cause.value} for root, cause in found.unresolved
        ]
    if found is not None and found.anchor_cause is not None:
        detail["anchor_cause"] = found.anchor_cause.value
    if undetermined:
        detail["pins"] = [
            {
                "pin": pin.pin,
                "roots": [f"{root}@{version}" for root, version in pin.roots],
                "unread_roots": [
                    {"root": f"{root}@{version}", "cause": cause.value}
                    for (root, version), cause in pin.unread
                ],
                "cause": pin.cause.value,
                "candidate_bases": sorted(pin.candidates),
            }
            for pin in undetermined
        ]
    if plan.faults:
        detail["faults"] = [fault.value for fault in plan.faults]
    if found is not None and found.unverified:
        detail["unverified_scopes"] = list(found.unverified)
    verdict = skip.verdict
    if isinstance(verdict, Frozen):
        detail["frozen"] = verdict.reason.value
    # The mark the row has, whichever rule its verdict follows, as the summary counts it.
    if skip.accepted is not None:
        detail["accepted"] = skip.accepted
    if skip.written is not None:
        drawing = None if draws is None else draws[skip.plan.pair]
        detail["card_heads"] = None if drawing is None else drawing.card_heads
        detail["share_slots"] = None if drawing is None else drawing.share_slots
    emit(
        "datasets_recipe_normalise_skipped",
        severity="WARNING",
        spec_id=plan.spec_id,
        content_version=plan.content_version,
        reason=skip.reasons[0].value,
        reasons=[reason.value for reason in skip.reasons],
        settle=_SETTLES[skip.reasons[0]],
        verdict="settleable" if isinstance(verdict, Settleable) else "frozen",
        **detail,
    )


def _holds_shared_root(recipe: Mapping[str, Any]) -> bool:
    """Whether a root of `recipe` is marked `RENDERING_SHARED` true, which data-mcp's replay
    refuses, so the card drawing its frame stops refreshing."""
    return any(root.get(RENDERING_SHARED) is True for root in recipe["roots"])


def run_survey_recipes(*, datasets: DatasetStore, runner_since: datetime) -> int:
    """Read every stored recipe and write one `datasets_recipes_surveyed` line: how many rows
    there are (`recipes`) and how many state schema version 2 (`current`), the newest
    `recorded_at` of a row with a root copied from a data-mcp mint record (it includes
    `stat_var_count`), which says whether a writer of copied records still writes
    (`newest_copied_recorded_at`, `None` when no row has one), and how many rows with no
    such root at schema version 1 were recorded before `runner_since`, when the analysis route
    first wrote a recipe (`uncounted_before_runner`): data-mcp rows from before the count,
    which `normalise-recipes` leaves as `count_unrecorded`. It writes nothing and returns 0."""
    with datasets.transaction() as tx:
        rows = tx.fetch_all("SELECT recipe, recorded_at FROM datasets.frame_recipe")
    copied: list[datetime] = []
    uncounted = 0
    for row in rows:
        recorded_at = cast(datetime, row["recorded_at"])
        if _holds_copied_root(row["recipe"]):
            copied.append(recorded_at)
        elif recorded_at < runner_since and _form_of(row["recipe"]) != RECIPE_FORM:
            # A row already at version 2 was swept or written in the canonical form, so it
            # waits on no mark.
            uncounted += 1
    emit(
        "datasets_recipes_surveyed",
        severity="INFO",
        recipes=len(rows),
        current=sum(_form_of(row["recipe"]) == RECIPE_FORM for row in rows),
        runner_since=runner_since.isoformat(),
        newest_copied_recorded_at=max(copied).isoformat() if copied else None,
        uncounted_before_runner=uncounted,
    )
    return 0


class RestoreRefusal(StrEnum):
    """Why `restore-recipes` leaves a swept row as it is."""

    # The row's live columns are neither what the run wrote nor what it found, and no `--force`
    # was given.
    CHANGED = "changed_since_run"
    # Another live row has the replay key the row had before the run.
    KEY_HELD = "replay_key_held"


_RECIPE_COLUMNS = ("recipe", "normal_form_hash", "replay_key", "superseded_at")
"""The `datasets.frame_recipe` columns `normalise-recipes` rewrites and a restore puts back."""


def run_restore_recipes(
    *,
    datasets: DatasetStore,
    run_id: str,
    pair: tuple[str, str] | None = None,
    force: bool = False,
) -> int:
    """Put back each row run `run_id` of `normalise-recipes` rewrote or marked for an `--accept`,
    or the one row of `pair`,
    from its pre-image (`datasets.frame_recipe_preimage`), in one Datasets transaction, and
    return how many rows it refuses.

    It locks each row and compares its live `recipe`, hashes and `superseded_at` with the
    pre-image. A row with what the run wrote takes back what the run found, copied in the
    database from the pre-image, so the row and its hashes are the ones the run read. A row
    already matching what the run found is left (`already_restored`), so a second restore
    changes nothing. Any other row changed since the run and is refused as `changed_since_run`
    unless `force`, which restores it too (`forced`). A row whose old replay key another live
    row has is left under a savepoint and tried again after the rest, pass after pass while a
    pass restores a row (`_in_passes`), so a key the run moved from one row to another goes back
    whatever order the rows come in. A row still blocked when a pass restores none is refused
    as `replay_key_held`, naming the holder: a row outside the run, which a later restore gets
    past once the holder has moved off the key, or a row of a cycle, each row waiting on the
    next, which no restore resolves.

    It writes one `datasets_recipe_restore_row_refused` line per refused row and one
    `datasets_recipes_restored` line with `preimages`, `restored`, `forced`, `already_restored`
    and `refused`. With no pre-image for `run_id` and `pair` it writes one
    `datasets_recipes_restore_no_preimage` line and returns 1."""
    selected = "" if pair is None else " AND subject_id = %s AND content_version = %s"
    refused: list[tuple[tuple[str, str], RestoreRefusal, str | None]] = []
    restorable: list[tuple[tuple[str, str], object, bool]] = []
    already = 0
    with datasets.transaction() as tx:
        images = tx.fetch_all(
            "SELECT subject_id, content_version, recipe, normal_form_hash, replay_key, "
            "superseded_at, swept_recipe, swept_normal_form_hash, swept_replay_key, "
            "swept_superseded_at FROM datasets.frame_recipe_preimage WHERE run_id = %s"
            f"{selected} ORDER BY subject_id, content_version",
            (run_id, *(pair or ())),
        )
        for image in images:
            held = (cast(str, image["subject_id"]), cast(str, image["content_version"]))
            live = tx.fetch_one(
                "SELECT recipe, normal_form_hash, replay_key, superseded_at "
                "FROM datasets.frame_recipe WHERE subject_id = %s AND content_version = %s "
                "FOR UPDATE",
                held,
            )
            # The pre-image's foreign key has the row, and recipe rows are never deleted.
            assert live is not None
            now_held = [live[column] for column in _RECIPE_COLUMNS]
            if now_held == [image[column] for column in _RECIPE_COLUMNS]:
                already += 1
                continue
            changed = now_held != [image[f"swept_{column}"] for column in _RECIPE_COLUMNS]
            if changed and not force:
                refused.append((held, RestoreRefusal.CHANGED, None))
                continue
            restorable.append((held, image["replay_key"], changed))

        def restore(row: tuple[tuple[str, str], object, bool]) -> _KeyTaken | None:
            held, replay_key, _ = row
            return _restore_row(tx, run_id=run_id, pair=held, replay_key=replay_key)

        # A run can move a key from one row to another. Wait to restore a row if its old key
        # is still assigned to another row from this run.
        blocked = _in_passes(restorable, restore)
    held_back = {row[0] for row, _ in blocked}
    refused.extend((row[0], RestoreRefusal.KEY_HELD, taken.holder) for row, taken in blocked)
    refused.sort(key=lambda refusal: refusal[0])
    restored = len(restorable) - len(blocked)
    forced = sum(changed for held, _, changed in restorable if held not in held_back)
    target = None if pair is None else "@".join(pair)
    if not images:
        emit(
            "datasets_recipes_restore_no_preimage",
            severity="ERROR",
            run_id=run_id,
            pair=target,
            reason="preimage_not_held",
        )
        return 1
    for (spec_id, content_version), reason, holder in refused:
        emit(
            "datasets_recipe_restore_row_refused",
            severity="WARNING",
            run_id=run_id,
            spec_id=spec_id,
            content_version=content_version,
            reason=reason.value,
            **({} if holder is None else {"holder": holder}),
        )
    emit(
        "datasets_recipes_restored",
        severity="WARNING" if refused else "INFO",
        run_id=run_id,
        pair=target,
        force=force,
        preimages=len(images),
        restored=restored,
        forced=forced,
        already_restored=already,
        refused=len(refused),
    )
    return len(refused)


def _restore_row(
    tx: Transaction, *, run_id: str, pair: tuple[str, str], replay_key: object
) -> _KeyTaken | None:
    """Put the pre-image stored for `run_id` and `pair` back on its row and return `None`; or, when
    another live row has the row's old `replay_key`, leave the row as it is and name that row
    (`_KeyTaken`). The columns are copied from the pre-image in the database, so the restored
    body is the stored one, byte for byte."""
    tx.execute("SAVEPOINT recipe_restore", ())
    try:
        tx.execute(
            "UPDATE datasets.frame_recipe "
            "SET (recipe, normal_form_hash, replay_key, superseded_at) = "
            "(SELECT recipe, normal_form_hash, replay_key, superseded_at "
            "FROM datasets.frame_recipe_preimage "
            "WHERE run_id = %s AND subject_id = %s AND content_version = %s) "
            "WHERE subject_id = %s AND content_version = %s",
            (run_id, *pair, *pair),
        )
    except Exception as exc:
        if extract_sqlstate(exc) != _UNIQUE_VIOLATION:
            raise
        tx.execute("ROLLBACK TO SAVEPOINT recipe_restore", ())
        holder = tx.fetch_one(
            "SELECT subject_id, content_version FROM datasets.frame_recipe "
            "WHERE replay_key = %s AND superseded_at IS NULL "
            "AND NOT (subject_id = %s AND content_version = %s)",
            (replay_key, *pair),
        )
        return _KeyTaken(
            None if holder is None else f"{holder['subject_id']}@{holder['content_version']}"
        )
    tx.execute("RELEASE SAVEPOINT recipe_restore", ())
    return None


def _normalise_recipes(
    dry_run: bool,
    *,
    runner_since: datetime,
    survey: bool = False,
    allow_moved_periods: bool = False,
    basis: Sequence[tuple[str, str | None, DeflationBasis]] = (),
    shared: Sequence[tuple[str, bool]] = (),
    accept: Sequence[str] = (),
) -> int:
    if survey and accept:
        emit(
            "datasets_recipes_normalise_refused",
            severity="ERROR",
            dry_run=dry_run,
            accepts_refused=[
                {"pair": pair, "reason": FlagRefusal.SURVEY_READS.value} for pair in accept
            ],
        )
        return 2
    datasets = LiveDatasetStore(connections=shared_pool())
    try:
        if survey:
            return run_survey_recipes(datasets=datasets, runner_since=runner_since)
        # Presentation is another surface's store, so its modules load for this task alone.
        from presentation_store import provider as presentation_provider

        presentation = LiveDatasetStore(connections=presentation_provider.shared_pool())
        try:
            skipped = run_normalise_recipes(
                datasets=datasets,
                presentation=presentation,
                runner_since=runner_since,
                dry_run=dry_run,
                allow_moved_periods=allow_moved_periods,
                bases=basis,
                shared=shared,
                accepts=accept,
            )
        except AcceptRefused:
            return 2
        finally:
            presentation_provider.close_shared_pool()
    finally:
        close_shared_pool()
    return 1 if skipped else 0


def _restore_recipes(run_id: str, *, pair: tuple[str, str] | None, force: bool) -> int:
    datasets = LiveDatasetStore(connections=shared_pool())
    try:
        refused = run_restore_recipes(datasets=datasets, run_id=run_id, pair=pair, force=force)
    finally:
        close_shared_pool()
    return 1 if refused else 0


def _pair_flag(value: str) -> tuple[str, str]:
    """A `--pair SPEC_ID@CONTENT_VERSION` flag."""
    spec_id, _, content_version = value.partition("@")
    if not spec_id or not content_version:
        raise argparse.ArgumentTypeError(f"{value!r} is not SPEC_ID@CONTENT_VERSION")
    return spec_id, content_version


def _runner_since(value: str) -> datetime:
    """The `--runner-since` instant, which must state its UTC offset."""
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None:
        raise argparse.ArgumentTypeError(f"{value!r} states no UTC offset, such as Z")
    return instant


def _shared_flag(value: str) -> tuple[str, bool]:
    """A `--shared SPEC_ID@CONTENT_VERSION=true|false` flag."""
    pair, _, mark = value.rpartition("=")
    spec_id, _, content_version = pair.partition("@")
    if not spec_id or not content_version or mark not in ("true", "false"):
        raise argparse.ArgumentTypeError(f"{value!r} is not SPEC_ID@CONTENT_VERSION=true|false")
    return pair, mark == "true"


def _accept_flag(value: str) -> str:
    """An `--accept SPEC_ID@CONTENT_VERSION` flag."""
    spec_id, _, content_version = value.partition("@")
    if not spec_id or not content_version:
        raise argparse.ArgumentTypeError(f"{value!r} is not SPEC_ID@CONTENT_VERSION")
    return value


def _basis_flag(value: str) -> tuple[str, str | None, DeflationBasis]:
    """A `--basis SPEC_ID@CONTENT_VERSION:PIN=BASIS` flag, or `SPEC_ID@CONTENT_VERSION=BASIS`
    for every pin of the row, its basis one of `DeflationBasis`."""
    target, _, basis = value.rpartition("=")
    pair, colon, pin = target.partition(":")
    spec_id, _, content_version = pair.partition("@")
    bases = get_args(DeflationBasis)
    if not spec_id or not content_version or (colon and not pin) or basis not in bases:
        raise argparse.ArgumentTypeError(
            f"{value!r} is not SPEC_ID@CONTENT_VERSION[:PIN]=BASIS with BASIS one of "
            f"{', '.join(bases)}"
        )
    return pair, pin or None, cast(DeflationBasis, basis)


type _RootBases = Callable[[str, str], frozenset[DeflationBasis] | BasisCause]
"""The bases a root version's constant-price conversion deflated on (`_root_bases`), by its
`spec_id` and `content_version`, or why its stored version cannot tell."""


type _PinBases = Mapping[str | None, DeflationBasis]
"""The `--basis` flags of one row: the basis of each pin by its name (`_pin_names`), and under
`None` the basis the pair-wide form gives every pin its roots cannot settle."""


@dataclass(frozen=True)
class _UndeterminedPin:
    """A pin of a constant-price unit without its basis that the run cannot give one.

    `pin` is its name (`_pin_names`). `roots` the `(spec_id, content_version)` of every root
    feeding it; `unread` those whose stored version cannot tell, each with its `BasisCause`;
    `cause` why, the first unread root's cause, else `SEVERAL_BASES` or `NO_BASIS`; and
    `candidates` the bases a `--basis` may give it: those its readable roots deflated on, and
    every `DeflationBasis` when they give none."""

    pin: str
    roots: tuple[tuple[str, str], ...]
    unread: tuple[tuple[tuple[str, str], BasisCause], ...]
    cause: BasisCause
    candidates: frozenset[DeflationBasis]


@dataclass(frozen=True)
class _Normalised:
    """What `_normalised_recipe` makes of one stored recipe.

    `recipe` is the stored recipe with its mint-record copies judged and every rewrite that
    applies made, and `rewritten` whether a rewrite beyond the marks changes it. `undetermined`
    has each pin whose basis the run cannot give, `pins` the name of every unit pin of its
    tree, `applied` the pins a `--basis` settled and `wide_used` whether the pair-wide form
    did. `unresolved` is every root whose rewrite needs its version's roles that it cannot
    rewrite, with the cause, `anchor_cause` why a rolling tree naming no `anchor_roots` gets
    none, `anchoring` what the anchor rewrite makes of its tree, `widened` how many roots
    naming no `kind` it gives the flow enrichment, `shared` how many roots it marks
    `RENDERING_SHARED` true, and `judged` how many roots it writes `RENDERING_SHARED` on.
    `unverified` is every root whose scope the run cannot clear (`_with_cleared_scopes`)."""

    recipe: Mapping[str, Any]
    rewritten: bool
    undetermined: tuple[_UndeterminedPin, ...]
    unresolved: list[tuple[str, RootCause]]
    anchor_cause: AnchorCause | None
    anchoring: _Anchoring
    widened: int
    shared: int
    judged: int
    pins: frozenset[str] = frozenset()
    applied: frozenset[str] = frozenset()
    wide_used: bool = False
    unverified: tuple[str, ...] = ()

    @property
    def basis_used(self) -> bool:
        """Whether a `--basis` settled a pin."""
        return bool(self.applied)


def _normalised_recipe(
    recipe: Mapping[str, Any],
    *,
    root_bases: _RootBases,
    root_roles: _RootRoles,
    raw_single: _RawSingle,
    scope_verified: _ScopeVerified,
    bases: _PinBases | None = None,
) -> _Normalised:
    """`recipe` with each mint-record copy judged (`_with_rendering_marks`), read from its
    options as stored, then each root's request rewritten as the analysis route writes it
    (`_with_canonical_roots`), each scope that is a fixed point of its root's spec cleared
    (`_with_cleared_scopes`), the roots that are then one root made one
    (`recipe_store.merged_recipe`), its tree given the canonical form (`_with_anchor_roots`), and
    each pin of a constant-price unit without its basis given its roots' basis, or the basis
    `bases` names for it where they cannot (`_basis_pinned`). The pair-wide basis in `bases`
    settles the pins no named basis settles only when it is a candidate of every one."""
    marked, shared, judged = _with_rendering_marks(recipe, raw_single=raw_single)
    rooted, unresolved, widened = _with_canonical_roots(marked, root_roles=root_roles)
    cleared, unverified = _with_cleared_scopes(
        marked if rooted is None else rooted, scope_verified=scope_verified
    )
    anchoring = _with_anchor_roots(dict(merged_recipe(cleared)))
    rewritten = dict(anchoring.recipe)
    given = dict(bases or {})
    wide = given.pop(None, None)
    names = _pin_names(rewritten["tree"])
    chosen: dict[str, DeflationBasis] = {
        pin: basis for pin, basis in given.items() if pin is not None
    }

    def pinned_with(
        chosen: Mapping[str, DeflationBasis],
    ) -> tuple[Mapping[str, Any], set[str], list[_UndeterminedPin]]:
        applied: set[str] = set()
        undetermined: list[_UndeterminedPin] = []
        tree = _basis_pinned(
            rewritten["tree"],
            roots=rewritten["roots"],
            root_bases=root_bases,
            chosen=chosen,
            names=names,
            applied=applied,
            undetermined=undetermined,
        )
        return tree, applied, undetermined

    tree, applied, undetermined = pinned_with(chosen)
    wide_used = (
        wide is not None
        and bool(undetermined)
        and all(wide in pin.candidates for pin in undetermined)
    )
    if wide_used:
        tree, applied, undetermined = pinned_with(
            {**chosen, **{pin.pin: cast(DeflationBasis, wide) for pin in undetermined}}
        )
    rewritten["tree"] = tree
    return _Normalised(
        recipe=rewritten,
        rewritten=any(rewritten[key] != marked[key] for key in ("tree", "roots")),
        undetermined=tuple(undetermined),
        unresolved=unresolved,
        anchor_cause=anchoring.cause,
        anchoring=anchoring,
        widened=widened,
        shared=shared,
        judged=judged,
        pins=frozenset(names.values()),
        applied=frozenset(applied),
        wide_used=wide_used,
        unverified=unverified,
    )


type _PinPath = tuple[tuple[str, ...], str]
"""Where a unit pin sits: the input slots from the top node to its op-spec, and the parameter."""


def _pin_names(tree: Mapping[str, Any]) -> dict[_PinPath, str]:
    """The name of each unit pin (`recipe_store.PIN_SLOTS`) of `tree` by where it sits: its
    parameter, or where the tree pins that parameter on several op-specs, the parameter and the
    input slots from the top node to its op-spec, as `unit/frame_ref/right_frame_ref`, so a
    `--basis` names one pin."""
    found: list[_PinPath] = []

    def walk(node: Mapping[str, Any], path: tuple[str, ...]) -> None:
        if "root" in node:
            return
        for slot, child in node["inputs"].items():
            walk(child, (*path, slot))
        parameters = node["op_spec"].get("parameters") or {}
        found.extend((path, name) for name in sorted(PIN_SLOTS.keys() & parameters.keys()))

    walk(tree, ())
    repeated = {name for _, name in found if sum(other == name for _, other in found) > 1}
    return {
        (path, name): "/".join((name, *path)) if name in repeated else name for path, name in found
    }


def _basis_pinned(
    node: Mapping[str, Any],
    *,
    roots: Sequence[Mapping[str, Any]],
    root_bases: _RootBases,
    chosen: Mapping[str, DeflationBasis],
    names: Mapping[_PinPath, str],
    applied: set[str],
    undetermined: list[_UndeterminedPin],
    path: tuple[str, ...] = (),
) -> Mapping[str, Any]:
    """`node` with each op-spec pin of a constant-price unit without its basis given the basis
    of the roots feeding that parameter (`recipe_store.PIN_SLOTS`), on every constant-price
    side without one. Every root feeding a pin is read. A pin whose readable roots give one
    basis and none of whose roots is unread takes it. Any other pin takes the basis `chosen`
    names for it when that basis is one of its candidates, which `applied` gains, and is
    otherwise left as it is and added to `undetermined` (`_UndeterminedPin`). `node` itself
    when no pin under it changes."""
    if "root" in node:
        return node
    inputs: dict[str, Mapping[str, Any]] = {
        slot: _basis_pinned(
            child,
            roots=roots,
            root_bases=root_bases,
            chosen=chosen,
            names=names,
            applied=applied,
            undetermined=undetermined,
            path=(*path, slot),
        )
        for slot, child in node["inputs"].items()
    }
    parameters = node["op_spec"]["parameters"]
    pinned: dict[str, object] = {}
    for name in sorted(PIN_SLOTS.keys() & parameters.keys()):
        pin = unit_cell_from_json(parameters[name])
        if pin is None or not constant_without_basis(pin):
            continue
        slot = PIN_SLOTS[name]
        fed = (
            list(node["inputs"].values())
            if slot is None
            else [node["inputs"].get(slot, node["inputs"]["frame_ref"])]
        )
        datasets = [roots[index]["dataset"] for child in fed for index in _root_indexes(child)]
        fed_roots = sorted(
            {(str(dataset["spec_id"]), str(dataset["content_version"])) for dataset in datasets}
        )
        bases: set[DeflationBasis] = set()
        unread: list[tuple[tuple[str, str], BasisCause]] = []
        for root in fed_roots:
            found = root_bases(*root)
            if isinstance(found, BasisCause):
                unread.append((root, found))
            else:
                bases |= found
        if not unread and len(bases) == 1:
            pinned[name] = unit_cell_to_json(_with_basis(pin, next(iter(bases))))
            continue
        named = names[(path, name)]
        candidates = frozenset(bases) or frozenset(get_args(DeflationBasis))
        if (basis := chosen.get(named)) is not None and basis in candidates:
            pinned[name] = unit_cell_to_json(_with_basis(pin, basis))
            applied.add(named)
            continue
        cause = (
            unread[0][1] if unread else BasisCause.SEVERAL_BASES if bases else BasisCause.NO_BASIS
        )
        undetermined.append(
            _UndeterminedPin(
                pin=named,
                roots=tuple(fed_roots),
                unread=tuple(unread),
                cause=cause,
                candidates=candidates,
            )
        )
    if not pinned and all(inputs[slot] is node["inputs"][slot] for slot in inputs):
        return node
    op_spec = node["op_spec"]
    return {
        **node,
        "op_spec": {**op_spec, "parameters": {**parameters, **pinned}},
        "inputs": inputs,
    }


def _root_indexes(node: Mapping[str, Any]) -> Iterator[int]:
    """The `roots` index of every root under `node`."""
    if "root" in node:
        yield node["root"]
        return
    for child in node["inputs"].values():
        yield from _root_indexes(child)


def _with_basis(cell: UnitCell, basis: DeflationBasis) -> UnitCell:
    """`cell` with `basis` on it, or on each side of it when composed, that is a converted
    unit at constant prices naming no basis."""
    if isinstance(cell, ComposedUnit):
        return ComposedUnit(
            numerator=_side_with_basis(cell.numerator, basis),
            denominator=_side_with_basis(cell.denominator, basis),
        )
    return _side_with_basis(cell, basis)


def _side_with_basis[T](side: T, basis: DeflationBasis) -> T:
    if isinstance(side, UnitRequest) and side_without_basis(side):
        return replace(side, deflation_basis=basis)
    return side


def _root_bases(
    snapshots: LiveSnapshotReader, spec_id: str, content_version: str
) -> frozenset[DeflationBasis] | BasisCause:
    """The bases the root version `spec_id`, `content_version` deflated its observation groups on at
    constant prices, from the recipe and declared roles its version stores per observation group
    (`stored_series_conversions`), as the conversion labels each converted cell
    (`dfo_data_tools.materialise.rates.recipes.deflation_basis`). A derived version reads its base's. Empty for a
    version without a constant-price request. Return a `BasisCause` if the version or its
    base cannot be read with its facts (`VersionFactsMissing`), has no conversion record,
    refers to an unknown recipe, or has a group without a single deflator role."""
    try:
        version = snapshots.read_version(spec_id, content_version)
        if version is not None and version.base_content_version is not None:
            version = snapshots.read_version(spec_id, version.base_content_version)
    except VersionFactsMissing:
        return BasisCause.ROOT_UNREAD
    if version is None or not isinstance(version.facts, ManifestFacts):
        return BasisCause.ROOT_UNREAD
    request = stored_unit_request(version.facts.definition)
    if request is None or request.get("prices") != "constant":
        return frozenset()
    conversions = stored_series_conversions(version.facts)
    if not conversions:
        return BasisCause.NO_SERIES_RECORD
    bases: set[DeflationBasis] = set()
    for (_stat_var, roles), conversion in conversions.items():
        recipe = RECIPE_BODIES.get(conversion.recipe_id)
        if recipe is None:
            return BasisCause.UNKNOWN_RECIPE
        basis = deflation_basis(recipe, role_sets=[tuple(role for role, _ in roles)])
        if basis is None:
            return BasisCause.NO_SINGLE_DEFLATOR_ROLE
        bases.add(basis)
    return frozenset(bases)


RENDER_AHEAD_BUDGET = timedelta(minutes=45)
"""How long after its start `render-ahead` starts a render, within the Job's timeout."""


def run_render_ahead(
    *,
    store: DatasetStore,
    deps: DefinitionDeps,
    deadline: float,
    now: Clock = utc_now,
) -> int:
    """Render ahead from the head of every dataset whose links an analysis root read within
    `render_ahead_read_window_seconds` (`render_ahead.render_ahead`), datasets read latest
    first, at most `render_ahead_per_head` renderings each and `render_ahead_max` in all,
    starting none once the monotonic `deadline` has passed. Emit one `datasets_render_ahead_run`
    line with the counts and return the number of renders that failed. A second run renders
    nothing a first one rendered."""
    settings = deps.settings
    since = now() - timedelta(seconds=settings.render_ahead_read_window_seconds)
    heads = heads_read_since(store, read_since=since)
    remaining = settings.render_ahead_max
    totals = RenderedAhead()
    visited = 0
    for subject_id, head in heads:
        if remaining <= 0 or time.monotonic() >= deadline:
            break
        visited += 1
        done = render_ahead(
            subject_id,
            head_content_version=head,
            deps=deps,
            read_since=since,
            limit=min(settings.render_ahead_per_head, remaining),
            deadline=deadline,
        )
        remaining -= done.rendered + done.failed
        totals = RenderedAhead(
            due=totals.due + done.due,
            rendered=totals.rendered + done.rendered,
            failed=totals.failed + done.failed,
            left=totals.left + done.left,
        )
    emit(
        "datasets_render_ahead_run",
        heads=len(heads),
        heads_visited=visited,
        due=totals.due,
        rendered=totals.rendered,
        failed=totals.failed,
        left=totals.left,
        code_index=deps.code_index.stamp.content_hash,
    )
    return totals.failed


def _render_ahead() -> int:
    """Run `run_render_ahead` with the worker's dependencies (`operations.worker_app`), built
    from the settings the worker reads, under the served graph release and the published origin
    catalogue."""
    deadline = time.monotonic() + RENDER_AHEAD_BUDGET.total_seconds()
    try:
        build = DatasetsBuildSettings.from_env()
        _check_one_holder(build, task="render-ahead")
        settings = DatasetsSettings.from_env()
    except (DatasetsConfigError, ValidationError) as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task="render-ahead", error=str(exc))
        return 1
    store = LiveDatasetStore(connections=shared_pool())
    try:
        with ExitStack() as stack:
            release = get_release_service()
            stack.enter_context(bound_served_release(release))
            stack.enter_context(bound_catalogue(get_catalogue_service().snapshot()))
            graph = build_graph_client(
                base_url=settings.graph_base_url,
                token=build.graph_token,
                un_base_url=settings.un_graph_base_url,
                un_availability=SdmxClient(
                    base_url=settings.un_graph_base_url, timeout=build.sdmx_timeout_seconds
                ),
                **settings.graph_cache_options(),
            )
            stack.callback(graph.close)
            sdmx = SdmxClient(
                base_url=settings.sdmx_base_url,
                token=build.graph_token,
                timeout=build.sdmx_timeout_seconds,
            )
            stack.callback(sdmx.close)
            ledger = ByteLedger.single(build.single_holder_bytes)
            check_pool_covers_holders(holders=ledger.most_holders, pool_size=build.store_pool_size)
            deps = _live_deps_factory(
                store=store,
                graph=graph,
                sdmx=sdmx,
                artifact_store=LiveArtifactStore(
                    buckets={
                        Tier.working: settings.artifact_bucket_working,
                        Tier.pinned: settings.artifact_bucket_pinned,
                    },
                    inventory=LiveArtifactInventory(store=store),
                ),
                coverage=get_coverage_service(),
                materialise_ledger=ledger,
                settings=build,
            )(code_index=get_index())
            failed = run_render_ahead(store=store, deps=deps, deadline=deadline)
    except DatasetsStoreUnavailable as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task="render-ahead", error=str(exc))
        return 1
    finally:
        close_shared_pool()
    return 1 if failed else 0


class FrameReferenceDisposition(StrEnum):
    """What a card or live share slot drawing a frame pair finds of the pair, for
    `list-frame-references`. A reference takes the first member that applies, in declaration
    order, which `frame_disposition` checks in turn. A permanent disposition comes before a
    settleable one."""

    ARTIFACT_MISSING = "artifact_missing"
    """The pair cannot be drawn and nothing restores it: no version row holds a dataset pair,
    it or its base version is revoked under its id or a served id bound to it, its id is
    quarantined, its stored frame passes the card load's admission bounds
    (`frame_store.frame_refusal`), which a refresh of the same rows meets again, or it is a
    derived pair whose stored frame the card load refuses and whose recipe is `Frozen`
    (`replay_verdict`)."""
    RECIPE_MISSING = "recipe_missing"
    """A derived pair (`ops_`) apis holds no recipe for, and may hold no version of. The card
    load refuses an unpublished one as `ops_unsupported` until it is published, and a publish
    from the bucket restores the version and its recipe both."""
    RECIPE_FROZEN = "recipe_frozen"
    """A derived pair whose recipe the runner never computes again (`replay_verdict.Frozen`),
    so its card keeps the frame it loads."""
    RECIPE_UNMIGRATED = "recipe_unmigrated"
    """A derived pair whose recipe `normalise-recipes` may still bring to the canonical form
    (`replay_verdict.Settleable`)."""
    ARTIFACT_EXPIRED = "artifact_expired"
    """A pair whose stored frame the card load refuses now (`frame_store.drawable_frame`), such
    as one past working retention, or a derived pair apis holds no version of whose recipe the
    runner replays, and that a refresh restores: a dataset refresh renders or builds it again,
    and a derived replay computes it again."""
    SERVED = "served"
    """Every other pair: a dataset pair whose stored frame loads, or a derived pair whose
    stored frame loads and whose recipe the runner replays (`replay_verdict.Replayable`)."""


_DERIVED_SPEC_PREFIX = "ops_"


def _revoking_ids(datasets: DatasetStore, spec_id: str) -> tuple[str, ...] | None:
    """The ids whose revocation withdraws a pair naming `spec_id`, as
    `presentation_store.LiveFrameStore` reads them: `spec_id` and every served id the registry
    binds to it (`subject_ids.served_subject_ids`), none for an id no definition registers,
    such as an `ops_` op-spec. `None` when `spec_id` or a served id bound to it is quarantined,
    which no read of the pair answers."""
    try:
        return served_subject_ids(spec_id, spec_reader=LiveSpecReader(store=datasets))
    except SpecNotFound:
        return ()
    except IdentityQuarantined:
        return None


type ObjectHeld = Callable[[str, str], bool]
"""Whether a bucket, the first argument, holds the object the second names."""


def gcs_object_held(client: Any) -> ObjectHeld:
    """`ObjectHeld` read from Cloud Storage with `client`, one metadata read per call, which
    downloads nothing. A failed read raises."""

    def held(bucket: str, object_name: str) -> bool:
        return client.bucket(bucket).get_blob(object_name) is not None

    return held


@dataclass(frozen=True)
class _ObjectCheck:
    """A pair whose disposition waits on one metadata read: `held` when the bucket `bucket`
    has `object_name`, else `gone`."""

    bucket: str
    object_name: str
    held: FrameReferenceDisposition
    gone: FrameReferenceDisposition


def frame_disposition(
    datasets: DatasetStore,
    *,
    spec_id: str,
    content_version: str,
    now: datetime,
    object_held: ObjectHeld,
) -> FrameReferenceDisposition:
    """The first `FrameReferenceDisposition` that applies to the pair at `now`.

    The version is read as every read of a pair reads it (`read_servable_version`), under the ids
    whose revocation withdraws it (`_revoking_ids`), so a revoked version or base version cannot be
    drawn. A derived pair apis has no version of is judged by its recipe row alone, as a pair
    whose frame the load refuses, so it is `recipe_missing` when apis has no recipe for it
    either, since a publish from the bucket restores the version with its recipe. A stored frame
    is judged by the card load's
    rule (`presentation_store.frame_store.drawable_frame`), for a dataset and a derived pair alike,
    and is `artifact_missing` when the load's admission check refuses it
    (`presentation_store.frame_store.frame_refusal`) on its recorded size or the rows its version
    records. A published frame records no rows, and the publish door bounds its rows as the load
    does.
    A pair is derived when its `spec_id` starts `ops_`, the prefix of an op-spec hash id, and its
    stored recipe is judged by the runner's rule (`replay_verdict`), which reads any body and
    raises nothing. A recipe the sweep can still settle (`Settleable`) reads `recipe_unmigrated`
    whatever its frame's age, since the sweep settles it first; after the sweep it reads
    `artifact_expired` when its frame has aged out. A frame the rule finds is read as the load
    fetches it only once `object_held` finds its object in its bucket, a metadata read, so a
    link whose object the bucket deleted loads nothing, as at the load. No read is made when
    the disposition is the same either way. A superseded recipe row still has its pair's
    recipe.
    """
    judged = _stored_disposition(
        datasets, spec_id=spec_id, content_version=content_version, now=now
    )
    if isinstance(judged, _ObjectCheck):
        return judged.held if object_held(judged.bucket, judged.object_name) else judged.gone
    return judged


def _stored_disposition(
    datasets: DatasetStore, *, spec_id: str, content_version: str, now: datetime
) -> FrameReferenceDisposition | _ObjectCheck:
    """`frame_disposition` read from the dataset store alone: the disposition, or the object
    read it waits on and the disposition each answer gives."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_data_tools.assembler.core.ports import FrameUnavailable
    from presentation_store.frame_store import drawable_frame, frame_refusal, recorded_frame_rows

    revoked_under = _revoking_ids(datasets, spec_id)
    if revoked_under is None:
        return FrameReferenceDisposition.ARTIFACT_MISSING
    derived = spec_id.startswith(_DERIVED_SPEC_PREFIX)
    location = None
    try:
        stored = read_servable_version(
            LiveSnapshotReader(store=datasets, facts_stamp=EVERY_FACTS_ROW),
            subject_id=spec_id,
            content_version=content_version,
            now=now,
            revoked_under=revoked_under,
        )
    except SnapshotNotFound:
        if not derived:
            return FrameReferenceDisposition.ARTIFACT_MISSING
    except SnapshotRevoked:
        return FrameReferenceDisposition.ARTIFACT_MISSING
    else:
        with suppress(FrameUnavailable):
            location = drawable_frame(stored, now=now)
        if (
            location is not None
            and frame_refusal(
                location.media_type,
                size_bytes=location.size_bytes,
                rows=recorded_frame_rows(stored.version),
                frame1_max_bytes=_card_load_frame1_max_bytes(),
            )
            is not None
        ):
            return FrameReferenceDisposition.ARTIFACT_MISSING
    if not derived:
        held, gone = FrameReferenceDisposition.SERVED, FrameReferenceDisposition.ARTIFACT_EXPIRED
    else:
        record = LiveRecipeStore(store=datasets).read_recipe(
            spec_id=spec_id, content_version=content_version
        )
        if record is None:
            return FrameReferenceDisposition.RECIPE_MISSING
        match replay_verdict(record.body):
            case Frozen():
                held = FrameReferenceDisposition.RECIPE_FROZEN
                gone = FrameReferenceDisposition.ARTIFACT_MISSING
            case Settleable():
                return FrameReferenceDisposition.RECIPE_UNMIGRATED
            case Replayable():
                held = FrameReferenceDisposition.SERVED
                gone = FrameReferenceDisposition.ARTIFACT_EXPIRED
    if location is None:
        return gone
    return _ObjectCheck(
        bucket=location.bucket, object_name=location.object_name, held=held, gone=gone
    )


type FramePair = tuple[str, str]
"""A frame pair, `(spec_id, content_version)`."""


_ACCEPTED_SPEC_ID = re.compile(VERSION_ID_PATTERN)
_ACCEPTED_CONTENT_VERSION = re.compile(CONTENT_VERSION_PATTERN)


def accepted_reference(value: str) -> tuple[FramePair, FrameReferenceDisposition]:
    """An `--accept SPEC_ID@CONTENT_VERSION=DISPOSITION` of `list-frame-references`: the pair
    and the one disposition the owner accepted it in. The spec id and content version follow
    the stored description's grammar (`dfo_data_tools.description.records.stored.VERSION_ID_PATTERN` and
    `CONTENT_VERSION_PATTERN`) and belong to one family (`same_version_family`), so a flag
    form, a comment or a second entry run into this one is refused.

    Raises:
        ValueError: `value` names no pair in that grammar, a pair of two families, or a
            disposition that is not one or is `served`.
    """
    pair, _, named = value.rpartition("=")
    spec_id, _, content_version = pair.partition("@")
    if not (
        _ACCEPTED_SPEC_ID.fullmatch(spec_id)
        and _ACCEPTED_CONTENT_VERSION.fullmatch(content_version)
    ):
        raise ValueError(
            f"{value!r} is not SPEC_ID@CONTENT_VERSION=DISPOSITION with a spec id matching "
            f"{VERSION_ID_PATTERN} and a content version matching {CONTENT_VERSION_PATTERN}"
        )
    if not same_version_family(id=spec_id, content_version=content_version):
        raise ValueError(f"{value!r} pairs a spec id and a content version of different families")
    try:
        disposition = FrameReferenceDisposition(named)
    except ValueError:
        raise ValueError(f"{value!r} names no disposition {named!r}") from None
    if disposition is FrameReferenceDisposition.SERVED:
        raise ValueError(f"{value!r} accepts served, which passes unaccepted")
    return (spec_id, content_version), disposition


def accepted_references(values: Sequence[str]) -> dict[FramePair, FrameReferenceDisposition]:
    """The `--accept` flags of `list-frame-references`, by pair (`accepted_reference`).

    Raises:
        ValueError: A flag is malformed, or two name one pair.
    """
    accepted: dict[FramePair, FrameReferenceDisposition] = {}
    for value in values:
        pair, disposition = accepted_reference(value)
        if pair in accepted:
            raise ValueError(f"--accept names {pair[0]}@{pair[1]} twice")
        accepted[pair] = disposition
    return accepted


REFERENCE_GATE_ACCEPTS = "REFERENCE_GATE_ACCEPTS"
"""The environment variable `reference-gate` reads its exceptions from, which the job's own
definition sets, in the text form `reference_gate_accepts` reads."""

REFERENCE_GATE_ACCEPTS_URI = "REFERENCE_GATE_ACCEPTS_URI"
"""The environment variable naming the object `reference-gate` also reads its exceptions from,
for a list past Cloud Run's 32 KiB cap on one variable's value, as
`gs://bucket/object#GENERATION`. The generation pins the bytes, so the list changes only when
the job's definition names another. The object holds the text form `reference_gate_accepts`
reads, in UTF-8."""


def _refuse_unsafe_characters(text: str) -> None:
    """Refuse, in comment lines too, a `\r` not followed by `\n`, a control character other
    than `\n`, `\r` and `\t`, a format character (Unicode category Cf, the byte order mark
    among them), a line or paragraph separator, and a space separator other than U+0020, any
    of which could hide an entry or a comment's end from a reader of the list. `text` has its
    `\r\n` pairs already turned into `\n`.

    Raises:
        ValueError: Naming the character and its line and column.
    """
    for line_number, line in enumerate(text.split("\n"), start=1):
        for column, char in enumerate(line, start=1):
            if char in " \t":
                continue
            if unicodedata.category(char) in {"Cc", "Cf", "Zl", "Zp", "Zs"}:
                raise ValueError(
                    f"U+{ord(char):04X} at line {line_number} column {column}; entries are "
                    "separated by U+0020 spaces, tabs and newlines alone"
                )


def reference_gate_accepts(value: str) -> dict[FramePair, FrameReferenceDisposition]:
    """The exceptions `value` has, each read as an `--accept` of `list-frame-references`
    (`accepted_references`). Each `\r\n` is read as `\n` and lines are split on `\n`. A line
    whose first character other than a space or tab is `#` is a comment, and entries on a line
    are separated by spaces and tabs. An empty or blank value accepts nothing.

    Raises:
        ValueError: A character `_refuse_unsafe_characters` refuses, an entry that is
            malformed, or two naming one pair.
    """
    text = value.replace("\r\n", "\n")
    _refuse_unsafe_characters(text)
    entries = [
        entry
        for line in text.split("\n")
        if not line.lstrip(" \t").startswith("#")
        for entry in line.replace("\t", " ").split(" ")
        if entry
    ]
    return accepted_references(entries)


class ReferenceGateAcceptsUnreadable(Exception):
    """The object `REFERENCE_GATE_ACCEPTS_URI` names could not be read as UTF-8 text."""

    def __init__(self, uri: str, cause: Exception) -> None:
        super().__init__(f"{uri} could not be read: {type(cause).__name__}: {cause}")


class AcceptsObject(NamedTuple):
    """The exceptions a pinned object has, with the generation read and its bytes' SHA-256."""

    accepts: dict[FramePair, FrameReferenceDisposition]
    generation: int
    sha256: str


_GENERATION = re.compile(r"[1-9][0-9]*")


def reference_gate_accepts_object(uri: str) -> AcceptsObject:
    """The exceptions listed in the object generation pinned by `uri`, as
    `gs://bucket/object#GENERATION` (`reference_gate_accepts`), read with the runtime
    identity's default credentials. A later generation of the object is never read.

    Raises:
        ValueError: `uri` pins no generation or names no `gs://bucket/object`, or the text is
            malformed. The message names `uri`.
        ReferenceGateAcceptsUnreadable: The read fails, as when the pinned generation is gone,
            or the bytes are not UTF-8.
    """
    location, marker, generation = uri.rpartition("#")
    if not marker or not _GENERATION.fullmatch(generation):
        raise ValueError(f"{uri!r} pins no generation; name gs://bucket/object#GENERATION")
    try:
        target = _gcs_object(location)
    except ValueError as exc:
        raise ValueError(f"{uri}: {exc}") from None
    try:
        held = (
            _storage_client()
            .bucket(target.bucket)
            .blob(target.name, generation=int(generation))
            .download_as_bytes()
        )
        text = held.decode("utf-8")
    except Exception as exc:
        raise ReferenceGateAcceptsUnreadable(uri, exc) from exc
    try:
        accepts = reference_gate_accepts(text)
    except ValueError as exc:
        raise ValueError(f"{uri}: {exc}") from exc
    return AcceptsObject(
        accepts=accepts, generation=int(generation), sha256=hashlib.sha256(held).hexdigest()
    )


DEFAULT_FRAME_REFERENCE_OBJECT_CHECKS = 16


class FrameReferenceSettings(BaseSettings):
    """How many Cloud Storage metadata reads `list-frame-references` and `reference-gate` hold
    open at once."""

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    frame_reference_object_checks: int = Field(default=DEFAULT_FRAME_REFERENCE_OBJECT_CHECKS, ge=1)


def run_list_frame_references(
    *,
    datasets: DatasetStore,
    presentation: DatasetStore,
    accept: Mapping[FramePair, FrameReferenceDisposition],
    object_held: ObjectHeld,
    out: TextIO,
    now: Clock = utc_now,
    page_size: int = 500,
    object_checks: int = DEFAULT_FRAME_REFERENCE_OBJECT_CHECKS,
) -> int:
    """Write one JSON line to `out` per live reference to a frame pair, then one line of
    totals, and return 1 when a reference is neither `served` nor accepted, else 0.

    The references are each card's latest revision drawing a frame
    (`presentation_store.store.frame_heads`), then each slot naming a frame in the latest
    revision of each live share not taken down (`presentation_store.shares.live_share_frames`):
    the frame the slot's newest-data check serves now, else the frame its revision records, then
    the recorded frame when the check serves another, since the slot falls back to it when a
    check fails, so such a slot takes two lines, the served frame first. Every page of both is
    read in one Presentation snapshot (`presentation_store.store.read_snapshot`), so the list is
    the references of one instant and a write landing during the read changes none of it.

    The run writes each reference to a scratch file as it reads it and closes the snapshot
    before it judges a pair, so the transaction waits on no dataset store or Cloud Storage
    read. It then judges each distinct pair once (`frame_disposition`), at one instant, reading
    the dataset store a pair at a time and each distinct object once with `object_held`, at
    most `object_checks` reads at a time. Once every pair is judged it writes each line to
    `out` in the order it read the references, so no line reaches `out` before the snapshot
    closes, and the run has the distinct pairs and objects, never the list. A caller that
    writes the list elsewhere passes a scratch file and copies it once the run returns.

    A card line contains exactly `kind` (`card`), `id`, `revision`, `spec_id`,
    `content_version` and `disposition`; a share line adds `slot`, with `id` and `revision` the
    share's. The closing line is `{"totals": {disposition: count, ...}, "references": count}`,
    with every disposition listed. A reference is accepted when `accept`
    has its pair with the disposition it takes now, so a pair accepted in one disposition
    fails the run once it takes another. One `datasets_frame_references_listed` summary line
    goes to stderr."""
    with tempfile.TemporaryFile("w+", encoding="utf-8") as scratch:
        pairs = _scan_references(presentation, scratch=scratch, page_size=page_size)
        dispositions = _judge_pairs(
            datasets, pairs=pairs, now=now(), object_held=object_held, object_checks=object_checks
        )
        totals = dict.fromkeys(FrameReferenceDisposition, 0)
        counts = {"card": 0, "share": 0}
        refused = 0
        matched: set[FramePair] = set()
        scratch.seek(0)
        for read in scratch:
            line = json.loads(read)
            pair = (line["spec_id"], line["content_version"])
            disposition = dispositions[pair]
            out.write(json.dumps({**line, "disposition": disposition.value}, sort_keys=True) + "\n")
            totals[disposition] += 1
            counts[line["kind"]] += 1
            if disposition is FrameReferenceDisposition.SERVED:
                continue
            if accept.get(pair) is disposition:
                matched.add(pair)
            else:
                refused += 1
    references = counts["card"] + counts["share"]
    out.write(
        json.dumps(
            {
                "totals": {disposition.value: count for disposition, count in totals.items()},
                "references": references,
            },
            sort_keys=True,
        )
        + "\n"
    )
    out.flush()
    emit(
        "datasets_frame_references_listed",
        sys.stderr,
        severity="ERROR" if refused else "INFO",
        references=references,
        cards=counts["card"],
        share_slots=counts["share"],
        accepted=sorted(f"{pair[0]}@{pair[1]}={accept[pair].value}" for pair in matched),
        accepts_unmatched=sorted(
            f"{pair[0]}@{pair[1]}={disposition.value}"
            for pair, disposition in accept.items()
            if pair not in matched
        ),
        refused=refused,
        **{disposition.value: count for disposition, count in totals.items()},
    )
    return 1 if refused else 0


def _scan_references(
    presentation: DatasetStore,
    *,
    scratch: TextIO,
    page_size: int,
) -> dict[FramePair, None]:
    """Write each reference `run_list_frame_references` lists to `scratch` as one JSON line
    without its disposition, read in one Presentation snapshot, and return the distinct pairs
    in the order first read."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from presentation_store.shares import live_share_frames
    from presentation_store.store import frame_heads, read_snapshot

    pairs: dict[FramePair, None] = {}

    def write(line: dict[str, object]) -> None:
        scratch.write(json.dumps(line) + "\n")
        pairs[(cast(str, line["spec_id"]), cast(str, line["content_version"]))] = None

    with read_snapshot(presentation) as tx:
        for head in frame_heads(tx, page_size=page_size):
            write(
                {
                    "kind": "card",
                    "id": head.component_id,
                    "revision": head.revision,
                    "spec_id": head.spec_id,
                    "content_version": head.content_version,
                }
            )
        for slot in live_share_frames(tx, page_size=page_size):
            recorded = (slot.spec_id, slot.content_version)
            served = (
                recorded
                if slot.checked is None
                else (slot.checked.spec_id, slot.checked.content_version)
            )
            for spec_id, content_version in dict.fromkeys((served, recorded)):
                write(
                    {
                        "kind": "share",
                        "id": slot.share_id,
                        "revision": slot.revision,
                        "slot": slot.slot,
                        "spec_id": spec_id,
                        "content_version": content_version,
                    }
                )
    return pairs


def _judge_pairs(
    datasets: DatasetStore,
    *,
    pairs: Iterable[FramePair],
    now: datetime,
    object_held: ObjectHeld,
    object_checks: int,
) -> dict[FramePair, FrameReferenceDisposition]:
    """The disposition of each of `pairs` at `now`, as `frame_disposition` judges it, with each
    distinct object read once and at most `object_checks` reads in flight. A failed read
    raises and cancels the reads not yet started."""
    stored = {
        pair: _stored_disposition(datasets, spec_id=pair[0], content_version=pair[1], now=now)
        for pair in pairs
    }
    objects = list(
        dict.fromkeys(
            (judged.bucket, judged.object_name)
            for judged in stored.values()
            if isinstance(judged, _ObjectCheck)
        )
    )
    executor = ThreadPoolExecutor(max_workers=object_checks)
    try:
        held = dict(zip(objects, executor.map(lambda key: object_held(*key), objects), strict=True))
    finally:
        executor.shutdown(cancel_futures=True)
    return {
        pair: (
            (judged.held if held[(judged.bucket, judged.object_name)] else judged.gone)
            if isinstance(judged, _ObjectCheck)
            else judged
        )
        for pair, judged in stored.items()
    }


def unswept_recipes(datasets: DatasetStore, *, page_size: int = 500) -> list[FramePair]:
    """Every stored recipe row `normalise-recipes` may still bring to `RECIPE_FORM`, a row whose
    verdict is `replay_verdict.Settleable`, oldest first. These are the rows the analysis route
    answers `recipe_not_migrated` once `analysis_refuse_unmigrated_recipes` is on, and so are
    the rows a version 1 store wrote since the last sweep, whether or not a card draws them now:
    a derived root nested in another recipe is read only through that recipe. The recipe store
    writes one for a body its rewrite cannot bring to `RECIPE_FORM` (`recipe_store.RecipeStore.
    write_recipe`, logged as `datasets_recipe_stored_unnormalised`), so such a row is also one
    the sweep left, one `restore-recipes` put back, or one an apis release older than that store
    wrote. The rows are read `page_size` to a transaction, so the run has one page of
    bodies, never the table."""
    form = json.dumps(RECIPE_FORM)
    unswept: list[FramePair] = []
    after: tuple[object, str, str] | None = None
    while True:
        with datasets.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT recorded_at, subject_id, content_version, recipe "
                "FROM datasets.frame_recipe "
                "WHERE (recipe -> 'schema_version' = %s::jsonb) IS NOT TRUE "
                + (
                    ""
                    if after is None
                    else "AND (recorded_at, subject_id, content_version) > (%s, %s, %s) "
                )
                + "ORDER BY recorded_at, subject_id, content_version LIMIT %s",
                (form, *(after or ()), page_size),
            )
        unswept.extend(
            (str(row["subject_id"]), str(row["content_version"]))
            for row in rows
            if isinstance(replay_verdict(row["recipe"]), Settleable)
        )
        if len(rows) < page_size:
            return unswept
        last = rows[-1]
        after = (last["recorded_at"], str(last["subject_id"]), str(last["content_version"]))


def run_reference_gate(
    *,
    datasets: DatasetStore,
    presentation: DatasetStore,
    accept: Mapping[FramePair, FrameReferenceDisposition],
    object_held: ObjectHeld,
    out: TextIO,
    now: Clock = utc_now,
    object_checks: int = DEFAULT_FRAME_REFERENCE_OBJECT_CHECKS,
) -> int:
    """The check a deploy that turns on strict recipe reads waits on: return 0 when
    `run_list_frame_references` with `accept` passes and every unswept recipe row
    (`unswept_recipes`) is one `accept` names as `recipe_unmigrated`, else 1.

    The listing writes its lines to `out` and its summary line to stderr. Each unswept row
    `accept` does not name gets one `datasets_reference_gate_unswept` line on stderr, then one
    `datasets_reference_gate` line counts the rows (`unswept`), those accepted
    (`unswept_accepted`) and those refused (`unswept_refused`), and states whether the listing
    passed (`references_passed`). An unswept row is a version 1 row that no sweep has reached,
    so a pass means none was written after the last sweep it saw."""
    listed = run_list_frame_references(
        datasets=datasets,
        presentation=presentation,
        accept=accept,
        object_held=object_held,
        out=out,
        now=now,
        object_checks=object_checks,
    )
    unswept = unswept_recipes(datasets)
    unmigrated = FrameReferenceDisposition.RECIPE_UNMIGRATED
    refused = [pair for pair in unswept if accept.get(pair) is not unmigrated]
    for spec_id, content_version in refused:
        emit(
            "datasets_reference_gate_unswept",
            sys.stderr,
            severity="ERROR",
            spec_id=spec_id,
            content_version=content_version,
        )
    failed = bool(listed or refused)
    emit(
        "datasets_reference_gate",
        sys.stderr,
        severity="ERROR" if failed else "INFO",
        references_passed=listed == 0,
        unswept=len(unswept),
        unswept_accepted=len(unswept) - len(refused),
        unswept_refused=len(refused),
    )
    return 1 if failed else 0


@dataclass(frozen=True)
class GcsObject:
    """A `gs://bucket/object` URI, split."""

    bucket: str
    name: str


_GCS_SCHEME = "gs://"
FRAME_REFERENCES_MEDIA_TYPE = "application/x-ndjson"


def _references_out(value: str) -> Path | GcsObject:
    """The `--out` of `list-frame-references`: a `gs://bucket/object` URI naming both parts,
    else a local path.

    Raises:
        ValueError: A `gs://` URI names no bucket or no object.
    """
    if not value.startswith(_GCS_SCHEME):
        return Path(value)
    return _gcs_object(value)


def _gcs_object(value: str) -> GcsObject:
    """The bucket and object a `gs://bucket/object` URI names.

    Raises:
        ValueError: `value` is no `gs://` URI, or names no bucket or no object.
    """
    bucket, _, name = value.removeprefix(_GCS_SCHEME).partition("/")
    if not value.startswith(_GCS_SCHEME) or not bucket or not name or name.endswith("/"):
        raise ValueError(f"{value!r} names no gs://bucket/object")
    return GcsObject(bucket=bucket, name=name)


def _storage_client() -> Any:
    """The Cloud Storage client the task writes a `gs://` `--out` and reads the gate's
    exceptions object with, on the runtime identity's default credentials."""
    from google.cloud import storage

    return storage.Client()


def _artifact_objects() -> ObjectHeld:
    """The `ObjectHeld` the task reads each drawable frame's object with, on the runtime
    identity's default credentials."""
    return gcs_object_held(_storage_client())


def _list_frame_references(accept: Sequence[str], out: str | None) -> int:
    """Run `run_list_frame_references` over both runtime databases into a scratch file, then
    copy the file to stdout, to a new local file `out` names, or to the new `gs://` object it
    names (`_upload_references`). A local `out` naming an existing file fails before the run
    reads anything. Every target is written once the run has read every reference, so a failed
    read writes nothing, a failed copy deletes the local file it began, and the copy streams, so
    memory does not grow with the list. Any failure, a malformed `--accept` (`accepted_references`), an `out` naming
    no `gs://` object or an existing file, a missing setting, a store, object read or upload
    failure, or a defect, exits 2 with one `datasets_maintenance_failed` line on stderr with
    the exception class and traceback."""
    return _listed(
        task="list-frame-references",
        accepted=lambda: accepted_references(accept),
        out=out,
        run=run_list_frame_references,
    )


def _reference_gate() -> int:
    """Run `run_reference_gate` over both databases the job's settings name, with the exceptions
    `_reference_gate_accepted` reads, the listing going to stdout once every reference is read.
    It does not take any argument, so an execution can run nothing else, and it writes to no store and no
    bucket. Any failure, a malformed exception or an object it cannot read among them, exits 2
    as `list-frame-references` does, before it judges anything."""
    return _listed(
        task="reference-gate",
        accepted=_reference_gate_accepted,
        out=None,
        run=run_reference_gate,
    )


def _reference_gate_accepted() -> dict[FramePair, FrameReferenceDisposition]:
    """The exceptions listed in `REFERENCE_GATE_ACCEPTS` together with those of the object
    `REFERENCE_GATE_ACCEPTS_URI` names (`reference_gate_accepts_object`). A pair both name
    must take one disposition in both. With the URI set it writes one
    `datasets_reference_gate_accepts` line counting the exceptions each source lists and
    naming the object's generation and SHA-256. Unset or
    blank, it reads no object and writes no line.

    Raises:
        ValueError: An entry is malformed, or names a pair another names, in its source or
            in another disposition in the other.
        ReferenceGateAcceptsUnreadable: The object cannot be read.
    """
    try:
        accepted = reference_gate_accepts(os.environ.get(REFERENCE_GATE_ACCEPTS, ""))
    except ValueError as exc:
        raise ValueError(f"{REFERENCE_GATE_ACCEPTS}: {exc}") from exc
    uri = os.environ.get(REFERENCE_GATE_ACCEPTS_URI, "").strip()
    if not uri:
        return accepted
    held = reference_gate_accepts_object(uri)
    united = dict(accepted)
    for pair, disposition in held.accepts.items():
        if united.setdefault(pair, disposition) is not disposition:
            raise ValueError(
                f"{uri}: {pair[0]}@{pair[1]}={disposition} names a pair "
                f"{REFERENCE_GATE_ACCEPTS} accepts as {united[pair]}"
            )
    emit(
        "datasets_reference_gate_accepts",
        sys.stderr,
        uri=uri,
        generation=held.generation,
        sha256=held.sha256,
        from_environment=len(accepted),
        from_object=len(held.accepts),
    )
    return united


def _listed(
    *,
    task: str,
    accepted: Callable[[], Mapping[FramePair, FrameReferenceDisposition]],
    out: str | None,
    run: Callable[..., int],
) -> int:
    """The body `_list_frame_references` and `_reference_gate` share: `run` over both
    databases, with the exceptions `accepted` reads, into a scratch file copied to `out` once
    the run returns."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from presentation_store import provider as presentation_provider

    try:
        exceptions = accepted()
        object_checks = FrameReferenceSettings().frame_reference_object_checks
        target = None if out is None else _references_out(out)
        if isinstance(target, Path) and target.exists():
            raise FileExistsError(f"{target} exists; name a new file")
        with ExitStack() as stack:
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "references"
            with ExitStack() as stores:
                datasets = LiveDatasetStore(connections=shared_pool())
                stores.callback(close_shared_pool)
                presentation = LiveDatasetStore(connections=presentation_provider.shared_pool())
                stores.callback(presentation_provider.close_shared_pool)
                with scratch.open("x", encoding="utf-8") as lines:
                    code = run(
                        datasets=datasets,
                        presentation=presentation,
                        accept=exceptions,
                        object_held=_artifact_objects(),
                        out=lines,
                        object_checks=object_checks,
                    )
            if target is None:
                with scratch.open(encoding="utf-8") as lines:
                    shutil.copyfileobj(lines, sys.stdout)
                sys.stdout.flush()
            elif isinstance(target, Path):
                with scratch.open("rb") as lines:
                    file = target.open("xb")
                    try:
                        with file:
                            shutil.copyfileobj(lines, file)
                    except BaseException:
                        target.unlink()
                        raise
            else:
                _upload_references(target, scratch)
    except Exception as exc:
        emit(
            "datasets_maintenance_failed",
            sys.stderr,
            severity="ERROR",
            task=task,
            error=str(exc),
            error_type=type(exc).__name__,
            traceback=traceback.format_exc(),
        )
        return 2
    return code


class ReferencesObjectTaken(Exception):
    """The `gs://` object `list-frame-references` writes already contains other bytes."""

    def __init__(self, target: GcsObject) -> None:
        super().__init__(
            f"gs://{target.bucket}/{target.name} already holds another list; name a new object"
        )


_UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024
"""The resumable upload's chunk, a multiple of 256 KiB, so an upload holds one chunk of the
list in memory, not the whole list."""


def _upload_references(target: GcsObject, source: Path) -> None:
    """Create the object `target` with the bytes of the file `source`, streamed a chunk at a
    time, only when no object has its name (`if_generation_match=0`). When one does, the
    write stands only if that object's CRC32C is the file's: the client retries an upload whose
    first attempt may have landed, and the retry then finds the object the first attempt wrote.

    Raises:
        ReferencesObjectTaken: The object has other bytes.
    """
    import base64

    import google_crc32c
    from google.api_core.exceptions import PreconditionFailed

    bucket = _storage_client().bucket(target.bucket)
    blob = bucket.blob(target.name)
    blob.chunk_size = _UPLOAD_CHUNK_BYTES
    try:
        with source.open("rb") as file:
            blob.upload_from_file(
                file, content_type=FRAME_REFERENCES_MEDIA_TYPE, if_generation_match=0
            )
    except PreconditionFailed:
        checksum = google_crc32c.Checksum()
        with source.open("rb") as file:
            for chunk in iter(lambda: file.read(_UPLOAD_CHUNK_BYTES), b""):
                checksum.update(chunk)
        held = bucket.get_blob(target.name)
        sent = base64.b64encode(checksum.digest()).decode("ascii")
        if held is None or held.crc32c != sent:
            raise ReferencesObjectTaken(target) from None


def run_take_down_share(*, share_store: ShareStore, share_id: str) -> None:
    """Take the share `share_id` down as its owner's delete does, and log whether one was up."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from presentation_store import ShareNotFound

    try:
        share_store.delete_share(share_id=share_id)
    except ShareNotFound:
        emit("presentation_share_take_down_not_found", share_id=share_id)
        return
    emit("presentation_share_taken_down", share_id=share_id)


def _take_down_share(share_id: str) -> int:
    from presentation_store import LiveShareStore
    from presentation_store import provider as presentation_provider
    from presentation_store.ids import SHARE_ID_PATTERN

    if not SHARE_ID_PATTERN.fullmatch(share_id):
        emit(
            "presentation_share_take_down_refused",
            severity="ERROR",
            share_id=share_id,
            reason=f"not a share id ({SHARE_ID_PATTERN.pattern})",
        )
        return 1
    presentation = LiveDatasetStore(connections=presentation_provider.shared_pool())
    try:
        run_take_down_share(share_store=LiveShareStore(store=presentation), share_id=share_id)
    finally:
        presentation_provider.close_shared_pool()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="datasets-maintenance")
    tasks = parser.add_subparsers(dest="task", required=True)
    tasks.add_parser(
        "sweep", help="report orphaned and missing artifact objects per tier"
    ).set_defaults(run=_sweep)
    tasks.add_parser(
        "sweep-export-claims",
        help="settle the pin claims of exports and pins past their lease, refunding where no copy stands",
    ).set_defaults(run=_sweep_copy_claims)
    tasks.add_parser(
        "age-operations",
        help="fail abandoned operations and delete done and failed ones past their retention",
    ).set_defaults(run=_age_operations)
    frame1 = tasks.add_parser(
        "backfill-frame1",
        help="link a canonical frame for every version a frame1 copy could serve once its "
        "canonical copies expire",
    )
    frame1_mode = frame1.add_mutually_exclusive_group()
    frame1_mode.add_argument("--dry-run", action="store_true")
    frame1_mode.add_argument("--verify", action="store_true")
    frame1.set_defaults(run=_backfill_frame1)
    tasks.add_parser(
        "settle", help="label raw pin principals and count version rows holding no facts"
    ).set_defaults(run=_settle)
    tasks.add_parser(
        "rewrite-warnings",
        help="rewrite stored warnings in an old format",
    ).set_defaults(run=_rewrite_warnings)
    tasks.add_parser(
        "backfill-descriptions",
        help="write a description record for every version made before records existed",
    ).set_defaults(run=_backfill_descriptions)
    warnings = tasks.add_parser(
        "backfill-warnings",
        help="rewrite stored member sentences into the counts and fields a mint writes",
    )
    warnings.add_argument("--dry-run", action="store_true")
    warnings.set_defaults(run=_backfill_warnings)
    within_sets = tasks.add_parser(
        "backfill-within-sets",
        help="list, or with --apply fill, the sets records made before sets were recorded lack",
    )
    within_sets.add_argument("--apply", action="store_true")
    within_sets.set_defaults(run=_backfill_within_sets)
    remint = tasks.add_parser(
        "remint-card-descriptions",
        help=(
            "list, or with --apply revise, the cards described before backfill-within-sets, "
            "or with --all every described card"
        ),
    )
    remint.add_argument("--apply", action="store_true")
    remint.add_argument("--all", action="store_true", dest="every")
    remint.set_defaults(run=_remint_card_descriptions)
    tasks.add_parser(
        "backfill-frame-summed",
        help="record whether each derived version recorded without it stores its collapse",
    ).set_defaults(run=_backfill_frame_summed)
    party_kind = tasks.add_parser(
        "backfill-party-kind-coverage",
        help="count each output profile's party_kind coverage again for each row's dataset",
    )
    party_kind.add_argument("--dry-run", action="store_true")
    party_kind.set_defaults(run=_backfill_party_kind_coverage)
    reporters = tasks.add_parser(
        "backfill-reporters-combined",
        help="warn reporters_combined on each version recorded before versions counted reporters",
    )
    reporters.add_argument("--dry-run", action="store_true")
    reporters.set_defaults(run=_backfill_reporters_combined)
    diff = tasks.add_parser(
        "diff-recipes",
        help="compute every stored recipe again on its own roots and compare its output",
    )
    diff.add_argument("--report", type=Path, default=Path("recipe-diff.jsonl"))
    diff.set_defaults(run=_diff_recipes)
    golden = tasks.add_parser(
        "record-recipe-golden",
        help="write readable recipes with their root and output frames as golden cases",
    )
    golden.add_argument("--out", type=Path, required=True)
    golden.add_argument("--limit", type=int, default=50)
    golden.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    golden.add_argument("--origin", default="dfo-dev")
    golden.set_defaults(run=_record_recipe_golden)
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
        type=_runner_since,
        required=True,
        help="when the analysis route first wrote a recipe here, with its UTC offset",
    )
    normalise.add_argument(
        "--basis",
        type=_basis_flag,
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
        type=_shared_flag,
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
        type=_accept_flag,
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
    normalise.set_defaults(run=_normalise_recipes)
    restore = tasks.add_parser(
        "restore-recipes",
        help=(
            "put back the recipe rows one normalise-recipes run rewrote, or one of them, from "
            "the pre-images it wrote"
        ),
    )
    restore.add_argument(
        "--run",
        dest="run_id",
        required=True,
        help="the run_id of the datasets_recipes_normalised line of the run to restore",
    )
    restore.add_argument(
        "--pair",
        type=_pair_flag,
        default=None,
        metavar="SPEC_ID@CONTENT_VERSION",
        help="restore this row of the run alone",
    )
    restore.add_argument(
        "--force",
        action="store_true",
        help="restore a row though it changed since the run",
    )
    restore.set_defaults(run=_restore_recipes)
    tasks.add_parser(
        "render-ahead",
        help="render from each dataset's head the sums and cuts analysis roots read recently",
    ).set_defaults(run=_render_ahead)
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
    references.set_defaults(run=_list_frame_references)
    # No argument: the job runs this task alone and reads its exceptions from its
    # definition, so an execution without overrides can run nothing else.
    tasks.add_parser(
        "reference-gate",
        help=(
            "list-frame-references with the exceptions REFERENCE_GATE_ACCEPTS and the object "
            "REFERENCE_GATE_ACCEPTS_URI names hold, then "
            "refuse any recipe row no sweep has settled; reads both databases, writes nothing"
        ),
    ).set_defaults(run=_reference_gate)
    take_down = tasks.add_parser(
        "take-down-share", help="take a share down as its owner's delete does, with no token"
    )
    take_down.add_argument("share_id")
    take_down.set_defaults(run=_take_down_share)
    args = parser.parse_args(argv)
    options = {key: value for key, value in vars(args).items() if key not in ("task", "run")}
    return args.run(**options)


if __name__ == "__main__":
    sys.exit(main())
