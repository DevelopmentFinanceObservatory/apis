"""Datasets maintenance tasks, run as Cloud Run jobs under the runtime identity.

`datasets-maintenance <task>` runs one task and exits non-zero when it fails. Each task is a
subcommand registered in `main`.

`sweep` runs daily from Cloud Scheduler. It settles pin claims past their lease as
`sweep-export-claims` does, then sweeps both artifact tiers with the read-only
`reconciliation.sweep` at the current time, whatever the claims did, and writes one structured
`datasets_reconciliation_sweep` line per tier with its orphaned, missing, expired working and
unreferenced counts. Missing objects count only rows that should have bytes, so a working row
past `WORKING_TIER_RETENTION` counts as expired. For each non-empty orphaned, missing or
unreferenced leg the line also carries the sorted object names, digests for the unreferenced
leg, at most `SWEEP_NAMES_PER_LEG` of them, under `<leg>_sample`. The report repairs nothing. It
reads `DATASETS_ARTIFACT_BUCKET_WORKING`, `DATASETS_ARTIFACT_BUCKET_PINNED` and the runtime
database settings `dataset_store.provider.shared_pool` reads.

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
(`version_store.delete_aged_sum_refusals`), and writes one `datasets_operations_aged` line with
the three counts. When deleting the refusals fails it writes the line with
`deleted_sum_refusals` null, writes a `datasets_maintenance_failed` line and exits 1. It reads
the runtime database settings and `DATASETS_OPERATION_DEADLINE_SECONDS`, whose default is the
API's own.

`backfill-frame1 [--dry-run | --verify]` runs once per environment, before the serving frame1
decode cap (`DATASETS_FRAME1_DECODE_MAX_BYTES`) takes effect there. It selects every version with
a frame1 copy that no canonical copy outlives (`_exposed_frame1`): a pinned copy with no pinned
canonical copy, or a working copy, within retention or past it with its object still in the
bucket, with no pinned canonical copy and no working one stored at or after it. A read prefers a
canonical frame only while one serves, so each such copy would serve its frame1 document, and
meet the cap, once the canonical copies beside it expire. For each version it reads the frame
from the most durable such copy (`store_errors.read_stored_frame`), stores it as the canonical
frame, checks the stored frame reads back as the same frame, and copies it to the pinned tier
when that copy is pinned, or renews a working canonical copy stored before it. In one
transaction it links the canonical frame under `render.CANONICAL_FRAME_RENDERING`, copies every
`artifact_reference` row the frame1 held under the version to it, so the sweep counts the
canonical frame referenced exactly as the frame1 was, and records the frame's hash as the
version's `frame_sha256` when it holds none. It prices each document's decode from its
recorded size before it reads it, against the job's one-holder ledger
(`DatasetsBuildSettings.single_holder_bytes`, 3,358 MiB at the defaults), so it converts the
documents past the serving cap that the cap exists to retire, and leaves one past that budget
unread as `unconvertible`. It then records the frame hash of every other
version recording none whose canonical frame a read could serve, such as one an earlier run
converted, reading the frame only when its Parquet footer counts no more rows than a decode
within the same budget holds (`_job_decode_rows`). Last it records the
StatVars of every version whose trace counts no observations, whose StatVars no read recorded,
and whose stored frame a read could serve, reading that frame's `stat_var` column within the
same row bound (`analysis_roots.frame_stat_vars`), so an analysis read takes them from records
and never reads the frame for them. It skips every version `--verify` lists as unhashable or
unreadable, below, with the same `WARNING` line, since no run changes them. Each version commits
on its own, so a run cut short resumes where it stopped, and a second run finds nothing to do.
It writes one `datasets_frame1_backfill_failed` line, with `step` `convert`, `hash` or
`stat_vars`, per version it cannot convert, hash or record and one `datasets_frame1_backfilled`
line with the converted, unconvertible, hashed, StatVars-recorded, unhashable,
StatVars-unreadable and failed counts, exits 1 when any version failed or is unconvertible, so exits 0 whenever the verify
would pass, and reads the settings `sweep` reads and the Datasets build settings.
`--dry-run` changes nothing and writes one `datasets_frame1_backfill_planned` line with the count
of the versions it would convert, in all and per exposure (`pinned`, `working`, `aged`), the
total, median, 90th-percentile and largest size of their frame1 copies, the count of the
others it would hash (`hashless`) and would leave unread as unhashable (`unhashable`), and of
the versions whose StatVars it would read and record (`stat_vars_unrecorded`) and would leave
unread (`stat_vars_unreadable`), each as the verify counts it. `--verify` changes nothing, writes one `ERROR`
`datasets_frame1_backfill_unconverted`, `datasets_frame1_backfill_hashless` or
`datasets_frame1_backfill_stat_vars_unrecorded` line per version still selected that a run can
convert, hash or record, one `ERROR` `datasets_frame1_backfill_unconvertible` line per version
whose decode passes the job's budget, which no read can serve and which is repaired by hand,
one `WARNING` `datasets_frame1_backfill_unhashable` or
`datasets_frame1_backfill_stat_vars_unreadable` line per version a run cannot hash or record,
because no stored copy a read could serve has its object in its bucket (`object_missing`) or its
record states more rows than the decode holds (`past_decode_bound`), and one
`datasets_frame1_backfill_verified` line with the same counts, `unhashable` and
`stat_vars_unreadable`, and exits 1 when any version a run can convert, hash or record remains,
or any is unconvertible.

`settle` runs on every deploy, after the services move to the new image. Between the migration
job and the service move the previous image can still write a pin reference holding the raw
shared secret, so `settle` repeats the statements of migration 0026 that turn the secret into
its label (`SETTLE_STATEMENTS`). Each touches only a pin principal that is neither a label nor
an open caller's `ip:`, `user:` or `conversation:` key, so a repeat run changes nothing, and the
table lock they run under holds concurrent pins back until they finish. It runs them in one transaction, then writes one
`datasets_settled` line counting the pin references still holding a raw secret, the version rows holding no facts, and
the version rows whose output profile, in the column or the body, still names the party-kind
enrichment `kind`. Insert triggers repair the previous image's version rows, also for a request
an old revision finishes after this task: migration 0030's fills the facts of a row written with
only `immutable_body`, and migration 0033's renames the enrichment `party_kind`. The facts count
is therefore above 0 only for a row whose body holds neither `prepared_at` nor
`input_content_versions`, which `settle` leaves as it is, and the enrichment count only when
0033's trigger is missing. When any count is above 0 the line has `ERROR` severity and the task
exits 1. It reads only the runtime database settings.

`rewrite-warnings` runs on every deploy run whose target image serves, after `settle`. It
rewrites the stored warnings that name refs in an old format
(`dataset_store.warning_formats.rewrite_old_formats`), in the column and the body, each from its
own value. It scans `datasets.version_record` on every run, a page of rows per transaction, so
a failure keeps the pages committed before it, and the next run, which scans from the start,
finds only the rows still holding an old format. It leaves the member sentences, which
`backfill-warnings` rewrites, and any list the rewrite cannot parse, which stays as stored. It
writes one `datasets_warnings_rewritten` line once its last page has committed, counting the
rows it rewrote (`rewritten_warning_rows`), which sets no exit code; the rows still holding an
old format are counted by `backfill-warnings`, which runs after it (`legacy_warning_refs`).
When a page fails, the line is at `ERROR` with the rows its committed pages rewrote, and the
task fails. It reads only the runtime database settings.

`backfill-descriptions` runs on every deploy, after the services move and the code index they
run is recorded. It first fills the `continuations` of every published frame's version row
holding none, recorded before versions stored them or by the previous image until the services
move, oldest first, as a publish derives them (`run_backfill_continuations`), with one
`datasets_continuations_backfill_failed` `ERROR` line per version it cannot fill, tried again on
the next run, and one `datasets_continuations_backfilled` line counting the versions filled,
failed and left for the next run. It then writes a description record
with basis `backfill` for every dataset and frame version row that holds none: those made before
records existed, those the previous image writes until the services move, and those whose
stored record, of this image's schema version or an earlier one, fails validation, which it
replaces (`description_store.insert_description`). Collection versions are skipped, since a
record names only a `spec_` or `ops_` version. Versions recorded last come first, so the previous image's versions, whose artifacts every tier still holds, are
described before older ones that may fail for want of them. It reads each
version's stored facts, its series statistics artifact while a tier holds it, else its body's
inline statistics, an `ops_` version's stored frame, and the image's code index
(`code_index.shared.get_index`). Status counts come from the statistics through the fold a mint
uses, and a version's period count is unknown without a known grain. An `ops_` version whose
frame no tier holds gets a record whose series facts are unknown. Each record is inserted with
`ON CONFLICT DO NOTHING`, so a valid record a mint or publish wrote first stands and a second
run writes nothing. Versions that collapse no other come first, so a multi-contributor collapse is
derived from its base version's record (`backfill_record`), and from none when its base holds
no record. A stored warning code whose fact cannot be stated, a `withheld_by_registry` or
`un_system_unavailable` warning carrying no `unserved_entities` or a `withheld_by_registry`
one carrying no `withheld_members`, or a choice,
conversion gap or projection the trace holds no step for, is left out of the record, which
serves its steps as a gap when the code was a step, with one
`datasets_description_backfill_warning_unstated` line naming the version and code. A version it
cannot backfill is skipped with one `ERROR` line `datasets_description_backfill_failed` naming
it, holding the traceback and saying whether the failure was transient, and is tried again on
the next run (`run_backfill_descriptions` gives the rule). It starts no version once
`BACKFILL_DESCRIPTIONS_BUDGET` has passed, so the run ends before the Job's timeout and the next
run carries on from the versions still without a record. The run ends with one
`datasets_descriptions_backfilled` line counting the versions written, failed permanently,
failed transiently and left for the next run. It exits 1 when the store is unreachable, or when
it read no version and at least one failed for a cause a retry clears (`_clears_on_retry`).
It reads the settings `sweep` reads.

`backfill-warnings [--dry-run]` runs on every deploy run whose target image serves, after
`rewrite-warnings`. It rewrites each stored
`coverage_below_scope` member sentence that names members by ref into the counts and member
fields a mint writes, in the `warnings` column and in `immutable_body`, each from its own stored
value, reading each row's members from the graph (`warning_backfill`), one row per transaction,
starting none once `BACKFILL_DESCRIPTIONS_BUDGET` has passed. It writes one
`datasets_warning_backfill_failed` line per row it leaves, at `ERROR` when a later run can get
past the failure and at `WARNING` when the row is refused for good, and one
`datasets_warnings_backfilled` line with the counts and the version rows still holding a
warning in any old format (`legacy_warning_refs`). It stops at a store outage
(`_clears_on_retry`), and exits 1 when a row failed transiently, lost the compare, was left or
failed with a defect, which the next run selects again until the code is fixed.
A row refused for good is refused again on every run from what it stores, so it is reported each
time and sets no exit code, as `legacy_warning_refs` does. A count of those rows that fails or
runs past five sixths of the store's socket bound, 25 s by default, leaves `legacy_warning_refs`
null, puts the line at `ERROR` with `count_error`, and sets no exit code, since the rows are
already written. `--dry-run` writes nothing, adds one `datasets_warning_backfill_row` line per
row, and compares its split with the stored one on rows a mint already split. When no row
matches it opens no release and builds no client. It reads the runtime database settings,
`DatasetsSettings`, `DATASETS_GRAPH_TOKEN`, `DATASETS_SDMX_TIMEOUT_SECONDS`, the served graph
release and `ORIGIN_CATALOGUE_URI`.

`backfill-frame-summed` runs by hand once the deploy that applies migration 0038 has moved the
services to the new image, since the previous image records derived rows without `frame_summed`
until then. A later run is safe and fills any row the previous image wrote after an earlier one.
It fills `frame_summed` on each derived version row recorded without it whose record cannot say
what its own frame holds (`recorded_rendering.own_frame_mode`): a party-totals cut minted with a
groupby, which otherwise renders from its base frame alone. It reads the base version's stored
frame from any tier holding its bytes, cuts it as the version's trace recorded
(`party_totals_left_out`, an entry without a `provenance` cutting its parties from the rows of
every dataset, `PartyTotalsCut.of_trace_entries`) and hashes the cut frame. A frame is the version's own when its hash
equals the version's `frame_sha256`, or when the version minted from that hash
(`mint_version_from_digest`) is the row's `content_version`, which a derived version mints from
its frame hash alone, so a row recorded before versions stored the hash matches too. The cut
frame being the version's own sets `frame_summed` false. Otherwise it collapses the cut frame by
each groupby the version's files record, under the served graph release's code index, and the
collapse being the version's own sets it true. A row whose base frame no tier holds, or which
neither frame matches, as after a code index change, stays NULL. Rows are read
`FRAME_SUMMED_PAGE` at a time, and the update holds each row to `frame_summed IS NULL`, so no
run changes a value already set. It writes one `datasets_frame_summed_backfill_failed` `ERROR`
line per version that fails and one `datasets_frame_summed_backfilled` line counting each
`FrameSummedOutcome` and the failures, exits 1 when any version failed, and reads the settings
`sweep` reads. No deploy runs it, since a row that stays NULL would be read and cut again on
every deploy.

`backfill-party-kind-coverage [--dry-run]` runs by hand once per environment after the services
move to an image whose output profile counts a party in `party_kind` coverage where every
layout fills its cells (`materialise.profile`), with `--dry-run` first. A profile minted before
counted a party read for no dataset and on any axis, so the options document can misstate a
party column's kind coverage. For each version row holding an output profile it reads the
version's stored frame from any tier holding its bytes and counts each role column's
`party_kind` coverage again with the mint's fold under the served graph release's code index
(`profile.with_party_kind_coverage`). A row whose count differs gets the new count in its
`output_profile` column and in the `output_profile` of its `immutable_body`, written under the
version's link lock (`version_store.lock_version_links`) and only over the profile it was
counted from. The body's other keys and every other entry keep their place and value, and a new
entry takes its place by the profile's own role columns. A missing ref is named by a label the
profile already holds, since the task reads no graph. A row whose frame no tier holds stays as
it is. A second run changes nothing. It writes one `datasets_party_kind_backfill_failed`
`ERROR` line per version that fails and one `datasets_party_kind_backfilled` line counting each
`PartyKindOutcome`, the failures and whether it was a dry run, exits 1 when any version failed,
and reads the settings `sweep` reads. `--dry-run` reads and counts but writes nothing.

`backfill-within-sets [--apply]` runs by hand once per environment, after a deploy of this
image has run `backfill-descriptions`. A record written before records held
`DimensionFacts.within_set` holds a dimension its definition narrows to a set as if it were
open, so its title leaves the set out ("Gross ODA" where a fresh mint says "Gross ODA for
health and education"), and a computed version naming it as an input reads "X as a share of X".
The task selects every `spec_` record whose stored definition binds a slot to a set of two or
more codes while the record's dimension of that slot holds neither `within` nor `within_set`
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
until it restarts. The task selects each component whose head revision carries a description
and whose frame's version record, or one of the input records a computed version's record
names (`frame_store.input_versions`), holds a set the backfill filled
(`DimensionFacts.within_set`, basis `backfill`), as `run_remint_card_descriptions` reads it. It reads no
time, so a card written from a cached record after the fill is selected too. It revises each
through the write path an owner's revise takes, with an empty patch and no write token
(`assembler.pipeline.remint_component`), so the description is composed again from today's
records by the one description builder. A card already worded from today's records comes out
unchanged in everything a reader sees and writes nothing (`presentation_card_remint_unchanged`).
Without `--apply` each revision is minted in the write transaction and not appended, and each
card that would change gets one `presentation_card_remint_planned` line with its component id,
head revision, old and new `title`, `cite.text` and `about.measure.label`, and `changed`, the
payload members the revision changes (`assembler.pipeline.write.changed_members`). An empty
`changed` means the payload is equal and the revision changes the stored intent or the series
coordinates. With `--apply`
each line is `presentation_card_reminted` and names the new revision. A card in a composition
moves the composition's head with it, as any revise does. Older revisions keep their
descriptions, and a snapshot share keeps the frozen copy it took. One
`presentation_card_descriptions_reminted` line carries the counts, and the task exits 1 when
any card failed.

It reads both stores' runtime database settings, the served graph release and the origin
catalogue, and loads each selected card's frame as the Presentation service does
(`presentation_api.live.build_live_frame_store`), so it also needs the service's
`DATASETS_GRAPH_BASE_URL`, `DATASETS_SDMX_BASE_URL` and `ORIGIN_CATALOGUE_URI`, which the job
does not set. To run it:

1. Apply `backfill-within-sets`, then restart the Presentation service, so no instance composes
   from a record cached before the fill.
2. Run the dry run, passing the three settings with the values the apis service carries:

       gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" --region="$REGION" \
         --project="$PROJECT_ID" --args=remint-card-descriptions --wait \
         --update-env-vars="DATASETS_GRAPH_BASE_URL=$GRAPH,DATASETS_SDMX_BASE_URL=$SDMX,ORIGIN_CATALOGUE_URI=$CATALOGUE"

   and read the `presentation_card_remint_planned` lines.
3. Apply with the same command and `--args=remint-card-descriptions,--apply`.
4. Run the dry run again. It succeeds with `revised=0`. `selected` stays above zero,
   since every card over a filled record is selected and the revised ones are now no-ops.

Run dev first and compare its lines before prod.

`remint-card-descriptions --all [--apply]` selects every component whose head revision carries
a description, reading no record. Run it after a release that raises
`description.vocabulary.COMPOSER_VERSION`, since a stored revision keeps the words it was issued
with until it is revised: once the new image serves the Presentation service, run steps 2 to 4
with `--args=remint-card-descriptions,--all` and then `--args=remint-card-descriptions,--all,--apply`.
A card the change leaves as it was writes nothing, so the second dry run reports `revised=0`
with `selected` equal to the number of described cards. Without `--all` the task keeps the
backfill selection above.

`diff-recipes --report PATH` runs by hand against an environment to check the analysis runner
against its stored frames. It computes every recipe in `datasets.frame_recipe` again on its own root versions through
the analysis runner (`recipe_replay.replay_recipe`) and compares the result frame's `cv_` and
output digest with the stored frame's. It writes nothing to any store: roots are read only where
their version already holds the frame or file (`recipe_replay.StoredRootSource`), nothing renders,
and nothing is published, pinned or recorded. Each recipe's stored frame, roots and computed
frame are read inside one reservation of the job's budget, the one-holder ledger it sizes from
its own instance (`_job_budget_bytes`, `DatasetsBuildSettings.single_holder_bytes`, 3,358 MiB
at the defaults), through `_frame_permit`, and `record-recipe-golden` reads each case inside
one too. That ledger is the task's own and admits one holder, and the task replays one recipe
at a time, so the reservation never waits: the task holds one recipe's frames at a time
because it is serial. Every frame1 document it reads, the stored frame's and each root's, is
bounded by the largest one whose decode fits that budget (`config.frame1_decode_fitting`), so
a document past the serving decode cap still replays.
It writes one JSON line per recipe that is not
equal to `PATH` (default `recipe-diff.jsonl`), each `{spec_id, content_version, family, outcome,
stored, computed, detail}`, and one `datasets_recipes_diffed` line holding the count of each
outcome (`equal`, `differs`, `roots_unreadable`, `over_ceiling`, `over_job_budget`,
`frame_unreadable`, `unavailable`, as `recipe_replay` defines them) per family (`compare`,
`sum_of`, `other`) and in total. It exits 1 when any recipe differs or could not be computed
now (`unavailable`: a store failure, backpressure or another failure a rerun can get past),
with that line at `ERROR` severity. A recipe past the job budget (`over_job_budget`, its
`detail` naming the bytes priced and the budget) fails every run alike, so it is counted and
fails nothing: with no failure the line is at `WARNING` severity while that count is above 0.
Read the count after each run. It reads the settings `sweep` reads and the Datasets build
settings.

`record-recipe-golden --out DIR [--limit N] [--max-bytes B] [--origin NAME]` writes up to `N`
(default 50) recipes whose roots and stored frame it can read, with those frames, into `DIR`, one
case directory each labelled `NAME` (default `dfo-dev`) (`recipe_golden.record_case`), skipping
a recipe whose frames together pass `B` bytes (default 2,000,000), one whose frame, roots or
root frames are no longer held, and one whose roots pass the root-row cap or hold a frame1
document past the decode bound. It reads the stores as `diff-recipes` does and writes only
under `DIR`, one `datasets_recipe_golden_skipped` line per recipe skipped past a bound, naming
its `spec_id`, `content_version` and `ceiling_kind`, and one `datasets_recipe_golden_recorded`
line counting the cases written and skipped, and the skipped by reason
(`recipe_golden.CaseOutcome`).

`normalise-recipes [--dry-run]` runs by hand, once after the website's share migration job and
once per environment after the services move to an image whose converted unit keys name their
deflation basis (`materialise.unit_cells.unit_key_text`), with `--dry-run` first. It rewrites
each recipe in `datasets.frame_recipe`, superseded or not, in two ways. Root `options.columns`
not sorted and listed once, and root `options.groupby.by` not sorted, are sorted as
`analysis_roots.mint_options` writes them. A unit an op-spec pins in `unit`, `left_unit`,
`right_unit`, `numerator_unit` or `denominator_unit` (`dfo_analysis_engine.op_spec.PinnedUnit`)
with a constant-price side and no basis gets the basis of the roots feeding that parameter:
`left_unit` and `numerator_unit` the roots under `frame_ref`, `right_unit` those under
`right_frame_ref`, `denominator_unit` those under `denominator_frame_ref`, each of the last two
the roots under `frame_ref` when its slot is unset, and `unit` every root under the op-spec. Each
side of a composed unit takes that basis. A root's basis is the one its mint deflated each series
on, from the recipe and declared roles its version stores per series
(`datasets_api.manifest.stored_series_conversions`, `materialise.recipes.deflation_basis`), and
a root whose definition asks no constant prices adds none. Such a pin equals no rebuilt root's
cell, so without the basis the recipe refuses `unit_not_present` and its frame stops refreshing.
For each recipe it changes, it recomputes `normal_form_hash` and `replay_key` as the analysis
route does, moves the card revisions drawing that frame from the old hash to the new one in the
Presentation database (`presentation_store.store.rehash_derived_rendering`), then rewrites the
recipe row. Each database commits on its own, revisions first, so a run stopped between them
leaves the recipe to the next run. It skips a recipe whose stored hashes the stored recipe does
not reproduce and one whose new replay key another frame's recipe holds. It leaves the pins of a
recipe as they are where a pin's roots give no basis or several, or a root's version cannot
tell, and sorts that recipe's root options. Each skip (`RecipeSkip`) gets one
`datasets_recipe_normalise_skipped` line, which for an undetermined basis also names the pin's
parameter, its roots and the cause (`BasisCause`). It writes one `datasets_recipes_normalised`
line with the counts and exits 1 when it skipped any. `--dry-run` counts and changes nothing, and a
second run changes nothing. Once a pin carries `deflation_basis`, an image from before the basis
refuses the recipe, since its frame grammar knows no such member. It reads the runtime database
settings of both stores.

`take-down-share SHARE_ID` runs by hand to take a share down for its owner, as for the ids the
website's `share_cleanup` table holds. It takes the share down as the owner's delete with its
write token does (`ShareStore.delete_share`) and needs no token. It writes one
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
`ORIGIN_CATALOGUE_URI`, beside the buckets and the database. The maintenance Job carries them
and the worker's 6 GiB.

Each task builds only what it uses from the environment the Job sets, so none reads a setting
of the API surfaces, such as `DFO_PUBLIC_SITE_URL`. `remint-card-descriptions` and
`render-ahead` are the exceptions: the first loads frames as the Presentation service does, and
its execution passes the service's graph and catalogue settings, and the second renders as the
worker does.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timedelta
from enum import StrEnum
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast

import pg8000.exceptions
import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar import frame_sha256
from dfo_frame_grammar.grammar import (
    ComposedUnit,
    DeflationBasis,
    UnitCell,
    UnitRequest,
    unit_cell_from_json,
    unit_cell_to_json,
)
from google.api_core.exceptions import RetryError, ServerError, TooManyRequests
from google.auth.exceptions import TransportError
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from artifact_publication.jobs import emit
from artifact_store import (
    ArtifactInventoryError,
    ArtifactNotFoundError,
    ArtifactStore,
    ArtifactStoreError,
    LiveArtifactInventory,
    LiveArtifactStore,
    RenewingArtifactStore,
    Tier,
)
from artifact_store.errors import ArtifactIntegrityError
from code_index.query import CodeIndex
from code_index.shared import get_index
from code_index.types import PartyRow
from dataset_store import DatasetStore, Transaction
from dataset_store.connection import default_is_broken
from dataset_store.errors import PoolTimeoutError
from dataset_store.provider import close_shared_pool, shared_pool
from dataset_store.snapshot import (
    WORKING_TIER_RETENTION,
    FrameLineage,
    LiveSnapshotReader,
    ManifestFacts,
    StoredArtifactLocation,
    StoredVersion,
    VersionState,
    select_servable_locations,
    working_tier_expired,
)
from dataset_store.store import LiveDatasetStore
from dataset_store.warning_formats import rewrite_old_formats
from datasets_api import pricing
from datasets_api.allowance import LiveAllowanceLedger
from datasets_api.analysis import AnalysisTooLarge, FrameUnavailable
from datasets_api.analysis_roots import frame_stat_vars, stat_vars_frame
from datasets_api.config import (
    DEFAULT_OPERATION_DEADLINE_SECONDS,
    DatasetsBuildSettings,
    DatasetsConfigError,
    DatasetsSettings,
    check_pool_covers_holders,
    frame1_decode_fitting,
    refuse_ledger_past_memory,
    stored_render_rows_fitting,
)
from datasets_api.current import DefinitionDeps
from datasets_api.description_record import (
    backfill_record,
    computed_inputs,
    stored_unit_request,
    unrecorded_sets,
)
from datasets_api.description_store import (
    fill_late_fields,
    insert_description,
    read_description,
    validated_record,
)
from datasets_api.ledger import ByteLedger, CallerClass, Reservation
from datasets_api.lineage_continuations import derived_continuations, lineage_inputs
from datasets_api.manifest import provenance_refs_of, stored_series_conversions
from datasets_api.mint_models import GroupbyOptions, MintOptions
from datasets_api.operation_store import (
    Clock,
    delete_terminal_operations,
    fail_abandoned_operations,
    utc_now,
)
from datasets_api.operations.worker_app import _live_deps_factory
from datasets_api.party_totals import TRACE_KEY as PARTY_TOTALS_TRACE_KEY
from datasets_api.party_totals import PartyTotalsCut, cut_frame
from datasets_api.recipe_golden import DEFAULT_MAX_BYTES, CaseOutcome, record_case
from datasets_api.recipe_replay import ReplayOutcome, StoredRootSource, replay_recipe
from datasets_api.recipe_store import LiveRecipeStore
from datasets_api.reconciliation import sweep
from datasets_api.recorded_rendering import (
    derived_version_sums,
    own_frame_mode,
    recorded_mintings,
)
from datasets_api.render import (
    CANONICAL_FRAME_RENDERING,
    FoldPastCeiling,
    FrameMode,
    entity_roles,
    groupby_collapse_sha256,
    is_canonical_frame_rendering,
    is_statistics_rendering,
    refuse_past_fold_ceiling,
    render_and_store_canonical_frame,
    stored_frame_location,
)
from datasets_api.render_ahead import RenderedAhead, heads_read_since, render_ahead
from datasets_api.retention_admission import sweep_copy_claims
from datasets_api.serve import refs_from_resolved_stat_vars
from datasets_api.store_errors import (
    DatasetsStoreUnavailable,
    StoredFrameUnreadable,
    read_stored_frame,
    stored_frame_row_count,
)
from datasets_api.version_descriptions import mint_title
from datasets_api.version_store import (
    LiveVersionLister,
    LiveVersionRecordWriter,
    delete_aged_sum_refusals,
    lock_version_links,
    rendering_key,
)
from datasets_api.versions import ArtifactRecord
from datasets_api.warning_backfill import (
    Readers,
    emit_nothing_backfilled,
    run_backfill_warnings,
    select_rows,
)
from dc_sdmx import SdmxClient
from description.facts import SCHEMA_VERSION, DescriptionRecord, VariableFacts
from dfo_analysis_engine.recipe import (
    normal_form,
    normal_form_hash,
    replay_key,
    root_identity,
)
from dfo_platform.caller import CALLER_KEY_DIGEST_LENGTH, CALLER_KEY_PREFIXES
from dfo_platform.store_errors import extract_sqlstate, store_failure_is_permanent
from graph_release.context import bound_served_release
from graph_release.service import get_release_service
from materialise.content_version import mint_version_from_digest
from materialise.continued_series import ContinuedSeries, continued_series_of_trace
from materialise.errors import OverCeilingError
from materialise.formats import (
    FRAME1_MEDIA_TYPE,
    Frame,
    frame_entity_columns,
)
from materialise.profile import OutputProfile, with_party_kind_coverage
from materialise.recipe_bodies import RECIPE_BODIES
from materialise.recipes import deflation_basis
from materialise.reshape import RollupNotSummableError
from materialise.statistics import (
    SERIES_STATISTICS_SCHEMA,
    SeriesFigures,
    SeriesStatisticsSink,
)
from origin_catalogue import bound_catalogue
from origin_catalogue.graph import build_graph_client
from origin_catalogue.service import get_catalogue_service
from series_coverage.shared import get_coverage_service

if TYPE_CHECKING:
    from assembler.ports import FrameStore, ReleaseRegistry, RevisionStore, VocabularySource
    from presentation_store import ShareStore
    from presentation_store.frame_store import DescriptionReader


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
    """Run `run` over the runtime store and both artifact buckets, closing the pool after.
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


def run_age_operations(*, store: DatasetStore, deadline: timedelta, now: Clock = utc_now) -> int:
    """Fail abandoned operations, delete terminal ones and recorded sum refusals past the
    published retention, and emit the three counts. A failed refusal delete is logged, its
    count emitted as `None` beside the other two, and returned as one failure."""
    failed = fail_abandoned_operations(store=store, deadline=deadline, now=now)
    deleted = delete_terminal_operations(store=store, older_than=WORKING_TIER_RETENTION, now=now)
    refusals: int | None = None
    try:
        refusals = delete_aged_sum_refusals(store=store, older_than=WORKING_TIER_RETENTION, now=now)
    except DatasetsStoreUnavailable as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="age-operations",
            step="delete_aged_sum_refusals",
            error=str(exc),
        )
    emit(
        "datasets_operations_aged",
        failed_abandoned_operations=failed,
        deleted_operations=deleted,
        deleted_sum_refusals=refusals,
    )
    return 0 if refusals is not None else 1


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
of any kind in `dfo_platform.caller.CALLER_KEY_PREFIXES` (an address's `ip:` key, a vouched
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
    """Run `SETTLE_STATEMENTS` in one transaction, emit the pin references holding a raw
    secret, the version rows holding no facts and the version rows whose output profile still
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
    only while `working_objects`, the working bucket's object names, holds its object."""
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
    object names, still holds, which a read renews (`doors.files._renew`)."""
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
    reader = LiveSnapshotReader(store=store)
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
    first. A version whose canonical copies are all gone holds no frame a read decodes, so it
    is left out. The working bucket's listing (`objects`) is read only when a version's copies
    are all past retention."""
    reader = LiveSnapshotReader(store=store)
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
    would count its StatVars from its stored frame, in order: one whose trace counts no
    observations, that records no StatVars (`datasets.version_stat_vars`), and whose stored
    frame a read could serve, at `location` (`analysis_roots.stat_vars_frame`). `rows` are the
    rows the version records, `None` when it states none. Each version's trace is read on its
    own, so no more than one is held at a time."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT v.subject_id AS subject_id, v.content_version AS content_version "
            "FROM datasets.version_record v "
            "WHERE v.trace IS NOT NULL AND NOT EXISTS ("
            "SELECT 1 FROM datasets.version_stat_vars s "
            "WHERE s.subject_id = v.subject_id AND s.content_version = v.content_version) "
            "ORDER BY v.subject_id, v.content_version"
        )
    reader = LiveSnapshotReader(store=store)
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
    canonical frame the first of `copies` whose object reads holds. The frame's rows are read
    from its Parquet footer first, and a frame past `max_rows`, the most rows a decode within
    the job's budget holds (`_job_decode_rows`), is refused before any cell is decoded.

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
    ledger (`_job_budget_bytes`), as a render that folds none holds them
    (`config.stored_render_rows_fitting`)."""
    return stored_render_rows_fitting(budget, folds=False, fold_max_rows=0)


def _job_budget_bytes() -> int:
    """The budget of the one-holder ledger a maintenance job sizes from its own memory, as
    `render-ahead` and the operations worker build it
    (`config.DatasetsBuildSettings.single_holder_bytes`): the most one serial holder holds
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
    hashless: int,
    unhashable: int,
    stat_vars_unrecorded: int,
    stat_vars_unreadable: int,
) -> None:
    """Emit the count, the count per `Frame1Exposure` and the size distribution of the frame1
    copies a run would convert, `planned` holding each one's exposure and recorded size, the
    count of `unconvertible` versions it would leave unconverted, of `hashless` versions it would hash and not convert and of `unhashable` ones it would
    leave unread, and the count of versions whose StatVars it would read and record
    (`stat_vars_unrecorded`) and would leave unread (`stat_vars_unreadable`)."""
    sizes = sorted(size for _, size in planned)
    emit(
        "datasets_frame1_backfill_planned",
        versions=len(sizes),
        **_exposure_counts(exposure for exposure, _ in planned),
        unconvertible=unconvertible,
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
    """Why a run cannot hash a version recording no frame hash (`_unhashable`) or record the
    StatVars of a version recording none (`_stat_vars_unreadable`)."""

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
    """The rows the version's record states its frame holds, `None` when it states none."""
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
    """Emit one `WARNING` `event` line naming a version no run can hash or record StatVars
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
    not (`_unconvertible`), one `datasets_frame1_backfill_hashless` `ERROR` line per
    other version a run would hash (`_hashless_frames`) and can, one
    `datasets_frame1_backfill_unhashable` `WARNING` line per such version it cannot, naming why
    (`_unhashable`), the StatVars lines (`_verify_stat_vars`), and one
    `datasets_frame1_backfill_verified` line with the count of the first in all and per
    `Frame1Exposure`, of the unconvertible ones as `unconvertible`, of the second as
    `hashless`, of the third as `unhashable`, and of the versions whose StatVars a run can and
    cannot record as `stat_vars_unrecorded` and `stat_vars_unreadable`. Return the count of the
    versions a run can convert, hash or record StatVars for, and of the unconvertible ones: no
    read can serve an unconvertible version once the decode cap applies, so it fails the
    verify until it is repaired by hand. No run changes the unhashable and unreadable ones, and
    a read still serves them, so they never fail it."""
    exposures: list[Frame1Exposure] = []
    exposed: set[tuple[str, str]] = set()
    unconvertible = 0
    objects = _bucket_listings(artifact_store)
    for subject_id, content_version, exposure, location in _frame1_exposures(
        store, now=now, objects=objects
    ):
        if _unconvertible(location, budget=budget):
            unconvertible += 1
            _emit_unconvertible(subject_id, content_version, exposure, location, budget=budget)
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
    reader = LiveSnapshotReader(store=store)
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
    """Why a run cannot record the StatVars of the version whose stored frame is at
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
    StatVars a run would record (`_stat_vars_unrecorded`) and can, and one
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
    holds has another digest than the frame's own frame1 bytes.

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
    convert or leave unconvertible (`_unconvertible`), hash or leave unhashable
    (`_unhashable`), and record StatVars for or leave unreadable (`_stat_vars_unreadable`), as
    the verify does, on one listing of each bucket."""
    objects = _bucket_listings(artifact_store)
    exposures = list(_frame1_exposures(store, now=now, objects=objects))
    planned = [exposed for exposed in exposures if not _unconvertible(exposed[3], budget=budget)]
    reader = LiveSnapshotReader(store=store)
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
        unconvertible=len(exposures) - len(planned),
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
    version's `frame_sha256` when the version holds none. A version that fails, its document
    unreadable included, emits `datasets_frame1_backfill_failed` naming it, and the run goes on
    to the next. Each version commits on its own, so a run cut short resumes from the versions
    still unconverted. Each document's decode is priced from its recorded size
    (`pricing.frame1_decode_bytes`) before it is read, against `budget_bytes`, the budget of
    the job's one-holder ledger (`_job_budget_bytes` unless given), so a document past the
    serving decode cap converts while its decode fits the job's memory. A document past the
    budget is left unread with the verify's `ERROR` `datasets_frame1_backfill_unconvertible`
    line, counted `unconvertible` and returned with the failures, since no run converts it and
    no read serves it.

    It then records the frame hash of every version still recording none whose canonical frame
    a read could serve (`_hashless_frames`), a version converted before conversions recorded
    it among them, read from its canonical frame within `max_rows`, the rows a decode within
    the budget holds (`_job_decode_rows`) unless given (`_canonical_frame_sha256`), with the same guard. A version the verify lists as
    unhashable (`_unhashable`) is left unread with the verify's `WARNING`
    `datasets_frame1_backfill_unhashable` line, since no run changes it. A version that fails
    emits `datasets_frame1_backfill_failed` with `step` `hash`, those of the conversion
    carrying `convert`, and `datasets_frame1_backfilled` counts the `hashed` and `unhashable`
    versions beside the `converted` and `unconvertible` ones.

    Last it records the StatVars of every version whose analysis read would count them from
    its stored frame (`_stat_vars_unrecorded`): a version whose trace counts no observations,
    with no StatVars recorded and a stored frame a read could serve. It reads that frame's
    `stat_var` column (`analysis_roots.frame_stat_vars`) and records the StatVars as the read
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
    unhashable (`unhashable`), and of the versions whose StatVars it would read and record
    (`stat_vars_unrecorded`) and would leave unreadable (`stat_vars_unreadable`), so its counts
    are the verify's. With `verify` it writes nothing and returns the count of
    the versions a run can still convert, hash or record StatVars for (`_verify_frame1`),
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
    converted = unconvertible = failed = 0
    for subject_id, content_version, exposure, location in _frame1_exposures(
        store, now=now(), objects=_bucket_listings(artifact_store)
    ):
        digest = location.artifact_digest
        if _unconvertible(location, budget=budget):
            unconvertible += 1
            _emit_unconvertible(subject_id, content_version, exposure, location, budget=budget)
            continue
        try:
            frame = read_stored_frame(
                artifact_store.get(artifact_digest=digest, tier=Tier(location.tier)),
                media_type=FRAME1_MEDIA_TYPE,
                digest=digest,
            )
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
    reader = LiveSnapshotReader(store=store)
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
    """Record the StatVars of every version `_stat_vars_unrecorded` names, read from its
    stored frame (`analysis_roots.frame_stat_vars`), and return how many it recorded, how many
    it left unread and how many failed. A version whose StatVars the verify lists as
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
    holds transient, the artifact inventory's lookup failing in the store
    (`ArtifactInventoryError`, which wraps only a store failure), and the artifact store's
    transport failing, timing out or answering 429 or 5xx. Anything else, such as an object
    whose bytes no longer hash to its digest, is permanent."""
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
    holds no description record, or one that fails validation, those that collapse no other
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
    artifact store failure raises, so a passing outage never reads as data no longer held."""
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
    """The series figures of the per-series `statistics` list a body stored before the series
    statistics artifact existed, or `None` when the body holds no such list."""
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
    holds it."""
    location = stored_frame_location(servable)
    data = _held_bytes(artifact_store, location)
    if location is None or data is None:
        return None
    return read_stored_frame(data, media_type=location.media_type, digest=location.artifact_digest)


def run_backfill_continuations(*, store: DatasetStore, deadline: datetime, now: Clock) -> None:
    """Fill `continuations` on every published frame's version row holding none, oldest
    first, starting none once `deadline` has passed, and emit the counts.

    Each version's continuations derive as its publish derives them
    (`lineage_continuations.derived_continuations`): from the versions its record's `retrieve`
    steps name, else from those its stored lineage lists. An older version is filled before the
    versions computed from it, which then take its entries as stored. The update holds the row
    to `continuations IS NULL`, so a second run, or a row a publish filled meanwhile, changes
    nothing. A version that fails is logged with its traceback and tried again on the next run.
    """
    reader = LiveSnapshotReader(store=store)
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
            # One version that fails is skipped; the run carries on with the others.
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
    """Write a backfilled description record for every version holding none, starting none
    once `budget` has passed, emit the counts, and return the number of versions that failed
    transiently when it read none, else 0.

    A version fails transiently when a later run can get past its failure (`_clears_on_retry`):
    the store or the artifact store unreachable, timing out or overloaded. Every other failure
    is permanent: building its record raises, or a stored row or object it reads is damaged.
    Each failure is logged with its traceback, and the
    version is skipped and tried again on the next run. Only a run that read no version and
    met a transient failure exits non-zero, so an outage fails it and versions that can never be
    described do not. A collapse whose base holds no record, as when the base failed earlier in
    the run, is logged with both content versions and counted as a permanent failure, so a
    later run derives it from the base's record."""
    reader = LiveSnapshotReader(store=store)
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
            # One version that fails is skipped; the run carries on so every other version is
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
    """Whether the version `state` holds sums its definition's variables, as a backfilled
    record states it: a published frame always, a derived version as the frames that serve it
    read its own frame (`recorded_rendering.own_frame_mode`), and one whose record cannot say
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
    base holds no record."""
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
    dimension does not hold, emit one line per record with its title before and after, and
    the counts, and return how many records failed.

    A record is selected when a slot of its version's stored definition is bound to a set of
    two or more codes, the record holds that slot's dimension, and the dimension holds neither
    `within` nor `within_set` (`description_record.unrecorded_sets`), which marks a record written before
    sets were recorded. The set is read from the definition as a mint reads it, and each title
    is the one a mint composes (`version_descriptions.mint_title`), over today's code index and
    the labels the record holds. Without `apply` the run writes nothing. With it each record
    is filled through `description_store.fill_late_fields`, with basis `backfill`, and a
    record holding a title composed at mint (`evidence.title`) takes the new one with it. A
    filled record holds its set, so a second run selects nothing. A record of a later schema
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
                                f"variables.dimensions.{position}.within_set": refs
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
                        # A concurrent filler won; its run reports the record.
                        continue
                    filled += 1
            except Exception as exc:
                # One record that fails is skipped and the run carries on with the others.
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
    """The title a mint composes for `record`, in the labels it holds and `code_index`."""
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
    """Revise each card whose head revision carries a description and is composed from a record
    `run_backfill_within_sets` filled a set in, or with `every` each card whose head carries a
    description, emit one line per card and the counts, and return how many cards failed.

    Without `every`, a card is selected when its head revision carries a description and the record of the
    version its frame names, or of an input that record names
    (`presentation_store.frame_store.input_versions`), holds a `within_set` late field with
    basis `backfill`. These are the records the frame store composes its description from. Selection
    reads no time, since a Presentation instance that cached a record before the fill keeps
    composing from it until it restarts, so a card written after the fill can still carry the
    old words. Each is revised through `assembler.pipeline.remint_component`, an owner's revise
    with an empty patch. Without `apply` the revision is minted and not appended. A card whose
    revision is unchanged in everything a reader sees is a no-op, logged as
    `presentation_card_remint_unchanged`, so a card already worded from today's records,
    including one this task revised, stays selected and writes nothing. `every` selects each
    described head without reading a record, for a run after the composer's words change
    (`description.vocabulary.COMPOSER_VERSION`), and relies on that no-op for the cards the
    change leaves as they were. Heads are read a page at a time (`described_heads`).
    """
    # Presentation is another surface's store, so its modules load for this task alone.
    from assembler.pipeline import remint_component
    from assembler.pipeline.write import changed_members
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
            # One card that fails is skipped and the run carries on with the others.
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
    carries."""
    description = cast("Mapping[str, Any]", payload.get("description") or {})
    measure = (description.get("about") or {}).get("measure") or {}
    return {
        "title": description.get("title"),
        "cite": (description.get("cite") or {}).get("text"),
        "measure": measure.get("label"),
    }


def _remint_card_descriptions(apply: bool, every: bool) -> int:
    # Presentation is another surface's store, so its modules load for this task alone.
    from assembler.catalogue import BakedReleaseRegistry
    from datasets_api.description_store import LiveDescriptionStore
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
        # description reads, so each borrow has its own `close_shared_pool()` below.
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
    """What `run_backfill_frame_summed` found for one derived version holding no
    `frame_summed`. `SUMMED` and `CUT` are set on the row; every other outcome leaves it NULL."""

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
    holding no `frame_summed`, past `after` in key order."""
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
    """Whether the frame hashing to `frame_sha256` is derived `version`'s own: the hash it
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
    otherwise since the mint cuts as it did then. The collapse reads `code_index`.

    A cut folds nothing, so the cut is matched whatever the base holds. The collapse folds
    beside the whole base frame, and the job's ledger prices one frame of up to `fold_max_rows`
    rows, its fold ceiling: a base whose rows, the more of `recorded_rows`, its record's count,
    and its decoded rows, pass the ceiling is tried for no collapse (`PAST_FOLD_CEILING`) and
    logs one `datasets_frame_summed_past_fold_ceiling` line. Measured locally, the collapse of
    a 2,000,000-row base cut to 1,999,500 rows, one group a row, peaks at 2,126 to 2,167 MiB
    above idle, within the 3,358 MiB `single_holder_bytes` holds at the defaults."""
    # Only a dataset version names a base.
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
            )
        except RollupNotSummableError:
            # Under `code_index` the groupby does not sum this frame.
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
    outcome, `None` for a row no longer recorded. The base frame is decoded whole: within the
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
    """Set `frame_summed` on every derived version row holding none whose frame hash a re-cut
    of its base frame, or a collapse of that cut, reproduces, emit the count of each
    `FrameSummedOutcome`, and return the number of versions that failed.

    Rows are read `FRAME_SUMMED_PAGE` at a time in key order. The update holds the row to
    `frame_summed IS NULL`, so a second run, or a row the previous image left, changes no value
    already set. A version that fails is logged with its traceback and left NULL. A version
    whose cut does not match, and whose base frame, by its recorded count or its decoded rows,
    holds more than `fold_max_rows` rows, the job's fold ceiling, is tried for no collapse,
    logged and left NULL (`PAST_FOLD_CEILING`)."""
    reader = LiveSnapshotReader(store=store)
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
                # A version that fails is skipped and the run carries on with the others.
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
    """What `run_backfill_party_kind_coverage` found for one version row holding an output
    profile."""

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
    """`(subject_id, content_version)` of up to `PARTY_KIND_PAGE` version rows holding an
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
    `immutable_body`, `None` for a row no longer recorded or holding no profile."""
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
    still holds the profile it was counted from. The update compares the stored profile with
    it, so a profile any writer changed meanwhile stays. The write takes the version's link
    lock (`version_store.lock_version_links`), as the coverage fill does, and sets the body's
    `output_profile` key alone, so it keeps every other writer's change to the body. Both
    copies are compared, as `warning_backfill` compares its two, and a row whose copies
    differ is refused (`PartyKindOutcome.COPIES_DIFFER`). A new entry takes its place by the
    profile's own role columns. `None` for a row no longer recorded."""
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

    Rows are read `PARTY_KIND_PAGE` at a time in key order. A row already holding the count is
    left alone, so a second run changes nothing. A version that fails is logged with its
    traceback and left as it is, and one whose copies differ is logged at `ERROR`
    (`datasets_party_kind_backfill_copies_differ`) and left as it is."""
    reader = LiveSnapshotReader(store=store)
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
                # A version that fails is skipped and the run carries on with the others.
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


def stored_recipe_pairs(store: DatasetStore) -> list[tuple[str, str]]:
    """`(spec_id, content_version)` of every frame holding a recipe, oldest recipe first."""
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
        snapshot_reader=LiveSnapshotReader(store=store),
        artifact_store=artifact_store,
        recipes=LiveRecipeStore(store=store),
        now=now,
        frame1_max_bytes=frame1_max_bytes,
    )


def _frame_permit(budget: int) -> Callable[[], Reservation]:
    """The reservation a maintenance run holds in each phase of one recipe that holds frames,
    reading and writing no record under it (`recipe_replay.replay_recipe`,
    `recipe_golden.record_case`): the whole of a ledger of the task's own that admits one
    holder, `budget` bytes (`_job_budget_bytes`, `pricing.serial`). The task replays one
    recipe at a time, so the reservation never waits and bounds no memory: the task holds one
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
        except FrameUnavailable:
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
    """Why `normalise-recipes` leaves a recipe it would rewrite as it is."""

    # The stored hashes differ from those the analysis route computes from the stored recipe,
    # as for a tree whose frames different engine builds computed.
    UNREPRODUCIBLE = "unreproducible"
    # Another frame's recipe holds the replay key the rewritten recipe computes.
    REPLAY_KEY_HELD = "replay_key_held"
    # A pin of a constant-price unit without its basis whose roots give no basis or several, or
    # a root whose stored version cannot tell (`_root_bases`).
    BASIS_UNDETERMINED = "basis_undetermined"


class BasisCause(StrEnum):
    """Why a pin's roots give it no one deflation basis (`RecipeSkip.BASIS_UNDETERMINED`)."""

    # A root's version, or the base version of a derived one, is not held as a mint's.
    ROOT_UNREAD = "root_unread"
    # A root asks constant prices and stores no per-series conversion record.
    NO_SERIES_RECORD = "no_series_record"
    # A root's series record names a recipe this build lacks.
    UNKNOWN_RECIPE = "unknown_recipe"
    # A root's series declares no single deflator role of its recipe.
    NO_SINGLE_DEFLATOR_ROLE = "no_single_deflator_role"
    # No root converted at constant prices.
    NO_BASIS = "no_basis"
    # The roots deflated on more than one basis.
    SEVERAL_BASES = "several_bases"


def _recipe_hashes(recipe: Mapping[str, Any]) -> tuple[str, str]:
    """The `normal_form_hash` and `replay_key` of `recipe`, computed as the analysis route
    computes them for the frame it runs (`datasets_api.analysis._recipe_hashes`)."""
    roots = recipe["roots"]
    normal_hash = normal_form_hash(normal_form(recipe["tree"], roots))
    key = replay_key(
        normal_form_hash=normal_hash,
        root_datasets=[
            root_identity(root["dataset"], enrichment_stamp=root.get("enrichment_stamp"))
            for root in roots
        ],
        execution_identities=[recipe["execution_identity"]],
    )
    return normal_hash, key


def _with_sorted_options(recipe: Mapping[str, Any]) -> dict[str, Any] | None:
    """`recipe` with each root's `options.columns` sorted and listed once and its
    `options.groupby.by` sorted, as `analysis_roots.mint_options` writes them, or `None` when
    every root's already are."""
    roots: list[Mapping[str, Any]] = []
    for root in recipe["roots"]:
        options = dict(root.get("options", {}))
        if (columns := options.get("columns")) is not None:
            options["columns"] = sorted(set(columns))
        if (groupby := options.get("groupby")) is not None:
            options["groupby"] = {**groupby, "by": sorted(groupby["by"])}
        if options != root.get("options", {}):
            root = {**root, "options": options}
        roots.append(root)
    if roots == recipe["roots"]:
        return None
    return {**recipe, "roots": roots}


def run_normalise_recipes(
    *, datasets: DatasetStore, presentation: DatasetStore, dry_run: bool = False
) -> int:
    """Rewrite every stored recipe that lists its root columns or `groupby.by` out of order,
    or pins a constant-price unit without its deflation basis (`_normalised_recipe`),
    recompute its two hashes, and move the card revisions drawing its frame to the new
    `normal_form_hash`.
    Return how many recipes it skipped (`RecipeSkip`).

    Each recipe takes one outcome, so the summary's `normalised`, `unchanged` and skip counts
    add up to its `recipes`. A recipe whose sort is unreproducible or whose new replay key
    another recipe row holds is left whole under that reason, its line naming any undetermined
    pin too. One whose pin alone is undetermined is `basis_undetermined`, and its sort is
    written under the replay key its line names.

    The revisions move first, in the Presentation database, then the recipe row, in the
    Datasets one, so a run stopped between the two leaves the recipe to the next run. With
    `dry_run` it counts and changes nothing."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from presentation_store.store import rehash_derived_rendering

    with datasets.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version, normal_form_hash, replay_key, recipe "
            "FROM datasets.frame_recipe ORDER BY recorded_at, subject_id, content_version"
        )
    snapshots = LiveSnapshotReader(store=datasets)
    root_bases = cache(partial(_root_bases, snapshots))
    normalised = unchanged = revisions = 0
    skipped: dict[RecipeSkip, int] = dict.fromkeys(RecipeSkip, 0)
    for row in rows:
        spec_id, content_version = str(row["subject_id"]), str(row["content_version"])
        stored = cast(Mapping[str, Any], row["recipe"])
        old_hash, old_key = str(row["normal_form_hash"]), str(row["replay_key"])
        new_key: str | None = None
        skip: RecipeSkip | None = None
        rewritten, undetermined = _normalised_recipe(stored, root_bases=root_bases)
        if rewritten is not None:
            new_hash, new_key = _recipe_hashes(rewritten)
            if _recipe_hashes(stored) != (old_hash, old_key):
                skip = RecipeSkip.UNREPRODUCIBLE
            else:
                with datasets.transaction() as tx:
                    holder = tx.fetch_one(
                        "SELECT subject_id, content_version FROM datasets.frame_recipe "
                        "WHERE replay_key = %s AND superseded_at IS NULL "
                        "AND NOT (subject_id = %s AND content_version = %s)",
                        (new_key, spec_id, content_version),
                    )
                if holder is not None:
                    skip = RecipeSkip.REPLAY_KEY_HELD
        # A recipe takes one outcome. A sort it cannot take leaves it whole. Otherwise an
        # undetermined pin is its outcome, and the run writes its sort too.
        if skip is None and undetermined is not None:
            skip = RecipeSkip.BASIS_UNDETERMINED
        if skip is not None:
            skipped[skip] += 1
            emit(
                "datasets_recipe_normalise_skipped",
                severity="WARNING",
                spec_id=spec_id,
                content_version=content_version,
                reason=skip.value,
                replay_key=new_key,
                **(
                    {}
                    if undetermined is None
                    else {
                        "parameter": undetermined.parameter,
                        "roots": [f"{root}@{version}" for root, version in undetermined.roots],
                        "cause": undetermined.cause.value,
                    }
                ),
            )
            if skip is not RecipeSkip.BASIS_UNDETERMINED:
                continue
        if rewritten is None:
            if skip is None:
                unchanged += 1
            continue
        if skip is None:
            normalised += 1
        revisions += rehash_derived_rendering(
            presentation,
            spec_id=spec_id,
            content_version=content_version,
            old_hash=old_hash,
            new_hash=new_hash,
            dry_run=dry_run,
        )
        if dry_run:
            continue
        with datasets.transaction() as tx:
            tx.execute(
                "UPDATE datasets.frame_recipe "
                "SET normal_form_hash = %s, replay_key = %s, recipe = %s "
                "WHERE subject_id = %s AND content_version = %s AND replay_key = %s",
                (
                    new_hash,
                    new_key,
                    {**rewritten, "normal_form_hash": new_hash, "replay_key": new_key},
                    spec_id,
                    content_version,
                    old_key,
                ),
            )
    emit(
        "datasets_recipes_normalised",
        severity="WARNING" if any(skipped.values()) else "INFO",
        dry_run=dry_run,
        recipes=len(rows),
        normalised=normalised,
        unchanged=unchanged,
        revisions=revisions,
        **{reason.value: count for reason, count in skipped.items()},
    )
    return sum(skipped.values())


def _normalise_recipes(dry_run: bool) -> int:
    # Presentation is another surface's store, so its modules load for this task alone.
    from presentation_store import provider as presentation_provider

    datasets = LiveDatasetStore(connections=shared_pool())
    try:
        presentation = LiveDatasetStore(connections=presentation_provider.shared_pool())
        try:
            skipped = run_normalise_recipes(
                datasets=datasets, presentation=presentation, dry_run=dry_run
            )
        finally:
            presentation_provider.close_shared_pool()
    finally:
        close_shared_pool()
    return 1 if skipped else 0


type _RootBases = Callable[[str, str], frozenset[DeflationBasis] | BasisCause]
"""The bases a root version's constant-price conversion deflated on (`_root_bases`), by its
`spec_id` and `content_version`, or why its stored version cannot tell."""


class _BasisUndetermined(Exception):
    """A pin of a constant-price unit without its basis, on op-spec parameter `parameter`,
    whose roots give no basis or several. `roots` holds the `(spec_id, content_version)` of the
    one root whose version cannot tell, or of every root feeding the pin, and `cause` says
    why."""

    def __init__(
        self, *, parameter: str, roots: Sequence[tuple[str, str]], cause: BasisCause
    ) -> None:
        super().__init__(parameter, cause)
        self.parameter = parameter
        self.roots = tuple(roots)
        self.cause = cause


def _normalised_recipe(
    recipe: Mapping[str, Any], *, root_bases: _RootBases
) -> tuple[dict[str, Any] | None, _BasisUndetermined | None]:
    """`recipe` with its root options sorted (`_with_sorted_options`) and each pin of a
    constant-price unit without its basis given its roots' basis (`_basis_pinned`), or `None`
    when neither changes it, and the pin whose roots give no basis or several. Each rewrite
    applies on its own, so a recipe whose pins stay as they are takes the sort."""
    sorted_recipe = _with_sorted_options(recipe)
    rewritten = dict(recipe) if sorted_recipe is None else sorted_recipe
    try:
        tree = _basis_pinned(rewritten["tree"], roots=rewritten["roots"], root_bases=root_bases)
    except _BasisUndetermined as undetermined:
        return sorted_recipe, undetermined
    if tree is rewritten["tree"]:
        return sorted_recipe, None
    return {**rewritten, "tree": tree}, None


# The frame slot whose roots feed each op-spec parameter that pins a unit
# (`dfo_analysis_engine.op_spec.PinnedUnit`), `None` for every slot. A slot left unset falls
# back to `frame_ref`, which is then a second slice of the same frame.
_PIN_SLOTS: Mapping[str, str | None] = {
    "unit": None,
    "left_unit": "frame_ref",
    "right_unit": "right_frame_ref",
    "numerator_unit": "frame_ref",
    "denominator_unit": "denominator_frame_ref",
}


def _basis_pinned(
    node: Mapping[str, Any], *, roots: Sequence[Mapping[str, Any]], root_bases: _RootBases
) -> Mapping[str, Any]:
    """`node` with each op-spec pin of a constant-price unit without its basis given the basis
    of the roots feeding that parameter (`_PIN_SLOTS`), on every constant-price side without
    one. `node` itself when no pin under it lacks a basis.

    Raises:
        _BasisUndetermined: a pin's roots give no basis or several."""
    if "root" in node:
        return node
    inputs = {
        slot: _basis_pinned(child, roots=roots, root_bases=root_bases)
        for slot, child in node["inputs"].items()
    }
    parameters = node["op_spec"]["parameters"]
    pinned: dict[str, object] = {}
    for name in _PIN_SLOTS.keys() & parameters.keys():
        pin = unit_cell_from_json(parameters[name])
        if pin is None or not _constant_without_basis(pin):
            continue
        slot = _PIN_SLOTS[name]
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
        for root in fed_roots:
            found = root_bases(*root)
            if isinstance(found, BasisCause):
                raise _BasisUndetermined(parameter=name, roots=(root,), cause=found)
            bases |= found
        if len(bases) != 1:
            raise _BasisUndetermined(
                parameter=name,
                roots=fed_roots,
                cause=BasisCause.SEVERAL_BASES if bases else BasisCause.NO_BASIS,
            )
        pinned[name] = unit_cell_to_json(_with_basis(pin, bases.pop()))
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


def _constant_without_basis(cell: UnitCell) -> bool:
    """Whether `cell`, or a side of it when composed, is a converted unit at constant prices
    that names no deflation basis."""
    sides = (cell.numerator, cell.denominator) if isinstance(cell, ComposedUnit) else (cell,)
    return any(_side_without_basis(side) for side in sides)


def _side_without_basis(side: object) -> bool:
    return (
        isinstance(side, UnitRequest) and side.prices == "constant" and side.deflation_basis is None
    )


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
    if isinstance(side, UnitRequest) and _side_without_basis(side):
        return replace(side, deflation_basis=basis)
    return side


def _root_bases(
    snapshots: LiveSnapshotReader, spec_id: str, content_version: str
) -> frozenset[DeflationBasis] | BasisCause:
    """The bases the root version `spec_id`, `content_version` deflated its series on at
    constant prices, from the recipe and declared roles its version stores per series
    (`stored_series_conversions`), as the conversion labels each converted cell
    (`materialise.recipes.deflation_basis`). A derived version reads its base's. Empty for a
    version whose definition asks no constant prices. The `BasisCause` when the version is not
    held, stores no series record, names a recipe this build lacks, or holds a series whose
    declared roles give no single deflator role."""
    version = snapshots.read_version(spec_id, content_version)
    if version is not None and version.base_content_version is not None:
        version = snapshots.read_version(spec_id, version.base_content_version)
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
        help="sort root columns and name pinned units' deflation basis, moving cards to the new hash",
    )
    normalise.add_argument("--dry-run", action="store_true")
    normalise.set_defaults(run=_normalise_recipes)
    tasks.add_parser(
        "render-ahead",
        help="render from each dataset's head the sums and cuts analysis roots read recently",
    ).set_defaults(run=_render_ahead)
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
