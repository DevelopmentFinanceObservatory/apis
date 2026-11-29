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
`operation_retention_days`, and writes one `datasets_operations_aged` line with both counts. It
reads the runtime database settings and `DATASETS_OPERATION_DEADLINE_SECONDS`, whose default is
the API's own.

`backfill-frame1` runs once per environment. For every version linking a pinned frame1 document
and no pinned canonical frame, it reads the document's frame (`store_errors.read_stored_frame`),
stores it as the canonical frame, checks the stored frame reads back as the same frame, copies
it to the pinned tier
and, in one transaction, links it under `render.CANONICAL_FRAME_RENDERING` and copies every
`artifact_reference` row the frame1 held under the version to it, so the sweep counts the
canonical frame referenced exactly as the frame1 was. A second run finds nothing to convert. It
writes one `datasets_frame1_backfill_failed` line per version it cannot convert and one
`datasets_frame1_backfilled` line with the converted and failed counts, exits 1 when any version
failed, and reads the settings `sweep` reads.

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
and nothing is published, pinned or recorded. It writes one JSON line per recipe that is not
equal to `PATH` (default `recipe-diff.jsonl`), each `{spec_id, content_version, family, outcome,
stored, computed, detail}`, and one `datasets_recipes_diffed` line holding the count of each
outcome (`equal`, `differs`, `roots_unreadable`, `over_ceiling`, `frame_unreadable`, as
`recipe_replay` defines them) per family (`compare`,
`sum_of`, `other`) and in total. It exits 1 when any recipe differs, with that line at `ERROR`
severity. It reads the settings `sweep` reads.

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

`normalise-recipes [--dry-run]` runs by hand, once after the website's share migration job,
once per environment after the services move to an image whose converted unit keys name their
deflation basis (`materialise.unit_cells.unit_key_text`), and around the data-mcp release that
replays recorded root options as they are, with `--dry-run` first each time
(`deploy/README.md` gives the runs). It rewrites each recipe in `datasets.frame_recipe`, superseded or not,
in four ways, and marks the roots whose recorded options may be another request's.

Before it rewrites a root's options, it judges each root copied from a data-mcp mint record
that carries no `RENDERING_SHARED`, from the options as stored, and writes the decision on it
when the recipe's roots are, after the run's write, the root rewrite's fixed point: a recipe
skipped with roots still to rewrite takes no marks and counts in `unmarked_recipes`, and is
judged in the run that migrates its roots. The decision is
true on a root `_rendering_shared` finds and false on any other mint-record copy, a root whose
version's definition pins one StatVar among them, since every version of its spec holds that
StatVar alone. A root that
carries the member is not judged again, so a second run keeps the first's decision. A marked
root is a mint-record copy (it carries `stat_var_count`) whose count is not two or more, whose dataset version is raw and holds fewer than two contributing StatVars by its trace
(`analysis_roots.recorded_contributors`) or cannot be read, and whose frame pair does not name
its groupby (`_names_its_groupby`). Before data-mcp named a groupby in a pair, a summed and an
unsummed request over a version one StatVar contributes to reached one pair, and the recipe
copied the first request's record; data-mcp's replay refuses a marked root once its version's
renderings differ, and refuses every root marked true, so the dry run counts the recipes
rewritten or already canonical that hold one after the run (`frozen_recipes`), the cards whose
latest revision draws them (`frozen_cards`) and every revision drawing them
(`frozen_revisions`), and the same for skipped recipes that take their marks
(`frozen_skipped_recipes`, `frozen_skipped_cards`, `frozen_skipped_revisions`). A root
the runner recorded states its rendering and is never judged. A root of neither shape, with no
`stat_var_count` and members beyond those the runner writes, stops a real run before it writes
unless `--allow-unshaped` is given, and so does a recipe whose anchor hoist moves its
period roots (`periods_moved`), unless `--allow-moved-periods` is given. Both stops count the
rows the run would rewrite, live or superseded; the rows it leaves as they are count in
`unshaped_roots_skipped` and `periods_moved_skipped`. A
version whose trace counts no observations marks its roots: only its stored frame, which the
task does not read, names its contributors, and marking is the safe direction. The mark
describes the root's reading, which the normal form does not read, so it moves no hash.

It rewrites a root's request and leaves its reading as stored. The request is its `options`,
which the normal form reads with the dataset's `spec_id` and which a refresh mints from. The
reading is the `dataset` version, `frame`, any `enrichment_stamp` and `artifact_digest`: the
file the stored frame was computed from, which only a mint reads again. Its `scope` stays too.
A root whose `options.columns` hold the legacy `kind` token, which the mint door refuses as
`column_unknown`, gets the party kind, class and whole columns in its place when the roles its
version's stored coverage holds include a flow party role, a role on a flow axis as the mint
door reads it (`materialise.enrichment.is_party_role`), `origin` and `destination` among them,
and none otherwise. A flow root copied from a data-mcp mint record (it carries
`stat_var_count`), one whose version holds such a role, gets the request data-mcp's former
replay sent for it (`data_mcp.frame_materialisation.replayed_mint_options`),
since data-mcp replays recorded root options as they are: a root recorded with no
columns, with a kind token, or with the `{role}_type` column of a flow party role keeps its
other columns and gains the type column of each flow party role its version holds and the
three kind columns, and a party-totals cut asking for kinds alone reads the three kind
columns. That replay added the `financingProvider_type` and `financingRecipient_type` columns
whatever the version held, so a version holding one side refused the other side's as
`column_unknown`; the task adds the sides the version holds. Without the kind columns the
runner's pooling verbs refuse `place_levels_mixed`. A flow request that already holds those
columns, or names none of those tokens, stays as recorded, since rewriting a request that
replays would move its recipe's normal form. A root on any other version keeps its columns,
`kind` aside. A root whose version cannot say its roles is rewritten as any other root when
its rewrite is the same on every role set it may hold: no flow side, or any of the flow party
roles the mint door admits, the axis labels and every graph role the spec kit places on an
axis. A root whose rewrite depends on any of them is skipped. Each root's options are then
written as the analysis route writes a request (`analysis_roots.mint_options`
of `analysis.RootRendering.of_options`): columns sorted, listed once and dropped when empty,
and `groupby.by` sorted. Options the route's request cannot say, a member outside
`analysis.ROOT_MINT_OPTIONS`, a file other than the frame-layout Parquet file or a rendering
`RootRendering` refuses, keep their other members, their columns sorted and listed once and
their `groupby.by` sorted, unless the `kind` or flow rewrite changes the root's columns, when
the recipe is skipped.

Every tree is rewritten to the canonical form the analysis route stores
(`recipe_store.canonical_recipe`): its `anchor_roots` on its top node alone, each
`{"frame", "root"}`, and its roots numbered as the route numbers them. A top node naming
`anchor_roots` keeps them. Otherwise the top node takes, along each rolling path, the anchor
roots of the nearest node below it that names them, else that path's rolling roots
(`dfo_analysis_engine.rolling.anchor_roots_of`), and every inner `anchor_roots` is removed. A
rolling tree naming none thus gets its rolling roots, as the route stores a request whose
`anchor_roots` name those roots, which is how data-mcp calls every rolling step. A tree over a
derived root the route stored with that root's anchor roots on its node is hoisted
(`anchors_hoisted`), and where the roots its period is taken over change from the union the
engine read before (`periods_moved`), the stored frame was computed under another period. The
route places anchors by the same function, so the request run after the task stores the
rewritten recipe. Until then, and for a recipe the task skips, the route accepts the row as
stored (`recipe_store.names_same_recipe`). Without the rewrite a replay's request names
another normal form under the same frame pair, which the route refuses. A unit an op-spec pins
in `unit`, `left_unit`, `right_unit`, `numerator_unit` or `denominator_unit`
(`dfo_analysis_engine.op_spec.PinnedUnit`) with a constant-price side and no basis gets the
basis of the roots feeding that parameter: `left_unit` and `numerator_unit` the roots under
`frame_ref`, `right_unit` those under `right_frame_ref`, `denominator_unit` those under
`denominator_frame_ref`, each of the last two the roots under `frame_ref` when its slot is
unset, and `unit` every root under the op-spec. Each side of a composed unit takes that basis.
A root's basis is the one its mint deflated each series on, from the recipe and declared roles
its version stores per series (`datasets_api.manifest.stored_series_conversions`,
`materialise.recipes.deflation_basis`), and a root whose definition asks no constant prices
adds none. Such a pin equals no rebuilt root's cell, so without the basis the recipe refuses
`unit_not_present` and its frame stops refreshing.

For each recipe it changes, it recomputes `normal_form_hash` and `replay_key` as the analysis
route does, moves the card revisions drawing that frame from the old hash to the new one in the
Presentation database (`presentation_store.store.rehash_derived_rendering`) when the hash
moves, then rewrites the recipe row. The `rendering_shared` marks move no hash, so they are
written apart from these rewrites: a recipe skipped for its rewrite still takes its marks under
its stored hashes, and a recipe its marks alone change counts as `unchanged`. Each database commits on its own, revisions first, so a run stopped between them
leaves the recipe to the next run. A recipe it would change is checked first against its stored
hashes, and, when the row is live, its new replay key against the other live recipe rows and
the keys the run has given earlier live recipes, in both modes. A row holding a key an earlier
live recipe of the run has moved off does not hold it, as the real run has already moved it, so
a dry run predicts the run. A superseded row is not checked and claims no key, since the key's unique index covers live
rows alone. It skips the recipe for each
reason (`RecipeSkip`) that applies: `unreproducible`, its stored hashes not reproduced by the
stored recipe; `replay_key_held`, its new replay key held by another frame's recipe or given
to an earlier recipe in the run, unless the holder is a live row the run did not rewrite that
stores the same recipe (`_stores_recipe`), as when the route, missing the old row's key,
stored the request again under its own pair: that row is rewritten and retired
(`superseded_at`), counted as `superseded`, and its cards move to the shared hash; `root_unresolved`, a root whose rewrite needs its version's
roles, for `kind` or a request data-mcp's former replay widened, that it cannot rewrite
(`RootCause`: `roles_unread` or `rendering_unparsed`); `anchor_undetermined`, a rolling tree
whose rolling roots the engine refuses (`AnchorCause`); and `basis_undetermined`, a pin whose
roots give no basis or several, or a root whose version cannot tell (`BasisCause`). It counts
the recipe under the first of them in that order and leaves it whole, except that a recipe
whose only reason is `basis_undetermined` keeps its pins and takes its other rewrites. A
real run locks each row as planned before it moves the row's cards; a row whose replay key a
concurrent writer changed since the plan is skipped as `changed_under_run`, its cards and the
key it would have freed left as they are. Each
skipped recipe gets one `datasets_recipe_normalise_skipped` line naming its `reason`, every
applicable reason in `reasons`, the `replay_key` it computes, left out when it computes none,
the `holder` of a held key, every unresolved root with its cause in `unresolved_roots`, the
`anchor_cause`, and an undetermined pin's `parameter`, `roots` and `cause`. It writes one
`datasets_recipes_normalised` line with the counts, `kind_roots`, `kind_recipes`,
`anchor_recipes`, `anchors_hoisted`, `periods_moved`, `widened_roots`, `widened_recipes`, `noncanonical_roots`, `judged_roots`
(the roots it writes the mark on), `shared_roots` (those it marks true) and `unshaped_roots` (the roots of neither record shape: no
`stat_var_count` and members beyond those the runner writes) among them, the
widened counts naming the roots and recipes a flow root's legacy request gives the flow
enrichment other than for `kind`, the last counting the roots of unchanged
recipes whose options the route's request can say but differ from it, zero when the rewrite
misses none, and exits 1 when it skipped any. `--dry-run` counts and changes nothing, and a second run changes nothing.
`diff-recipes` reports a recipe whose `kind` it rewrote as `roots_unreadable`, since its stored
frame was computed from a rendering the door has retired. Once a pin carries `deflation_basis`,
an image from before the basis refuses the recipe, since its frame grammar
knows no such member. It reads the runtime database settings of both stores.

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
and the worker's 4 GiB.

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
import re
import sys
import time
import traceback
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from enum import StrEnum
from functools import cache, partial
from itertools import permutations
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast

import pg8000.exceptions
import pyarrow as pa
import pyarrow.parquet as pq
import rfc8785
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
    Tier,
)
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
)
from dataset_store.store import LiveDatasetStore
from dataset_store.warning_formats import rewrite_old_formats
from datasets_api.admission import MaterialisePermits
from datasets_api.allowance import LiveAllowanceLedger
from datasets_api.analysis import (
    ROOT_MINT_OPTIONS,
    AnalysisTooLarge,
    FrameUnavailable,
    RootRendering,
)
from datasets_api.analysis_roots import mint_options, recorded_contributors, requests_kinds
from datasets_api.config import (
    DEFAULT_OPERATION_DEADLINE_SECONDS,
    DatasetsBuildSettings,
    DatasetsConfigError,
    DatasetsSettings,
    FoldCeilingSettings,
)
from datasets_api.current import DefinitionDeps
from datasets_api.default_enrichment import KIND_COLUMNS, coverage_roles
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
from datasets_api.lineage_continuations import derived_continuations, lineage_inputs
from datasets_api.manifest import provenance_refs_of, stored_series_conversions
from datasets_api.manifest_models import CoverageModel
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
from datasets_api.recipe_replay import (
    ReplayOutcome,
    StoredRootSource,
    replay_recipe,
)
from datasets_api.recipe_store import LiveRecipeStore, canonical_recipe, recipe_hashes
from datasets_api.reconciliation import sweep
from datasets_api.recorded_rendering import (
    derived_version_sums,
    own_frame_mode,
    recorded_mintings,
)
from datasets_api.render import (
    CANONICAL_FRAME_RENDERING,
    FrameMode,
    entity_roles,
    groupby_collapse_sha256,
    is_statistics_rendering,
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
)
from datasets_api.version_descriptions import mint_title
from datasets_api.version_store import (
    LiveVersionRecordWriter,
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
from dfo_analysis_engine.place_type import type_column
from dfo_analysis_engine.recipe import derived_nodes
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.rolling import rolling_roots
from dfo_platform.caller import CALLER_KEY_DIGEST_LENGTH, CALLER_KEY_PREFIXES
from dfo_platform.roles import AXIS_LABELS, ROLE_AXES
from dfo_platform.store_errors import extract_sqlstate, store_failure_is_permanent
from graph_release.context import bound_served_release
from graph_release.service import get_release_service
from materialise.content_version import mint_version_from_digest
from materialise.continued_series import ContinuedSeries, continued_series_of_trace
from materialise.enrichment import is_party_role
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


def run_age_operations(*, store: DatasetStore, deadline: timedelta, now: Clock = utc_now) -> None:
    """Fail abandoned operations, delete terminal ones past the published retention, and emit
    both counts."""
    failed = fail_abandoned_operations(store=store, deadline=deadline, now=now)
    deleted = delete_terminal_operations(store=store, older_than=WORKING_TIER_RETENTION, now=now)
    emit(
        "datasets_operations_aged",
        failed_abandoned_operations=failed,
        deleted_operations=deleted,
    )


def _age_operations() -> int:
    try:
        settings = OperationAgeingSettings()
    except ValidationError as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task="age-operations", error=str(exc))
        return 1
    try:
        run_age_operations(
            store=LiveDatasetStore(connections=shared_pool()),
            deadline=timedelta(seconds=settings.operation_deadline_seconds),
        )
    finally:
        close_shared_pool()
    return 0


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


def _pinned_frame1_versions(store: DatasetStore) -> list[tuple[str, str, str]]:
    """`(subject_id, content_version, frame1 digest)` of every version linking a pinned frame1
    document and no pinned canonical frame."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT va.subject_id AS subject_id, va.content_version AS content_version, "
            "va.artifact_digest AS artifact_digest "
            "FROM datasets.version_artifact va "
            "JOIN datasets.artifact_location al "
            "ON al.artifact_digest = va.artifact_digest AND al.tier = 'pinned' "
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
    return [
        (str(row["subject_id"]), str(row["content_version"]), str(row["artifact_digest"]))
        for row in rows
    ]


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


def run_backfill_frame1(*, store: DatasetStore, artifact_store: ArtifactStore) -> int:
    """Link a pinned canonical frame, holding the frame1's references, under every version
    holding only a pinned frame1 document, emit the counts, and return the number of versions
    it could not convert. A version that fails, its document unreadable included, emits
    `datasets_frame1_backfill_failed` naming it, and the run goes on to the next."""
    writer = LiveVersionRecordWriter(store=store)
    converted = failed = 0
    for subject_id, content_version, digest in _pinned_frame1_versions(store):
        try:
            frame = read_stored_frame(
                artifact_store.get(artifact_digest=digest, tier=Tier.pinned),
                media_type=FRAME1_MEDIA_TYPE,
                digest=digest,
            )
            record = _stored_canonical_frame(
                frame,
                subject_id=subject_id,
                content_version=content_version,
                artifact_store=artifact_store,
            )
            artifact_store.copy(record.artifact_digest, from_tier=Tier.working, to_tier=Tier.pinned)
            writer.record_replacement_artifact(
                subject_id=subject_id,
                content_version=content_version,
                artifact=ArtifactRecord(
                    artifact_digest=record.artifact_digest,
                    rendering=record.rendering,
                    media_type=record.media_type,
                ),
                replaces=digest,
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
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=digest,
                error=f"{type(exc).__name__}: {exc}",
            )
            continue
        converted += 1
    emit("datasets_frame1_backfilled", converted=converted, failed=failed)
    return failed


def _backfill_frame1() -> int:
    return _run_over_artifacts("backfill-frame1", run_backfill_frame1)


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
) -> FrameSummedOutcome:
    """Match `version`'s frame (`_is_own_frame`) against `base_frame` less the party cut its
    trace records (`CUT`), else against a groupby its files record collapsing the cut frame
    (`SUMMED`), else `UNMATCHED`. The cut replays the trace's entries, so a party classified
    otherwise since the mint cuts as it did then. The collapse reads `code_index`."""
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


def _backfill_frame_summed_of(
    subject_id: str,
    content_version: str,
    *,
    store: DatasetStore,
    reader: LiveSnapshotReader,
    artifact_store: ArtifactStore,
    code_index: CodeIndex,
) -> FrameSummedOutcome | None:
    """Set `frame_summed` on one derived version row when its frame hash matches
    (`_matched_frame_summed`), and return the outcome, `None` for a row no longer recorded."""
    state = reader.read_version_state(subject_id, content_version)
    if state is None:
        return None
    version = state.version
    renderings = [location.rendering for location in state.locations]
    if own_frame_mode(version, renderings=renderings) is not None:
        return FrameSummedOutcome.OWN_FRAME_KNOWN
    assert version.base_content_version is not None
    base_frame = _stored_frame(
        artifact_store,
        reader.read_artifact_locations(subject_id, version.base_content_version),
    )
    if base_frame is None:
        return FrameSummedOutcome.BASE_FRAME_GONE
    outcome = _matched_frame_summed(
        version, renderings=renderings, base_frame=base_frame, code_index=code_index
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
    *, store: DatasetStore, artifact_store: ArtifactStore, code_index: CodeIndex
) -> int:
    """Set `frame_summed` on every derived version row holding none whose frame hash a re-cut
    of its base frame, or a collapse of that cut, reproduces, emit the count of each
    `FrameSummedOutcome`, and return the number of versions that failed.

    Rows are read `FRAME_SUMMED_PAGE` at a time in key order. The update holds the row to
    `frame_summed IS NULL`, so a second run, or a row the previous image left, changes no value
    already set. A version that fails is logged with its traceback and left NULL."""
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
    # The run reads one code index, the served graph release's.
    with bound_served_release(get_release_service()):
        return _run_over_artifacts(
            "backfill-frame-summed", partial(run_backfill_frame_summed, code_index=get_index())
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
    store: DatasetStore, *, artifact_store: ArtifactStore, now: Clock, fold_max_rows: int
) -> StoredRootSource:
    return StoredRootSource(
        snapshot_reader=LiveSnapshotReader(store=store),
        artifact_store=artifact_store,
        recipes=LiveRecipeStore(store=store),
        now=now,
        fold_max_rows=fold_max_rows,
    )


def run_diff_recipes(
    *, store: DatasetStore, artifact_store: ArtifactStore, report: TextIO, now: Clock = utc_now
) -> int:
    """Replay every stored recipe, write each one that is not equal to `report` and emit the
    counts. Return how many differ."""
    counts = {family: dict.fromkeys(ReplayOutcome, 0) for family in ("compare", "sum_of", "other")}
    fold_max_rows = FoldCeilingSettings.from_env().groupby_fold_max_rows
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
                store, artifact_store=artifact_store, now=now, fold_max_rows=fold_max_rows
            ),
        )
        counts[replay.family][replay.outcome] += 1
        if replay.outcome is not ReplayOutcome.EQUAL:
            report.write(json.dumps(replay.as_json(), sort_keys=True) + "\n")
    totals = {outcome: sum(by[outcome] for by in counts.values()) for outcome in ReplayOutcome}
    differs = totals[ReplayOutcome.DIFFERS]
    emit(
        "datasets_recipes_diffed",
        severity="ERROR" if differs else "INFO",
        **{outcome.value: count for outcome, count in totals.items()},
        families={
            family: {outcome.value: count for outcome, count in by.items()}
            for family, by in counts.items()
        },
    )
    return differs


def _diff_recipes(report: Path) -> int:
    with report.open("w", encoding="utf-8") as sink:
        return _run_over_artifacts("diff-recipes", partial(run_diff_recipes, report=sink))


def run_record_recipe_golden(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    out: Path,
    limit: int,
    max_bytes: int,
    origin: str,
    now: Clock = utc_now,
) -> None:
    """Write up to `limit` readable recipes with their frames under `out`, one case each,
    labelled `origin`."""
    outcomes = dict.fromkeys(CaseOutcome, 0)
    fold_max_rows = FoldCeilingSettings.from_env().groupby_fold_max_rows
    for spec_id, content_version in stored_recipe_pairs(store):
        if outcomes[CaseOutcome.WRITTEN] >= limit:
            break
        try:
            outcome = record_case(
                spec_id=spec_id,
                content_version=content_version,
                source=_replay_source(
                    store, artifact_store=artifact_store, now=now, fold_max_rows=fold_max_rows
                ),
                out=out / f"{spec_id}-{content_version}",
                origin=origin,
                max_bytes=max_bytes,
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
    return _run_over_artifacts(
        "record-recipe-golden",
        partial(run_record_recipe_golden, out=out, limit=limit, max_bytes=max_bytes, origin=origin),
    )


class RecipeSkip(StrEnum):
    """Why `normalise-recipes` leaves a recipe it would rewrite as it is, in the order a recipe
    with several takes its outcome."""

    # The stored hashes differ from those the analysis route computes from the stored recipe,
    # as for a tree whose frames different engine builds computed.
    UNREPRODUCIBLE = "unreproducible"
    # Another frame's recipe holds the replay key the rewritten recipe computes.
    REPLAY_KEY_HELD = "replay_key_held"
    # A root whose rewrite needs its version's roles, for the legacy `kind` column or a request
    # data-mcp's former replay widened, that the run cannot rewrite (`RootCause`).
    ROOT_UNRESOLVED = "root_unresolved"
    # A rolling tree naming no `anchor_roots` whose rolling roots the engine cannot give
    # (`AnchorCause`).
    ANCHOR_UNDETERMINED = "anchor_undetermined"
    # A pin of a constant-price unit without its basis whose roots give no basis or several, or
    # a root whose stored version cannot tell (`_root_bases`).
    BASIS_UNDETERMINED = "basis_undetermined"
    # A row whose stored replay key changed between the run's plan and its write, which a
    # concurrent writer moved; the run leaves it, its cards and its key as they are.
    CHANGED_UNDER_RUN = "changed_under_run"


class RootCause(StrEnum):
    """Why a root whose rewrite needs its version's roles keeps its options
    (`RecipeSkip.ROOT_UNRESOLVED`)."""

    # Its version is not held as a mint's or stores coverage that does not validate, so it
    # cannot say the roles its rewritten columns follow.
    ROLES_UNREAD = "roles_unread"
    # Its options state a member the analysis route's request does not write, or a rendering
    # `analysis.RootRendering` refuses (`_canonical_options`).
    RENDERING_UNPARSED = "rendering_unparsed"


class AnchorCause(StrEnum):
    """Why a rolling tree naming no `anchor_roots` gets none
    (`RecipeSkip.ANCHOR_UNDETERMINED`)."""

    # The engine refuses to give the roots its rolling periods are taken over
    # (`dfo_analysis_engine.rolling.rolling_roots`), as for a predicate that is no object.
    ROLLING_ROOTS_REFUSED = "rolling_roots_refused"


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


LEGACY_KIND_COLUMN = "kind"
"""The column token for every party role's kind that recipes recorded before the mint door read
the kinds as `default_enrichment.KIND_COLUMNS`. The door refuses it as `column_unknown`."""


type _RootRoles = Callable[[str, str], tuple[str, ...] | None]
"""The role columns of a root version's frame (`_root_roles`), by its `spec_id` and
`content_version`, or `None` when its stored version cannot say."""

_ROUTE_BASE_OPTIONS = mint_options(RootRendering(columns=()))
"""The members every root request the analysis route writes holds (`analysis_roots.mint_options`):
the frame-layout Parquet file."""


def _kind_roots(recipe: Mapping[str, Any]) -> int:
    """How many of `recipe`'s roots name `LEGACY_KIND_COLUMN` among their `options.columns`."""
    return sum(
        LEGACY_KIND_COLUMN in (root.get("options", {}).get("columns") or ())
        for root in recipe["roots"]
    )


def _canonical_options(options: Mapping[str, Any]) -> dict[str, Any] | None:
    """`options` as the analysis route writes a root's request
    (`analysis_roots.mint_options` of `analysis.RootRendering.of_options`): `columns` sorted,
    listed once and dropped when empty, and `groupby.by` sorted. `None` when they state a member
    outside `analysis.ROOT_MINT_OPTIONS` or a file other than the route's, which the route's
    request cannot say, or a rendering `RootRendering` refuses."""
    if not set(options) <= ROOT_MINT_OPTIONS or any(
        options.get(key) != value for key, value in _ROUTE_BASE_OPTIONS.items()
    ):
        return None
    try:
        return mint_options(RootRendering.of_options(options))
    except ValidationError:
        return None


# The party kind tokens a recorded selection may hold, the legacy one among them.
_KIND_TOKENS = frozenset({LEGACY_KIND_COLUMN, *KIND_COLUMNS})


def _party_roles(roles: Collection[str]) -> list[str]:
    """The roles of `roles` that are parties of a flow, sorted, by the mint door's own test
    (`materialise.enrichment.is_party_role`): a role on a flow axis, `origin` and
    `destination` among them."""
    return sorted(role for role in roles if is_party_role(role))


_TYPE_SUFFIX = type_column("")
"""The suffix of a role's type column (`dfo_analysis_engine.place_type.type_column`)."""


def _party_type_column(column: str) -> bool:
    """Whether `column` is the `{role}_type` column of a flow party role."""
    role = column.removesuffix(_TYPE_SUFFIX)
    return role != column and is_party_role(role)


def _legacy_flow_selection(options: Mapping[str, Any]) -> bool:
    """Whether `options` hold a request data-mcp's former replay widened on a flow root
    (`data_mcp.frame_materialisation.replayed_mint_options`): no columns, a kind token (the
    legacy `kind` or a party kind column) or the `{role}_type` column of a flow party role.
    Any other request stays as recorded, since rewriting it would move the normal form of a
    recipe that replays as it is."""
    columns = list(options.get("columns") or ())
    return not columns or any(
        column in _KIND_TOKENS or _party_type_column(column) for column in columns
    )


def _upgraded_columns(options: Mapping[str, Any], *, roles: Collection[str]) -> list[str]:
    """The columns data-mcp's former replay sent for a root of `options` on a version whose
    frame holds `roles` (`data_mcp.frame_materialisation.replayed_mint_options`), with the type
    columns of the flow party roles the version holds in place of that replay's two, a flow
    root being one whose roles hold a flow party role (`_party_roles`).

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


# The role sets a version whose roles the run cannot read may hold, for the outcome of its
# rewrite: none on a flow axis, or any one of the flow party roles the mint door admits
# (`materialise.enrichment.is_party_role`): the axis labels and every graph role the spec kit
# places on an axis (`dfo_platform.roles.ROLE_AXES`), a closed set. The rewrite adds each held
# party role's type column and the kind columns, so a set of several adds what its members add
# alone, and the single roles cover every set.
_UNREAD_ROLE_SETS: tuple[tuple[str, ...], ...] = (
    (),
    *((role,) for role in sorted({*AXIS_LABELS, *ROLE_AXES})),
)


def _reads_roles(options: Mapping[str, Any]) -> bool:
    """Whether the rewrite of a root of `options` needs its version's roles: its upgraded
    columns (`_upgraded_columns`) differ from its own on some role set its version may hold
    (`_UNREAD_ROLE_SETS`), as they do on every set for the legacy `kind` token."""
    stated = set(options.get("columns") or ())
    return any(
        set(_upgraded_columns(options, roles=roles)) != stated for roles in _UNREAD_ROLE_SETS
    )


def _kind_replaced(options: Mapping[str, Any], *, roles: Collection[str]) -> list[str]:
    """The columns of a root of `options` other than a mint-record copy, on a version whose
    frame holds `roles`, with the legacy `kind` token replaced by the kind columns those roles
    take: all three when one is a flow party role (`_party_roles`), none otherwise."""
    columns = [column for column in options.get("columns") or () if column != LEGACY_KIND_COLUMN]
    if not _party_roles(roles):
        return columns
    return [*columns, *(column for column in KIND_COLUMNS if column not in columns)]


def _with_canonical_roots(
    recipe: Mapping[str, Any], *, root_roles: _RootRoles
) -> tuple[dict[str, Any] | None, list[tuple[str, RootCause]], int]:
    """`recipe` with each root's request rewritten as the analysis route writes it today
    (`_canonical_options`), or `None` when every root's already is; the
    `spec_id@content_version` of each root it cannot rewrite, with the cause; and how many
    roots naming no `kind` it widens.

    A copied mint record (it carries `stat_var_count`) holding a request data-mcp's former
    replay widened (`_legacy_flow_selection`) takes
    the columns that replay sent for it (`_upgraded_columns`), decided by the roles its
    version's stored coverage holds: the legacy `kind` token gives way, and a flow root gains
    the type column of each flow party role its version holds and the three kind columns
    where it lacks them, since data-mcp replays recorded root options as they are.
    Any other request keeps its columns, and a root the runner recorded naming `kind` has it
    replaced by the kind columns its roles take (`_kind_replaced`). A root's request is its
    `options`;
    its reading, the `dataset` version, `frame`, any `enrichment_stamp` and `artifact_digest`,
    and its `scope` stay as stored, since only a mint reads a version again and the normal form
    reads only `spec_id` and `options`. Any other root whose options the route's request cannot
    say has its columns sorted and listed once and its `groupby.by` sorted, its other members
    as stored (`_sorted_options`). A root whose version cannot say its roles is rewritten so
    when its outcome is the same on every role set it may hold (`_reads_roles`). A root whose
    rewrite needs its version's roles when the version cannot say them, or whose upgraded
    options the route's request cannot say, is not rewritten."""
    roots: list[Mapping[str, Any]] = []
    unresolved: list[tuple[str, RootCause]] = []
    widened = 0
    for root in recipe["roots"]:
        options = root.get("options", {})
        # data-mcp's former replay widened the mint records a recipe copied, and nothing else:
        # the runner reads its own roots as they state their rendering.
        copied = _MINT_RECORD_KEY in root
        widens = copied and _legacy_flow_selection(options)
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
            canonical = _canonical_options({**options, "columns": columns})
            if canonical is None and (LEGACY_KIND_COLUMN in stated or set(columns) != stated):
                unresolved.append((f"{spec_id}@{content_version}", RootCause.RENDERING_UNPARSED))
                roots.append(root)
                continue
            widened += LEGACY_KIND_COLUMN not in stated and not set(columns) <= stated
        else:
            canonical = _canonical_options(options)
        if canonical is None:
            canonical = _sorted_options(options)
        if canonical == options:
            roots.append(root)
        else:
            roots.append({**root, "options": canonical})
    if not unresolved and roots == recipe["roots"]:
        return None, [], 0
    return {**recipe, "roots": roots}, unresolved, widened


def _sorted_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """`options` with `columns` sorted and listed once and `groupby.by` sorted, as
    `analysis_roots.mint_options` writes them, for options the route's request cannot say."""
    rewritten = dict(options)
    if isinstance(columns := rewritten.get("columns"), list):
        rewritten["columns"] = sorted({str(column) for column in columns})
    if isinstance(groupby := rewritten.get("groupby"), Mapping) and isinstance(
        groupby.get("by"), list
    ):
        rewritten["groupby"] = {**groupby, "by": sorted(groupby["by"])}
    return rewritten


def _noncanonical_roots(recipe: Mapping[str, Any]) -> int:
    """How many of `recipe`'s roots hold options the route's request can say
    (`_canonical_options`) but that differ from it."""
    return sum(
        (canonical := _canonical_options(options := root.get("options", {}))) is not None
        and canonical != options
        for root in recipe["roots"]
    )


@dataclass(frozen=True)
class _Anchoring:
    """What the anchor rewrite makes of a stored recipe: `recipe`, the recipe itself when it
    changes nothing; `cause`, why the engine gives no anchor roots; `filled`, whether a rolling tree
    naming none gets them; `hoisted`, whether anchor roots below the top are removed; and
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
    named = [node for node in derived_nodes(tree) if _ANCHOR_ROOTS in node]
    # The period roots compared as the root records they name, since the rewrite renumbers.
    after = {
        _root_key(canonical["roots"][node["root"]])
        for node in canonical["tree"].get(_ANCHOR_ROOTS, ())
    }
    return _Anchoring(
        recipe=canonical,
        filled=not named and _ANCHOR_ROOTS in canonical["tree"],
        hoisted=any(node is not tree for node in named),
        periods_moved=bool(named) and {_root_key(roots[index]) for index in before} != after,
    )


def _root_key(root: Mapping[str, Any]) -> str:
    """The root record `root` as one comparable string."""
    return rfc8785.dumps(root).decode()


def _former_period_roots(tree: Mapping[str, Any]) -> set[int]:
    """The roots the engine took `tree`'s latest period over before it read the top node's
    anchor roots alone: those every node names, else the rolling roots."""
    nodes = list(derived_nodes(tree))
    # A tree with no rolling op-spec takes no period, as `anchor_roots_of` reads it, so its
    # predicates are never read here.
    if not any(
        isinstance(node["op_spec"].get("parameters", {}).get(_ROLLING), Mapping) for node in nodes
    ):
        return set()
    named = [root for node in nodes for root in node.get(_ANCHOR_ROOTS, ())]
    return {node["root"] for node in named or rolling_roots(tree)}


_ANCHOR_ROOTS = "anchor_roots"
_ROLLING = "rolling"


RENDERING_SHARED = "rendering_shared"
"""The root record member `normalise-recipes` writes on each mint-record copy it judges: true
when the root's recorded options may be another request's (`_rendering_shared`), false
otherwise. A root carrying it is not judged again. It describes the root's reading, so the
normal form, which reads a root's `spec_id` and `options` alone, leaves it out."""

# The members of a root record the analysis route's runner writes (`analysis_roots._root`).
_RUNNER_ROOT_KEYS = frozenset(
    {"schema_version", "frame", "dataset", "options", "scope", "enrichment_stamp"}
)
# The member every root a recipe copied from a data-mcp mint record carries
# (`common.materialisation.mint_record.MintRecord`, which dumps it even when `None`).
_MINT_RECORD_KEY = "stat_var_count"
# The longest `by` whose every order data-mcp may have named a frame by
# (`data_mcp.frame_materialisation.named_groupbys`).
_MAX_PERMUTED_BY = 4


type _RawSingle = Callable[[str, str], bool]
"""Whether a root's dataset version is raw and holds fewer than two contributing StatVars, or
cannot be read (`_raw_single`), by its `spec_id` and `content_version`."""


def _unshaped(root: Mapping[str, Any]) -> bool:
    """Whether `root` is neither a mint-record copy (it carries `stat_var_count`) nor a record
    the runner writes (its members are among `_RUNNER_ROOT_KEYS`)."""
    return _MINT_RECORD_KEY not in root and not set(root) <= _RUNNER_ROOT_KEYS


def _rendering_shared(root: Mapping[str, Any], *, raw_single: _RawSingle) -> bool:
    """Whether `root`, as stored, is a mint-record copy whose options may be those of another
    request that reached its frame pair first: it carries `stat_var_count`, that count is not
    two or more, its dataset version is raw with fewer than two contributing StatVars or cannot
    be read (`raw_single`), and its pair does not name its groupby (`_names_its_groupby`).

    Before data-mcp named a groupby in a frame's pair, a summed and an unsummed request over a
    version one StatVar contributes to reached one pair, and the mint record copied into the
    recipe is the first request's. Once a second StatVar contributes, the two renderings
    differ, and only such a root's frame says which it was. A runner record states its
    rendering and is never marked."""
    if _MINT_RECORD_KEY not in root:
        return False
    count = root[_MINT_RECORD_KEY]
    if isinstance(count, int) and count >= 2:
        return False
    dataset = root["dataset"]
    if not raw_single(str(dataset["spec_id"]), str(dataset["content_version"])):
        return False
    return not _names_its_groupby(root)


def _names_its_groupby(root: Mapping[str, Any]) -> bool:
    """Whether `root`'s frame pair is one data-mcp named with its options' groupby in the
    preimage (`common.materialisation.frame_name.frame_ref_for`): `frame_ref_under` with no
    render format, with `by` in the sorted order, the recorded order or, for a `by` of at most
    `_MAX_PERMUTED_BY` axes, any order, and with or without the root's `artifact_digest`.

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
    (`common.materialisation.frame_name.frame_ref_for` with `keep_by_order`): the preimage of
    `analysis_roots.frame_ref_under` with no render format, `groupby.by` in the order given,
    and an `artifact_digest` member when one is given."""
    preimage: dict[str, Any] = {
        "columns": sorted(columns),
        "content_version": content_version,
        "groupby": dict(groupby),
    }
    if without_party_totals:
        preimage["without_party_totals"] = True
    if enrichment_stamp is not None and requests_kinds(columns):
        preimage["enrichment_stamp"] = enrichment_stamp
    if artifact_digest is not None:
        preimage["artifact_digest"] = artifact_digest
    digest = hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()[:32]
    return {"spec_id": spec_id, "content_version": f"cv_{digest}"}


def _raw_single(snapshots: LiveSnapshotReader, spec_id: str, content_version: str) -> bool:
    """Whether the dataset version `spec_id`, `content_version` is raw (no
    `base_content_version`), holds fewer than two contributing StatVars, as
    `analysis_roots.LiveRootSource` reads them from its trace (`recorded_contributors`), and
    could hold another: its definition does not pin one StatVar (`_pins_one_stat_var`). A
    version not held as a mint's counts as one, and so does one whose trace counts no
    observations, since only its stored frame, which this task does not read, then names its
    contributors."""
    version = snapshots.read_version(spec_id, content_version)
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
    """Whether the stored `definition` pins its one StatVar: its identity's `shape` is the
    pinned arm (`kind` `stat_var`), which resolves to that StatVar alone
    (`adapter.resolve_definition_members`). A `spec_id` is the hash of its identity, so every
    version of the spec holds that StatVar and no other, and a summed and an unsummed read of
    it are one rendering for good. A composite cannot pin a StatVar
    (`code_index.composites.component_identities`)."""
    identity = definition.get("identity")
    shape = identity.get("shape") if isinstance(identity, Mapping) else None
    return isinstance(shape, Mapping) and shape.get("kind") == "stat_var"


def _with_rendering_marks(
    recipe: Mapping[str, Any], *, raw_single: _RawSingle
) -> tuple[Mapping[str, Any], int, int]:
    """`recipe` with `RENDERING_SHARED` written on each mint-record copy (it carries
    `stat_var_count`) that holds no such member, judged from the root as stored
    (`_rendering_shared`); how many it marks true; and how many it judges. A root that
    carries the member was judged by an earlier run, from the options it then held, so a
    second run reads the first's decision."""
    roots: list[Mapping[str, Any]] = []
    shared = judged = 0
    for root in recipe["roots"]:
        if _MINT_RECORD_KEY in root and RENDERING_SHARED not in root:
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
    version is not held as a mint's or its coverage does not validate."""
    version = snapshots.read_version(spec_id, content_version)
    if version is None or not isinstance(version.facts, ManifestFacts):
        return None
    try:
        coverage = CoverageModel.model_validate(version.facts.coverage)
    except ValidationError:
        return None
    return coverage_roles(coverage)


def run_normalise_recipes(
    *,
    datasets: DatasetStore,
    presentation: DatasetStore,
    dry_run: bool = False,
    allow_unshaped: bool = False,
    allow_moved_periods: bool = False,
    now: Clock = utc_now,
) -> int:
    """Rewrite every stored recipe whose roots' requests differ from the analysis route's,
    for the legacy `kind` column or for order, that holds a rolling tree naming no
    `anchor_roots`, or that pins a constant-price unit without its deflation basis
    (`_normalised_recipe`), recompute its two hashes, and move the card revisions drawing its
    frame to the new `normal_form_hash`. Return how many recipes it skipped (`RecipeSkip`).

    Each recipe takes one outcome, so the summary's `normalised`, `superseded`, `unchanged`
    and skip counts add up to its `recipes`. A recipe it would change is checked against its stored hashes,
    and its new replay key against the other recipe rows and the keys the run has given
    earlier live recipes, in both modes, a key an earlier live recipe of the run has moved off
    (`vacated`) held by none, so a dry run predicts the run. Every row's rewrite is planned
    first (`_planned`), and a row whose new key a moving live row holds is rewritten after
    that row (`_in_key_order`), so one run migrates what two would; a superseded row is not
    checked and claims no key, since the key's unique index covers live rows alone. Its skip
    line names every
    applicable reason in `reasons` and counts it under the first in `RecipeSkip` order. A
    recipe skipped for any reason but `basis_undetermined` is left whole. One whose only
    reason is `basis_undetermined` keeps its pins and takes its other rewrites, under the
    replay key its line names. A line's `cause` is an undetermined pin's `BasisCause`;
    `anchor_cause`, `unresolved_roots` and `holder` carry the other reasons' detail, and
    `replay_key` is left out when the recipe computes no new one. The summary's `kind_roots`
    and `kind_recipes` count the roots and recipes whose `kind` the run rewrites,
    `widened_roots` and `widened_recipes` the other roots and their recipes it gives the flow
    enrichment, `anchor_recipes` the recipes it gives `anchor_roots`, or with `dry_run` would,
    `anchors_hoisted` those whose inner `anchor_roots` it moves to the top node, and
    `periods_moved` the recipes whose hoist would change their latest-period roots, counted
    before the run and stopping a real one unless `allow_moved_periods`, and
    `noncanonical_roots` the roots of unchanged recipes whose options the route's request can
    say but differ from it, zero when the rewrite misses none. `judged_roots` counts the
    mint-record copies it writes `RENDERING_SHARED` on, or with `dry_run` would,
    `shared_roots` those it marks true, and `unshaped_roots` the roots read that are neither a
    mint-record copy nor a runner record (`_unshaped`). `frozen_cards` counts the components
    whose latest revision draws a recipe, rewritten or already canonical, holding a root
    data-mcp's replay refuses, `frozen_revisions` every revision drawing one, and the
    `frozen_skipped_*` counts the same over skipped recipes. `answers_rewritten` counts the
    stored analysis answers whose ref the run moves to a rewritten row's hashes, and
    `answers_dropped` those whose ref names the pair in no member it can rewrite.

    The revisions move first, in the Presentation database, then the recipe row, in the
    Datasets one, with the stored analysis answers naming its pair in the same transaction,
    so a cached ref always names the hashes its pair holds (`analysis.stored_answer` treats
    any other as a miss). A run stopped between the two databases leaves the recipe to the
    next run. With
    `dry_run` it counts and changes nothing."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from presentation_store.store import rehash_derived_rendering

    with datasets.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version, normal_form_hash, replay_key, recipe, "
            "superseded_at FROM datasets.frame_recipe "
            "ORDER BY recorded_at, subject_id, content_version"
        )
    snapshots = LiveSnapshotReader(store=datasets)
    root_bases = cache(partial(_root_bases, snapshots))
    root_roles = cache(partial(_root_roles, snapshots))
    raw_single = cache(partial(_raw_single, snapshots))
    plans = [
        _planned(row, root_bases=root_bases, root_roles=root_roles, raw_single=raw_single)
        for row in rows
    ]
    # The stops count the rows the run would rewrite, live or superseded, since a card can draw
    # either; the rows it leaves as they are are reported beside them.
    # A recipe whose anchor hoist changes the roots its latest period is taken over holds
    # op-spec literals resolved under the former roots. Where the period over the new roots
    # differs, an exact read (`latest` false) of its frame refuses `literal_differs` and a
    # refresh on newer data computes the new period under a new pair, so the owner reads the
    # count before allowing the run.
    unshaped_roots = unshaped_roots_skipped = periods_moved = periods_moved_skipped = 0
    for plan in plans:
        unshaped = sum(_unshaped(root) for root in plan.stored["roots"])
        moved = int(plan.found.anchoring.periods_moved)
        if plan.writes:
            unshaped_roots += unshaped
            periods_moved += moved
        else:
            unshaped_roots_skipped += unshaped
            periods_moved_skipped += moved
    unshaped_stop = bool(unshaped_roots) and not allow_unshaped
    moved_stop = bool(periods_moved) and not allow_moved_periods
    if not dry_run and (unshaped_stop or moved_stop):
        # A root of neither record shape passes for a runner root downstream, and a moved
        # period changes what a card's reads answer, so the run stops until the count is
        # understood or overridden.
        emit(
            "datasets_recipes_normalise_refused",
            severity="ERROR",
            recipes=len(rows),
            unshaped_roots=unshaped_roots,
            unshaped_roots_skipped=unshaped_roots_skipped,
            periods_moved=periods_moved,
            periods_moved_skipped=periods_moved_skipped,
        )
        return 1
    normalised = superseded = unchanged = revisions = kind_roots = kind_recipes = 0
    anchor_recipes = 0
    widened_roots = widened_recipes = 0
    noncanonical_roots = shared_roots = judged_roots = unmarked_recipes = 0
    frozen_recipes = frozen_cards = frozen_revisions = anchors_hoisted = 0
    frozen_skipped_recipes = frozen_skipped_cards = frozen_skipped_revisions = 0
    answers_rewritten = answers_dropped = 0
    # The replay key each live recipe the run rewrites takes, to the recipe's pair, and the keys
    # those recipes held before, which the run has freed: a dry run, which writes no key, reads
    # a row still holding a freed key, which the real run has already moved.
    claimed: dict[str, str] = {}
    vacated: set[str] = set()
    skipped: dict[RecipeSkip, int] = dict.fromkeys(RecipeSkip, 0)
    for plan in _in_key_order(plans):
        spec_id, content_version = plan.spec_id, plan.content_version
        stored, found, live = plan.stored, plan.found, plan.live
        old_hash, old_key = plan.old_hash, plan.old_key
        rewritten, undetermined = found.recipe, found.undetermined
        reasons: list[RecipeSkip] = []
        new_key = plan.new_key
        new_hash = plan.new_hash
        holder: str | None = None
        # Another live row stores this recipe already, as the route writes a request it finds
        # under no replay key: this row is retired beside it.
        superseding = False
        if plan.unreproducible:
            reasons.append(RecipeSkip.UNREPRODUCIBLE)
        if new_key is not None and new_hash is not None and live:
            with datasets.transaction() as tx:
                held = tx.fetch_one(
                    "SELECT subject_id, content_version, normal_form_hash, replay_key, recipe "
                    "FROM datasets.frame_recipe "
                    "WHERE replay_key = %s AND superseded_at IS NULL "
                    "AND NOT (subject_id = %s AND content_version = %s)",
                    (new_key, spec_id, content_version),
                )
            if held is not None and new_key not in vacated:
                holder = f"{held['subject_id']}@{held['content_version']}"
                # A row this run rewrote to the key is a twin, which keeps its skip, as the
                # dry run, whose store still holds the twin's old key, reports it.
                superseding = holder not in claimed.values() and _stores_recipe(
                    held, hashes=(new_hash, new_key)
                )
            else:
                holder = claimed.get(new_key)
            if holder is not None and not superseding:
                reasons.append(RecipeSkip.REPLAY_KEY_HELD)
        if found.unresolved:
            reasons.append(RecipeSkip.ROOT_UNRESOLVED)
        if found.anchor_cause is not None:
            reasons.append(RecipeSkip.ANCHOR_UNDETERMINED)
        if undetermined is not None:
            reasons.append(RecipeSkip.BASIS_UNDETERMINED)
        skip = reasons[0] if reasons else None
        if skip is not None:
            skipped[skip] += 1
            emit(
                "datasets_recipe_normalise_skipped",
                severity="WARNING",
                spec_id=spec_id,
                content_version=content_version,
                reason=skip.value,
                reasons=[reason.value for reason in reasons],
                **({} if new_key is None else {"replay_key": new_key}),
                **({} if holder is None else {"holder": holder}),
                **(
                    {}
                    if not found.unresolved
                    else {
                        "unresolved_roots": [
                            {"root": root, "cause": cause.value} for root, cause in found.unresolved
                        ]
                    }
                ),
                **(
                    {} if found.anchor_cause is None else {"anchor_cause": found.anchor_cause.value}
                ),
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
        if rewritten is None or (skip is not None and skip is not RecipeSkip.BASIS_UNDETERMINED):
            if skip is None:
                unchanged += 1
                noncanonical_roots += _noncanonical_roots(stored)
            # A mark records that a root was migrated, so it is written only where the stored
            # roots are already the rewrite's fixed point.
            marks = found.marked if not found.roots_pending else None
            if found.marked is not None and marks is None:
                unmarked_recipes += 1
            if marks is not None:
                shared_roots += found.shared
                judged_roots += found.judged
                if not dry_run:
                    _write_marks(
                        datasets,
                        spec_id=spec_id,
                        content_version=content_version,
                        replay_key=old_key,
                        recipe=marks,
                    )
            final = marks if marks is not None else stored
            if _holds_shared_root(final):
                heads, drawn = _drawing(
                    presentation, spec_id=spec_id, content_version=content_version, hash_=old_hash
                )
                # An unchanged recipe is canonical after the run; a skipped one waits for
                # another, so its frozen cards are counted apart.
                if skip is None:
                    frozen_recipes += 1
                    frozen_cards += heads
                    frozen_revisions += drawn
                else:
                    frozen_skipped_recipes += 1
                    frozen_skipped_cards += heads
                    frozen_skipped_revisions += drawn
            continue
        # A recipe left whole skipped above, so the rewrite computed its key.
        assert new_key is not None and new_hash is not None
        hashes = {"normal_form_hash": new_hash, "replay_key": new_key}
        with nullcontext(None) if dry_run else datasets.transaction() as tx:
            # The real run locks the row as planned before anything moves, so a row a
            # concurrent writer changed since the plan keeps its cards, and the key it would
            # have freed stays held.
            if (
                tx is not None
                and tx.fetch_one(
                    "SELECT subject_id FROM datasets.frame_recipe "
                    "WHERE subject_id = %s AND content_version = %s AND replay_key = %s "
                    "FOR UPDATE",
                    (spec_id, content_version, old_key),
                )
                is None
            ):
                if skip is not None:
                    skipped[skip] -= 1
                skipped[RecipeSkip.CHANGED_UNDER_RUN] += 1
                emit(
                    "datasets_recipe_normalise_skipped",
                    severity="WARNING",
                    spec_id=spec_id,
                    content_version=content_version,
                    reason=RecipeSkip.CHANGED_UNDER_RUN.value,
                    reasons=[RecipeSkip.CHANGED_UNDER_RUN.value],
                )
                continue
            if skip is None and superseding:
                superseded += 1
            elif skip is None:
                normalised += 1
            if roots_of_kind := _kind_roots(stored):
                kind_roots += roots_of_kind
                kind_recipes += 1
            anchor_recipes += found.anchoring.filled
            anchors_hoisted += found.anchoring.hoisted
            shared_roots += found.shared
            judged_roots += found.judged
            if found.widened:
                widened_roots += found.widened
                widened_recipes += 1
            if live and not superseding:
                claimed[new_key] = f"{spec_id}@{content_version}"
            if live and new_key != old_key:
                vacated.add(old_key)
            if _holds_shared_root(rewritten):
                heads, drawn = _drawing(
                    presentation, spec_id=spec_id, content_version=content_version, hash_=old_hash
                )
                # A recipe skipped as `basis_undetermined` keeps its pins for another run, so
                # its frozen cards count with the skipped.
                if skip is None:
                    frozen_recipes += 1
                    frozen_cards += heads
                    frozen_revisions += drawn
                else:
                    frozen_skipped_recipes += 1
                    frozen_skipped_cards += heads
                    frozen_skipped_revisions += drawn
            # The revisions move before the row commits, so a run stopped between the two
            # databases leaves the row to the next run, which finds the cards moved.
            if new_hash != old_hash:
                revisions += rehash_derived_rendering(
                    presentation,
                    spec_id=spec_id,
                    content_version=content_version,
                    old_hash=old_hash,
                    new_hash=new_hash,
                    dry_run=dry_run,
                )
            if tx is None:
                with datasets.transaction() as read:
                    answered = _answers_rewritten(
                        read, spec_id=spec_id, content_version=content_version, hashes=hashes
                    )
                answers_rewritten += sum(body is not None for body in answered.values())
                answers_dropped += sum(body is None for body in answered.values())
                continue
            tx.execute(
                "UPDATE datasets.frame_recipe "
                "SET normal_form_hash = %s, replay_key = %s, recipe = %s, "
                "superseded_at = COALESCE(%s, superseded_at) "
                "WHERE subject_id = %s AND content_version = %s AND replay_key = %s",
                (
                    new_hash,
                    new_key,
                    {**rewritten, **hashes},
                    now() if superseding else None,
                    spec_id,
                    content_version,
                    old_key,
                ),
            )
            # A stored answer's ref names the pair's recipe hashes, so the answers move with
            # the row in its transaction and a cached ref always names a held recipe.
            answered = _answers_rewritten(
                tx, spec_id=spec_id, content_version=content_version, hashes=hashes
            )
            for request_key, body in answered.items():
                if body is None:
                    tx.execute(
                        "DELETE FROM datasets.analysis_answer WHERE request_key = %s",
                        (request_key,),
                    )
                    answers_dropped += 1
                else:
                    tx.execute(
                        "UPDATE datasets.analysis_answer SET body = %s WHERE request_key = %s",
                        (body, request_key),
                    )
                    answers_rewritten += 1
    emit(
        "datasets_recipes_normalised",
        severity="WARNING" if any(skipped.values()) else "INFO",
        dry_run=dry_run,
        recipes=len(rows),
        normalised=normalised,
        superseded=superseded,
        unchanged=unchanged,
        revisions=revisions,
        kind_roots=kind_roots,
        kind_recipes=kind_recipes,
        anchor_recipes=anchor_recipes,
        widened_roots=widened_roots,
        widened_recipes=widened_recipes,
        noncanonical_roots=noncanonical_roots,
        shared_roots=shared_roots,
        judged_roots=judged_roots,
        unmarked_recipes=unmarked_recipes,
        frozen_recipes=frozen_recipes,
        frozen_cards=frozen_cards,
        frozen_revisions=frozen_revisions,
        frozen_skipped_recipes=frozen_skipped_recipes,
        frozen_skipped_cards=frozen_skipped_cards,
        frozen_skipped_revisions=frozen_skipped_revisions,
        periods_moved_skipped=periods_moved_skipped,
        unshaped_roots_skipped=unshaped_roots_skipped,
        anchors_hoisted=anchors_hoisted,
        answers_rewritten=answers_rewritten,
        answers_dropped=answers_dropped,
        periods_moved=periods_moved,
        unshaped_roots=unshaped_roots,
        **{reason.value: count for reason, count in skipped.items()},
    )
    return sum(skipped.values())


@dataclass(frozen=True)
class _Plan:
    """A stored recipe row and what the rewrite makes of it, before any row is written:
    `found`, the rewrite; `whole`, a rewrite left whole for an unresolved root or anchors;
    `unreproducible`, stored hashes its recipe does not give; `new_hash` and `new_key`, the
    hashes of the rewrite where one is computed; and `writes`, whether the run rewrites it
    unless its new key is held."""

    spec_id: str
    content_version: str
    stored: Mapping[str, Any]
    old_hash: str
    old_key: str
    live: bool
    found: _Normalised
    whole: bool
    unreproducible: bool
    new_hash: str | None
    new_key: str | None

    @property
    def writes(self) -> bool:
        return self.new_key is not None and not self.unreproducible

    @property
    def moves(self) -> bool:
        """Whether the row gives up its replay key for another."""
        return self.live and self.writes and self.new_key != self.old_key


def _planned(
    row: Mapping[str, Any],
    *,
    root_bases: _RootBases,
    root_roles: _RootRoles,
    raw_single: _RawSingle,
) -> _Plan:
    """`row` and its rewrite (`_normalised_recipe`)."""
    stored = cast(Mapping[str, Any], row["recipe"])
    old_hash, old_key = str(row["normal_form_hash"]), str(row["replay_key"])
    found = _normalised_recipe(
        stored, root_bases=root_bases, root_roles=root_roles, raw_single=raw_single
    )
    whole = bool(found.unresolved) or found.anchor_cause is not None
    changes = found.recipe is not None or found.undetermined is not None or whole
    new_hash = new_key = None
    if found.recipe is not None and not whole:
        new_hash, new_key = recipe_hashes(found.recipe)
    return _Plan(
        spec_id=str(row["subject_id"]),
        content_version=str(row["content_version"]),
        stored=stored,
        old_hash=old_hash,
        old_key=old_key,
        # The replay key's unique index covers live rows alone, so a superseded row holds a
        # key beside any other row's and claims none.
        live=row["superseded_at"] is None,
        found=found,
        whole=whole,
        unreproducible=changes and recipe_hashes(stored) != (old_hash, old_key),
        new_hash=new_hash,
        new_key=new_key,
    )


def _in_key_order(plans: Sequence[_Plan]) -> list[_Plan]:
    """`plans` in table order, except that a row whose new replay key another live row holds
    and gives up comes after that row, so the key is free when it is claimed and one run
    migrates what two would. Rows whose keys form a cycle come in their table order, and each
    finds its key held."""
    giving_up = {plan.old_key: index for index, plan in enumerate(plans) if plan.moves}
    placed: set[int] = set()
    ordered: list[_Plan] = []
    for start in range(len(plans)):
        chain: list[int] = []
        index: int | None = start
        while index is not None and index not in placed and index not in chain:
            chain.append(index)
            plan = plans[index]
            holder = giving_up.get(plan.new_key) if plan.live and plan.writes else None
            index = None if holder == index else holder
        # The chain runs from a row to the holder of its key; the holders go first. A chain
        # that returns to one of its rows ends in a cycle, whose rows keep their table order.
        cycle = chain[chain.index(index) :] if index is not None and index in chain else []
        for index in [*sorted(cycle), *reversed(chain[: len(chain) - len(cycle)])]:
            placed.add(index)
            ordered.append(plans[index])
    return ordered


def _answers_rewritten(
    tx: Transaction, *, spec_id: str, content_version: str, hashes: Mapping[str, str]
) -> dict[str, dict[str, Any] | None]:
    """Each stored analysis answer naming the pair `spec_id`, `content_version`, by request
    key, as its body with every ref member naming the pair given the recipe `hashes`, or
    `None` for a body whose ref names the pair in no member it can rewrite, which is dropped
    so the next request computes it again."""
    rows = tx.fetch_all(
        "SELECT request_key, body FROM datasets.analysis_answer "
        "WHERE subject_id = %s AND content_version = %s",
        (spec_id, content_version),
    )
    answered: dict[str, dict[str, Any] | None] = {}
    for row in rows:
        body = row["body"]
        answered[str(row["request_key"])] = _answer_with_hashes(
            body, spec_id=spec_id, content_version=content_version, hashes=hashes
        )
    return answered


def _answer_with_hashes(
    body: object, *, spec_id: str, content_version: str, hashes: Mapping[str, str]
) -> dict[str, Any] | None:
    """`body` with each ref member naming the pair given the recipe `hashes`, `None` when no
    member names it in the shape `AnalysisResult.ref` writes."""
    if not isinstance(body, Mapping):
        return None
    answer = cast(Mapping[str, Any], body)
    ref = answer.get("ref")
    if not isinstance(ref, Mapping) or not isinstance(ref.get("members"), list):
        return None
    rewritten: list[Any] = []
    named = False
    for member in cast(list[Any], ref["members"]):
        spec = member.get("spec") if isinstance(member, Mapping) else None
        if (
            isinstance(spec, Mapping)
            and spec.get("spec_id") == spec_id
            and member.get("content_version") == content_version
            and isinstance(spec.get("recipe"), Mapping)
        ):
            rewritten.append({**member, "spec": {**spec, "recipe": dict(hashes)}})
            named = True
        else:
            rewritten.append(member)
    if not named:
        return None
    return {**answer, "ref": {**cast(Mapping[str, Any], ref), "members": rewritten}}


def _stores_recipe(row: Mapping[str, Any], *, hashes: tuple[str, str]) -> bool:
    """Whether the stored recipe row `row` holds the recipe whose canonical `normal_form_hash`
    and `replay_key` are `hashes`: its body reproduces its own hashes and, in the canonical form
    the route stores (`recipe_store.canonical_recipe`), gives `hashes`."""
    try:
        body = cast(Mapping[str, Any], row["recipe"])
        if recipe_hashes(body) != (row["normal_form_hash"], row["replay_key"]):
            return False
        return recipe_hashes(canonical_recipe(body)) == hashes
    except (KeyError, TypeError, AttributeError, ValueError, AnalysisRefused):
        return False


def _holds_shared_root(recipe: Mapping[str, Any]) -> bool:
    """Whether a root of `recipe` is marked `RENDERING_SHARED` true, which data-mcp's replay
    refuses, so the card drawing its frame stops refreshing."""
    return any(root.get(RENDERING_SHARED) is True for root in recipe["roots"])


def _drawing(
    presentation: DatasetStore, *, spec_id: str, content_version: str, hash_: str
) -> tuple[int, int]:
    """How many cards draw the frame `spec_id`, `content_version` under the recipe hash
    `hash_`, each component's head revision alone (`count_drawing_heads`), and how many of
    their revisions do, the revisions a rehash of it moves (`rehash_derived_rendering`)."""
    from presentation_store.store import count_drawing_heads, rehash_derived_rendering

    heads = count_drawing_heads(
        presentation, spec_id=spec_id, content_version=content_version, normal_form_hash=hash_
    )
    revisions = rehash_derived_rendering(
        presentation,
        spec_id=spec_id,
        content_version=content_version,
        old_hash=hash_,
        new_hash=hash_,
        dry_run=True,
    )
    return heads, revisions


def _write_marks(
    datasets: DatasetStore,
    *,
    spec_id: str,
    content_version: str,
    replay_key: str,
    recipe: Mapping[str, Any],
) -> None:
    """Store `recipe`, the stored recipe of the pair with its judged roots' marks, under the
    hashes the row holds: the marks are out of the normal form, so they move neither hash."""
    with datasets.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s "
            "WHERE subject_id = %s AND content_version = %s AND replay_key = %s",
            (dict(recipe), spec_id, content_version, replay_key),
        )


def _normalise_recipes(
    dry_run: bool, *, allow_unshaped: bool = False, allow_moved_periods: bool = False
) -> int:
    # Presentation is another surface's store, so its modules load for this task alone.
    from presentation_store import provider as presentation_provider

    datasets = LiveDatasetStore(connections=shared_pool())
    try:
        presentation = LiveDatasetStore(connections=presentation_provider.shared_pool())
        try:
            skipped = run_normalise_recipes(
                datasets=datasets,
                presentation=presentation,
                dry_run=dry_run,
                allow_unshaped=allow_unshaped,
                allow_moved_periods=allow_moved_periods,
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


@dataclass(frozen=True)
class _Normalised:
    """What `_normalised_recipe` makes of one stored recipe.

    `recipe` is the rewritten recipe, `None` when nothing changes it. `undetermined` is the
    pin whose roots give no basis or several, `unresolved` every root whose rewrite needs its
    version's roles that it cannot rewrite, with the cause, `anchor_cause` why a rolling tree naming no `anchor_roots` gets
    none, `anchoring` what the anchor rewrite makes of its tree, and `widened` how many roots naming no
    `kind` it gives the flow enrichment, `shared` how many roots it marks `RENDERING_SHARED`
    true, `judged` how many roots it writes `RENDERING_SHARED` on, `marked` the stored
    recipe with those marks alone, `None` when it judges none, and `roots_pending` whether its
    roots are not yet the root rewrite's fixed point (`_with_canonical_roots` changes one or
    cannot rewrite one). `recipe` holds the marks too."""

    recipe: dict[str, Any] | None
    undetermined: _BasisUndetermined | None
    unresolved: list[tuple[str, RootCause]]
    anchor_cause: AnchorCause | None
    anchoring: _Anchoring
    widened: int
    shared: int
    judged: int
    marked: dict[str, Any] | None
    roots_pending: bool


def _normalised_recipe(
    recipe: Mapping[str, Any],
    *,
    root_bases: _RootBases,
    root_roles: _RootRoles,
    raw_single: _RawSingle,
) -> _Normalised:
    """`recipe` with each mint-record copy judged (`_with_rendering_marks`), read from its
    options as stored, then each root's request rewritten as the analysis route writes it
    (`_with_canonical_roots`), its rolling tree given `anchor_roots` when it names none
    (`_with_anchor_roots`), and each pin of a constant-price unit without its basis given its
    roots' basis (`_basis_pinned`). The pin rewrite applies on its own, so a recipe whose pins
    stay as they are takes the other rewrites. The marks move no hash, so they are kept apart
    (`_Normalised.marked`) and written whether or not the other rewrites are."""
    recipe, shared, judged = _with_rendering_marks(recipe, raw_single=raw_single)
    marked = dict(recipe) if judged else None
    rooted, unresolved, widened = _with_canonical_roots(recipe, root_roles=root_roles)
    roots_pending = rooted is not None or bool(unresolved)
    rewritten: dict[str, Any] = dict(recipe) if rooted is None else rooted
    anchoring = _with_anchor_roots(rewritten)
    anchor_cause = anchoring.cause
    anchored = anchoring.recipe is not rewritten
    rewritten = dict(anchoring.recipe)
    tree = rewritten["tree"]
    changed = rewritten if rooted is not None or anchored else None
    try:
        pinned = _basis_pinned(tree, roots=rewritten["roots"], root_bases=root_bases)
    except _BasisUndetermined as undetermined:
        return _Normalised(
            recipe=changed,
            undetermined=undetermined,
            unresolved=unresolved,
            anchor_cause=anchor_cause,
            anchoring=anchoring,
            widened=widened,
            shared=shared,
            judged=judged,
            marked=marked,
            roots_pending=roots_pending,
        )
    if pinned is not tree:
        changed = {**rewritten, "tree": pinned}
    return _Normalised(
        recipe=changed,
        undetermined=None,
        unresolved=unresolved,
        anchor_cause=anchor_cause,
        anchoring=anchoring,
        widened=widened,
        shared=shared,
        judged=judged,
        marked=marked,
        roots_pending=roots_pending,
    )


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
                materialise_semaphore=MaterialisePermits(1),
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
    tasks.add_parser(
        "backfill-frame1", help="link a pinned canonical frame for every pinned frame1 document"
    ).set_defaults(run=_backfill_frame1)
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
        help=(
            "rewrite each stored recipe to the analysis route's: replace the legacy kind token "
            "with the kind columns its roles take, give legacy flow roots data-mcp's former "
            "request, sort root options, place anchor roots on the top node, retire a recipe "
            "another row already holds, name pinned units' deflation basis, and mark mint-record "
            "roots whose rendering may be shared; cards move to the new hash"
        ),
    )
    normalise.add_argument("--dry-run", action="store_true")
    normalise.add_argument(
        "--allow-unshaped",
        action="store_true",
        help="rewrite recipes though a root is neither a mint-record copy nor a runner record",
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
