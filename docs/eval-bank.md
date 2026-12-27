# Replay the Search eval offline

The recorder runs the eligible corpus against the in-process Search app. It
requires the engine and eval extras. Use a fresh process for each command.
Keep staged files, model replies and answers in private storage outside the
checkout. Use the dev graph and corpus. Never put a production clone in a bank.

## Record

Use the eval reader's credentials and the same environment as
`.github/workflows/eval-gate.yml`. Set `GRAPH_RELEASE_URI`,
`ORIGIN_CATALOGUE_URI`, `GEMINI_API_KEY`, `SEARCH_GRAPH_BASE` and
`SEARCH_GRAPH_TOKEN`, and `SEARCH_BINDER=gemini` as the workflow does, or
`TYPESAFE_API_KEY` to bind on Jev. Recording spends model credits and reads the graph.

```sh
export DATASETS_GRAPH_BASE_URL="${SEARCH_GRAPH_BASE}/core/api"
export DATASETS_SDMX_BASE_URL="$DATASETS_GRAPH_BASE_URL"
export DATASETS_GRAPH_TOKEN="$SEARCH_GRAPH_TOKEN"
bank="$(mktemp -d)"
.venv/bin/python scripts/stage_eval_data.py --head . --base . --dest "$bank"
.venv/bin/python -m search.eval.bank_cli record "$bank"
```

Staging rebuilds the DFO layer. Keep `graph-release-head/`,
`origin-catalogue/`, `manifest.json` and `reads.json.gz` together. The manifest
pins each staged file, the compressed reads, the UTC day, model stages and
expected answers. Recording builds the skills index and stores it with the Graph replies.
Replay loads the index directly because the builder can batch different
subjects together across hash seeds. Both modes rebuild rate tables from
the same SDMX replies and compare their admitted versions. It also reads materialisation inputs through
those transports. The recorder keeps the first result for each distinct
request, including separate model seeds. Concurrent copies of one read share
one fetch. The recorder allows three requests in flight by default. Use
`--concurrency` with a value from 1 to 8 to set a different maximum. Each
completed request reports its identifier, HTTP status and progress on stderr.
Recording and replay disable the response cache and the model
memo. Both modes also bypass caches for individual Graph results, settled
variable scopes, entity lookups and SDMX facets. Otherwise, an earlier
case can remove items from a later request and change its batch boundaries.

If recording stops before it writes the bank, repeat the same command in
the same directory. The private `.recording` checkpoints reuse successful
inputs under the same date, stages, graph root, staged files and case bodies.
The app recomputes every answer. A different input needs a fresh directory.

## Pilot

To check a smaller set first, stage a separate directory and replace the
record command with the following pair. Repeat `--case-id` for more cases.
An unknown, duplicate or ineligible identifier fails the pilot.

```sh
.venv/bin/python -m search.eval.bank_cli record "$bank" --case-id std-01 --concurrency 1
.venv/bin/python -m search.eval.bank_cli replay "$bank" --pilot
```

Pilot replay reads the selected identifiers from the manifest. The full gate
refuses pilot banks and checks every eligible identifier and request against
the recording.

## Replay

In a credential-free checkout with the same dependencies, set `bank` to the
directory containing those four entries. Run the command twice with different
hash seeds to check for ordering differences. Replay gets the graph address
and concurrency from the manifest. It does not need cloud credentials or graph
environment variables. Override `--concurrency` to test a different limit.

```sh
PYTHONHASHSEED=0 .venv/bin/python -m search.eval.bank_cli replay "$bank"
PYTHONHASHSEED=987654 .venv/bin/python -m search.eval.bank_cli replay "$bank"
```

The runner uses a ten-minute watchdog per request. Auxiliary waits exceed the
watchdog so a slow machine fails the run instead of changing an answer.
This includes waiting for the selected availability lists and checking their
places in Graph. The interactive time limits can otherwise drop a late list
and change the boundaries of the recorded Graph batches. The probe count
and individual transport limits still apply.
Each batch counts probes independently, even if another case is reading the same
variable. The runner skips background warming beyond the cap. A timeout on
a selected listing or an incomplete node check fails the bank. A list over
the value or byte cap still takes the usual countries fallback.
Replay compares the HTTP status, degraded flag and buffered answer, excluding
`trace_id` and `timing_ms`. A missing input fails even when Search recovers.
A changed case set or stage also requires a fresh recording.

The usual CI suite checks `baselines/eval-stages.json` against the system
prompts and response schemas. Review a changed model contract and record a new
bank before copying its `stages` object into that file. Keep the previous bank
for rollback.

## Check the durable memo

Run both commands against the same full bank in separate processes.

```sh
DFO_V2_ANSWER_MEMO=false .venv/bin/python -m search.eval.bank_cli replay "$bank"
DFO_V2_ANSWER_MEMO=true .venv/bin/python -m search.eval.bank_cli replay "$bank"
```

Both runs must match every recorded answer. The second runs the Search memo
with an in-memory store so the network stays blocked. Each case starts with
an empty store. When Search stores an answer, the runner repeats the request
and checks every field against the first reply. A hit must report
`extract_skipped: true` and zero model tokens. A memo fault, a different
answer, or a run with no verified hits fails the check.

Measure database latency separately. Apply migration `1000_memo.sql` on the
isolated v2 clone and set `DFO_REQUEST_METRICS=true` and
`DFO_V2_ANSWER_MEMO=true` on the API. Run the weekly sample across instances
and read `scripts/step_one_weekly.sql` in the linked log dataset. Check the
hit, miss, and fault counts and require a lookup p95 below 20 ms. Compare
release changes with changes in content and the hit rate.

Use pinned model names for the engine, decision model, binder, parser service and parser fallback.
Search keys answers by the configured names and the reader that read the query.
An answer on a fallback reading that the parsed door refuses is
served and kept in the instance's own cache, and the memo does not store it.
An injected client must expose its pin as `model_name` to participate. A new
pin starts cold. A rollback can reuse unexpired entries for the old pin if
the other inputs still match. Search skips durable reuse for explicit
`latest` and `-latest` aliases. It does not track model identifiers in provider
replies. If a provider changes behaviour under an unchanged name, change
the pin or bump the answer version to invalidate those entries.

The memo defaults to off. Switch it off to stop lookups and writes.
The daily `age-operations` task deletes expired rows with the switch off.
For the v2 rollback drill, prepare a reviewed push restoring the previous
application while retaining the deploy caller, migration files and history.
Switch off the memo, drain enabled instances and empty `datasets.memo`
before reverting the cleanup task. Keep the table for roll-forward.
For permanent removal, drop it in a new migration. Never delete applied
migration records or drop the table during a temporary rollback.
Use `datasets-maintenance admin purge --question TEXT` or
`datasets-maintenance admin purge --dataset ID` to remove a wrong answer.
Use a private shell for questions. The argument can appear in shell history.
## Parser and its fallback

The bank records both raw_text readers. The `parser` stage keeps each `/parse`
reply under `parser-<model>-<digest>`, where `<model>` is
`SEARCH_PARSER_SERVICE_MODEL` and the digest covers the query and the year.
The `fallback` stage keeps the Gemini fallback's raw sample under
`fallback-<model>@<prompt digest>-<digest>`: the reader id from
`parser_fallback.fallback_reader`, then a digest of the user message (query
and year), the `Target` schema and the sampling. Set
`SEARCH_PARSER_SERVICE_URL` while recording to read raw_text through a parser
service. The manifest records the model, and replay serves the parser from the
bank with no service. The recorder refuses a reply from another model. It
records a 422, which replay raises as the client does, so the fallback reads
that query.

The eval gate reads the committed reader bank, `corpus/readers.jsonl`, one
line per reading: the parser reply to each eligible raw_text query, and the
Gemini fallback's sample for each query whose reply the app would not use (a
422, a target the contract refuses, a reading that names a country or region the query
does not, or a reading the parsed door refuses).
Fill its misses for a year from a parser service, and from Gemini for those
fallbacks, then commit the file:

```sh
SEARCH_PARSER_SERVICE_URL=https://parser.example .venv/bin/python -m search.eval.reader_bank record
```

`record`, `coverage` and `serve` judge a parser reply against the graph release at
`GRAPH_RELEASE_URI`, and fail when it is unset.

`--stage parser` or `--stage fallback` records one stage, `--case-id` one
case, and `--year` another year. `python -m search.eval.reader_bank coverage`
exits 1 when the bank lacks a reading the app would ask for. The gate runs it
before each shard, serves each app's `/parse` with `python -m
search.eval.reader_bank serve`, which refuses to start on a gap unless given
`--allow-gaps`, and serves each app through `search.eval.reader_bank:replay_app`,
which answers the fallback from the bank. A reading either app asks for that
the bank lacks fails the shard. Base coverage checks head's queries
on the base tree's parser model, so a pull request that adds raw_text cases
or changes the parser model records base-model rows for those queries too. A new parser model, fallback prompt, fallback
model or year is a miss, so record before such a change reaches the gate, and
the next year before it starts.

## Pull requests

CI runs the full comparison in the `test-extras` job once the repository
has both `SEARCH_BANK_URL` and `SEARCH_BANK_SHA256` configured. The first
must be an HTTPS URL readable without credentials by all PR authors. The
second must be the SHA-256 digest of a reviewed tar.gz archive containing
only the four entries listed above at its root. Keep the resolver cache,
checkpoints and logs out. Never put a signed URL in these settings.

The digest enables the check. While configured, CI ignores earlier
passing trees because the bank can change independently of Git.
Once set, a failed download, checksum
mismatch, pilot manifest, missing read or changed answer fails the job.
Keep the digest unset until distribution is approved. The prompt and
schema checks run even without a distributed bank.

A read that times out or returns a server error gets two further attempts
after one and three seconds. Only the successful response enters the bank.
Authentication failures and rate limits stop recording immediately. To
allow a slow Gemini response, set `SEARCH_LLM_TIMEOUT_S=240` for the
recording process. Replay reads the recorded responses locally.

## Native v2 evaluation

The native scorer grounds public nodes, dataset definitions, explicit member
claims, and complete membership using bounded reads. It counts materialised
rows when the public definition, membership, and coverage establish an exact
count. Checks that need omitted fields or unsupported evidence remain
unverifiable. A catalogue refusal's documented next read can establish its
scope, and a recognised no-data reason determines its category. Unknown
reasons and ambiguous evidence remain unverifiable.

### Paired and nightly runs

The paired driver accepts `--api-version 2` to score native Search answers. The
manually dispatched gate and nightly workflows expose the same choice through
`native_v2`; their default remains v1. The native paired replay requires a
complete guide index on each app and checks that its digest stays unchanged.
It also uses a local reader-bank observer to count parser reads and a dedicated
`RECORDS_PRINCIPAL` to read complete dataset membership. A missing proof,
incomplete membership, or missing parser observation remains visible as an
infrastructure failure or an unverifiable check.

Each replay uses its own checkout's parser and fallback. The head's local driver
counts calls around that parser, verifies the imported checkout, and checks a
recorded read and its counter before evaluation starts.

The paired launcher injects a task client that rejects enqueues and lookups.
This also prevents the Datasets startup sweep. Both sides use temporary
databases. The driver seeds the unchanged resubmits before starting either
server. The deployed nightly performs read-only membership checks for those
in its selected tier before syncing or making any model requests. An absent
or empty record stops the run and identifies the case.

The deployed nightly does not expose the local replay's guide and parser proofs,
so those assertions cannot be established there. A parser sample that succeeds
after a retry also lacks an isolated counter. Do not switch the scheduled gate
to v2 until a complete baseline and equivalent evidence are available.
The native nightly runs when it cannot identify the served data build; it does
not use an uncertain fingerprint to skip evaluation.

### Native answer recordings

Record into a fresh directory. Use the same version for both steps. A replay
rejects a bank from a different API version. A recording without a version
belongs to v1.

```sh
.venv/bin/python -m search.eval.bank_cli record "$bank" --api-version 2
DFO_V2_ANSWER_MEMO=true .venv/bin/python -m search.eval.bank_cli replay "$bank" --api-version 2
```

For a pilot, add `--case-id std-01` to the recording and `--pilot` to the
replay. The memo check compares cold and warm answers and verifies a hit.
Keep the optional CI bank disabled until a complete native recording has
passed replay and its archive and digest have been reviewed.

### Paired control

The [control table](../baselines/search-v2-control.tsv) records the request
hash, HTTP outcome, answer verdict, and parser evidence for each of 561 fixed
questions. Both versions returned HTTP 200 on 559 questions. The v1 request
for `cur-crs-france-unit-xdr` returned 501. The v1 run for `nd-07` could
not be replayed, so the comparison excludes it.

Of 560 scored v2 answers, 240 passed, 76 failed, 220 lacked evidence, and
24 did not reach the answer check. To isolate gaps in the checks, the control
used the same v2 answer for both revisions and for confirmation. The gate
reported 308 unchanged and blocked 252. An unchanged answer can still be wrong.
The control measures neither model variation nor the cost of a new run.

Of the 146 core questions, 63 were blocked. Parser counts were missing for
46. Even after setting aside missing parser evidence, 22 still lacked other
evidence. Keep these cases visible when assessing readiness. The table
records observations and grants no exceptions.

## Step 1 measurement window

Use the isolated project's linked dataset after checking the new sink with a known API event. Record start and end timestamps and the exact Cloud Run revision for each traffic sample. Compare the same approved requests in both runs. Run the query once per revision with `MEMO_ENABLED` set to `false` or `true`. Both runs report latency and swaps. The enabled run requires at least one timed hit or miss. A failed stream counts as an error even after HTTP 200. `wall_p95_ms` covers successful resolves and `all_requests_wall_p95_ms` includes failures. Token totals cover reported usage only. Check `missing_input_token_counts` and `uncounted_calls` before comparing arms. Aborted calls may still incur charges. Compare these counts with the client replay log, including errors that never reached Search.

```sh
bq --project_id=v2-fin-observatory --location=northamerica-northeast1 query \
  --use_legacy_sql=false \
  --parameter="window_start:TIMESTAMP:$START_UTC" \
  --parameter="window_end:TIMESTAMP:$END_UTC" \
  --parameter="memo_enabled:BOOL:$MEMO_ENABLED" --parameter="revision:STRING:$REVISION" < scripts/step_one_weekly.sql
```

A missing release event is inconclusive. Confirm that at least one API process spans the controlled mixer change and observe its release swaps before assessing invalidation.
