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
Replay compares the HTTP status and the answer, excluding
`trace_id` and `timing_ms`. A missing input fails even when Search recovers.
A changed case set or stage also requires a fresh recording.

The usual CI suite checks `baselines/eval-stages.json` against the system
prompts and response schemas. Review a changed model contract and record a new
bank before copying its `stages` object into that file. Keep the previous bank
for rollback.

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
has both `SEARCH_BANK_V2_URL` and `SEARCH_BANK_V2_SHA256` configured, for a
bank recorded with `--api-version 2`. The first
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

The eval gate, the nightly run and CI all score `/v2` answers. The two workflows
pass `--api-version 2`, the only value the drivers accept, and have no input to
choose a version.

`eval-gate.yml` runs `scripts/eval_paired.py` on a pull request's merge commit
and on its base, in shards. It starts on a non-draft pull request into `main`,
and on the `run-eval` or `run-eval-full` label (`eval-request.yml`). It runs the
core cases and every case the pull request adds or changes, or every eligible
case under the scope `full`. Each shard writes its report to its run summary. The
workflow posts the merged report as one pull request comment, and its check is
`Eval gate`. The check passes when the eval judged the pull request, whatever it
found, and fails when it could not.

`eval-nightly.yml` runs `search.eval.sync --nightly` against the deployed dev
service: every eligible case on Sunday, and the core cases from Monday to
Saturday. A dispatch takes the tier as its one input. The report goes to the run
summary and to Langfuse.

`ci.yml` replays the recorded bank with `search.eval.bank_cli replay` when
`SEARCH_BANK_V2_SHA256` is set (see Pull requests above).

Every question proves a service account with the `publish` grant, so the service
counts it as a first-party caller's and not a guest's, and complete dataset membership
is read with the `records` grant. The gate's local apps admit the test accounts of
`tests/service_accounts.py`, which the gate asks as because it passes `--test-accounts`.
Without that option an eval sends no test token. A target that answers 401 or 403 stops
the run with exit code 2, and no refusal is scored. On dev the caller is the nightly's
own account, whose ID token `search.eval.apis_auth` sends in `x-dfo-service-token`, so
`DATASETS_PRINCIPAL_ACCOUNTS` there lists that account under both grants.

The paired replay requires a complete guide index on each app and checks that its
digest stays unchanged. It also uses a local reader-bank observer to count parser
reads. A missing proof, incomplete membership, or missing parser observation remains
visible as an infrastructure failure or an unverifiable check. A check that
neither side of a paired run can verify does not fail the run, and nor does one
the nightly cannot verify, except `structural`. Both reports count and name these
checks.

Each replay uses its own checkout's parser and fallback. The head's local driver
counts calls around that parser by the `x-eval-request` id of each post, which the
replay app forwards. Every attempt has its own id, so a retried sample keeps the count
of the attempt it scores. It also verifies the imported checkout, and checks a
recorded read and its counter before evaluation starts.

The paired launcher injects a task client that rejects enqueues and lookups.
This also prevents the Datasets startup sweep. Both sides use temporary
databases. The driver seeds the datasets the cases describe before starting either
server. The deployed nightly performs read-only membership checks for those
in its selected tier before syncing or making any model requests. An absent
or empty record stops the run and identifies the case.

The deployed nightly does not expose the local replay's guide and parser proofs,
so those assertions cannot be established there.
A scheduled core run is skipped when the graph release and origin catalogue the
service serves are the ones the last judged run saw. It runs when it cannot
identify either. The service does not report its catalogue build, so the core run
is not skipped today.

### Native answer recordings

Record into a fresh directory. A replay refuses a bank whose manifest does not
state API version 2.

```sh
.venv/bin/python -m search.eval.bank_cli record "$bank" --api-version 2
.venv/bin/python -m search.eval.bank_cli replay "$bank" --api-version 2
```

For a pilot, add `--case-id std-01` to the recording and `--pilot` to the
replay. Keep the optional CI bank disabled until a complete native recording has
passed replay and its archive and digest have been reviewed.

## Step 1 measurement window

Use the isolated project's linked dataset after checking the new sink with a known API event. Record start and end timestamps and the exact Cloud Run revision for each traffic sample. Compare the same approved requests in both runs. Run the query once per revision. Each run reports latency and swaps. A failed stream counts as an error even after HTTP 200. `wall_p95_ms` covers successful resolves and `all_requests_wall_p95_ms` includes failures. Token totals cover reported usage only. Check `missing_input_token_counts` and `uncounted_calls` before comparing arms. Aborted calls may still incur charges. The query counts the questions whose log line carries `search.answered`. A question whose caller left before the result, and one refused before Search or for capacity, carries none and is not counted, so compare these counts with the client replay log.

```sh
bq --project_id=v2-fin-observatory --location=northamerica-northeast1 query \
  --use_legacy_sql=false \
  --parameter="window_start:TIMESTAMP:$START_UTC" \
  --parameter="window_end:TIMESTAMP:$END_UTC" \
  --parameter="revision:STRING:$REVISION" < scripts/step_one_weekly.sql
```

A missing release event is inconclusive. Confirm that at least one API process spans the controlled mixer change and observe its release swaps before assessing invalidation.
