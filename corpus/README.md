# Eval corpus

The cases the Search eval sends to the engine, and what a correct answer to each looks like. [docs/development.md](../docs/development.md) covers how cases are scored, the paired gate, the nightly run and the CI workflows.

## Case format

Each `corpus/*.yaml` file is a YAML list of cases, one file per source. Measure families live in `corpus/families/<source>.yaml`. `src/search/eval/cases.py` defines both as pydantic models, and `just corpus-schema` prints the JSON schema with every field and tag value.

```yaml
- id: dq-crs-061
  query: gender equality aid to Afghanistan
  why: Gender marker is dropped; only purpose codes 15170 and 15180 answer, or the qualifier is refused.
  tags: { theme: gender, entity: country, direction: destination_only }
  known_failure: { issue: 757, checks: [measure] }
  expect:
    entities: [{ dcid: country/AFG, role: destination }]
    window: { kind: all }
    definite:
      measure:
        family: crs.disbursement_gross
        bound: { crsPurpose: [CRSPurpose15170, CRSPurpose15180] }
    no_data: { reason: qualifier_not_bound, category: absent }
```

- `why` is one present-tense line of at most 200 characters saying why the answer is right.
- `door` is `raw_text` (default), `parsed` (with a `parsed` list) or `dataset_resubmit` (with a `resubmit` body).
- `slice: holdout` and `activation: pending_data:<dataset>` (data not yet imported) keep a case out of the gate. So does a `{gl: "..."}` value, which marks a value to be confirmed against the graph.
- `known_failure` names the checks the engine fails today and the issue tracking the fault. Keep the expectation correct.
- `repeat` (at least 2) takes that many fresh runs on each side of the gate, which must all agree.
- `tags` describe a case for reports and never change what it asserts. A tagged case must tag `door` with its door. `climate` is climate finance, `climate_energy` also covers energy, emissions and pollution, and `profile` is who asks. A new value goes in its `Literal` in `cases.py`.
- Run records also tag each case `answerability:` with each kind of answer it accepts: `answer` (definite, mixed or catalogue), `candidates`, `no_data` or `decline` (unsupported, declined or a problem document).

### Expected answers

`expect.kind` is `resolution` (default), `catalogue` or `declined`, or a list of them. A resolution case needs at least one status key: `definite`, `candidates`, `no_data`, `unsupported` or `mixed`. Fields under a status key apply when that status returns, and fields beside the keys apply to every accepted status. Write `definite: {}` to accept a status with nothing more to assert.

The usual fields are `measure` (a `family` or inline `shape`, with `bound`, `open` and `stat_vars`), `entities` (the exact set of `{dcid, role}`), `provenance`, `window`, `unit`, `operations`, `open_roles`, `warnings`, `warnings_absent`, `assumptions`, `exclusions` and `departures`. A multi-part question uses `parts`, one block per part.

- In a `shape`, an omitted key is not asserted and `null` asserts absence. Use `stat_vars` only where the StatVar is the answer.
- A family fixes the Data Commons origin, provenance, partial shape and fixed slots that a kind of question resolves to. A case cannot bind a fixed slot to another value.
- A group read as its members is `expands: true`, named by `dcid` (preferred), `group_id` or `label`. Add `or_total: <dcid>` where the published total is also right.
- A warning code must be allowed for the case's door in `search.eval.assertable_warnings.ASSERTABLE_WARNINGS`, because a warning that depends on model output is unstable.
- Assert `total: true` only where the question asks for one figure, since many questions accept a breakdown.
- A definite answer also passes a block that accepts `candidates` and has no `definite` key, when it is one of the candidates.

### Intents and noise

Cases with the same `intent`, in any file, are the wordings of one question and must have the same `expect`. A variant whose correct answer differs says why in `intent_delta` and is left out of the comparison. `corpus/noise.yaml` asks base questions again with typing and paste noise. Each noisy case shares its base's `intent` and `expect` and is tagged `probe: noise`. Do not add whitespace-only noise, which only tests the response cache.

### Tiers

A case gates when it is in the `main` slice, is `live`, has no `gl` value and every check it asserts has an evaluator. The Sunday run takes every such case. A pull request's gate takes the `tier: core` cases plus every case the pull request adds, changes or makes eligible.

Core is defined by coverage: each tag value (except on `conjunction`, `overlap`, `probe` and `none`), dataset, answer kind and `known_failure` issue needs two eligible core cases, or all of them where there are fewer. A case with a `known_failure` counts only for its issue. A new case may therefore have to join core, and `tests/eval/test_corpus_tiers.py` lists the candidates when there is a gap.

Editing `query`, the door or `expect`, or a family the case names, makes the gate treat the case as new. Editing a family runs every case that cites it without a base comparison.

## Add and check a case

1. Add the case to `corpus/<source>.yaml`.
1. Run `just corpus-check`. It validates the corpus and lists each case that cannot gate, with the reasons.
1. Score it on a local app. `just eval-app` needs `GEMINI_API_KEY`, `GRAPH_RELEASE_URI` and `ORIGIN_CATALOGUE_URI`, and scoring needs the graph settings and `GRAPH_RELEASE_URI`.

```sh
just eval-app 8100
just eval-run http://127.0.0.1:8100 --test-accounts --case <id>
```

4. The offline suite runs every case, so record its LLM, graph and SDMX fixtures with `just record-fixtures --file <file stem> --ids <id>`. This also needs `SEARCH_GRAPH_BASE`.
1. For a new `raw_text` query, add its reading to the reader bank (below) and commit `corpus/readers.jsonl`.

## Record and replay the eval bank

The eval bank records one run of every eligible case so that it can be replayed offline. Keep staged files, model replies and answers in private storage outside the checkout. Use the dev graph and corpus, and never put a production clone in a bank.

### Record

Recording spends model credits and reads the graph. Use the eval reader's credentials and the environment of `.github/workflows/eval-gate.yml`: `GRAPH_RELEASE_URI`, `ORIGIN_CATALOGUE_URI`, `GEMINI_API_KEY`, `SEARCH_GRAPH_BASE`, `SEARCH_GRAPH_TOKEN` and `SEARCH_BINDER=gemini` (or `TYPESAFE_API_KEY` to bind on Jev). Install the `engine` and `eval` extras, and use a fresh process for each command.

```sh
export DATASETS_GRAPH_BASE_URL="${SEARCH_GRAPH_BASE}/core/api"
export DATASETS_SDMX_BASE_URL="$DATASETS_GRAPH_BASE_URL"
export DATASETS_GRAPH_TOKEN="$SEARCH_GRAPH_TOKEN"
bank="$(mktemp -d)"
.venv/bin/python scripts/stage_eval_data.py --head . --base . --dest "$bank"
.venv/bin/python -m search.eval.bank_cli record "$bank"
```

The bank is `graph-release-head/`, `origin-catalogue/`, `manifest.json` and `reads.json.gz`. If recording stops, repeat the command in the same directory to reuse the reads made so far. Changed cases, stages or staged files need a fresh directory. For slow Gemini replies set `SEARCH_LLM_TIMEOUT_S=240`.

To try a few cases first, stage a separate directory, record with `--case-id std-01 --concurrency 1` (repeat `--case-id` for more), and replay with `--pilot`.

### Replay

Replay needs the same dependencies and no credentials or graph settings. Run it twice to catch ordering differences.

```sh
PYTHONHASHSEED=0 .venv/bin/python -m search.eval.bank_cli replay "$bank"
PYTHONHASHSEED=987654 .venv/bin/python -m search.eval.bank_cli replay "$bank"
```

A missing input, a changed case set or model stage, or a different answer fails the run.

### Reader bank

`corpus/readers.jsonl` is the committed bank of parser and Gemini fallback readings that the eval gate serves. A new `raw_text` query, parser model, fallback prompt, fallback model or year is a miss, and a missing reading fails the gate. Record before such a change reaches the gate, and record the next year before it starts. `record` needs `GRAPH_RELEASE_URI`, a parser service and, for fallbacks, `GEMINI_API_KEY`.

```sh
SEARCH_PARSER_SERVICE_URL=https://parser.example .venv/bin/python -m search.eval.reader_bank record
.venv/bin/python -m search.eval.reader_bank coverage
```

`--stage parser` or `--stage fallback`, `--case-id` and `--year` narrow a recording. The gate also checks the head's queries against the base's parser model, so a pull request that adds `raw_text` cases or changes the parser model records rows for the base's model too.

### Model stages and the CI bank

CI checks the system prompts and response schemas against `baselines/eval-stages.json`. When a model contract changes, review it and record a new bank before copying its `stages` object into that file. Keep the previous bank for rollback.

CI's `test-extras` job replays the full bank when the repository variables `SEARCH_BANK_V2_URL` and `SEARCH_BANK_V2_SHA256` are set. The URL is HTTPS, readable without credentials by every pull request author, and never a signed URL. The digest is that of a reviewed `tar.gz` with only the four bank entries at its root, without the resolver cache, checkpoints or logs. Setting the digest enables the check, so leave it unset until distribution is approved.

## Flow direction set

`corpus/direction/role_direction_cases.yaml` tests, offline and with no model or graph call, which named place a query states as donor (`origin`) and which as recipient (`destination`). Each record has `id` (`dir-<category>-NN`), `category`, `query`, `entities` (`surface`, `dcid`, `expected_axis`) and `note`.

`expected_axis` is `origin` or `destination` only when the query's wording states it, by a preposition, a verb, a possessive, juxtaposition or the passive voice. Otherwise it is `unspecified`, even where world knowledge suggests an answer.

```sh
uv run scripts/eval_role_direction.py --scanner corpus.direction.role_text_pinned:detect_directions
```

A scanner takes `(query, [(surface, dcid), ...])` and returns one verdict per entity. `role_text_pinned.py` is a frozen earlier scanner kept as the baseline, and `tests/scripts/test_role_text_pinned_baseline.py` pins its score.
