# Search

Search turns a question into a dataset definition that DFO can build. It reads plain text, or a request already split into fields, and finds the variables that measure what was asked. It binds the places, dates, sources, and units, and checks that data exists. It answers with a definition and a sentence that says what it covers. It names a ranking or a growth rate that the question asked for, and leaves the calculation to others.

Search serves no route. `dfo_apis.v2` serves `POST /v2/search/resolve`, `GET /v2/datasets/{id}/options`, `GET /internal/search/catalogue`, and `POST /internal/search/stated-scope` with the dependencies this package loads, and [the contract](../../contract/v2/openapi.yaml) states what they accept and return.

## Words used here

- A **part** is one measure of a question. "Population and GDP in Brazil" has two, and each is resolved alone and has a status.
- A **shape** is a group of variables that differ only in the values of their constraints, such as ODA disbursements by sector. Search elects a shape first, and the members of it afterwards.
- A **Spec** is a definition with its resolved facts. Its `spec_id` hashes the identity alone: shape, slots, entities, open roles, facets, and window.
- A **mint** is the Datasets build that turns an identity into stored data.
- A **door** is a way in: `raw_text` for a question, `parsed` for fields, and `dataset_resubmit` for a stored definition, which no public request reaches.

## Map

Search has two packages. `src/search` has the engine that runs a request. `src/dfo_apis/search` has the parts that Datasets and `/v2` use too, so it must not import `search` at run time.

| Package | What is in it |
| --- | --- |
| `search.engine` | `core.py` runs a request, `fanout.py` runs its parts, and `conjoin.py`, `same_shape.py`, and `assemble.py` join their answers |
| `search.engine.entry` | The doors: reading the question, and corrections to that reading |
| `search.engine.region` | One part from start to end. `pipeline.py` has the phases and `state.py` what they share |
| `search.engine.options`, `.sources` | The values that can replace one in a stored dataset, and the other datasets that publish the same quantity |
| `search.scope` | The choices a request for a whole total makes |
| `search.catalogue` | The counts and examples for new visitors ([runbook](../../deploy/search-catalogue.md)) |
| `search.eval` | The eval cases, checks, and gate ([corpus](../../corpus/README.md)) |

The layers of `dfo_apis.search`, from top to bottom. A layer imports only those below it, and `.importlinter` enforces this.

| Package | What is in it |
| --- | --- |
| `retrieval` | Reads of the graph and SDMX, read plans, unit conversion |
| `binding` | The binders, which choose a shape, and the house policies |
| `reading` | What the words of a question say: quantities, dates, units, roles, sources |
| `scope` | The scope axes: sector, region, measure basis, provider |
| `render` | The sentences |
| `families` | Shapes, their members, and the values they share |
| `runtime` | Settings, deadlines, model clients, the response cache, errors |
| `models` | The typed request and answer |

Import each name from the module that defines it, since the packages re-export nothing. An alias would let a test patch a name that the code does not read.

The facts about sources and codes are in another package, `dfo_data_tools.indexes`: `code_index` for the datasets, codes, and conventions we declare, and `origin_catalogue` for the sources we admit.

## The order of a resolve

1. **Look in the cache.** A `raw_text` question is looked up by its words before any model reads it.
2. **Read the question.** The parser service reads it, or Gemini when that service is not set or fails. A question about what data DFO has, or one outside its subject, is answered here unless it names a measure.
3. **Interpret the parts.** A `parsed` request starts here. The names in a request of several parts are resolved in one call.
4. **Run one leg per part, side by side.** Each leg runs recall once, then the phases below until one returns a result.
5. **Join the legs.** Parts with one shape merge where they can, the sentence of the whole answer is composed, and the other sources are listed.
6. **Withhold.** Figures of withdrawn datasets are left out, after every cache.

The phases of a leg are recall and then `_PHASES` in `region/pipeline.py`:

| Phase | What it settles |
| --- | --- |
| `_phase_recall` | Candidate variables from the graph's resolver, or from the code index when the part names a publisher's code |
| `_phase_resolve_places` | The part's currencies, then the set of places behind each name |
| `_phase_check_entities` | Refuses a name that did not resolve, before the bind call |
| `_phase_derive_shapes` | Groups the candidates into shapes, and starts the UN search beside them |
| `_phase_prune_and_rank` | Drops shapes that cannot answer, and ranks the rest into a menu |
| `_phase_bind` | A binder elects a shape and its values, and the house policies run |
| `_phase_settle` | Repairs the bindings and applies declared defaults |
| `_phase_place_bindings` | Puts the places on roles: subject, provider, recipient |
| `_phase_facet_requests` | Binds the unit |
| `_phase_unit_hold_shape` | Applies the unit that a publisher's code fixes |
| `_phase_materialise` | Checks which members have data at the places and dates, and tries stand-ins when none has |
| `_phase_outcome` | Sets the status, and builds the Spec or the refusal |

A leg can run the phases again. `_fill_gap` runs them over the UN's variables, and `_default_after_others` over datasets that publish later years than the default. A part that read "multilateral" as the name of a provider starts again without that reading when no answer binds it.

## Decisions

### What an answer promises

- **Search elects exactly what a mint would.** Previews, counts, and members follow the same rules as the build: the elected dataset, the facet defaults the graph declares, and one period for all variables under `latest`. Otherwise the answer would describe a file that the download does not give. So every read plan passes through `read_plan.in_elected_datasets`, and a failed read of the facet declarations fails the part.
- **Every door agrees.** A first answer, a resubmit, the options list, and a mint resolve the same members, name the same dataset, and refuse the same places and facets. An option offered by one and refused by another is a fault, so change the function they share.
- **No part is dropped in silence.** Each part has an entry in the answer, in query order, with a refusal when it has no data. A warning says when a question had more parts than the limit. Two parts that resolve to one definition share its `spec_id`, except where one code is inside the other, since that question asks for both figures.
- **What the question asked and did not get is stated.** A difference between the two is a departure. Requirements are recorded as they are read, and judged once, on the final answers (`requirements.judge`), so the sentence, the trace, and the refusal agree.
- **What Search assumed is stated apart.** The measure, the price basis, and an open period are not listed as assumptions, because the heading and its byline state them.
- **An exclusion is not part of the identity.** "Not from the CRS" binds the dataset that serves in its place. When it changes nothing, the identity is the plain question's.

### How a reading is chosen

- **Scores rank, rules decide.** A similarity score puts shapes in order and drops those below a floor. It never sets a status: `status_rule.py` offers several readings only when they differ on something the question left open and have data.
- **House policies settle conventions, not the model.** "Aid" fits several shapes that differ by convention alone, such as net or gross. `house_policy.py` chooses among them in a fixed order. A binder runs the policies exactly once on a reply that elects a shape, through a fallback too, because a second run would narrow a choice already made. A policy never sets aside a value the question named.
- **The dataset is chosen after the bind.** A question of aid to a recipient answers from DAC2a, a provider's total from DAC1, and a sector from the CRS. One step after the election moves the part there when that dataset can state every value and breakdown asked for, and has data there unless the first choice has none either.
- **The measure basis follows the OECD.** A provider's total is in grant equivalents from 2018 and net before it, a recipient's total is net, and a part with a sector, instrument, or modality is gross. The words of the question win.
- **The UN is searched second.** Its resolver scores on another scale, so the two lists cannot be ranked together. The UN search starts beside ours, and its answer is used only when ours does not find data or our binder doubts its choice. A refusal over a place or an ambiguous source stands.
- **A publisher's code replaces recall.** A part that names a code, such as `DT.TDS.DEGG.CD`, reads only the variables filed under it, in the dataset that files it, and runs no UN pass. Search refuses a code it cannot answer exactly, and gives the cause.
- **A role that is not named is a total.** "ODA to Kenya" reads the published total over providers where the source has one. Search lists each provider only when asked, with "by provider" or `open_roles`. A published total never stands in for a ranking or a filter over the side.
- **ODA counts official providers.** Private providers are left out of the provider side of ODA variables, and the answer says how many.
- **DAC2a totals leave out core contributions.** DAC2a lists multilateral agencies as recipients, so a provider's total there would count money given to them as a flow. A fresh DAC2a answer therefore reads the bilateral destinations alone, as a declared composite, and the wider total is an option.

### Failures, time, and money

- **A failed read is never read as "no data".** A read that is lost marks the answer degraded, and one cut by its time budget marks it cut. Neither is stored in a cache. Note each one through `degraded_reads.note_lost_read` or `fail_open_reads`.
- **The first reason that applies is the one reported.** `NO_DATA_RESOLUTION_ORDER` is the order of `no_data` reasons, and the phases follow it, so the first refusal is the right one. Nothing enforces the order: moving a check can change the reason. The exception is `entity_set_too_large` for an elected shape, which comes after `variable_not_resolved` because the count depends on the shape's roles.
- **A settling writes at the end.** `_phase_settle` changes the shared state only in `_install`, so each alternative settles from the same start.
- **A soft deadline comes before the hard one.** At the soft deadline a request answers with the parts that finished, and the others say `timed_out`. The hard cap ends the request with a 504 a moment later.
- **A model call outside a spend scope is not sent.** `runtime/clients/spend.py` raises, so a path that loses its context cannot spend unmetered. `/v2` reserves the cost first.
- **Drop a raised error.** Code that keeps a reference to an exception keeps every frame of the search in memory. Use `errors.raise_if`.
- **Logs have no query text.** The `resolve` line has a keyed digest of it, and errors are logged by type where their message could quote it.

### Caching and withdrawn data

- **The response cache has two layers.** The first is keyed by the words of a question and the reader expected to read it, the second by the parsed request. The keys have everything else an answer depends on: options, build, model, binder, day, and the versions of the graph, coverage, and catalogues. An answer that read words missing from a key is not stored under it. `test_response_cache_signals.py` fails on a new read of the question's text that nobody has ruled on.
- **Withdrawn figures go after every cache.** A cached answer must follow a takedown, so `withheld_figures.py` checks each Spec as it is served. It compares content as well as ids, because one dataset can have a version 1 id and two version 2 ids. When the list of withdrawals cannot be read, the last one serves for ten minutes, and then every figure is withheld.
- **A new field needs a ruling.** `withheld_fields.py` says for each field of an answer whether it stays when the figures go. A field with no row raises, and a test fails.

## Limits

Most limits are in `dfo_apis/search/runtime/config.py`, with the reason beside each.

| Limit | Value |
| --- | --- |
| Characters in a question | 2,000 |
| Parts of a request | 6, or 32 when every part names a publisher's code |
| Distinct places and organisations in a request | 96, and 16 in a part |
| Places in one Spec | 256, since SDMX filters go in the URL |
| Shapes on a menu | 8 |
| Readings offered for a part | 6 |
| Time for a request | 45 s, then 2 s to finish. 90 s for a stored definition whose members need a full read |

Some limits are about what Search can know:

- A series listed in more than 5,000 places answers a question that names no place with its countries only.
- SDMX serves DFO's variables alone, so a variable of base Data Commons or the UN cannot be read by provider and recipient.
- Two stored definitions of the same content with different forms, such as a region and the list of its members, count as two when one is withdrawn. Withdraw both.

## Settings

[The API reference](../../docs/reference.md#settings) lists the main variables and `config.py` has all of them, as `SEARCH_` and the field's name in capitals. These need a decision or depend on each other:

| Variable | What to know |
| --- | --- |
| `GEMINI_API_KEY`, `SEARCH_GRAPH_BASE`, `GRAPH_RELEASE_URI`, `ORIGIN_CATALOGUE_URI` | Required by a live service. |
| `SEARCH_BINDER` | `jev`, the default, asks Jev and falls back to Gemini. `gemini` asks Gemini alone. `shadow` answers with Gemini and compares a sample with Jev. `jev` and `shadow` need `TYPESAFE_API_KEY`, and the service does not start without it. |
| `SEARCH_JEV_MODEL` | Keep a versioned id. The thresholds are fitted on one version, and the `jev-latest` alias moves. |
| `SEARCH_PARSER_SERVICE_URL` | The parser that reads `raw_text`. Empty reads every question with Gemini. |
| `SEARCH_STUDIO_ROUTER` | `off` stops routing questions to Studio, with no client deploy. |
| `SEARCH_REQUEST_TIMEOUT_S`, `SEARCH_FINALISE_GRACE_S` | Keep their sum under 50 seconds, when the MCP server gives up on a resolve. |
| `SEARCH_UN_FIRST_PASS_WAIT_S` | How long a part waits for the UN search. At most `SEARCH_UN_RESOLVE_TIMEOUT_S`. |
| `SEARCH_QUERY_HMAC_KEY` | The key of the digest in the log. A new key starts the count of repeated questions again. |

## Reading the logs

Each resolve ends with one line, `resolve ` and a JSON object. To find out why an answer was slow or incomplete, read these members:

- `timed_out` and `degraded_leg`. A part that timed out and a part that failed look alike in the answer, and only `degraded_leg` marks the failure.
- `not_stored`, the reason an answer stayed out of the cache: `timed_out`, `degraded_leg`, `read_cut`, `size`, or `not_cacheable`.
- `reader` and `fallback_reason`, which say who read the question.
- `by_step`, `parts_by_step`, and `graph_by_phase`. The last adds up the times of parallel reads, so it can exceed the time that passed.

Two other events need action. `withholding_failed`, at ERROR, means a part was served without its figures because of a fault, often a field with no row in `withheld_fields.py`. `withdrawn_datasets_unchecked`, at start, means the process has no Datasets store and shows figures without checking for withdrawals.

## Change it safely

1. Run the tests of the package you change, then `just test tests/apis/search/`.
2. Run the eval cases your change can affect against a local app:

   ```bash
   just eval-app 8100
   just eval-run http://127.0.0.1:8100 --test-accounts --file crs
   ```

3. Add a case to `corpus/` for the behaviour you add or fix, and run `just corpus-check`.
4. Ask for the eval gate on the pull request with the `run-eval` label ([the paired gate](../../docs/development.md#the-gate-on-a-pull-request)). It runs on the Gemini binder, so test a change to the Jev path in an app with `SEARCH_BINDER=jev`.

A change to an identity changes `spec_id`s, and stored ids are permanent. Do not change what an existing identity means.

### Add a scope axis

A scope axis is a choice about how a part is counted, such as net or gross. Each has options, a default, and an edit of the identity for each option.

1. Add the name to `ScopeAxis` in `models/terms/vocab.py` and to `SCOPE_OPTION_ID_PATTERN` beside it. Defaults are derived in the order of the list, so put the axis after those its default depends on.
2. Add its option ids to `scope/vocabulary.py`, as `<axis>:<value>`. An option has the same id on every part.
3. Say in `AXIS_BINDING` of `scope/edits.py` what its options edit. A new kind of edit also needs a row in `EDITS`. An edit must replace whatever another option put there.
4. Write its rule in `scope/axes/` and add it to `AXIS_RULES` in `scope/rules.py`. The rule returns the axis's table, or `None` when the part has no such choice. It reads the identity and the facts it is given, and no global state, so a stored dataset offers what its search offered. Declare options that exclude each other in `CONFLICTS`.
5. Put its conventions in `scope_conventions.py` of the code index, and add each table to `rule_version`, which marks the scopes compiled under other rules.
6. Write an `AxisRecord` where the part settles the axis. If words can state it, read them in `reading/matches/stated_scope.py`. An entry from the words wins over one from the conversation, and both win over the default.
7. Add the axis to the contract's option ids, and to `v2/scope_names.py` if its public name differs, as `provider` is `flow_scope`. Then run the commands in [the contract's README](../../contract/v2/README.md).
8. Add tests in `tests/apis/search/scope/` and cases to the corpus.

An axis that only a request for a whole total reads, as `donor` and `recipient`, has its rule in `SIDE_RULES` of `search/scope/whole.py` instead.

### Add a source

Search finds a source's variables once they are in the graph and the origin catalogue admits them.

1. Admit it. A DFO import is admitted by its provenance. A base or UN source needs an entry in `registry.toml` ([origin catalogue](../../deploy/origin-catalogue.md)). Add an `[[alias]]` there when people use a name the catalogue does not have.
2. Declare it in `DATASETS` of the code index's `declarations.py` if its variables use coded values or flow roles, or if it competes with a dataset already there. These fields need thought:
   - `label` must be true of every row, since a word of it in the question counts as answered.
   - `rank` decides which dataset serves when several can. Each rank is used once.
   - `opt_in` keeps the dataset out of questions that do not name it, unless no other publishes the measure.
   - `house_default_for` makes it the default for a kind of question. Each kind has one dataset.
   - `default_after_others` lets an `opt_in` dataset answer for years the defaults have not published yet.
   - `invariants` become part of the meaning of stored identities. A table whose invariant changes needs a new provenance.
3. Declare its code systems in `CODE_SYSTEMS`, and in `QUANTITIES` the quantities it shares with other datasets, so that it is offered as another source. Codes of two tables that mean one thing are one `Concept` in `declared_words.py`.
4. Deploy, and wait for the next [graph release](../../deploy/graph-release.md). Most declarations reach Search in the release, which the job rebuilds when they change.
5. Add a case file for the source in `corpus/`, and its measure families in `corpus/families/`.

### Add a warning code

1. Check that it is a warning. A difference between the answer and the question is a departure, and a part with no answer has a `no_data` reason.
2. Add the constant to `models/parts/warning_codes.py` and the code to `WARNING_CODES` in `engine/codes.py`. A test finds every `Warning(code=...)` in the source, so pass a literal or a constant.
3. If it says that a read did not finish, add it to `INCOMPLETE_READ_CODES`, or a cache will keep the incomplete answer.
4. If it explains a missing preview, add the same code to `ObservationsOmissionReason` in `models/terms/vocab.py`. The two lists are kept in step by hand.
5. Decide if `/v2` serves it. To serve it, add it with its severity and `params` to `x-warning-codes` in the contract and run the commands in [the contract's README](../../contract/v2/README.md). To leave it out, add it to `DROPPED` in `v2/answer/served_warnings.py` with the reason. A code in neither place is left out of the answer and logged.
6. Add a code that is served to `contract/registries/codes.json` and its copy in `packages/spec-kit`. If `params` has a `why`, list its values in `warning-reasons.json`. [The contract tools](../../contract/tools/README.md) check both.
7. To assert it in an eval case, add the code and door to `ASSERTABLE_WARNINGS`. Add only a pair that does not depend on a model's reading.
