# Eval corpus

The cases the Search eval sends to the engine, and what a correct answer to each looks like. `src/search/eval/cases.py` defines the format as one pydantic model, `Case`. `just corpus-schema` prints its JSON schema.

## Layout

Each `corpus/*.yaml` file is a YAML list of cases. Measure families live in `corpus/families/<source>.yaml`, each a mapping from family id to family. A family id is unique across files. `corpus/direction/` is a separate harness with its own format.

`just corpus-check` (`scripts/eval_corpus.py check`) loads every case with its families and fails on a schema error (a tag outside its axis's vocabulary among them), a duplicate id or YAML key, an unknown family, a `why` over 200 characters, a `known_failure` naming an unknown check, or an intent whose variants expect different answers. It also prints each case that cannot gate, with the reasons.

## A case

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
        bound:
          {
            crsTypeOfFlow: CRSTypeOfFlow10,
            crsPurpose: [CRSPurpose15170, CRSPurpose15180],
          }
    no_data: { reason: qualifier_not_bound, category: absent }
```

| Field                  | Meaning                                                                                                                                                 |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `id`                   | Lower-case letters, digits and hyphens; unique across all files.                                                                                        |
| `query`                | The question text.                                                                                                                                      |
| `door`                 | `raw_text` (default), `parsed` with a `parsed` list of `dfo_apis.search.models.doors.request.ParsedPart`, or `dataset_resubmit` with a `resubmit` body. |
| `resubmit`             | `variable_text`, `shape`, `slots`, and optional `entity_dcids`, `origin_dcids` and `facets`.                                                            |
| `include_observations` | Asks for the observation preview on the request.                                                                                                        |
| `studio_routing`       | Lets a raw_text question route to Studio, so a growth, explain or report operation is met by the answer's route.                                        |
| `slice`                | `main` (default) or `holdout`. Holdout cases never gate.                                                                                                |
| `activation`           | `live` (default) or `pending_data:<dataset>` for data not yet imported.                                                                                 |
| `tier`                 | `full` (default) or `core`. Core cases run on every pull request's eval gate and the scheduled core runs; every eligible case runs on Sunday.           |
| `why`                  | Required. One line of at most 200 characters stating, in the present tense, why the expected answer is right.                                           |
| `reuse`                | Optional sentence-panel id.                                                                                                                             |
| `intent`               | Optional. The information need the case is one variant of, in lower-case snake or kebab case. See [Intents](#intents).                                  |
| `intent_delta`         | One line on why this variant's `expect` differs from the rest of its intent's. Needs `intent`.                                                          |
| `tags`                 | A mapping of tag axis to a value or list of values from that axis's vocabulary. See [Tags](#tags).                                                      |
| `known_failure`        | `{issue, checks}`: checks that fail on the current engine, with the issue tracking the fault.                                                           |
| `repeat`               | Fresh runs the case takes on each side of the gate, at least two. The `agreement` check fails unless every run gives one answer.                        |
| `expect`               | What a correct answer looks like.                                                                                                                       |

## The `expect` block

`kind` is `resolution` (default), `catalogue` or `declined`, or a list of them. A declined answer carries `declined: {reason}`. A catalogue or declined answer may assert `scope_place`, where `null` asserts that the answer names no place.

The status keys `definite`, `candidates`, `no_data`, `unsupported` and `mixed` are the statuses a resolution may return. A resolution case needs at least one. Fields under a status key apply only when that status returns. The fields beside the status keys apply to every accepted status, and a status key may not repeat one of them. Write `definite: {}` to accept a status with nothing of its own to assert.

| Field                        | Where            | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ---------------------------- | ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `measure`                    | shared or status | `family` (one id or a list, any matching) or an inline `shape`; plus `bound`, `open` and `stat_vars`.                                                                                                                                                                                                                                                                                                                                                                                               |
| `entities`                   | shared or status | The exact set of `{dcid, role}`, role `origin`, `destination` or `observationAbout`; `expands: true` marks a group read as members, named by `dcid`, `group_id` or `label`. `or_total` also accepts its published total.                                                                                                                                                                                                                                                                            |
| `provenance`                 | shared or status | `{origin, dataset, bound}`: the Data Commons and provenance dcid, replacing the family's, and whether the identity binds it.                                                                                                                                                                                                                                                                                                                                                                        |
| `window`                     | shared or status | `{kind: all}`, `{kind: latest}`, or `{kind: range, start, end}` with either end open.                                                                                                                                                                                                                                                                                                                                                                                                               |
| `unit`                       | shared or status | `{currency, prices, base_year}` as the identity's unit request, or `none`.                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `operations`                 | shared or status | `[{verb, over, target_year, dimension}]` in query order; `[]` asserts no echoed operation. `dimension`, on a rank over category, names the slot every answer leaves open. A reader that echoes none meets a rank over a flow side or place by listing it, where a group read whole lists nothing; a rank over category by a Studio route beside the open `dimension`; growth by a Studio route over more than one year; and explain or report by an `auto` route (`search.eval.checks.operations`). |
| `open_roles`                 | shared or status | the flow sides (`origin`, `destination`) every answer opens member by member, as a set, for a breakdown such as "by donor" or "each donor"; `[]` asserts none. Scored by `operations`.                                                                                                                                                                                                                                                                                                              |
| `warnings`                   | shared or status | Warning codes the answer must carry; extra warnings pass.                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `warnings_absent`            | shared or status | Warning codes the answer must not carry, on the part or the request. A code may not be both required and absent.                                                                                                                                                                                                                                                                                                                                                                                    |
| `assumptions`                | shared or status | `[{kind, binding_ref, text}]` in clause order; `kind` is required and the others are asserted when set. `[]` asserts none.                                                                                                                                                                                                                                                                                                                                                                          |
| `exclusions`                 | shared or status | `{sources, organisation_warnings}`: the exact set of references the part leaves out (`asked.excluded_datasets` and each excluding `restatement.sources` ref), the exact list of its organisation warnings' `{organisations, roles, evidence}`, and `not_applied`, the exact phrases its `measure_not_applied` departures quote, `[]` asserting none. Any may be omitted.                                                                                                                            |
| `departures`                 | shared or status | `{present, absent}`: departure codes (`parts[].departures[].code`) the part must carry, extras passing, and codes it must not carry. Either may be omitted.                                                                                                                                                                                                                                                                                                                                         |
| `skills`                     | `definite`       | `{present, ids}`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `total`                      | `definite`       | `true` when the question asks for one total: the answer must serve one StatVar and carry no `family_total_absent` warning.                                                                                                                                                                                                                                                                                                                                                                          |
| `include_families`           | `candidates`     | Families the offered candidates must include.                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `reason`, `category`, `gate` | `no_data`        | The refusal; `reason` may be a list of accepted reasons.                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `code`                       | `unsupported`    | The unsupported code.                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `parts`                      | top level        | One status-keyed block per part, in query order. Exclusive with top-level status keys and shared fields.                                                                                                                                                                                                                                                                                                                                                                                            |

A measure's `shape` keys are `population_type`, `measured_property`, `stat_type`, `measurement_qualifier` and `measurement_denominator`. An omitted key is not asserted and `null` asserts absence. `bound` maps a slot to a value, or to a list for a set binding. `open` lists slots that must stay unbound. `stat_vars` pins exact StatVars only where the StatVar is the answer.

A `provenance` names the Data Commons (`dfo`, `base`, `un_system`) and the provenance dcid the answer's facets carry; naming either replaces the family's pair. `bound: true` asserts that `definition.identity.facets.provenance` is a value binding, which an answer carries when the part names or excludes a source, since the identity binds the provenance that served, or when bind elects a shape only an opt-in dataset publishes, which names that table, and `bound: false` asserts that it is not. Written alone, `bound` keeps the family's pair.

An expanding group is named by exactly one of `dcid` (the group's graph node, matched against `resolved.entity_groups[role].ref`), `group_id` (the membership registry id of a group with no node, such as `groups/WB.IncomeGroup.Low`, matched exactly against `entity_groups[role].group_id`) or `label` (the group's name, matched against `entity_groups[role].label` ignoring case and surrounding space, for a group with no node and no registry id). Prefer `dcid`, then `group_id`: both survive a change of wording. Add `or_total: <dcid>` where the question reads as the group's published total or as its members: an answer that binds that total alone on the role passes too. Without it, an answer that reads the group as its total fails.

A code under `warnings` or `warnings_absent` must be allowed for the case's door in `search.eval.assertable_warnings.ASSERTABLE_WARNINGS`: whether a warning fires can depend on model output, and that makes its absence as unstable as its presence. Departure codes come from the closed `DepartureCode` vocabulary and need no allowlist.

`total: true` catches a breakdown nobody asked for. The `total` check fails a definite answer that serves more than one StatVar (`resolved.stat_vars.served_count` above one, or, where the count is null, several StatVars from the members door) or whose part carries `family_total_absent`. A declared composite summed or spliced into one series (`sums_components` or `splices_components`) counts as one total, and the check reads no slots on such an answer, so a composite also broken down over an open slot passes. The check reads `family_total_absent` itself because the warning follows from the answer, so it sits outside the assertable-warnings list. With a null count and no members door the check is unverifiable. It is not a default: a case asserts it only where the question asks for one figure, since many questions accept a breakdown.

A definite answer passes a block that accepts `candidates` and has no `definite` key when it is one of the candidates. Its measure must match a candidate form: a form pinning several `stat_vars` counts as one candidate per StatVar, so the answer must serve exactly one of them, and each `include_families` family is a candidate. It must also meet the shared fields and the candidates block's `entities` and `window`. The candidates block's other fields describe the offered set and do not apply to it. A case that writes a `definite` block is scored against that block alone.

`{gl: "..."}` in place of a value marks it unconfirmed: the text says what the grounding pass must read from the graph.

## Families

```yaml
crs.disbursement_gross:
  origin: dfo
  dataset: provenance/OECDCreditorReportingSystem
  shape:
    {
      population_type: FinancialFlow,
      measured_property: amount,
      stat_type: measuredValue,
      measurement_qualifier: Nominal,
      measurement_denominator: null,
    }
  fixed: { financialFlowType: Disbursement, nettingBasis: Gross }
```

A family fixes what every query of one kind resolves to: the Data Commons `origin`, the provenance dcid `dataset`, a partial `shape`, the `fixed` slots every member binds, and optional `stat_vars`. The loader expands each family a case names into `Measure.forms`, one form per family, merging the case's `bound` over the family's `fixed`; a case binding a fixed slot to another value is an error. A case with an inline shape gets one form with no provenance.

## Intents

An intent groups the ways different people ask one question: an expert's wording, an informed user's and a novice's, or the base question with typing noise. Every case with the same `intent`, in any file, must have the same `expect` once families are expanded; the query, door and door payload may differ. `just corpus-check` fails on an intent whose variants differ.

A variant whose correct answer differs for a reason, such as a novice wording that leaves the measure too vague to bind, sets `intent_delta` to that reason and is left out of the comparison:

```yaml
- id: u5mr-trend-novice
  query: are fewer babies dying in nigeria
  intent: u5mr-trend
  intent_delta: The novice wording names no measure, so a decline asking for one is right.
  why: ...
```

### The noise family

`corpus/noise.yaml` asks five base questions again with typing and paste noise: changed casing, a misspelt measure word, and a chat prefix such as "can you show me". Each noisy case shares its base case's `intent` and `expect` and carries `probe: noise`, so it passes only when the noise leaves the answer unchanged. Three bases rest on fragile readings (a creditor class, a sector, a qualifier) and two on sturdy ones. The response cache collapses only whitespace, so every other kind of noise gets a fresh reading; whitespace-only noise would test the cache, and the family leaves it out.

## Tags

Tags describe a case for reports and never change what it asserts. Each key is one of the axes below, and each value comes from that axis's list; a tag takes one value or a list of them. Any other key or value fails the load, naming the case.

| Axis          | Values                                                                                                                                                                                                                                |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `theme`       | `aid`, `climate`, `climate_energy`, `debt`, `demography`, `education`, `gender`, `governance`, `health`, `humanitarian`, `macro`, `poverty`, `none`                                                                                   |
| `entity`      | `country`, `two_countries`, `two_roles`, `region_group`, `organisation`, `none`                                                                                                                                                       |
| `direction`   | `destination_only`, `origin_only`, `both`, `subject`, `none`                                                                                                                                                                          |
| `door`        | `raw_text`, `parsed`, `dataset_resubmit`                                                                                                                                                                                              |
| `operation`   | `aggregate`, `compare`, `exclusion`, `forecast`, `growth`, `rank`, `share_of`, `union`, `none`                                                                                                                                        |
| `time`        | `year`, `range`, `latest`, `projection`, `none`                                                                                                                                                                                       |
| `breakdown`   | `sector`, `commitment_vs_disbursement`, `creditor_class`, `flow_type`, `objective`, `modality`, `instrument`, `sex`, `age`, `residence`, `wealth`, `disability`, `none`                                                               |
| `phrasing`    | `casual`, `technical`, `terse`, `misspelt`                                                                                                                                                                                            |
| `unit`        | `default`, `currency`, `constant`, `base_year`, `unsupported`                                                                                                                                                                         |
| `probe`       | `sector_binding`, `missing_data`, `crs_quirk`, `income_group`, `source_election`, `stability`, `unsupported_unit`, `weo_unpublished`, `ids_projection`, `source_code`, `mls_channel`, `waf_blocked`, `constant_synonym_miss`, `noise` |
| `overlap`     | `crs`, `dac1`, `dac2a`, `eclac`, `ids`, `iom`, `mls`, `sdg_base`, `sdg_un`, `unaids`, `unhcr`, `unicef`, `unodc`, `wb_datasets`, `wdi`, `weo`, `who_un`                                                                               |
| `dataset`     | `named`, `described`, `excluded`, `undeclared`, `none`                                                                                                                                                                                |
| `language`    | `es`, `fr`                                                                                                                                                                                                                            |
| `conjunction` | `two_variables`, `two_questions`, `cross_shape`, `same_shape`, `none`                                                                                                                                                                 |
| `feature`     | `skills`                                                                                                                                                                                                                              |
| `profile`     | `expert`, `informed`, `novice`: who asks                                                                                                                                                                                              |

`climate` tags climate finance; `climate_energy` tags the wider set of energy, emissions and pollution questions. A case with tags must tag `door` with its `door` field's value, so coverage counts every tagged case for its door; the load fails on one that does not. To add a value, add it to its axis's `Literal` in `src/search/eval/cases.py` and to this table.

A run record tags each case with its case file (`corpus/dac.yaml`), then `axis:value` for each tag, `intent:<id>`, and `answerability:<kind>` for each kind of answer the case accepts: `answer` (definite, mixed or catalogue), `candidates`, `no_data`, or `decline` (unsupported, declined or a problem document). The results page reports pass rates by each of these tags.

## Eligibility

A case gates when it sits in the `main` slice, its activation is `live`, it holds no `gl` value (its families included), and every check its `expect` asserts has an evaluator. `scripts/eval_corpus.py check` prints the reasons for every other case, and fails on a `core` case that cannot gate.

## Tiers

The Sunday full run takes every eligible case, and the core run on other days, when the data the service serves has changed, takes the core cases. The eval gate on a pull request runs the `core` cases, about a quarter of the eligible ones, plus every case the pull request adds, changes, or makes eligible, including a case whose `known_failure` it drops a check from. For a pull request that changes few cases, that cuts its model calls by about three quarters. The `run-eval-full` label runs every eligible case on a pull request.

Core is defined by coverage. An item is one tag value (except the `conjunction`, `overlap` and `probe` axes and the value `none`), one provenance dataset a case's `expect` names, one answerability kind, or one issue a `known_failure` cites. A case with a known failure covers only its issue (nothing while the issue is 0), since the check it fails may be the one that would show a regression on its other items. Each item needs two eligible core cases, or every eligible case that has it where the corpus has fewer, so one flaky case cannot hide a regression alone and every tracked fault has a core case that shows when a pull request fixes it. A new case can therefore have to join core: one that has an item only one core case has, such as a second case citing an issue, raises that item's need to two. `tests/eval/test_corpus_tiers.py` fails on a gap and lists the full cases that would fill it. `scripts/eval_corpus.py check` warns on a core case whose every item three other core cases already have, which can move to `full`, and when the core run, at the minutes per case a full gate run measured, would pass half the gate job's timeout. Core was built by filling the gaps, preferring cases that passed every nightly, then moving to `full` the core cases the rule did not need, the flaky ones first. Later tag and marker changes leave some core cases that could move to `full` without opening a gap, and the redundancy warning names only those whose every item three other core cases have. To change core, set `tier: core` on a case or take it off, and keep tags accurate: the rule reads them, and a case with no tags covers only its datasets and answerability kinds.

A pull request that breaks a full case it does not change passes the gate and shows in the next Sunday full run. Editing a family changes every case that cites it, so those cases run on the pull request without a base comparison, and a failure they already had shows as a new case failing. When the corpus gains a new kind of question, add core cases for it.

## Expectation hash

`search.eval.cases.expectation_hash` is the sha256 of the case's query, door, door payload, `include_observations`, `repeat` and `studio_routing` where set, and `expect` as authored, with families expanded. Editing `why`, `tags`, `intent`, `intent_delta`, `slice`, `activation`, `tier`, `reuse` or `known_failure` leaves it unchanged. Editing a family changes it for every case that names the family. The paired gate treats a case whose hash differs from the base corpus as new. A case that drops a check from its `known_failure` also runs on a pull request: the gate judges the dropped checks as new and compares its other checks with base.
