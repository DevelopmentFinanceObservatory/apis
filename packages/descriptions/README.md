# dfo-spec-kit-descriptions (Python)

This package holds the contract for step records and descriptions. A step record says what was done to a result, one step per operation. A description answers a reader's five questions about a dataset version, a computed version or a card revision. The schemas, the operation list and the rules below are normative. The packaged vector suite pins them, and where this README and the vectors disagree, the vectors win and the disagreement is a bug. See the [repo README](../../README.md) for how this package fits with the rest of `dfo-spec-kit`.

The import name is `dfo_descriptions`. It depends on the standard library and `rfc8785`, the JCS serialiser the size bound counts bytes with.

## Installation

This package uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
uv sync
```

## Development

```bash
# Run tests
uv run pytest

# Lint
uv run ruff check .

# Format
uv run ruff format .

# Type check
uv run ty check src/dfo_descriptions
```

## Contents

`src/dfo_descriptions/schemas/` ships with the package.

| File                      | `$id` under `https://developmentfinance.org/descriptions/schema/v1/` | Holds                                                                                   |
| ------------------------- | -------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `steps.schema.json`       | `steps.schema.json`                                                  | A step list, and the shared `ref`, `version_ref`, `unit` and `step_members` definitions |
| `description.schema.json` | `description.schema.json`                                            | A description. Its steps reference `steps.schema.json` by relative `$ref`               |
| `operations.json`         |                                                                      | The operations a step can name                                                          |
| `operations.schema.json`  | `operations.schema.json`                                             | The shape of `operations.json`                                                          |

A validator resolves `description.schema.json` against `steps.schema.json` by registering both under their `$id`.

```python
from dfo_descriptions import StepsError, check_steps, description_schema, steps_schema

# after the step list validates against steps_schema(); a description that
# validates against description_schema() goes to check_description instead
try:
    check_steps(steps)
except StepsError as error:
    print(error.reason, error.step, error.detail)
```

| Function                         | Returns                                         |
| -------------------------------- | ----------------------------------------------- |
| `steps_schema()`                 | `steps.schema.json`, parsed                     |
| `description_schema()`           | `description.schema.json`, parsed               |
| `operations()`                   | `operations.json`, parsed                       |
| `operations_schema()`            | `operations.schema.json`, parsed                |
| `schema_dir()`                   | The installed `schemas/` directory              |
| `check_steps(steps)`             | `None`, or raises `StepsError` on a broken rule |
| `check_description(description)` | `None`, or raises `StepsError` on a broken rule |
| `steps_bytes(steps)`             | The bytes the size bound counts                 |

## Step records

A step list runs in order. Each step has an `id` unique in its list and an `op`. A step that takes one input names it in `input`, and a step that takes several names them in `inputs` by role, such as `numerator` and `denominator` or `left` and `right`. An input is an earlier step's id or a version reference `{id, content_version, label}`, where `id` is `spec_` with a `cv_` content version or `ops_` with an `ocv_` one. A choice the DFO made while minting a version takes no input.

| Member                   | Holds                                                                                                                       |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| `policy`                 | The operation's one fixed policy for aligning periods and handling gaps                                                     |
| `params`                 | What the caller chose, such as a filter's predicate, a rank's limit or the entity a share takes                             |
| `options`                | A retrieval's mint options                                                                                                  |
| `kept`                   | Counts of what the step kept, by name                                                                                       |
| `left_out`               | Data gaps, each `{reason, count, of}`, with `of` one of `entities`, `periods`, `entity_periods` or `pooled_entities`        |
| `period_coverage`        | How many entities each period's total covers, for share, quotient and aggregate                                             |
| `entity_coverage`        | How many of the window's periods each ranked entity holds, for rank                                                         |
| `choice`                 | A choice of source at mint: the source chosen, the others, and the ranking applied in order                                 |
| `summed`                 | A sum at mint: how many variables were summed, and up to 64 of them                                                         |
| `reporters_summed`       | `true` when a value adds rows several reporting organisations filed, of a dataset whose members report overlapping accounts |
| `reporters_combined`     | On the step whose result is the frame, how many reporting organisations of such a dataset its rows set side by side         |
| `converted_from`, `unit` | The unit a conversion started from, and the unit every step produces                                                        |
| `sides`                  | The entities each side of a two-sided operation holds, by input role; compare records it                                    |

A step is a fact stored once, so every label inside it is optional: a reference, a unit or a version reference needs only its `ref` or `id`. When a description is served, a reference inside a step carries the vocabulary's label, else the label stored with the step, else none and a gap. A producer with no vocabulary sends refs alone.

A unit names its dcid as `ref`, its ISO 4217 code as `currency`, or both. A converted unit is `{currency, prices, base_year}`, the frame grammar's own shape, so `ref` never holds a currency code. `prices` is `current` or `constant`, and a unit names `base_year` exactly when its prices are constant, as the frame grammar and the identity core require. A constant-price unit may also name `deflation_basis`, `donor`, `recipient` or `national`: whose prices deflated the amount, as the frame grammar's converted unit cell states it. It is refused at current prices or with no `prices`. Either side of a composed unit `{numerator, denominator}` may be a unit or a variable `{stat_var, label?}`, such as the population of a per-capita rate. Every dcid is bare, without a `dcid:` prefix, and a variable side refuses one.

`left_out` holds data gaps only. The caller's own selection, which the analysis engine records as `entity_not_selected`, `unit_not_selected`, `outside_window`, `predicate` or `beyond_limit`, is a parameter and stays out of it.

A `pooled_entities` count names its graph role in `role`, such as `financingProvider`, and counts the distinct parties of that pooled role across all the step's inputs. A `party_total` gap takes one entry per pooled role, and so does a `party_residual` gap, the residual members a rank leaves out of a role it ranks beside that role's parties. Those parties are never among the entities the step kept, so a reader words them with the role's noun and keeps them out of the kept entities' total. `role` is required with `pooled_entities` and refused with any other `of`.

A `rank` step's `party_total` entry for a role in the step's `params.rank_by` may state two counts, both or neither. `unranked_members` counts the distinct members of the totals whose groups are declared that the ranked data may lack and that hold no rank in that role. It counts members only, never totals. `undeclared_totals` counts the totals that declare no group, whose members are unknown, so some of their amounts may appear in no ranked figure. The data may lack a member that publishes in it and that its scope on the role leaves out. Data covering every party of the role, such as every donor to one recipient, lacks none, since a member with no row gave nothing. A member ranked beyond the rank's `limit` counts as ranked. When both counts are `0`, leaving the totals out loses no member's rows and a reader states no gap for them. When either is above `0`, the entry is a gap like any other. Absent, the producer did not count, and the entry is a gap like any other, since its members' coverage is unknown. The schema refuses either count on any entry but a `pooled_entities` `party_total`, on any step but `rank`, and without the other. `check_steps` refuses either on a role the step's `params.rank_by` does not hold, a comparison the schema cannot make.

`sides` is an object keyed by the step's input roles, `left` and `right` for compare. Each value maps a role column, such as `financingProvider` or `financingRecipient`, to the entity that side holds in it, written as a dcid in the form `params` use: `{"left": {"financingProvider": "dcid:country/FRA", "financingRecipient": "dcid:country/KEN"}, "right": {"financingProvider": "dcid:country/GBR", "financingRecipient": "dcid:country/KEN"}}`. A role column appears when the side's slice holds exactly one value in it; a column with several values or none is absent, so an empty map is valid. It lets a reader say which entity each side holds, including when the sides are two separate retrievals that bind no entity. `check_steps` requires `sides` on every compare step, keyed by exactly its input roles. The schema defines the member for any two-sided operation, and only compare records it.

`op`, `policy` and `left_out[].reason` are bounded lower-snake-case strings, so a step naming an operation or reason `operations.json` lacks still validates. A reader renders an unknown one as a gap that names it.

### Structure rules

`check_steps` checks what the schema cannot, on a list that already validates against `steps.schema.json`, and raises on the first rule broken. `check_description` runs the count bound, the I-JSON check and the id, input, `sides` and `params.rank_by` rules on a description's `steps` when they are a list, then checks the description's caveats and gaps, its drawn dimensions' `values`, its `source_codes` lists and its open dimensions' `party_kinds`. The two reporter kinds exclude each other: a description holds at most one `reporters_combined` caveat and none beside a `reporters_summed` one, and a step list states `reporters_combined` on its last step alone and holds no `reporters_summed` step beside it.

| Reason                        | Meaning                                                                                                                                 |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `too_many_steps`              | The list holds more than 64 steps (`MAX_STEPS`)                                                                                         |
| `steps_too_large`             | The stored list takes more than 65,536 bytes as JCS UTF-8 JSON (`MAX_STEPS_BYTES`)                                                      |
| `not_i_json`                  | The list holds a lone surrogate, a non-finite number or an integer outside ±(2^53 − 1), which JCS cannot serialise                      |
| `duplicate_step_id`           | A step's id repeats an earlier step's                                                                                                   |
| `unknown_input`               | An input names a step id no step in the list holds                                                                                      |
| `input_not_earlier`           | An input names the step itself or a later step                                                                                          |
| `missing_sides`               | A compare step has no `sides`                                                                                                           |
| `sides_roles_mismatch`        | A compare step's `sides` keys are not exactly its input roles                                                                           |
| `unknown_caveat_step`         | A description's caveat names a step its `steps` do not hold                                                                             |
| `unknown_gap_step`            | A description's gap names a step its `steps` do not hold                                                                                |
| `drawn_values_count_mismatch` | A drawn dimension lists `values` whose number differs from its `count`                                                                  |
| `duplicate_drawn_value`       | A drawn dimension's `values` repeat a `ref`                                                                                             |
| `source_codes_not_ascending`  | A `source_codes` list is out of order by provenance and then code, or lists a pair twice                                                |
| `reporter_kinds_mixed`        | A `reporters_combined` caveat sits beside a `reporters_summed` one, or a step's `reporters_combined` beside a step's `reporters_summed` |
| `reporters_combined_repeated` | A description holds two `reporters_combined` caveats                                                                                    |
| `reporters_combined_not_last` | A step other than the last states `reporters_combined`                                                                                  |
| `party_kinds_count_mismatch`  | An open dimension's `party_kinds` counts sum to a number other than its `count`                                                         |
| `party_kinds_not_flow_role`   | An open dimension states `party_kinds` on a property the flow role-axis registry (`registries/flow-role-axes.json`) does not list       |
| `unranked_role_not_ranked`    | A rank step's `left_out` entry states `unranked_members` or `undeclared_totals` on a role its `params.rank_by` does not hold            |

The size bound is on the stored list and `check_steps` checks it where the list is written, counting the list serialised by JCS (RFC 8785). `check_description` leaves it out, since a served step's labels come from the vocabulary and its `text` is added, so the served bytes differ from the stored list's. JCS spells numbers as ECMAScript does, so a TypeScript consumer counts the same bytes with `JSON.stringify` on the same members, once it refuses what I-JSON cannot carry (`String.prototype.isWellFormed`, `Number.isSafeInteger`, `Number.isFinite`). The bounds are checked first, on the whole list. Their errors, and those for a caveat or a gap, have no `step`. An input may name only an earlier step, so a list that passes cannot hold a cycle. Reasons are permanent once published. A changed meaning gets a new reason.

## Operations

`operations.json` lists, for each operation, its kind, whether it takes one input, inputs by role or none, its one fixed policy, the rule for the unit it produces, the coverage it records, and the data gaps it can leave out with what each counts. The analysis operations carry the policy names and exclusion reasons the `ai` repo's analysis engine already uses.

Each analysis operation also names its `verb`, the function a client calls, and its `output`, the shape of the rows it writes with a sentence on their values. `share` writes per cent, 100 times the ratio, under the unit `Percent`, which its unit's `ref` names. `join` writes long format, one row per side at each key and period, told apart by `stat_var`. `growth` writes one row per member with the window as its period, and a relative change as a fraction of the start value, 0.25 for 25 per cent, under the unit `RelativeChange`. An operation that takes inputs by role carries `arguments`: the role a client's first reading, `data`, fills, the role its second, `other`, fills, and how `on` pairs their roles. `sum` and `compare` pair by `on` as `quotient`, `share` and `join` do, and each side is one series when `on` is left out. `compare` subtracts the left series from the right, so `data` fills `right` and the client's call gives `data` minus `other`. The client contract's `operation-outputs` rule pins these units and shapes with vectors.

| `op`              | Kind            | Inputs                     | Policy                              | Unit                                | Coverage   | Known `left_out` reasons                                                               |
| ----------------- | --------------- | -------------------------- | ----------------------------------- | ----------------------------------- | ---------- | -------------------------------------------------------------------------------------- |
| `retrieve`        | retrieval       | one version                | `retrieve_minted_version`           | as recorded                         |            |                                                                                        |
| `sum`             | analysis        | `left`, `right`            | `sum_of_intersect_periods`          | the inputs' shared unit             |            | `unmatched_key`, `period_unmatched`, `unit_unbound`                                    |
| `quotient`        | analysis        | `numerator`, `denominator` | `quotient_of_intersect_periods`     | composed                            | per period | `unmatched_key`, `period_unmatched`, `zero_denominator`, `unit_unbound`, `party_total` |
| `share`           | analysis        | `numerator`, `denominator` | `share_of_intersect_periods`        | per cent                            | per period | `unmatched_key`, `period_unmatched`, `unit_unbound`, `party_total`                     |
| `growth`          | analysis        | one                        | `growth_endpoint_years`             | `RelativeChange`, or the input's    |            | `endpoint_missing`, `zero_or_sign_crossing_base`, `non_finite`, `unit_unbound`         |
| `rank`            | analysis        | one                        | `rank_what_is_present`              | the input's, or none for an ordinal | per entity | `party_total`, `party_residual`, `unit_unbound`                                        |
| `aggregate`       | analysis        | one                        | `aggregate_skip_absent_grain_cells` | the input's                         | per period | `party_total`, `unit_unbound`                                                          |
| `filter`          | analysis        | one                        | `filter_row_value_predicates`       | the input's                         |            |                                                                                        |
| `compare`         | analysis        | `left`, `right`            | `compare_intersect_periods`         | the inputs' shared unit             |            | `unmatched_key`, `period_unmatched`, `unit_unbound`                                    |
| `join`            | analysis        | `left`, `right`            | `join_inner`                        | each side its own                   |            | `unmatched_key`, `unit_unbound`                                                        |
| `source_step`     | source pipeline | none                       | `source_pipeline_as_recorded`       | as recorded                         |            |                                                                                        |
| `choose_source`   | mint choice     | none                       | `facet_default_by_coverage`         | as recorded                         |            |                                                                                        |
| `sum_variables`   | mint choice     | none                       | `sum_family_members`                | the summed variables' shared unit   |            |                                                                                        |
| `convert`         | mint choice     | none                       | `convert_by_rate_and_deflator`      | converted                           |            | `currency_unmapped`, `deflator_missing`                                                |
| `state_unit`      | mint choice     | none                       | `state_unit_for_stat_type`          | as recorded                         |            |                                                                                        |
| `continue_series` | mint choice     | none                       | `continue_with_source_estimates`    | as recorded                         |            |                                                                                        |
| `select`          | card selection  | one version                | `card_selection`                    | the version's                       |            |                                                                                        |
| `change`          | card derivation | one                        | `change_between_basis_periods`      | the input's, or per cent            |            |                                                                                        |

## Descriptions

A description carries `describes`, `title`, the five blocks `about`, `sources`, `freshness`, `steps` and `cite`, then `caveats`, `gaps` and `built_from`.

- `describes` is `{kind: "dataset_version", id, content_version}` with a `spec_` id, `{kind: "computed_version", …}` with an `ops_` id, or `{kind: "card_revision", component_id, revision}`.
- Each kind carries a fixed set of members, and a member it carries is present, `null` with a gap when unknown. A dataset version's `about` carries `measure`, `fixed`, `varies`, `variables`, `series`, `period` and `unit`; its `freshness` carries `prepared`, `latest_period`, `series_reaching_it`, `source_release`, `source_downloaded_at_mint`, `source_downloaded_since`, `next_release`, `estimated_values` and `provisional_values`; and its `cite` carries its `spec_` `id`, `content_version`, `retrieved` and `data`. A computed version's `about` carries `name`, `series`, `period` and `unit`; its `freshness` carries `computed`, `inputs`, `latest_period`, `series_reaching_it`, `estimated_values` and `provisional_values`; and its `cite` carries its `ops_` `id`, `content_version`, `retrieved`, `data` and `inputs`. A card revision's `cite` carries `component_id`, `revision`, then the version's `id`, `content_version`, `retrieved` and `data`. A card drawn from a version carries `about.drawn` and `about.unit`, and `freshness.latest_period`, `series_reaching_it`, `estimated_values` and `provisional_values`. A card drawn from a dataset version may also carry its version's `about.measure`, which names the version whatever subset the card draws, and `about.fixed`, the version's fixed values other than those the measure names. A card drawn from a computed version carries neither. A source card carries `about.name` and the three download and release members. A kind refuses the members of another kind's blocks. Any `freshness` may also carry `partial_periods`, a list of `{source, period}` naming each source whose import held only part of a period's data when retrieved: empty when a judgement was recorded and no drawn source marked a period partial, `null` or absent when no judgement was recorded.
- `lead` is one sentence, at most 300 characters, stating the drawn frame's latest reported figure. It is composed for each rendered frame, so a live card's lead follows its frame, and it is `null` or absent when the frame has no reported value, and for a note. The schema checks its type and length; the platform composes the sentence by these rules:
  - P is the latest period with at least one reported value. Periods rank by the day they end, then by the day they start, so "2018/2021" ranks after "2019", "2019" after "2019-06", and "2019-12" after "2019". A series reports P when its latest reported period is P. A partial P is labelled "(partial year)" for one year and "(partial)" for any other period. A projected period never leads.
  - A value of a million or more is scaled to million, billion or trillion by its size, to three significant digits: "US$127 million", "€2.35 billion", "US$1.2 trillion". A smaller value is written in full with thousands separators: "1,523 Indian rupees", "12,340 kilowatt hours". One with decimals is rounded to three significant digits and at most to whole units: "4.24", "0.000123", "1,524" for 1,523.7. Halves round up, so 126,500,000 reads "127 million". A value carries the currency symbol, else the currency noun, else the unit's label, else the ISO 4217 code ("1.2 million XDR"), and a percentage reads "4.2%". A currency noun after the number 1 reads in the singular: "1 Kenyan shilling". A unit's label that is a countable unit noun (year, month, day, hour, person, death, birth, kilometre, hectare, tonne, case, project) reads in the plural unless the number shown is 1, keeping its case: "63.8 years", "1 year", "5,300 people". Any other label reads as written: "12 kg", "7 tonnes CO2 equivalent". A currency after "per" reads in the singular: "US$0.042 per US dollar". A composed unit reads "per person" when its denominator is a count of people, and by the denominator's label otherwise. A unit that states a price basis carries it in brackets at the end, as "US$127 million (constant 2023 prices)" or "US$2,100 per person (constant 2023 prices)".
  - On a card drawn from a dataset version, the subject is the label of the variable every drawn series holds, which is the measure or narrower: "Official development assistance (gross disbursements)". Series of several variables, or of a variable without a label, take the measure's label.
  - On a card drawn from a computed version, the lead has a subject only when its steps keep stored values: one `retrieve` of a held `spec_` version, with no `summed`, no grouping and no `reporters_summed`, followed only by `filter`, or a per-period `rank` with a `limit` and no `aggregation`. The subject is the label of the one variable its drawn series hold, else the measure of the retrieved version, as on a card drawn from that version. A per-period `rank` with no `limit` gives positions, and a `rank` over the whole window states each value under the window's span, so neither names anything. Any other step (sum, aggregate, quotient, share, growth, compare, join, or a computed input), an input whose record is not held, drawn series holding several variables, or a retrieved version with no measure give no subject, and then the lead is `null` and `gaps` lists `lead`. A rank `limit`, or a filter on any column other than the variable, an entity role or that role's type column, cuts rows: the lead then states no count of series reporting the latest period, and several series reporting it give no lead.
  - The forms need no agreement with the subject's number. One series reporting P reads "<Subject> for <series> stood at <value> in <P>.", for example "Net ODA received for Kenya stood at US$127 million (constant 2023 prices) in 2023.", or "<Subject> stood at <value> in <P>." when nothing names the series apart from the subject.
  - Several series reporting P read "In <P>, <A> had the highest <subject>, at <value>, and <Z> the lowest, at <value>." A tie at the highest or the lowest value goes to the series whose name sorts first.
  - Both forms end "; <k> of <n> series report <P>" when fewer than all n drawn series report P, with "reports" when k is 1: "Net ODA received for Kenya stood at US$127 million in 2023; 1 of 3 series reports 2023."
  - When every value at P is equal, the lead reads "In <P>, <subject> stood at <value> for each of the <k> series reporting it.", with ", out of <n>" before the full stop when fewer than all n drawn series report P.
  - A series is named by the labels of its entity coordinates, joined by " / ", and by its variable's label first when the drawn series' variables differ. Among several series, only the coordinates that differ name each. Series reporting P that share a name add, in brackets, the labels of the facets that tell them apart, their source and then any other facet such as the measurement method: "Nigeria (OECD CRS)" and "Nigeria (OECD DAC1)".
  - A lead states no total and does not pick the first series. It names no raw id: when a series the sentence names has a coordinate or facet without a label, when the two named series still share a name, when the series reporting P hold different units, or when the sentence passes 300 characters, the lead is `null` and `gaps` lists `lead`.
- An id and its content version are of one family, `spec_` with `cv_` or `ops_` with `ocv_`, in `describes`, `cite`, `frame` and every input, including an input source's `ref`. Both schemas state the rule once, as `version_family` in `steps.schema.json`.
- No id, name, currency or date accepts a newline. Python's `re.search` lets a pattern's `$` match before a final newline, so each `$`-anchored pattern also refers to `one_line` in `steps.schema.json`.
- An open dimension with a known `count` carries `top`, up to two values by variable count, `more`, the count of the rest, and `values`, the route that pages them, provider included. A dimension whose values are unknown has `count: null` with a gap and none of the three. A dimension whose `property` is a flow role the flow role-axis registry (`registries/flow-role-axes.json`) lists may also carry `party_kinds`: how many of its values are parties, group totals that add up parties already listed, and residual members, which sum to `count`, and `example_total`, one of the totals by `ref` and `label`, which it carries only when `total` is more than 0. A dimension with `count: null` carries no `party_kinds`.
- A source that is not an input carries `publisher`, `licence` and `series`, each `null` with a gap when unknown. A dataset version has no inputs, so its sources carry no `content_version`.
- `about.measure` carries a `definition`, `null` with gap `about.measure.definition` when nothing defines the measure. Each `about.fixed[].value`, on a version or a card, may carry a `definition`, the graph's description of the value, 1 to 4096 characters, absent when the graph holds none. A card's `about.drawn.dimensions[]` may list the `values` it draws on that dimension, each with its `definition`, in the order the card first draws them. The list holds 1 to 50 values, and its presence means it names every value the card draws there. A list longer or shorter than the dimension's `count`, or one that repeats a `ref`, breaks the structure rules, and a card that draws none or more than 50 leaves `values` out.
- `about.source_codes` lists the codes publishers file the covered variables under, from each variable's `sourceIndicatorCode` arc, as `{provenance, code, exact?}`, sorted by provenance and then code, each once, as Search serves `stat_vars.source_codes`. The schema cannot hold the order, or tell a repeated pair that differs only in `exact`, so `check_description` raises `source_codes_not_ascending` on a list that is not strictly ascending by `(provenance, code)`. A card lists those of every series it draws, and a series of a computed version takes the codes of the variables it was computed from. A dataset version lists those of the one variable its definition resolved to. A card's drawn value on a dimension the variables declare carries the codes of the drawn variables holding it. A list holds 1 to 50 codes and is absent when there are none or more. `exact: true` marks a code that names the whole of what lists it: every series there is read from that provenance alone and is one the code names, and the provenance gives none of them another code. A code without it names variables the series are built from or hold beside others. A computed version and a source card carry no `about.source_codes`, and a card drawn from a computed version carries no exact code.
- Every reference is `{ref, label}`, and every unit, variable side and input version outside `steps` carries its `label` too. A label, source name, publisher or licence taken from the evidence stored at mint, in place of today's vocabulary, sits in an object carrying `at_mint: true`.
- A computed version's inputs, in `sources`, `freshness.inputs` and `cite.inputs`, name each version it was computed from by `id` and `content_version`, with a `label`. An input that no step retrieves, as on a version published without steps, has an unknown id: it is served with `id: null`, or in `sources` with `ref: null` and no `description` link, and a gap naming that member. Its label is the one stored with it, else its content version with a gap. Only an input, which carries `content_version`, may leave its `ref` null.
- `steps` is a step list whose every step adds `text`, the composer's sentence for that step, or `null` when the record holds none, with a gap. Both schemas build a step from `step_members` in `steps.schema.json`: a stored step closes it with `unevaluatedProperties: false`, so a stored list refuses `text`, and a served step requires `text` and closes it the same way.
- `caveats` are facts about the data in nine closed kinds, `estimated`, `provisional`, `break_in_series`, `coverage_gap`, `reporters_summed`, `reporters_combined`, `change_left_out`, `places_or_donors_overlap` and `official_donors_read`. Each but `reporters_combined` and the last two names at least one of the `series`, `entities` or `periods` it applies to, or the `step` that left data out, which must be a step in `steps`, and each carries `text`, the composer's sentence for it. A `coverage_gap` that points at a step words what that step left out with the step's own party noun and reasons. A `reporters_summed` caveat names the step whose `reporters_summed` says a value adds rows that two or more reporting organisations of a dataset whose members report overlapping accounts filed, and reads that money one passes to another can count twice. A `reporters_combined` caveat applies to the whole frame, which sets the figures of two or more such reporting organisations side by side with no value adding two of them; it names no series, entities, periods or step, which the schema refuses, and its required `count`, at least 2, counts those reporting organisations over the rows it describes: a version's rows, or the rows a card draws, which carries no caveat when they name fewer than two. A `change_left_out` caveat says a stat card draws its headline without the change its intent asks for, because the change's basis period is unobserved or the change is undefined there: a percent change from a base of zero or less, or a result that is not finite. It names in `periods` the basis periods it concerns, one or two, which the schema holds, and may say why in `reason`: `basis_unobserved` when those periods hold no observed value, `change_undefined` when the change is undefined over them. No other kind takes `reason`. A `places_or_donors_overlap` caveat says a figure adds up, averages or takes away two places or donors that include the same amounts, or may, and an `official_donors_read` caveat that the private donors reporting to the same table are left out. Each is a warning of the version a card draws, and has `kind` and `text` alone. The record stores the caveat's facts, and the composer writes `text` when it serves them.
- `gaps` lists the fields that could not be filled, as dotted paths. A segment names an object member, or a list item by its 0-based position (`sources.0.label`), except inside `steps`, where the second segment names a step by its `id` and the rest is a member path within that step (`steps.s3.op`, `steps.s3.inputs.numerator.label`). Two paths name a part of the step list instead: `steps.source_pipeline`, when a source's pipeline steps are unknown and left out of the list, and `steps.version`, when the version's own steps are unknown and left out of it. A gap that names a step must name one in `steps`. A member served as `null` reads two ways: with its path in `gaps` it is unknown, and with no gap the data declares none. An `about.unit` of `null` with an `about.unit` gap is a unit nobody recorded, and without the gap the data has no unit.
- `built_from` names the facts schema version and the `voc_` vocabulary revision.
- A card description composed per request carries `rendering: "live"` and the `frame` it rendered on. Only a card revision carries them.
- A source card's description is composed from the documents of the sources it lists: `about.name` names them, joined and clipped to 512 characters with an ellipsis, `sources` holds each one's document fields and full name, `freshness` when each was downloaded and its next release, `steps` is empty, and `cite` names the card and the sources.

## Vector suite

`src/dfo_descriptions/vectors/` ships with the package as the contract's language-neutral conformance suite. Its README defines the record format.

```bash
# Validate the schemas, the operation list and the vectors, without importing this package
uv run ../../tools/validate_descriptions_vectors.py

# Drive the schemas and check_steps against every vector
uv run pytest tests/test_vectors.py
```
