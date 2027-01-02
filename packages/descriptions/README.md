# dfo-spec-kit-descriptions (Python)

The contract for step records and descriptions, imported as `dfo_descriptions`. A step record says what was done to a result, one step per operation. A description answers a reader's five questions about a dataset version, a computed version or a card revision: what it shows, where it comes from, how current it is, what was done to it and how to cite it.

**The schemas, the operation list and the rules here are normative.** The packaged vectors pin them, and where this README and the vectors disagree the vectors win. `contract/policies/component-spec.toml` says which change needs which version bump. The [contract README](../../contract/README.md) says how to install the package.

## Contents

The files in `src/dfo_descriptions/schemas/` describe every member:

- `steps.schema.json`: a stored step list, and the definitions the other schema shares.
- `description.schema.json`: a description. It references the step schema, so a validator registers both under their `$id`.
- `operations.json` and `operations.schema.json`: each operation's inputs, its one fixed policy, the unit and rows it produces, its coverage, and the data gaps it can leave out.

Validate a document against its schema first, then run the check that JSON Schema cannot express:

```python
from dfo_descriptions import StepsError, check_steps

try:
    check_steps(steps)  # a stored list. A description goes to check_description
except StepsError as error:
    print(error.reason, error.step, error.detail)
```

## Step records

- **A step is a fact stored once.** Its labels are optional, and a producer with no vocabulary sends refs alone. When a description is served, a reference takes the vocabulary's label, else the one stored with the step, else none and a gap.
- **`op`, `policy` and a `left_out` reason are open strings.** A step with a value that `operations.json` lacks still validates, and a reader shows it as a gap that names it.
- **`left_out` has data gaps only.** What the caller chose, such as a filter or a rank's limit, is in `params`.
- **Pooled parties are never among the entities the step kept.** A reader words them with the noun of the `role` and keeps them out of the kept total. `party_total` and `party_residual` gaps take one entry per pooled role.
- **A rank's `party_total` entry is a gap unless `unranked_members` and `undeclared_totals` are both `0`.** When they are absent the producer did not count, so it is a gap too.
- **`sides` has a role column only when the side has exactly one value in it**, so an empty map is valid. Every `compare` step has `sides`, keyed by its input roles.
- **Every dcid is bare**, without `dcid:`, and a converted unit has `currency` and no `ref`. Only the `sides` and `params` of a step spell dcids with the prefix.
- **An analysis operation that takes inputs by role has `arguments`**, which say how a client's first reading, `data`, and second, `other`, fill the roles. `compare` subtracts left from right, so `data` fills `right`. The `operation-outputs` rule of the [client contract](../client-contract/src/dfo_client_contract/rules/README.md) pins the units and shapes of the outputs.

### Structure rules

`check_steps` raises on the first rule broken. `check_description` applies the same rules to a description's steps and adds the rules on its caveats, gaps, drawn values, source codes and party kinds. It leaves out `steps_too_large`, since served labels change the bytes.

| Reason                        | Meaning                                                                                                             |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `too_many_steps`              | More than 64 steps                                                                                                  |
| `steps_too_large`             | The stored list takes more than 65,536 bytes as JCS in UTF-8                                                        |
| `not_i_json`                  | A lone surrogate, a non-finite number or an integer outside ±(2^53 − 1)                                             |
| `duplicate_step_id`           | A step repeats an earlier step's id                                                                                 |
| `unknown_input`               | An input names a step that is not in the list                                                                       |
| `input_not_earlier`           | An input names the step itself or a later one                                                                       |
| `missing_sides`               | A `compare` step has no `sides`                                                                                     |
| `sides_roles_mismatch`        | The keys of `sides` are not exactly the input roles                                                                 |
| `unknown_caveat_step`         | A caveat names a step that `steps` lacks                                                                            |
| `unknown_gap_step`            | A gap names a step that `steps` lacks                                                                               |
| `drawn_values_count_mismatch` | A drawn dimension lists more or fewer `values` than its `count`                                                     |
| `duplicate_drawn_value`       | A drawn dimension's `values` repeat a `ref`                                                                         |
| `source_codes_not_ascending`  | `source_codes` are not in strict order of provenance, then code                                                     |
| `reporter_kinds_mixed`        | `reporters_combined` beside `reporters_summed`, among the caveats or the steps                                      |
| `reporters_combined_repeated` | Two `reporters_combined` caveats                                                                                    |
| `reporters_combined_not_last` | A step other than the last states `reporters_combined`                                                              |
| `party_kinds_count_mismatch`  | The `party_kinds` counts do not sum to the dimension's `count`                                                      |
| `party_kinds_not_flow_role`   | `party_kinds` on a property that `registries/flow-role-axes.json` does not list                                     |
| `unranked_role_not_ranked`    | A rank step states `unranked_members` or `undeclared_totals` on a role its `params.rank_by` lacks                   |

The checks of the whole list run first. Their errors, and those of a caveat or gap, have no `step`. Reasons are permanent once published, and a changed meaning gets a new one.

A TypeScript consumer counts the same bytes with `JSON.stringify` once it refuses what I-JSON cannot carry (`String.prototype.isWellFormed`, `Number.isSafeInteger`, `Number.isFinite`).

## Descriptions

- **`null` has two meanings.** With the member's path in `gaps` the value is unknown. Without it, the data declares none.
- **`at_mint: true`** marks a label taken from the evidence stored at mint, in place of today's vocabulary.
- **An id and its content version are of one family**: `spec_` with `cv_`, or `ops_` with `ocv_`.
- **An input that no step retrieves has an unknown id.** It is served with `id: null`, or with `ref: null` in `sources`, and a gap names that member. Its label is the stored one, else its content version with a gap.
- **Every anchored pattern also refers to `one_line`.** Python's `re.search` lets `$` match before a final newline.
- **A served step has `text` and a stored one refuses it.** Both schemas build a step from `step_members`.
- **A list of `values` or `source_codes` is complete or absent.** A card that draws more than 50 values, or a list of more than 50 codes, leaves the member out.
- **A source code is `exact`** only when every series of what lists it is read from that provenance alone and is one the code names. A computed version has no source codes, and a card drawn from one has no exact code.

### The lead

`lead` is one sentence of at most 300 characters that states the latest reported figure of the drawn frame. It is composed for each rendered frame. The schema checks its type and length, and the platform composes it by these rules:

- The period P is the latest one with a reported value, by the day it ends and then the day it starts. A projected period never leads. A partial one is labelled "(partial year)", or "(partial)" when it is not one year.
- One series reporting P: "Net ODA received for Kenya stood at US$127 million (constant 2023 prices) in 2023."
- Several: "In 2023, A had the highest net ODA received, at US$5 million, and Z the lowest, at US$1 million." A tie goes to the name that sorts first. When all values are equal: "In 2023, net ODA received stood at US$5 million for each of the 3 series reporting it."
- When fewer than all drawn series report P, the sentence says how many do: "; 1 of 3 series reports 2023." When all values are equal it ends ", out of 3." instead.
- A value is rounded to three significant digits, halves up, and scaled from a million upwards. Below a million, whole numbers are written in full and decimals are rounded to at most whole units. It takes the currency's symbol, else its noun, else the unit's label, else the ISO 4217 code. A currency noun or a countable unit is singular after the number 1, and a currency after "per" is singular. Any other label is printed as written. A stated price basis follows in brackets.
- The subject is the label of the variable that every drawn series has, else the measure.
- A series is named by the labels of its entity coordinates, joined by " / ", with the variable's label first when the variables differ. Among several series, only the coordinates that differ name each. Series that share a name add, in brackets, the source or other facet that tells them apart.
- A card drawn from a computed version has a lead only when its steps keep stored values: one `retrieve` of a held `spec_` version, with no `summed`, no grouping and no step stating `reporters_summed`, then only `filter`, or a per-period `rank` with a `limit` and no aggregation. A rank's `limit`, or a filter on a column other than the variable, an entity role or that role's type, cuts rows. The lead then states no count of series, and several series reporting P give no lead.
- A lead states no total and no raw id, and it never picks the first series. When a name is missing or ambiguous, when the series have different units, or when the sentence is too long, it is `null` and `gaps` lists `lead`.

## Vectors

The [vectors](src/dfo_descriptions/vectors/README.md) ship with the package as its conformance suite.
