# Presentation catalogue

The presentation contract: what a client may ask to draw, and what a drawn component looks like on the wire. The schemas describe every field. `contract/policies/component-spec.toml` says which change needs which version bump.

| Path                                             | Content                                                                                                                                                       |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schemas/intent.v0.json`                         | The grammar of an intent, the request to create or revise a component.                                                                                        |
| `schemas/envelope.schema.json`                   | The shape of every resolved payload.                                                                                                                          |
| `schemas/component/*.schema.json`                | The resolved component of each type: `line_chart`, `bar_chart`, `table`, `stat_card`, `note_narration` and `source_card`.                                      |
| `intents/*.minimal.json`                         | The smallest valid intent of each type.                                                                                                                       |
| `fixtures/<type>/`                               | Worked intents and payloads. `intent.json` produces `payload.json`. An intent with relative periods has no payload, since a payload has only resolved labels. |
| `fixtures/constraints/<constraint_id>/*.json`    | Cases that pass or fail the assembler's named constraints.                                                                                                    |
| `manifest.json`                                  | `catalog_version`, the digest of every other JSON file here and of the two referenced description schemas, the encoding classes and retry modes, and the formatter profile. |

A validator registers `description.schema.json` and `steps.schema.json` of `dfo-spec-kit-descriptions` under their `$id`, because the envelope references them.

## Rules the schemas do not state

- **Selection.** A `select` maps each dimension to one value, and at most one dimension to an array. The assembler checks that the selection is complete, that only one dimension has an array, and that each value exists in the frame.
- **Constraints.** `comparable_units_required`, `log_scale_requires_positive_values`, `range_contains_visible_data` and `bar_zero_in_domain` compare several fields or read the data, so the assembler judges them.
- **Types served.** An intent naming a type that a deployment does not serve refuses with `release_mismatch`.
- **Lineage.** A payload with a `description` has only lineage in `provenance`, and its `source_ref` values name `description.sources[].ref`. A data card without one keeps `sources`, `freshness`, `warnings` and `citation` in `provenance`, and its `source_ref` values name `provenance.sources[].id`. A note draws no data and has lineage alone.

## Relative periods

A window or change period may be `{"anchor": "latest", "offset": n}`, with an integer `n` of 0 or less. `latest` is the newest period that at least half of the component's series have, and `offset` counts back from it in whole periods at the frame's grain. The stored intent keeps the relative form, so each draw resolves it again on the frame it draws from. `dfo_frame_grammar.rolling` is the one implementation of the rule.

## The unit slot

Presentation passes a `unit` through and converts nothing. It is `null`, a string with the unit's graph name or ref, a `structured_unit`, or a `composed_unit`.

- `deflation_basis` is valid only at constant prices. Amounts with different bases are different measures, so `comparable_units_required` refuses them together, and also one with a basis beside one without.
- A composed unit is the unit of a quotient and reads `<numerator> per <denominator>`. A part is never `null` and never a composed unit.
- A `counted_stat_var` stands for a measure that declares no unit, such as a population count. Its `label` is the StatVar's graph name, or the reference without `dcid:` when the graph has none.

Four schemas have identical copies of these definitions, which `tests/test_shared_defs_consistency.py` compares.

## Adding a schema or fixture

1. Add or edit the JSON file.
1. Set its digest in `manifest.json`: `"sha256:" + hex(sha256(file_bytes))`, over the file exactly as it is on disk.
1. Move `catalog_version` as the policy requires, in the manifest and in the payload fixtures.
1. Run `uv run pytest` from `packages/dfo-spec-kit-components/`.
