# Changelog

All notable changes to the `dfo-spec-kit-descriptions` Python package will be
documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this package adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Package scaffolding (uv, ruff, ty, pytest).
- `steps.schema.json`, the step list: one step per operation, with inputs by
  role, its fixed policy, the caller's parameters, what it kept, the data gaps
  it left out, its coverage and the unit it produces. A unit in constant
  prices names its `base_year`.
- A unit names its dcid as `ref`, its ISO 4217 code as `currency`, or both,
  so a converted unit is `{currency, prices, base_year}`. A side of a composed
  unit may be a variable, `{stat_var, label?}`, named by its bare dcid; a
  `dcid:` prefix is refused. A served description requires a variable side's
  `label`.
- A unit in constant prices may name `deflation_basis`, `donor`, `recipient`
  or `national`: whose prices deflated the amount, as the frame grammar's
  converted unit cell states it. The schema refuses it at current prices, with
  no `prices`, or with any other value. Three step vectors pin it:
  `steps-constant-prices-deflation-basis`,
  `steps-current-prices-deflation-basis-rejected` and
  `steps-deflation-basis-unknown-rejected`.
- The `state_unit` operation: a step that states a unit the source leaves
  unstated, such as `Percent` for a growth rate. Its params name `reason`
  (`source_unstated_for_stat_type`) and `stat_type`. Two step vectors pin it:
  `steps-state-unit` and `steps-state-unit-without-ref-rejected`.
- `operations.json` and its schema: retrieval, the nine analysis operations,
  a step of the source's pipeline, the four choices made at mint and a
  card's selection, each with its input roles, policy, unit rule, coverage and
  known `left_out` reasons.
- `description.schema.json`, the description: `describes`, `title`, the five
  blocks, `caveats` in four closed kinds, each with `text`, the composer's
  sentence for it, `gaps`, `built_from`, and
  `rendering` with `frame` for a card rendered live. Each served step carries
  `text`, the composer's sentence for it, which a stored step list refuses:
  both schemas build a step from `step_members`, closed by
  `unevaluatedProperties`. A nullable member that is `null` with a gap naming
  it is unknown, and `null` with no gap means the data declares none.
- Each `describes.kind` requires the members its blocks always carry, each
  `null` with a gap when unknown, and refuses another kind's members. A
  dataset version requires `about.measure`, `fixed`, `varies`, `variables`,
  `series`, `period` and `unit`, all nine `freshness` members, and `cite.id`,
  `content_version`, `retrieved` and `data`. A computed version requires
  `about.name` (nullable), `series`, `period` and `unit`, `freshness.computed`,
  `inputs`, `latest_period`, `series_reaching_it` and both status counts,
  and `cite.inputs` beside its identity. A card revision requires its id,
  revision and version identity in `cite`; a card drawn from a version
  requires `about.drawn` and `unit` and its latest period and status counts,
  and a source card requires `about.name` and the download and release
  members.
- An open dimension with a known `count` requires `top`, `more` and its
  `values` link.
- A source that is not an input requires `publisher`, `licence` and
  `series`. A dataset version has no inputs, so its source refuses
  `content_version`; only a computed version and a card drawn from one carry
  inputs.
- `MAX_CITE_TEXT_LENGTH`, the bound on a description's `cite.text`, equal to
  the schema's `maxLength` for it.
- Description vectors for a source card, accepted, and for one that leaves out
  `freshness.next_release`, and a rejected dataset version whose source carries
  a `content_version`.
- `cite` and `frame` pair an id with its content version by family, `spec_`
  with `cv_` and `ops_` with `ocv_`.
- `join` lists the `unit_unbound` left-out reason, and `rank`'s unit rule is
  `same_as_input_or_none`: the input's unit, or none for an ordinal ranking.
- A computed version's input whose id is unknown, because no step retrieves
  it, is served with `id: null` in `freshness.inputs` and `cite.inputs` (the
  served `input_ref`), and in `sources` with `ref: null` and no `description`
  link, each with a gap. A source without `content_version` keeps a required
  string `ref`.
- A step whose operation writes a new variable (sum, quotient, share and
  compare, marked `new_variable` in `operations.json`) may name it in
  `stat_var`, by its bare dcid, so a reader names that variable from the
  step's output.
- A step's `sides` member: the entities each side of a two-sided operation
  holds, keyed by input role. A side maps each role column whose slice holds
  exactly one value to that entity, as a dcid in the form `params` use; a
  column with several values or none is absent, so an empty map is valid. A
  compare step records it, so a reader can say which entity each side holds,
  including when the sides are two separate retrievals that bind no entity.
- `check_steps`, which raises `StepsError` with a `StepsErrorReason` when a
  step list breaks a structure rule: the count and size bounds (`MAX_STEPS`,
  `MAX_STEPS_BYTES`), unique ids, inputs that name an earlier step, and a
  compare step without `sides` (`missing_sides`) or with `sides` keys other
  than its input roles (`sides_roles_mismatch`). The
  size bound counts the stored list as JCS (RFC 8785) UTF-8 JSON, which
  `steps_bytes` returns; a value JCS cannot serialise raises `not_i_json`.
  The package depends on `rfc8785`.
- `check_description`, which checks a description's steps against the count
  bound, I-JSON and the id, input and `sides` rules, and leaves the byte bound to the
  stored list, since served labels come from the vocabulary. It also raises
  `unknown_caveat_step` or `unknown_gap_step` when a caveat's `step`
  or a gap names a step its `steps` do not hold.
  It raises `drawn_values_count_mismatch` or `duplicate_drawn_value` when a
  drawn dimension's `values` differ in number from its `count` or repeat a `ref`.
- A gap inside `steps` names a step by id, `steps.<step id>.<member path>`, or
  is `steps.source_pipeline` or `steps.version`, a part of the list that is
  unknown; the schema refuses any other two-segment `steps.` path.
- Operation `change`, a stat card's change between its two basis periods, of
  kind `card_derivation`, with policy `change_between_basis_periods`, params
  `derivation` and `basis`, and unit rule `same_as_input_or_percent`.
- A source card's description fills `about.name` with the names of the sources
  it lists.
- The vector suite as package data, with its record schema.
- A computed version's `cite.data` is `/api/presentation/frames/{id}/{content_version}`,
  the route that serves a published frame's data; a `spec_` version's stays
  `/api/datasets/{id}/{content_version}`.
- An open dimension whose values nothing recorded serves `count: null` with a
  gap naming it, and carries no `top`, `more` or `values` link.
- A unit's `prices` is `current` or `constant`, and `base_year` is present
  exactly when prices are constant, as in the frame grammar and the identity
  core. A frame grammar test holds the three lists of prices equal.
- `version_family` in `steps.schema.json` pairs a version id with its content
  version, `spec_` with `cv_` and `ops_` with `ocv_`, for every version
  reference in both schemas, an input source's `ref` included. A `null` id
  pairs with either family.
- Every `$`-anchored id, name, currency, date and gap-path pattern refers to
  `one_line`, which refuses a newline, since Python's `re.search` lets `$`
  match before a final one.
- A source card's `about.name` holds its sources' names joined and clipped to
  512 characters, ending in an ellipsis.
- A `left_out` count may be of `pooled_entities`, the distinct parties of one
  pooled role across a step's inputs, named by its graph role in `role`, which
  only that `of` takes. `party_total` counts `pooled_entities` in every
  operation that lists it, one entry per pooled role.
- A card revision drawn from a dataset version may carry its version's
  `about.measure` and `about.fixed`, the version's fixed values other than
  those its measure names. A card revision drawn from a computed version, or a
  source card, carries neither. `about.measure` stays optional on a card, so
  a revision composed without it stays valid.
- `$defs/defined_ref`, a served reference with an optional `definition` of 1
  to 4096 characters. `about.fixed[].value` uses it on versions and cards, and
  `about.drawn.dimensions[]` gains optional `values`, 1 to 50, the values the
  card draws there with their definitions, present only when complete, with
  as many as the dimension's `count` and each `ref` once. The schema holds the
  bounds, and `check_description` raises `drawn_values_count_mismatch` or
  `duplicate_drawn_value` for the rest.
  `about.measure.definition` shares the same bound through `$defs/definition`.
- Vectors for a card without a measure, accepted, and rejections for an
  empty definition, one past 4096 characters, 51 drawn values, a fixed value
  without `label`, an empty `values` list, fewer `values` than `count`, a
  repeated drawn `ref` and a card drawn from a computed version carrying a
  measure. The card-revision and live-rendering vectors carry the measure,
  fixed values and drawn values with graph definitions.
- `operations.json` names each analysis operation's `verb`, the function a
  client calls, and its `output`, the shape of the rows it writes; an
  operation that takes inputs by role carries `arguments`, the roles a
  client's `data` and `other` fill and how `on` pairs them, so `sum` and
  `compare` pair by role as `quotient`, `share` and `join` do. `compare` gives
  `data` minus `other`, with `data` in the `right` role. The `percent` unit
  rule names its unit, `Percent`, in `ref`. A relative growth is a fraction of its
  start value under `RelativeChange` (`relative_change_or_same_as_input`); an
  absolute growth keeps the input's unit.
  `tools/validate_descriptions_vectors.py` checks each verb is listed once and
  the arguments fill the op's two roles.
- `sum`, `share` and `compare` list `unmatched_key` under `left_out`, the
  members of one side with no partner on the other. The `sum` and `compare`
  descriptions cover the paired form: members of `data` and `other` pair by
  role through `on`, and a call to `compare` returns `data` minus `other`.
- `about.source_codes` on a card and a dataset version, and `source_codes` on
  a card's drawn value: the publishers' own series codes for the variables
  covered, as `{provenance, code, exact?}` in the shape and order of Search's
  `stat_vars.source_codes`, 1 to 50 of them, absent when there are none or
  more. `exact: true` marks a code that names the whole of what lists it. A
  computed version and a source card refuse `about.source_codes`, and a card
  drawn from a computed version refuses `exact`. `check_description` raises
  `source_codes_not_ascending` when a list, under `about` or on a drawn value,
  is not strictly ascending by provenance and then code, which catches a
  list out of order and a pair listed twice with and without `exact`.
- Vectors rejecting a drawn value's `source_codes` that list one pair twice,
  once exact, and an `about.source_codes` list in descending order.
- `freshness.partial_periods`, an optional member on every kind: `[{source, period}]`, up to 64 entries, naming each source whose import held only part
  of a period's data when retrieved, with that period. An empty list means
  a judgement was recorded and no drawn source marked a period partial;
  `null` and an absent member both mean no judgement was recorded. Four accepted and two rejected description vectors pin it.
- `lead`, an optional member of a description: a string of 1 to 300 characters with no newline, or `null`. It is one plain sentence stating the drawn frame's latest reported figure, and is `null` or absent when the frame has no reported value, and for a note. The schema checks length and type; the wording rules are in the README. Three accepted and three rejected description vectors pin it.
- A card drawn from a computed version has a `lead` only when its steps keep stored values: one `retrieve` of a held `spec_` version, with no `summed`, no grouping and no `reporters_summed`, followed only by `filter`, or a per-period `rank` with a `limit` and no `aggregation`. Its subject is the label of the one variable its drawn series hold, else the measure of the retrieved version. Any other step, drawn series holding several variables, or a retrieved version with no measure give no subject, and the lead is then `null` with `lead` in `gaps`. On a computed card whose steps cut rows (a rank `limit`, or a filter on a column other than the variable, an entity role or that role's type column), the lead leaves out the "k of n series report P" clause, and several series reporting P give no lead. A unit's label in a lead that is a countable unit noun reads in the plural unless the number shown is 1, any other label reads as written, and a currency noun reads in the singular after the number 1 and after "per". The schema's `lead` description says the same; its shape is unchanged.
- `reporters_summed`, a fifth caveat kind, and a step member of the same name. A step's `reporters_summed` is `true` when a value of the step adds rows that two or more reporting organisations of a dataset whose members report overlapping accounts filed, and is absent otherwise. A `reporters_summed` caveat requires `step`, naming the step that summed them, and reads that money one organisation passes to another can count twice. `steps-reporters-summed` and `description-caveat-reporters-summed` pin the accepted forms, and `steps-reporters-summed-false-rejected` and `description-caveat-reporters-summed-without-step-rejected` the refused ones.
- `reporters_combined`, a sixth caveat kind. It applies to the whole frame, which sets the figures of two or more reporting organisations of a dataset whose members report overlapping accounts side by side with no value adding two of them, so it names no series, entities, periods or step. Its `count` is required and counts those reporting organisations, at least 2, over the rows it describes: a version's rows, or the rows a card draws, which carries no caveat when they name fewer than two. `count` keeps its meaning of values or entities on every other kind. A step member of the same name, on the step whose result is a computed version's frame, counts the reporting organisations that frame's rows set side by side when no value of the version adds two of them. `description-caveat-reporters-combined` and `steps-reporters-combined` pin the accepted forms, and `description-caveat-reporters-combined-one-reporter-rejected`, `description-caveat-reporters-combined-uncounted-rejected` and `steps-reporters-combined-one-rejected` the refused ones.
- The two reporter kinds exclude each other. `check_description` refuses a description holding a `reporters_combined` caveat beside a `reporters_summed` one, or two `reporters_combined` caveats, and `check_steps` refuses `reporters_combined` on any step but the last, or beside a step that states `reporters_summed`. Three structure reasons carry it: `reporter_kinds_mixed`, `reporters_combined_repeated` and `reporters_combined_not_last`. `description-caveat-reporters-combined-beside-summed-rejected`, `description-caveat-reporters-combined-twice-rejected`, `steps-reporters-combined-with-summed-rejected` and `steps-reporters-combined-not-last-rejected` pin them.
- The schema refuses a `reporters_combined` caveat that names `series`, `entities`, `periods` or `step`. `description-caveat-reporters-combined-names-series-rejected` and `description-caveat-reporters-combined-names-step-rejected` pin it.
- `change_left_out`, a seventh caveat kind. It says a stat card draws its headline without the change its intent asks for, because the change's basis period is unobserved or the change is undefined: a percent change from a base of zero or less, or a result that is not finite. It requires `periods`, the basis periods it concerns, one or two. `description-caveat-change-left-out` and `description-caveat-change-left-out-two-periods` accept one and two, and `description-caveat-change-left-out-without-period-rejected` and `description-caveat-change-left-out-three-periods-rejected` pin the schema's refusals. An optional `reason` says why: `basis_unobserved` when the periods it names hold no observed value, `change_undefined` when the change is undefined over them. Every other kind refuses `reason`. `description-caveat-change-left-out-reason` accepts it, and `description-caveat-reason-on-coverage-gap-rejected` pins the refusal on another kind.
- `places_or_donors_overlap` and `official_donors_read`, the eighth and ninth caveat kinds. A card states them for the warnings of the version it draws, since a described card has no `provenance.warnings`. Each has `kind` and `text` alone, and the schema refuses any other member. `description-caveat-version-warnings` accepts both, and `description-caveat-places-or-donors-overlap-names-entities-rejected` pins the refusal.
- `party_kinds`, an optional member of an open dimension on a flow role: `party`, `total` and `residual`, the counts of the dimension's values that are parties, group totals adding up parties already listed, and residual members, which sum to its `count`, and `example_total`, one of the totals as a served reference. The schema refuses `example_total` when `total` is 0. `description-party-kinds` accepts it, and `description-party-kinds-example-without-total-rejected` pins the refusal.
- The schema refuses `party_kinds` on an open dimension whose `count` is `null`, and `check_description` refuses it with two new structure reasons: `party_kinds_count_mismatch` when `party`, `total` and `residual` sum to other than `count`, and `party_kinds_not_flow_role` when the dimension's `property` is not a role of the flow role-axis registry (`registries/flow-role-axes.json`). The package bundles a byte-identical mirror of that registry at `dfo_descriptions/registry/flow-role-axes.json`, which `tools/validate_flow_role_axes.py` checks, so the package still imports only the standard library and `rfc8785`. `description-party-kinds-unknown-count-rejected`, `description-party-kinds-sum-mismatch-rejected` and `description-party-kinds-not-flow-role-rejected` pin them.
- `operations.json` lists `party_residual` among the `rank` row's known `left_out` reasons, counted as `pooled_entities` with one entry per ranked role: the residual members a rank leaves out of a role whose parties it ranks. `steps-party-residual-ranked-role` pins it.
- `operations.json`'s `sum`, `compare` and `share` rows let `period_unmatched` count `entities`: the members that share no period with their partner, which the engine counts on a call that pairs the two sides' members. `steps-compare-paired-known-reasons` pins a compare stating every gap that path counts.
- The package version moves from `0.3.0` to `0.4.0`, a minor change: `description.schema.json` gains the optional `party_kinds` and `check_description` two structure reasons, so a description a `0.3.0` build refuses can pass a `0.4.0` one.
- `unranked_members` and `undeclared_totals`, optional counts on a `rank` step's `party_total` entry for a role in the step's `params.rank_by`, stated both or neither. `unranked_members` counts the distinct members of the totals whose groups are declared that the ranked data may lack and that hold no rank in that role, members only. `undeclared_totals` counts the totals that declare no group, whose members are unknown. The data may lack a member that publishes in it and that its scope on the role leaves out; data covering every party of the role, such as every donor to one recipient, lacks none, since a member with no row gave nothing. Both at `0` say leaving the totals out loses no member's rows; a member ranked beyond the `limit` counts as ranked. Absent, the producer did not count, and the entry is a gap like any other, since its members' coverage is unknown. The schema refuses either on any entry but a `pooled_entities` `party_total`, on any step but `rank`, and without the other. `check_steps` refuses either on a role the step's `params.rank_by` does not hold, with the new structure reason `unranked_role_not_ranked`. `steps-rank-party-total-unranked-members` accepts the counts, `steps-rank-party-total-without-unranked-members` accepts the entry without them, `steps-unranked-members-on-share-rejected`, `steps-unranked-members-on-party-residual-rejected`, `steps-unranked-members-without-undeclared-totals-rejected` and `steps-undeclared-totals-without-unranked-members-rejected` pin the schema's refusals, and `steps-unranked-members-on-role-not-ranked-rejected` pins the structure rule on a rank of recipients that counts providers.
- The package version moves from `0.4.0` to `0.5.0`, a minor change: `steps.schema.json` gains the optional `unranked_members` and `undeclared_totals` and `check_steps` a structure reason, so a step list a `0.4.0` build refuses can pass a `0.5.0` one.

[unreleased]: https://github.com/DevelopmentFinanceObservatory/spec-kit/commits/main/python

### Changed

- The `description-party-kinds` vector and its four rejected variants carry the
  vocabulary id of composer version 10 in `built_from.vocabulary`.
