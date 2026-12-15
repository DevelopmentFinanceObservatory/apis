# The default facet policy

Every materialised observation group has three facet axes, `provenance`,
`measurementMethod`, and `unit`, naming which source, method, and unit its
rows come from. A caller may bind any axis explicitly (`scope.facets`). An
axis left unbound resolves through a default policy instead. An indicator can
declare a default method in the graph. That method takes precedence when a
candidate has it (see "A default the graph declares" below, and
`default_facet_policies_live: true` on the capabilities document). The rest
of this document is the fallback this deployment applies when the graph
declares none. It states the rule and the two enforcement points that
implement it.
`spec-kit` does not record facet conventions, so this
document is the policy's authoritative record until it does.

The capabilities document publishes this policy's identity as
`default_facet_policy: {"policy": "dfo/facet-policy/most-observations",
"version": "1"}`.

## A default the graph declares

An indicator declares its default method with a `defaultMeasurementMethod`
arc to one measurement-method node, which the pipeline that publishes the
indicator emits. ONE Data Climate Finance declares
`ONEClimateFinanceWeighting` on its received indicators and
`ONEClimateFinanceWeightingCoreContributions` on its provided ones. The
`measurementMethod` axis is the only one with an arc. `provenance` and
`unit` always take the ranking below.

`GraphReader.default_facet_policy` reads the arc
(`dfo_data_tools.datacommons.graph.wire.facets.declared_facet_policy`). The origin client
(`dfo_data_tools.indexes.origin_catalogue.serving.graph.OriginGraphClient`) answers a variable the
catalogue has in its arc tables from those rows, without a graph request,
so the arc takes effect at the first catalogue build after the graph
has the arc. A variable the tables do not have is read from the graph. A
`StatVar` with two values on the arc declares no default. The read logs an
error naming the indicator and its values, once per process, and the axis ranks as it would
without a declaration.

On an unbound `measurementMethod` axis, the declared method serves when
at least one probed candidate has that method and satisfies every bound value, whatever the
other candidates' coverage or observation count. The selection records `basis: declared_default`,
`default_policy: defaultMeasurementMethod`, `default_policy_version: 1`
and `selection_reason: graph_declared`. The ranking then runs on the other
unbound axes over the candidates with the declared method
(`dfo_data_tools.materialise.facets.facets.fallback_pool`). A bound axis overrides the
declaration, as it overrides the deployment policy. Under a bound
provenance whose candidates lack the declared method, the ranking chooses
the method among that provenance's candidates.

If every probed candidate lacks the declared method, the ranking chooses one method with `basis: deployment_fallback`, and logs one line
naming the `StatVar` and the declared method, once per indicator in a process
(`dfo_data_tools.materialise.facets.selection.log_declared_miss`). The pipeline checks that every
`StatVar` has observations under its declared method. The method can still have
no observations for an individual provider and recipient pair.

A group follows the same rule over the facets its members share
(`dfo_data_tools.materialise.facets.group_facets.select_group_facets`), when every populated
member declares the same method. An index-sourced group, which otherwise
lets each member serve every method under the elected source and unit,
then resolves the axis to one method too: the declared one where the shared
pool contains it, else the top-ranked candidate's. A member that contains the
elected source and unit but no facet under that method serves nothing, and
the group's warning counts it among the groups with no observations
under the selected source, unit and method, as Search leaves it out of the
answer.
Members declaring different methods, or some none, give the group no
declared method, and it elects as it would without one.

A facet profile (`dfo_data_tools.materialise.facets.facet_profile`) elects its `default` under
the same declarations, so the card shows the method a mint serves.

## The rule

The policy picks **one whole candidate facet**, not one value per axis. All
three axes of the selection come from that same facet. A rule that resolved
each axis independently could select a combination that appears on no single facet. The resulting request would ask the source for rows that
satisfy provenance, method, and unit simultaneously when no observation
ever did, and it would silently return nothing.

Given the facets a probe reports for the requested indicator and bound
entities, narrowed to whichever facets also satisfy every axis the caller
_did_ bind, the policy narrows once more by the requested window. When the
request specifies a year range, it keeps the candidates whose
`[earliest_date, latest_date]` years overlap that range. If none overlaps,
it keeps them all. A date the probe does not report never excludes a
candidate, so a candidate with no `earliest_date` overlaps when its
`latest_date` reaches the window's start year. `all` and `latest` windows
leave the pool unchanged. The surviving candidates rank in one total order:

1. For an indicator the origin catalogue lists under both DFO and base Data
   Commons, DFO's facets first when DFO's broadest facet covers at least as
   many bound places, or role pairs, as the broadest base facet
   (`dfo_data_tools.materialise.facets.facets.dfo_precedence`),
2. Then the facet with a point in the window at the most bound places,
   or for a role-bearing indicator at the most provider and recipient pairs
   (`dfo_data_tools.materialise.facets.candidates.MemberProbe.breadth`),
3. then, for a year range, the most window years the facet's span covers
   (`dfo_data_tools.materialise.facets.facets.years_in_window`),
4. then most observations (`obsCount`, summed across every bound entity),
5. then most recent `latest_date`,
6. Then, for a request binding one place, the most places the facet contains
   a point at across the whole variable at its default place scope
   (`dfo_data_tools.materialise.facets.candidates.MemberProbe.variable_breadth`),
7. then `provenance_id`,
8. then `measurementMethod`,
9. then `unit`,
10. then `facet_id`.

One facet group serves a `StatVar` at every bound place, so the facet that
covers the most places leads: a request for Kenya and Ghana serves the
source with data for both places, even if another source has a longer sequence
for Kenya alone. Uncovered places contribute no rows. With one bound place every
candidate covers it, so count and date decide, and facets that tie on both
go to the one serving the variable most widely, as a request naming many
places would elect: France alone gets the IMF's US-dollar GDP (197 places)
over its observations in euros (25 places). The whole-variable breadth comes from the
variable's facet profile (`dfo_data_tools.materialise.facets.facet_profile`), read only when the
leading facets tie on every earlier step and differ in provenance, method,
unit or the cadence the dispatch serves, and at most once per variable per
request.

When that read fails, the tie cannot be broken on breadth, and the two
callers differ because one stores its election and the other does not. A
Datasets mint, rebuild or operation refuses rather than store the facet the
unit's name would pick. A transient failure (a timeout, a graph read error
or byte cap, a profile flight the executor refused) refuses
`service_unavailable` (503, retryable), and a retry reads again. A variable
whose profile raised for any other reason is a defect, logged as an
error with the variable, and refuses `internal_error` (500, not retryable),
since a retry would meet it again. Search falls back to the remaining steps,
so the unit's name decides, and marks the answer degraded, so neither the
answer nor an options result built on it is cached. A failed read that no
tie needed changes nothing.

The window step exists for `series` whose facets cover different years. A
`StatVar` with recorded values to 2024 (no `measurementMethod`) and a
projection facet for 2025-2032 (`measurementMethod: dcid:Estimated`)
serves the recorded facet with no window or with a 2020-2027 window, since
both facets overlap that range and the recorded one has more observations.
A 2027 window serves the projection, the only facet with a 2027 point.
Without the step, a window the winning facet does not reach returns an
empty `series` while another facet has the requested years. The probe already reports each candidate's first and last dates, so no
extra request is needed. A selection can therefore change with the window alone, and a
changed selection changes `content_version`.

A year range with no end year means recorded data: the request ends it at
the current year (`dfo_data_tools.materialise.vocabulary.window.election_window`) and both elects and
reads under that range, so a projection facet that starts later does not
lead a "since 2016" request and no later year is returned. A range starting
after the current year asks about the future and keeps its open end, and a
range naming its end year ("2016 to 2030") reaches projections. Search ends
an open-ended answer at the same year, so an answer and a dataset minted from
its Spec select the same facet and serve the same years. The stored identity
keeps its open end, so the selection and the years served can change when
the year changes. Its stored head's dependency fingerprint records the window
it read, and the first read past the recheck interval whose clock ends that
window at another year reads the data again (`dfo_data_tools.materialise.run.dependencies`). The applied window is judged against
the years the definition states: data that ends before the current year
answers the whole of "since 2016", so the window's origin is `query` and the
request includes no `coverage_below_scope`. A stated start or end year the
data falls short of is a `coverage_clamp`.

`obsCount` alone is a strong discriminator but not a total order. In a
survey of 2,016 indicator/entity pairs sampled against the dev graph, 95% of
pairs offered exactly one candidate facet, so this ranking decides only the
remaining 5%. Within that multi-candidate slice,
ranking by `obsCount` alone left ties in 11 of 101 pairs, which is why the
rule chains the further tiebreak keys above. `facet_id` closes the order
safely because it identifies the facet's metadata independently of the indicator. The same survey found a majority of observed
`facet_id`s recurring across more than one indicator, each mapping to
exactly one (`provenanceId`, `measurementMethod`, `unit`,
`observationPeriod`, `scalingFactor`) tuple.

A missing value sorts last on every key above `obsCount`. Every candidate
has an `obsCount`: a role-bearing indicator's candidates take theirs from
the coverage index. `facet_id` is unique per candidate, so the order is
total. The same candidate set always
ranks the same way, in any process, on any call. Determinism matters here
because the selection decides which rows the frame contains, and
`content_version` hashes that frame. An unstable rule would rotate a
materialisation's identity for reasons a caller could not observe or
reproduce.

The top-ranked candidate after narrowing is the selection for every unbound
axis. Each reason below describes the narrowed pool, window step included,
so a window that leaves one candidate yields `sole_candidate`:

- **If every narrowed candidate agrees with the top-ranked facet's value on
  an axis**, that value binds, with reason `sole_candidate` (exactly one
  candidate survived narrowing) or `most_observations` (more than one,
  agreeing).
- **If some narrowed candidate includes a different value, or no value at
  all, on an axis**, the top-ranked facet's value still binds, reason
  `most_observations_over_disagreement`. This is the one place the policy
  makes a real choice among live alternatives rather than confirming
  agreement. The trace's `choices` names the axis and each candidate value
  in rank order, and the version's description record states the choice
  as a `choose_source` step. `basis` is `deployment_fallback` on the wire
  for this outcome, the same as for every other outcome this rule
  produces. `declared_default` identifies a policy declared by the graph. The distinction between this outcome and the
  agreeing one above appears in `selection_reason` and the warning.
- **If the candidates disagree on an axis and DFO precedence put the
  top-ranked facet first**, its value binds, reason `dfo_precedence`, with
  no warning.
- **If the top-ranked facet itself includes no value on an axis**, that axis
  binds to null, reason `absent_on_selected_facet`, and resolution
  completes normally -- except on the `provenance` axis, where a null
  binding is refused with `default_facet_undefined` instead, since a
  manifest that serves rows cites a concrete provenance ref.
- **If the probe contains candidates and none survives narrowing by the
  request's bound axes**, each unbound axis is refused with
  `default_facet_undefined`. A probe that has no candidate at all is the
  empty result described under "A request that binds no entity" below and
  selects nothing.

Admission keeps DFO's and base facets alike at every place
(`dfo_data_tools.indexes.origin_catalogue.serving.catalogue.Catalogue.admit_series`), so the election alone picks the
origin and one facet group serves every bound place. DFO's facet leads when
it covers as many places as the best base facet. A narrower DFO facet gives
way: OECD DAC1 contains `Count_Person` at 50 countries and World Development
Indicators at 169, so a population request for every country serves the
World Bank's 169 from one source. A request at a single observation group ranks DFO’s facet first
when every candidate covers that group. For every other indicator the
candidates come from one origin and step 1 changes nothing.

Step 1 ranks the candidates left after narrowing by the caller's bound axes,
by the native-currency preference for a current-price currency request, and
by the window. The window step runs first, and `dfo_precedence` reads the
narrowed pool, so a window only a base facet reaches serves that base facet
where a DFO facet would have no observations. A spec that binds a
provenance, unit or measurement method only a base facet includes, or
requests a currency only a base facet is native in, gets that base facet at
every place it contains, DFO's places included. A spec that binds DFO's
provenance gets DFO's facet however few places it covers.

On the role-bearing path a candidate comes from the `dfo_data_tools.indexes.series_coverage`
index. `obsCount` is the index's observation count for the bound roles,
and `earliest_date` and `latest_date` are its first and last covered
years, so the window step tests both ends of the covered range.

## A request that binds no entity

A request whose identity binds no entity is probed and fetched over every
entity that contains data, and the probe and the fetch read the same source.

- A role-bearing indicator (one with provider and recipient roles) reads the
  `dfo_data_tools.indexes.series_coverage` index. An unbound role matches every row, so the
  candidates count every provider and recipient pair, and the fetch sends the
  index's exhaustive filter (`CoverageIndex.exhaustive_single_axis_filter`),
  which lists every covered entity on the smaller role axis.
- A subject-only indicator covers its default place scope: the countries
  under Earth where it contains admitted data, by dcid, and
  Earth alone, the worldwide total, when no country contains data
  (`dfo_data_tools.materialise.reads.place_scope`, the function Search's default scope calls,
  so a Search answer and its dataset cover the same places). Two graph
  reads give it: Earth's countries, then where the indicator has data among
  those countries and Earth (`read_default_presence`). The presence read
  counts admitted facets only and reads UN System Data Commons variables
  from the UN deployment. The facet probe reads only those places, the
  fetch names exactly those places, and a fetched row serves only where
  the probe admitted its facet at its place, as for a bound request.
  Regional aggregates, sub-national places and, beside country data, the
  worldwide total are outside the scope. A request can name them explicitly.

An indicator's scope depends on that indicator alone. Indicators probed together,
the members of a group, share one presence read and one facet read at the
union of their scopes, and each is admitted and fetched at the places in its scope,
so a member gets the scope, rows and `content_version` it gets when minted
by itself. A group's table contains each member's rows at the places in that member's scope: a
member with only a worldwide total adds an Earth row beside its
companions' country rows, and a member with country data does not add any Earth
row, whatever its companions contain.

The probe groups requests by declared roles and entity scope
(`dfo_data_tools.materialise.facets.candidates.request_scope_key`), and the fetch groups by the
same key plus origin and window, so a role-bearing member and a
subject-only member that both bind no entity are probed and fetched
separately. A place list that exceeds the URL size limit is read in slices (`dfo_data_tools.datacommons.sdmx.query.place_slices`), one request after another, with
the row guard counting the rows of every slice together.

The places are discovered at each mint and stay outside `spec_id`, which
hashes only the entities the definition binds. `content_version` changes
with them only through the rows they fetch.

When the probe does not return any candidate for any member, the places have no
observations of the definition's variables and the mint serves the empty
result: a 200 manifest with `coverage.rows` at 0, an `empty_result`
warning whose message states so, no facet selection and no cited source.
This applies to a request that binds no entity and for one that names its
places, for a single indicator and for a group, and whatever facet axes the
definition binds. No facet is selected and no conversion is planned.

Two causes of an empty probe refuse instead, before a version is stored.
When a UN System Data Commons facet read failed at one of the places, or
the UN front door refused a place the definition names, the request
refuses `upstream_error` (retryable). When every facet at the places of
a subject-only member is withheld by the origin catalogue, it
refuses `excluded_by_registry`. Every subject-only member is checked, in
one read for the members that share a list of places, and a check that
fails refuses `upstream_error` (retryable), or `timeout` when the
request's deadline ends it, so an empty result is stored only when the
check completed. The UN front door refuses a few countries
on every read, so for a request that binds no entity a place it refused
leaves the empty result as it is, and the `un_system_unavailable` warning
counts those places, as it does on a request that served rows. A failed read
of Earth's countries or of presence, in the probe or in the read that
explains an empty probe, refuses
the request `upstream_error` (retryable) and stores no version. A listing
of Earth that names no country is such a failure: Earth has every
country, and an empty listing taken as "no country" would serve the
worldwide total in place of every country's data.

Earth has about 250 countries, and the facet probe reads at most 200,000
indicator and place pairs, each member counted at the union of the scopes it
is read with, so a group of several hundred indicators probes and a larger
one refuses `collection_probe_ceiling`, with a detail that asks for named
places or fewer members. The count needs each member's scope, so the
check follows the group's one presence read and precedes every facet
batch. A check made before the presence read could count only every
member at every country, and would refuse groups whose scopes fit.

Size limits apply as they do to a bound request. The coverage index has
no subject-only `series`, so admission has no price for one, bound or not.
The request runs inline and the row ceiling refuses an oversized result
`over_ceiling`.

## Why an absent axis is a binding, not an omission

A `measurementMethod` or `unit` value is legitimately absent on a large
share of observed groups. In the same survey, roughly two in five pairs
did not include any `measurementMethod`, and a similar share included no `unit`, on
every candidate facet available for them. Refusing whenever the top-ranked
facet lacks a value would refuse a large, ordinary slice of traffic.

An absent axis is recorded as a selection whose `ref` is null, not as an
axis left out of the resolved set. The difference has a concrete
consequence. The row filter and the dispatch-candidate filter both treat an
axis present in the resolved set as a constraint every row or candidate
must match. Leaving the axis out would remove that constraint,
letting a different facet's rows, one that does include a value there, leak
into the same frame alongside the ones that don't. Binding the axis to
null keeps the constraint active. Only rows whose cell is null on that
axis are kept, matching the absent value on the winning facet exactly.

The full resolution, including the null, is recorded on the manifest's
trace.

## Enforcement points

Two enforcement points implement this policy:

1. **`dfo_data_tools.materialise.facets.selection.select_facet`** resolves an axis when
   `GraphReader.default_facet_policy` reports either an absent graph policy for
   that indicator and axis or one that no candidate can satisfy. It narrows the
   probed candidates by bound axes and by
   the request's window (`dfo_data_tools.materialise.facets.facets.narrow_to_window`), ranks the
   survivors (`dfo_data_tools.materialise.facets.facets.rank_candidates`), and returns the
   selection this document describes.
2. **`dfo_data_tools.materialise.run.generation.generate_member`**, which evaluates every axis
   for a member, aggregates any refusals into one error, and, once every
   axis has resolved, builds the row filter and facet-id dispatch set from
   the resolved selections, so the fetched and served rows match the
   selection exactly.

The dispatch set contains every probed facet including the selected value on
each axis, which can be more than one facet id. It contains facets of one
observation period only. The three axes leave out `observationPeriod`, and
a source may publish one `series` at two cadences under the same provenance
and unit: the UN graph's ILO unemployment rates come as an annual (`P1Y`)
and a quarterly (`P3M`) facet for most countries. The election decides the
period (`dfo_data_tools.materialise.facets.selection.dispatch_cadence`): among the facets including
every selected value, the one this policy's ranking puts first, under the
same window and the same breadth the election used, gives its cadence, and
only facets of that cadence dispatch. For an unbound request that facet is
the elected one. A group takes the period serving the most members
(below). For a request binding axes the ranking still decides, so a facet
covering more of the bound places leads one containing more points at fewer
of them. Member selection and group selection return the period with the
selections (`dfo_data_tools.materialise.facets.selection.FacetElection`), and the mint, a preview
and Search's served facets
(`dfo_data_tools.materialise.facets.group_facets.group_served`) all read it.

Each member determines the cadence of every facet id it has
(`dfo_data_tools.materialise.facets.facets.cadences_by_member`). A stated period applies to every member with that id. An id with no stated period reads as annual for a member
only when every facet for that member at every place, as the graph
reports it before any merge, dates by bare years: every date of a complete
date list, or its first and last dates when the read does not list any complete set
(`dfo_data_tools.datacommons.graph.wire.facets.Facet.reads_annual`). Merging facets of one id, across
places or blocks of one read, keeps that evidence only when every merged
facet has it, and never judges the widened bounds. Otherwise, each id has a
separate cadence. So one `series` split across a `P1Y`
facet and an unstated one serves whole, and an unstated facet that one
place dates by month stands alone. Members are judged apart, because one
unstated id can date one variable by year and another by month: the first
member's copy reads as annual and the second's does not, so no cadence
applies to both. Two unstated facets dispatch together only when both read as
annual. A coverage-index candidate's dates are coverage's years, whatever
its cadence, so they are no such evidence: it states its period through
the coverage metadata or stands alone.

A group serves one period, because it mints one frame. The election takes
the period at which the most members have a facet with every selected
value. When any member's facet has a point in a range window, a member
counts only facets for that member that do, so a member whose copy of a
facet falls outside the window does not count towards that facet's period.
When the same number of members have observations in several periods, the one whose facet ranks first
wins, under the group's ranking over the members' matching facets merged
by facet id and each facet's `series` count across the members
(`dfo_data_tools.materialise.facets.group_facets.group_breadth`), and then the one available to the earliest
member. Every member dispatches only its facets at that period. A
member with observations at another period alone dispatches nothing,
and the result includes a `coverage_below_scope` warning naming it by ref
in a structured field. The warning counts such members apart from those whose
observations all fall outside a range window. The first report the
requested years at another frequency, so the frame leaves their numbers
out. The second report nothing in those years, and does not raise any warning when
the served dataset reads an absent member as zero
(`dfo_data_tools.indexes.code_index.views.members.absent_member_reads_zero`), since they add nothing to
a sum over the requested years. A group
chunk fetches the union of its members' dispatch sets, and each member
serves only the rows from that member’s dispatch set (`dfo_data_tools.materialise.frames.columnar.dispatched_rows`).

Members whose copies of an unstated facet both lack annual evidence share
its cadence and both dispatch it, and their rows can still arrive at two
grains. The mint refuses a frame whose periods contain two grains with
`internal_error` (`dfo_data_tools.materialise.vocabulary.errors.MixedGrainError`), checked on each
member's frame and on every group chunk as it closes, so no such frame is
stored. The presentation assembler refuses one too
(`dfo_data_tools.assembler.core.frame_view`), so `2019` beside `2019-01` is refused rather
than drawn with one grain's points missing. Neither check sees two
cadences written at one grain (a monthly and a quarterly facet, or an
annual facet dated by month), so dispatch is where cadences are kept
apart.

Beyond that, this policy does not choose between cadences: a member serves
the period of the facet that wins the ranking above, annual or not, and a
group the period serving the most members. No axis lets a caller ask for a
cadence.

A stored dataset head containing two cadences rebuilds at its next source
refresh, which its dependency fingerprint compares past the recheck interval
(`DATASETS_HEAD_RECHECK_SECONDS`, default 900), at the next import for a
head keyed on one, or at the maximum-age rebuild
(`DATASETS_HEAD_MAX_AGE_SECONDS`, default 86,400, or
`DATASETS_HEAD_IMPORTED_DATA_MAX_AGE_SECONDS`, default 604,800, for a head
keyed on an import). Presentation
frames recompute their structural view on load, so the assembler refuses a
stored mixed frame on its next read.

## What this policy does not cover

Binding an axis explicitly always overrides the default policy. A caller
that disagrees with a default selection can pin the axis it cares about.
The window step never narrows a pinned axis or a graph-declared default. A
single member, a unit request, and a group all match them before it runs.

The identity grammar has no way to pin an axis to "absent" the way it can
pin a concrete ref. A caller cannot write `scope.facets` to lock in the
`absent_on_selected_facet` outcome and guard it against a future graph
re-import that adds a value where none existed before. Pinning the axis to
a concrete ref instead locks the result down, but resolves a different, and
possibly narrower, set of rows.

Group materialisation selects one facet across every member of a
group. It combines the members' candidate sets before making one selection. It applies the same
window step to the merged shared candidates before ranking them in the same
order, counting the places each facet covers across the members
(`dfo_data_tools.materialise.facets.group_facets.select_group_facets`, `group_breadth`). The group selection is
drawn from the members whose probe returns a candidate: a member whose
bound entities publish no observations for its `StatVar` contributes no
candidate, dispatches nothing, and adds zero rows to the frame,
the same outcome it reaches by itself. A member that has candidates and
shares none of them with the group, or a group where no member has a
candidate at all, stays a refusal.
