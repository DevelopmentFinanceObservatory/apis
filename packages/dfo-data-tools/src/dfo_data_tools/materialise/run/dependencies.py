"""The dependency fingerprint of a materialisation: what the run read that can change under an
unchanged definition, each member a token that exists today.

- `members`: a digest of the sorted, distinct bare member dcids (`members_digest`).
- `sources`: each dispatched provenance with its `lastDataRefreshDate`, a declared dataset's
  id with the newest of its Dataset node's and its members' dates.
- `revisions`: each dispatched declared dataset's id with its members revision
  (`member_folds.members_revision`), a digest of each member and its date, so a member
  whose date changes, or a member added or removed, changes the fingerprint even when the
  newest date stays the same. The revision is `None` while a member's date is
  unknown. A plain table has no entry.
- `member_sets`: each dispatched declared dataset's id with the digest of its member
  provenances alone (`member_folds.member_set_digest`). The bound code index always names the
  members, so the digest is always known, and a member added or removed changes it even
  while that member's date, and so the revision, is unknown. A plain table has no entry.
- `conversion_sources`: each rate table provenance with the refresh date its tables were
  admitted under (`ConversionRecord.table_refresh_date`).
- `recipes`: each conversion recipe with the digest of its deployed body
  (`content_version.recipe_dependency_fingerprint`), `None` for a recipe with no body.
- `window`: the start and end year a range read when its definition left the end unstated,
  the end `window.election_window` gave it from the clock, or `None` for a window that reads
  no clock.
- `latest_years`: for each member of a `latest` run, the year the coverage index elected for
  it and the year its rows have, with the facets and omitted entities the election counted
  (`window.LatestYear`).
- `held_back`: for each source, the horizon applied to partial and projected periods: its
  partial marks in the bound origin catalogue (`partial:<ref>`, the marks joined by commas, a
  declared dataset's being its member provenances' distinct marks) and the
  `measurementMethod`s declared its projections (`projected:<ref>`, the sorted methods joined by
  commas). A source with no mark or declaration has no entry. The catalogue is built apart from
  the graph, so a mark can change while `lastDataRefreshDate` stays the same, and this member moves the
  head with it (`dfo_data_tools.indexes.source_facts.held_back`).
- `composites`: for a composite run, the composite provenance with the digest of the
  declaration the run composed it by (`dfo_data_tools.indexes.code_index.model.composites.composite_digest`).
- `imported_data`: the bound graph release's digest of the import it copied and the serving
  views a mint reads (`dfo_data_tools.release.serving.service.Release.imported_data`) when only DFO has each
  member `StatVar` and every provenance the run read, rate tables included, is one the bound
  origin catalogue lists as DFO's, as is the provenance of every candidate its election
  ranked, and no member's default place scope was a fallback this request alone took, or
  `None` otherwise (`run_imported_data`, `build_dependencies`). The head rule runs the
  catalogue test again when it judges the head. A DFO
  provenance's rows reach the mixer only through an import, and every import that lands moves
  the digest, so an unchanged digest means unchanged rows. Base Data Commons and UN rows move
  without one, and a base or UN holder of a member could win its facet election.

- `scope_unsettled`: whether a member's default place scope was a countries fallback this
  request alone took (`place_scope.DefaultPresence.unsettled`), so the frame lacks places a
  later run can serve. It says nothing of the inputs, so `dependency_changes` never compares it.
  The head rule rebuilds a head that records it.

The graph serving revision is not a member: it moves on every graph restart. Materialisation
builds the fingerprint from what the run dispatched (`build_dependencies`), so every entry
point that runs the same inputs records the same fingerprint. A freshness check rebuilds the
fingerprint a run would record now against a stored one's refs and election arguments
(`refreshed_dependencies`), and `dependency_changes` compares the two member by member.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from dfo_data_tools.datacommons.graph.wire.records import ProvenanceRefresh
from dfo_data_tools.indexes.binding.catalogue import CatalogueNotBound, current_catalogue
from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.indexes.code_index.model.composites import (
    PopulationUnavailable,
    declared_composite_digest,
    provenance_datasets,
)
from dfo_data_tools.indexes.code_index.model.scope_conventions import OFFICIAL_DONOR_MEASURES
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Undocumented
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from dfo_data_tools.indexes.source_facts.member_folds import (
    members_of,
    partial_marks,
    projection_methods,
)
from dfo_data_tools.materialise.conversion.convert import ConversionRecord
from dfo_data_tools.materialise.facets.candidates import probe_provenance_refresh
from dfo_data_tools.materialise.frames.content_version import recipe_dependency_fingerprint
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.served_rows import (
    MemberElection,
    bare_stat_var_ref,
    family_latest_year,
)
from dfo_data_tools.materialise.vocabulary.window import LatestYear, RequestedWindow

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.materialise.run.request import MaterialisationRequest

DEPENDENCIES_SCHEMA = 3
"""The version of `Dependencies.as_json`'s shape. A stored fingerprint of another schema
compares as changed (`dependency_changes`). A deploy that changes what the materialiser writes
for unchanged inputs bumps it, since no member moves for a code change and a head keyed on an
import otherwise serves the old frame until the next import or its maximum age. A `latest` read
of several StatVars that serves one year for the read, where each member once served its own,
leaves it unbumped: a head whose members served several periods rebuilds on its recorded
periods (`serves_several_latest_periods`, `datasets_api.current._serves_mixed_latest_years`),
and any other head holds the frame the materialiser writes now. A head of several members
recorded before members recorded their period, whose members elected no year, as a
sub-annual group's do, rebuilds once on the same check, since its record cannot tell two
periods of one year apart."""

DONOR_MEMBERSHIP = "official_donors/1"
"""The donor membership a run over an official-finance table reads under: the donor side of
an ODA variable holds its official donors alone (`dfo_data_tools.indexes.code_index.views.donor_classes`). A run whose
sources include DAC2a or the CRS records it (`Dependencies.donor_membership`), and a head of
such a run that lacks it was minted when private donors' rows were read there, so it does not
serve and rebuilds (`unstamped_donor_membership`). A change to which donors such a side holds
moves it."""

# The JSON list fields of `Dependencies.as_json`, each with its entry's key and value names.
_PAIR_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("sources", "ref", "token"),
    ("conversion_sources", "ref", "token"),
    ("recipes", "id", "digest"),
    ("held_back", "ref", "horizon"),
)

# A `latest` member that elected no year, over no facet.
_NO_ELECTION = LatestYear(elected=None, served=None)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Dependencies:
    """A run's dependency fingerprint. Each pair tuple is sorted by its first element and
    has each ref, recipe id or `StatVar` once. `latest_years` has one pair per member of a
    `latest` run, keyed by the request's `stat_var`, and is empty for any other window."""

    members: str
    sources: tuple[tuple[str, str | None], ...]
    conversion_sources: tuple[tuple[str, str | None], ...]
    recipes: tuple[tuple[str, str | None], ...]
    window: tuple[int | None, int | None] | None
    latest_years: tuple[tuple[str, LatestYear], ...] = ()
    imported_data: str | None = None
    composites: tuple[tuple[str, str | None], ...] = ()
    held_back: tuple[tuple[str, str | None], ...] = ()
    revisions: tuple[tuple[str, str | None], ...] = ()
    member_sets: tuple[tuple[str, str | None], ...] = ()
    donor_membership: str | None = None
    stated_units: tuple[tuple[str, str], ...] = ()
    scope_unsettled: bool = False

    def as_json(self) -> dict[str, object]:
        """The stored shape, `{"schema", "members", "sources", "conversion_sources",
        "recipes", "held_back", "window"}`, with a JSON object per pair and `window` as
        `{"start_year", "end_year"}` or null. A `latest` run adds `latest_years`, one
        `{"stat_var", "elected", "served", "facet_ids", "omitted"}` per member, `omitted` a
        list of `{"role", "entity"}`, with `served_period` beside `served` for a member
        that served a period, and `newer` for one that gave a newer year up (`LatestYear.newer`). A run keyed on an import adds `imported_data`, a composite run `composites`, one
        `{"provenance", "digest"}` per composite, and a run of a declared dataset
        `revisions`, one `{"ref", "revision"}` per dataset, and `member_sets`, one
        `{"ref", "digest"}` per dataset. A run over an official-finance table adds
        `donor_membership` (`DONOR_MEMBERSHIP`). A run over a `StatVar` whose `statType`
        fixes a unit (`MaterialisationRequest.stated_unit`) adds `stated_units`, one
        `{"stat_var", "unit"}` per such request, whether or not any of its cells were empty.
        A run at an unsettled default place scope adds `"scope_unsettled": true`."""
        encoded: dict[str, object] = {"schema": DEPENDENCIES_SCHEMA, "members": self.members}
        for name, key, value in _PAIR_FIELDS:
            encoded[name] = [{key: ref, value: token} for ref, token in getattr(self, name)]
        encoded["window"] = (
            None
            if self.window is None
            else {"start_year": self.window[0], "end_year": self.window[1]}
        )
        if self.latest_years:
            encoded["latest_years"] = [
                {
                    "stat_var": stat_var,
                    "elected": latest.elected,
                    "served": latest.served,
                    "facet_ids": list(latest.facet_ids),
                    "omitted": [
                        {"role": role, "entity": entity} for role, entity in latest.omitted
                    ],
                }
                | (
                    {"served_period": latest.served_period}
                    if latest.served_period is not None
                    else {}
                )
                | (
                    {"newer": {"period": latest.newer[0], "without": list(latest.newer[1])}}
                    if latest.newer is not None
                    else {}
                )
                for stat_var, latest in self.latest_years
            ]
        if self.imported_data is not None:
            encoded["imported_data"] = self.imported_data
        if self.scope_unsettled:
            encoded["scope_unsettled"] = True
        if self.composites:
            encoded["composites"] = [
                {"provenance": provenance, "digest": digest}
                for provenance, digest in self.composites
            ]
        if self.revisions:
            encoded["revisions"] = [
                {"ref": ref, "revision": revision} for ref, revision in self.revisions
            ]
        if self.member_sets:
            encoded["member_sets"] = [
                {"ref": ref, "digest": digest} for ref, digest in self.member_sets
            ]
        if self.donor_membership is not None:
            encoded["donor_membership"] = self.donor_membership
        if self.stated_units:
            encoded["stated_units"] = [
                {"stat_var": stat_var, "unit": unit} for stat_var, unit in self.stated_units
            ]
        return encoded


def _official_finance_sources(provenances: Iterable[str]) -> bool:
    """Whether any of `provenances`, each expanded to the tables it serves from
    (`dfo_data_tools.indexes.code_index.model.composites.provenance_datasets`), is a table whose provider side lists its
    official providers alone on some variable (`OFFICIAL_DONOR_MEASURES`): DAC2a or the CRS."""
    tables = {row.dataset for row in OFFICIAL_DONOR_MEASURES}
    return any(dataset in tables for ref in provenances for dataset in provenance_datasets(ref))


def unstamped_donor_membership(encoded: Mapping[str, object] | None) -> bool:
    """Whether a stored fingerprint `encoded` (`Dependencies.as_json`) records a run whose
    sources or composites include DAC2a or the CRS (`_official_finance_sources`) and not the
    provider membership deployed now (`DONOR_MEMBERSHIP`). Such a run read private providers' rows
    where the provider side now lists official providers alone, so its head does not serve: the
    stored-read, recheck-window and freshness-check head rules each refuse it
    (`dfo_apis.datasets.serving.reads.frame_rendering`). A head with no fingerprint records no sources and is not
    refused here. The freshness check rebuilds it on `schema`."""
    if encoded is None or encoded.get("donor_membership") == DONOR_MEMBERSHIP:
        return False
    refs = [
        entry.get(key)
        for field, key in (("sources", "ref"), ("composites", "provenance"))
        for entry in cast("list[Mapping[str, object]]", encoded.get(field) or [])
        if isinstance(entry, Mapping)
    ]
    return _official_finance_sources(ref for ref in refs if isinstance(ref, str))


def _stated_units(requests: Iterable[MaterialisationRequest]) -> tuple[tuple[str, str], ...]:
    """The unit each of `requests` states for its rows with none, by `stat_var`, sorted,
    whether or not any of its rows has none. A request that states none has no pair. A head minted before a `statType` fixed a unit, or
    under another unit, differs on `stated_units:<stat_var>` and rebuilds, so a change to
    `dfo_data_tools.materialise.frames.stated_unit` rebuilds the heads it affects and no others."""
    return tuple(
        sorted(
            (request.stat_var, request.stated_unit.unit)
            for request in requests
            if request.stated_unit is not None
        )
    )


def members_digest(stat_vars: Iterable[str]) -> str:
    """`sha256:` and the hex digest of the JSON list of `stat_vars` as sorted, distinct bare
    dcids, so the digest is independent of resolution order and the `dcid:` prefix."""
    bare = sorted({bare_stat_var_ref(ref) for ref in stat_vars})
    encoded = json.dumps(bare, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _recipe_digest(recipe_id: str) -> str | None:
    fingerprint = recipe_dependency_fingerprint(recipe_id)
    return fingerprint[1] if fingerprint is not None else None


def applied_horizons(sources: Iterable[str]) -> tuple[tuple[str, str | None], ...]:
    """The excluded horizon of each of `sources` as sorted `(<kind>:<ref>, horizon)` pairs: a
    `partial:` entry with the source's partial marks in the bound origin catalogue
    (`member_folds.partial_marks`), sorted and joined by commas, and a `projected:` entry
    with the sorted `measurementMethod`s declared its projections
    (`member_folds.projection_methods`). A declared dataset's id has every distinct mark its
    member provenances include, since it excludes each period any member marks, and every
    projection method any member declares. A source with neither has no entry, as one the
    catalogue does not document, and with no catalogue bound no source has a mark."""
    try:
        catalogue = current_catalogue()
    except CatalogueNotBound:
        catalogue = None
    horizons: dict[str, str] = {}
    for ref in set(sources):
        methods = projection_methods(ref)
        if methods:
            horizons[f"projected:{ref}"] = ",".join(sorted(methods))
        if catalogue is None:
            continue
        try:
            marks = partial_marks(catalogue, ref)
        except Undocumented:
            continue
        if marks:
            horizons[f"partial:{ref}"] = ",".join(marks)
    return tuple(sorted(horizons.items()))


def _clock_window(window: RequestedWindow) -> tuple[int | None, int | None] | None:
    if window.kind != "range" or not window.end_unstated:
        return None
    return window.start_year, window.end_year


def _latest_members(
    requests: Sequence[MaterialisationRequest], latest_years: Mapping[str, LatestYear]
) -> dict[str, LatestYear]:
    """Each `latest` request's entry of `latest_years` by its `stat_var`, `_NO_ELECTION`
    for one it lacks, which a check elects for over no facet and so matches."""
    return {
        request.stat_var: latest_years.get(request.stat_var, _NO_ELECTION)
        for request in requests
        if request.window.kind == "latest"
    }


def run_imported_data(*, stat_vars: Iterable[str], provenances: Iterable[str | None]) -> str | None:
    """The bound graph release's `imported_data` digest when the bound origin catalogue names
    DFO alone as the listed provider for each `stat_vars` entry and lists each of `provenances`, which must not be
    empty, as DFO's. Otherwise `None`, also for a `None` provenance (a facet naming none), and
    with no release bound. A declared dataset's id among `provenances` reads as its member
    provenances in the release's code index (`member_folds.members_of`), the provenances the
    catalogue lists, so a dataset of DFO's provenances keys the run.

    The catalogue's `data_commons` lists every origin with admitted data for the
    `StatVar` at any place, so a base or UN facet that facet election could rank above DFO's
    (`facets.rank_candidates`, `facets.dfo_precedence`) unkeys the run whatever it
    dispatched."""
    release = bound_release_or_none()
    refs = set(provenances)
    if release is None or not refs:
        return None
    catalogue = current_catalogue()
    if any(catalogue.data_commons(bare_stat_var_ref(ref)) != (DFO,) for ref in set(stat_vars)):
        return None
    for ref in refs:
        if ref is None:
            return None
        for provenance in members_of(ref):
            row = catalogue.provenance(provenance)
            if row is None or row.data_commons != DFO:
                return None
    return release.imported_data


def build_dependencies(
    requests: Sequence[MaterialisationRequest],
    *,
    source_refs: Iterable[str],
    provenance_refresh: Mapping[str, ProvenanceRefresh],
    conversion_records: Iterable[ConversionRecord | None],
    latest_years: Mapping[str, LatestYear],
    candidate_provenances: Iterable[str | None],
    scope_settled: bool,
) -> Dependencies:
    """The fingerprint of a run over `requests` that dispatched the provenances `source_refs`,
    converted with `conversion_records`, and served each `latest` member at `latest_years`
    (`MaterialisationResult.latest_years`). `provenance_refresh` has each dispatched
    provenance's refresh dates. A ref it lacks records no date. The requests of one run share
    one window, so the first request's gives `window`. `imported_data` is `run_imported_data`
    over the requests' statistical variables and the provenances of the sources, the rate tables and
    `candidate_provenances`, every candidate the run's election ranked, and `None` when
    `scope_settled` is false: a member's default place scope was a countries fallback this
    request alone took (`place_scope.DefaultPresence.unsettled`)."""
    records = [record for record in conversion_records if record is not None]
    sources: dict[str, str | None] = {}
    revisions: dict[str, str | None] = {}
    member_sets: dict[str, str | None] = {}
    for ref in source_refs:
        refresh = provenance_refresh.get(ref)
        sources[ref] = refresh.last_data_refresh_date if refresh is not None else None
        if refresh is not None and refresh.declared_dataset:
            revisions[ref] = refresh.members_revision
            member_sets[ref] = refresh.member_set
    conversion_sources = {
        record.table_provenance_id: record.table_refresh_date for record in records
    }
    recipes = {record.recipe_id: _recipe_digest(record.recipe_id) for record in records}
    return Dependencies(
        members=members_digest(request.stat_var for request in requests),
        sources=tuple(sorted(sources.items())),
        revisions=tuple(sorted(revisions.items())),
        member_sets=tuple(sorted(member_sets.items())),
        conversion_sources=tuple(sorted(conversion_sources.items())),
        recipes=tuple(sorted(recipes.items())),
        window=_clock_window(requests[0].window),
        held_back=applied_horizons(sources),
        latest_years=tuple(sorted(_latest_members(requests, latest_years).items())),
        imported_data=(
            run_imported_data(
                stat_vars=(request.stat_var for request in requests),
                provenances=[*sources, *conversion_sources, *candidate_provenances],
            )
            if scope_settled
            else None
        ),
        donor_membership=DONOR_MEMBERSHIP if _official_finance_sources(sources) else None,
        stated_units=_stated_units(requests),
        scope_unsettled=not scope_settled,
    )


def _decode_pairs(
    entries: object, *, key: str, value: str
) -> tuple[tuple[str, str | None], ...] | None:
    """A stored pair list as sorted `(ref, token)` tuples, or `None` when malformed."""
    if not isinstance(entries, list):
        return None
    pairs: dict[str, str | None] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            return None
        pair = cast("Mapping[str, object]", entry)
        ref, token = pair.get(key), pair.get(value)
        if key not in pair or value not in pair or not isinstance(ref, str):
            return None
        if token is not None and not isinstance(token, str):
            return None
        pairs[ref] = token
    return tuple(sorted(pairs.items()))


def _is_year(year: object) -> bool:
    return year is None or (isinstance(year, int) and not isinstance(year, bool))


def _is_text_list(values: object) -> bool:
    return isinstance(values, list) and all(isinstance(value, str) for value in values)


def serves_several_latest_periods(encoded: Mapping[str, object]) -> bool:
    """Whether the `latest_years` of a stored fingerprint `encoded`, of any schema, record its
    members serving several periods: members served different years or, where recorded,
    different periods (`LatestYear.served_period`). A record of several members made before
    members recorded a period, whose served members elected no year, counts as several,
    since its years cannot tell two periods of one year apart, as a sub-annual group's
    members serve them. Its rebuild records the periods. A fingerprint recording no
    `latest_years`, or malformed ones, records none."""
    entries = encoded.get("latest_years")
    if not isinstance(entries, list):
        return False
    served: list[tuple[object, object, object]] = [
        (member.get("served"), member.get("served_period"), member.get("elected"))
        for entry in entries
        if isinstance(entry, Mapping)
        and isinstance((member := cast("Mapping[str, object]", entry)).get("served"), int)
        and not isinstance(member.get("served"), bool)
    ]
    if len({year for year, _period, _elected in served}) > 1:
        return True
    periods = {period for _year, period, _elected in served if period is not None}
    if len(periods) > 1:
        return True
    return (
        len(entries) > 1
        and len(served) > 1
        and not periods
        and all(elected is None for _year, _period, elected in served)
    )


def _decode_latest_years(entries: object) -> tuple[tuple[str, LatestYear], ...] | None:
    """A stored `latest_years` list as sorted `(stat_var, LatestYear)` pairs, or `None` when
    malformed."""
    if not isinstance(entries, list):
        return None
    years: dict[str, LatestYear] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            return None
        member = cast("Mapping[str, object]", entry)
        stat_var, elected, served = (
            member.get("stat_var"),
            member.get("elected"),
            member.get("served"),
        )
        facet_ids, omitted = member.get("facet_ids"), member.get("omitted")
        served_period = member.get("served_period")
        if not (isinstance(stat_var, str) and _is_year(elected) and _is_year(served)):
            return None
        if served_period is not None and not isinstance(served_period, str):
            return None
        if not (_is_text_list(facet_ids) and isinstance(omitted, list)):
            return None
        rows: list[tuple[str, str]] = []
        for row in omitted:
            if not isinstance(row, Mapping):
                return None
            role, entity = row.get("role"), row.get("entity")
            if not (isinstance(role, str) and isinstance(entity, str)):
                return None
            rows.append((role, entity))
        years[stat_var] = LatestYear(
            elected=cast("int | None", elected),
            served=cast("int | None", served),
            facet_ids=tuple(cast("list[str]", facet_ids)),
            omitted=tuple(rows),
            served_period=served_period,
        )
    return tuple(sorted(years.items()))


def decode_dependencies(encoded: Mapping[str, object]) -> Dependencies | None:
    """The fingerprint `Dependencies.as_json` stored as `encoded`, or `None` when its schema is
    unknown or its shape malformed. One stored with no `latest_years` has none, one with no
    `imported_data` is keyed on no import, and one with no `revisions`, `member_sets` or
    `stated_units` contains none of them."""
    members = encoded.get("members")
    if encoded.get("schema") != DEPENDENCIES_SCHEMA or not isinstance(members, str):
        return None
    if "window" not in encoded:
        return None
    window: tuple[int | None, int | None] | None = None
    if encoded["window"] is not None:
        if not isinstance(encoded["window"], Mapping):
            return None
        years = cast("Mapping[str, object]", encoded["window"])
        start, end = years.get("start_year"), years.get("end_year")
        if not (_is_year(start) and _is_year(end)):
            return None
        window = (cast("int | None", start), cast("int | None", end))
    pairs: dict[str, tuple[tuple[str, str | None], ...]] = {}
    for name, key, value in _PAIR_FIELDS:
        decoded = _decode_pairs(encoded.get(name), key=key, value=value)
        if decoded is None:
            return None
        pairs[name] = decoded
    latest_years = _decode_latest_years(encoded.get("latest_years", []))
    if latest_years is None:
        return None
    imported_data = encoded.get("imported_data")
    if imported_data is not None and not isinstance(imported_data, str):
        return None
    composites = _decode_pairs(encoded.get("composites", []), key="provenance", value="digest")
    if composites is None:
        return None
    revisions = _decode_pairs(encoded.get("revisions", []), key="ref", value="revision")
    if revisions is None:
        return None
    member_sets = _decode_pairs(encoded.get("member_sets", []), key="ref", value="digest")
    if member_sets is None:
        return None
    stated_units = _decode_pairs(encoded.get("stated_units", []), key="stat_var", value="unit")
    if stated_units is None or any(unit is None for _stat_var, unit in stated_units):
        return None
    donor_membership = encoded.get("donor_membership")
    return Dependencies(
        members=members,
        sources=pairs["sources"],
        conversion_sources=pairs["conversion_sources"],
        recipes=pairs["recipes"],
        held_back=pairs["held_back"],
        window=window,
        latest_years=latest_years,
        imported_data=imported_data,
        composites=composites,
        revisions=revisions,
        member_sets=member_sets,
        donor_membership=donor_membership if isinstance(donor_membership, str) else None,
        stated_units=cast("tuple[tuple[str, str], ...]", stated_units),
        scope_unsettled=scope_unsettled(encoded),
    )


def scope_unsettled(encoded: Mapping[str, object] | None) -> bool:
    """Whether the stored fingerprint `encoded` records a run at an unsettled default place
    scope (`Dependencies.scope_unsettled`). One that records none, or no fingerprint, does
    not."""
    return encoded is not None and encoded.get("scope_unsettled") is True


def refreshed_dependencies(
    stored: Dependencies,
    requests: Sequence[MaterialisationRequest],
    *,
    graph: GraphReader,
    coverage: CoverageIndex | None,
    code_index: CodeIndex,
) -> Dependencies:
    """The fingerprint a run over `requests` would record now against the refs and election
    arguments `stored` names, without materialising.

    The source and conversion-source refs keep `stored`'s, each with the `lastDataRefreshDate`
    the graph has now, read for all of them in one `node_arcs_many`, which `GraphReader`
    serves uncached. A declared dataset's id takes the newest of its Dataset node's date and
    every member's, as the run's did (`facets._probe_provenance_refresh`), and each stored
    source that is a declared dataset's id takes its members revision from the same read,
    so a member's move, or a member added or removed in the bound code index, differs in
    `revisions`, and takes its member set, so a member added or removed differs in
    `member_sets` even while its date is unknown. Each stored
    recipe takes the digest of its deployed body. `held_back` is the horizon of each stored
    source under the bound catalogue (`applied_horizons`), so a head rebuilds when the
    catalogue's mark for a source moves. `members` and `window` come from `requests` as
    `build_dependencies` takes them, so an open window ends at the year the requests were
    resolved in.

    The `latest` requests elect one year now (`family_latest_year`), the year the run's
    family election would give: each counts the observation group of the facets and omitted entities
    its stored entry names, read under the source scope in context, as the run's were, and a
    request `stored` has no entry for counts every facet the index has of its `StatVar`
    under that scope. Each entry keeps `stored`'s with that year as `elected`. A request with
    no stored entry gains one when the family elects a year, and so differs in
    `latest_years`, and gains none when it elects none, as a family outside the index or a
    subject-only one does, and matches.

    A read of one `StatVar` keeps the year it served, so a run that served another year than it
    elected differs only once the index elects another. A member of a family serves the
    family's year or nothing, or every member serves the newest period of the read when no
    member has a row of the family's year. A member stored as serving another year than
    the family's beside members stored at another, which a mint made before the family
    elected one year did, is recorded as serving nothing and differs, and the head rebuilds.

    Each stored composite takes the digest of the declaration deployed now under
    `dfo_data_tools.indexes.code_index` (`declared_composite_digest`), `None` for one absent from the current declaration or one
    reading a population of destinations `dfo_data_tools.indexes.code_index` cannot place
    (`dfo_data_tools.indexes.code_index.model.composites.PopulationUnavailable`), which is logged as
    `composite_digest_unavailable`. Either differs from the stored digest, so the head
    rebuilds and the mint answers the refusal. `stated_units` comes from `requests` as
    `build_dependencies` takes it, so a head minted under another unit rule rebuilds.
    `imported_data`
    keeps `stored`'s. The head rule compares it with the bound release's
    (`dfo_apis.datasets.serving.reads.frame_rendering`), and `dependency_changes` never does.
    """
    refs = sorted(
        {ref for ref, _ in stored.sources} | {ref for ref, _ in stored.conversion_sources}
    )
    refresh = probe_provenance_refresh(refs, graph=graph)

    def _token(ref: str) -> str | None:
        return refresh[ref].last_data_refresh_date

    recorded = dict(stored.latest_years)
    latest_requests = [request for request in requests if request.window.kind == "latest"]

    def _counted(request: MaterialisationRequest) -> MemberElection:
        latest = recorded.get(request.stat_var)
        if latest is not None:
            return request, latest.facet_ids, latest.omitted
        held = (
            coverage.facet_spans(variables=[bare_stat_var_ref(request.stat_var)])
            if coverage is not None
            else {}
        )
        return request, sorted(facet for _, facet in held), ()

    family = len(latest_requests) > 1
    elected_now = family_latest_year(map(_counted, latest_requests), coverage=coverage)
    # A family's members serve one year between them: the family's, or, when none has a
    # row of it, the newest period of the read. Members stored at several years were minted
    # before the family elected one year.
    mixed = len({latest.served for latest in recorded.values() if latest.served is not None}) > 1

    def _elected_now(request: MaterialisationRequest) -> LatestYear | None:
        latest = recorded.get(request.stat_var)
        if latest is None:
            return replace(_NO_ELECTION, elected=elected_now) if elected_now is not None else None
        if family and mixed and latest.served not in (None, elected_now):
            # A member stored at a year other than the family's beside members stored at
            # another is recorded as serving nothing, so the head rebuilds.
            return replace(latest, elected=elected_now, served=None, served_period=None)
        return replace(latest, elected=elected_now)

    return Dependencies(
        members=members_digest(request.stat_var for request in requests),
        sources=tuple((ref, _token(ref)) for ref, _ in stored.sources),
        revisions=tuple(
            sorted(
                (ref, refresh[ref].members_revision)
                for ref, _ in stored.sources
                if refresh[ref].declared_dataset
            )
        ),
        member_sets=tuple(
            sorted(
                (ref, refresh[ref].member_set)
                for ref, _ in stored.sources
                if refresh[ref].declared_dataset
            )
        ),
        conversion_sources=tuple((ref, _token(ref)) for ref, _ in stored.conversion_sources),
        recipes=tuple((recipe_id, _recipe_digest(recipe_id)) for recipe_id, _ in stored.recipes),
        window=_clock_window(requests[0].window),
        held_back=applied_horizons(ref for ref, _ in stored.sources),
        latest_years=tuple(
            sorted(
                (request.stat_var, latest)
                for request in requests
                if request.window.kind == "latest" and (latest := _elected_now(request)) is not None
            )
        ),
        imported_data=stored.imported_data,
        composites=tuple(
            (provenance, _composite_digest_now(provenance, code_index=code_index))
            for provenance, _ in stored.composites
        ),
        donor_membership=stored.donor_membership,
        stated_units=_stated_units(requests),
        scope_unsettled=stored.scope_unsettled,
    )


def _composite_digest_now(provenance: str, *, code_index: CodeIndex) -> str | None:
    """The digest of the composite `provenance` as deployed now under `dfo_data_tools.indexes.code_index`
    (`declared_composite_digest`), or `None` where it is absent from the current declaration or its population
    is unavailable."""
    try:
        return declared_composite_digest(provenance, index=code_index)
    except PopulationUnavailable as exc:
        logger.warning(
            "composite_digest_unavailable: %s reads a population that is unavailable; %s",
            provenance,
            exc.unclassified.message(),
        )
        return None


# The pair fields whose tokens are refresh dates, or a digest of them (`revisions`). A current
# `None` says nothing about the source, so it never differs from a stored one
# (`dependency_changes`). `member_sets` is absent: the bound code index always names a
# dataset's members, so a current member set is always known.
_DATE_FIELDS = ("sources", "conversion_sources", "revisions")


def _pairs_by_name(dependencies: Dependencies) -> dict[str, object]:
    members: dict[str, object] = {
        "members": dependencies.members,
        "window": dependencies.window,
        "latest_years": dependencies.latest_years,
    }
    for name, _key, _value in _PAIR_FIELDS:
        for ref, token in getattr(dependencies, name):
            members[f"{name}:{ref}"] = token
    for provenance, digest in dependencies.composites:
        members[f"composites:{provenance}"] = digest
    for ref, revision in dependencies.revisions:
        members[f"revisions:{ref}"] = revision
    for ref, digest in dependencies.member_sets:
        members[f"member_sets:{ref}"] = digest
    for stat_var, unit in dependencies.stated_units:
        members[f"stated_units:{stat_var}"] = unit
    return members


def dependency_changes(
    stored: Mapping[str, object] | None, current: Dependencies
) -> tuple[str, ...]:
    """The members in which `stored`, a fingerprint as `Dependencies.as_json` stored it, differs
    from `current`, sorted; empty when they agree.

    A member is `members`, `window`, `latest_years`, or a pair named `<field>:<ref>`, such as
    `held_back:partial:provenance/OECDDAC2A` (a horizon present on one side only differs), or
    `sources:provenance/OECDDAC2A`, `revisions:<dataset id>`, `member_sets:<dataset id>`, `composites:provenance/ONEBilateralAndImputedMultilateral` or
    `stated_units:<stat_var>`. A ref present on one side only differs. A source or
    conversion source whose current refresh date is `None`, and a declared dataset whose
    current members revision is `None`, is unknown and never differs, so a source with no
    refresh date, or one whose date the graph stops serving, never rebuilds on its token. A
    declared dataset's current member set is always known, so a member added or removed differs
    in `member_sets` whatever its date. A `stored` with no `member_sets` key records no member
    set, so its member set is unknown and no `member_sets:<dataset id>` differs; its other
    members compare as stored. A missing, malformed, or other-schema `stored`
    returns `("schema",)`.
    """
    if stored is None or (decoded := decode_dependencies(stored)) is None:
        return ("schema",)
    stored_members = _pairs_by_name(decoded)
    current_members = _pairs_by_name(current)
    member_sets_known = "member_sets" in stored

    def _differs(name: str) -> bool:
        if name.partition(":")[0] == "member_sets" and not member_sets_known:
            return False
        if name not in stored_members or name not in current_members:
            return True
        if current_members[name] is None and name.partition(":")[0] in _DATE_FIELDS:
            return False
        return stored_members[name] != current_members[name]

    return tuple(sorted(filter(_differs, stored_members.keys() | current_members.keys())))


__all__ = [
    "DEPENDENCIES_SCHEMA",
    "DONOR_MEMBERSHIP",
    "Dependencies",
    "applied_horizons",
    "build_dependencies",
    "decode_dependencies",
    "dependency_changes",
    "members_digest",
    "refreshed_dependencies",
    "run_imported_data",
    "scope_unsettled",
    "unstamped_donor_membership",
]
