"""The dependency fingerprint of a materialisation: what a run read that can change under an
unchanged definition, each member a token that exists today.

Built from what the run dispatched (`build_dependencies`), so every entry point records the same
fingerprint. A freshness check rebuilds it (`refreshed_dependencies`) and compares member by member.
The graph serving revision is not a member: it moves on every graph restart.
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
"""The version of `Dependencies.as_json`. A stored fingerprint of another schema compares as
changed. Bump it for a deploy that writes different output for unchanged inputs, as no member
moves for a code change.
"""

DONOR_MEMBERSHIP = "official_donors/1"
"""A run over DAC2a or the CRS records this, as ODA's donor side lists official donors alone. A head
without it read private donors' rows and rebuilds. A change to which donors the side has moves
it.
"""

_PAIR_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("sources", "ref", "token"),
    ("conversion_sources", "ref", "token"),
    ("recipes", "id", "digest"),
    ("held_back", "ref", "horizon"),
)

_NO_ELECTION = LatestYear(elected=None, served=None)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Dependencies:
    """Each pair tuple is sorted by its first element and has each ref once. `latest_years` is empty
    except for a `latest` run.
    """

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
    tables = {row.dataset for row in OFFICIAL_DONOR_MEASURES}
    return any(dataset in tables for ref in provenances for dataset in provenance_datasets(ref))


def unstamped_donor_membership(encoded: Mapping[str, object] | None) -> bool:
    """Whether a stored run used DAC2a or the CRS without today's `DONOR_MEMBERSHIP`.

    Such a head read private providers' rows and must not be served.
    """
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
    """Every request with a stated unit, used or not, so changing that rule rebuilds only those
    heads.
    """
    return tuple(
        sorted(
            (request.stat_var, request.stated_unit.unit)
            for request in requests
            if request.stated_unit is not None
        )
    )


def members_digest(stat_vars: Iterable[str]) -> str:
    """Independent of resolution order and the `dcid:` prefix."""
    bare = sorted({bare_stat_var_ref(ref) for ref in stat_vars})
    encoded = json.dumps(bare, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _recipe_digest(recipe_id: str) -> str | None:
    fingerprint = recipe_dependency_fingerprint(recipe_id)
    return fingerprint[1] if fingerprint is not None else None


def applied_horizons(sources: Iterable[str]) -> tuple[tuple[str, str | None], ...]:
    """The `partial:` and `projected:` horizons of each source under the bound catalogue.

    The catalogue is built apart from the graph, so a mark can change while `lastDataRefreshDate`
    does not. A declared dataset takes every member's marks. With no catalogue bound there are no
    marks.
    """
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
    return {
        request.stat_var: latest_years.get(request.stat_var, _NO_ELECTION)
        for request in requests
        if request.window.kind == "latest"
    }


def run_imported_data(*, stat_vars: Iterable[str], provenances: Iterable[str | None]) -> str | None:
    """The release's `imported_data` digest, only when DFO alone provides every member and
    provenance.

    DFO rows reach the mixer only through an import, which moves the digest. Base and UN rows move
    without one, and could win facet election, so any such holder or candidate gives `None`, as does
    a `None` provenance, an empty list or no bound release.
    """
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
    """`imported_data` is `None` when `scope_settled` is false: a member's default place scope was a
    fallback for this request alone. The first request gives `window`, as a run shares one.
    """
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
    """`None` when malformed."""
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
    """Whether a stored fingerprint records members serving several periods.

    Several members recorded without periods or elected years count as several, as years cannot tell
    two periods of one year apart; their rebuild records the periods.
    """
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
    """`None` when malformed."""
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
    """`None` for an unknown schema or malformed shape. Absent optional fields decode as empty."""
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
    return encoded is not None and encoded.get("scope_unsettled") is True


def refreshed_dependencies(
    stored: Dependencies,
    requests: Sequence[MaterialisationRequest],
    *,
    graph: GraphReader,
    coverage: CoverageIndex | None,
    code_index: CodeIndex,
) -> Dependencies:
    """The fingerprint a run over `requests` would record now against `stored`'s refs, without
    minting.

    Dates are read uncached. `latest` requests elect the year a run's family election would, and a
    member stored at another year than its family's is recorded as serving nothing, so the head
    rebuilds. A composite that is undeclared or has no population differs, so the head rebuilds and
    the mint refuses. `imported_data` keeps `stored`'s: the head rule, not `dependency_changes`,
    compares it.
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
    # A family serves one year; members stored at several predate the family election.
    mixed = len({latest.served for latest in recorded.values() if latest.served is not None}) > 1

    def _elected_now(request: MaterialisationRequest) -> LatestYear | None:
        latest = recorded.get(request.stat_var)
        if latest is None:
            return replace(_NO_ELECTION, elected=elected_now) if elected_now is not None else None
        if family and mixed and latest.served not in (None, elected_now):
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
    try:
        return declared_composite_digest(provenance, index=code_index)
    except PopulationUnavailable as exc:
        logger.warning(
            "composite_digest_unavailable: %s reads a population that is unavailable; %s",
            provenance,
            exc.unclassified.message(),
        )
        return None


# Refresh dates, or a digest of them: a current `None` is unknown and never differs. `member_sets`
# is always known.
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
    """The sorted names of what differs between a stored fingerprint and `current`.

    A current `None` date or revision is unknown and never differs, so such a source never rebuilds
    on it. A `stored` with no `member_sets` key has no member set to compare. A missing, malformed
    or other-schema `stored` returns `("schema",)`.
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
