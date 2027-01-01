"""What the origin catalogue adds to a mint: the traced build id, warnings for what could not be
served, and the `excluded_by_registry` refusal.

An empty answer says the places have no data, so there a failed re-read of withheld data refuses the
mint. Otherwise it is only logged.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, Protocol, runtime_checkable

from dfo_apis.datasets.models.manifest import CountedRefsModel, WarningModel
from dfo_apis.datasets.wire.codes.materialise import ExcludedByRegistry, UnSystemUnavailable
from dfo_apis.datasets.wire.warnings import DATASETS_WARNING_CATALOGUE
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError, GraphReadError
from dfo_data_tools.datacommons.sdmx.query import Among, ContainedIn
from dfo_data_tools.indexes.binding.catalogue import UnBlockedPlaces, current_catalogue
from dfo_data_tools.indexes.code_index.views.donor_classes import (
    private_donors_left_out,
    provenance_exclusions,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import is_un_dcid
from dfo_data_tools.materialise.facets.candidates import binds_no_place
from dfo_data_tools.materialise.reads.default_presence import (
    read_default_presence,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.reads.place_scope import (
    DEFAULT_SCOPE_PARENT,
    AvailabilityReader,
    earth_countries,
)
from dfo_data_tools.materialise.run.finish import MAX_COUNTED_REFS
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.window import Coverage
from dfo_data_tools.platform.vocabulary.roles import axis_for_role

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex

logger = logging.getLogger(__name__)

_SUBJECT_ROLE: Final[str] = "observationAbout"
_DCID_REF_PREFIX: Final[str] = "dcid:"

WITHHELD_READ_MAX_BYTES: Final[int] = 16 * 1024 * 1024


@dataclass(frozen=True)
class OriginGap:
    """The places an answer has no data at for a reason the origin reads found, as the manifest's
    trace records them.
    """

    code: Literal["withheld_by_registry", "un_system_unavailable"]
    entities: tuple[str, ...]
    variable: str | None = None
    provenances: tuple[str, ...] = ()

    def as_trace_entry(self) -> dict[str, object]:
        entry: dict[str, object] = {"code": self.code}
        if self.variable is not None:
            entry["variable"] = self.variable
        entry["entities"] = list(self.entities)
        if self.provenances:
            entry["provenances"] = list(self.provenances)
        return entry


@runtime_checkable
class WithheldReader(Protocol):
    def withheld_at(
        self,
        variables: Sequence[str],
        entities: Sequence[str],
        *,
        deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> Mapping[str, tuple[str, ...]]:
        """Per entity, the provenances the catalogue does not admit that have data for a variable
        there, for entities where it admits none of that variable's facets.
        """
        ...


def catalogue_build_id() -> str:
    return current_catalogue().build_id


def stale_warnings() -> tuple[WarningModel, ...]:
    catalogue = current_catalogue()
    if not catalogue.is_stale():
        return ()
    _title, detail, severity = DATASETS_WARNING_CATALOGUE["origin_catalogue_stale"]
    return (
        WarningModel(
            code="origin_catalogue_stale",
            severity=severity,
            message=f"{detail} This answer admits data by build {catalogue.build_id!r}, built "
            f"{catalogue.built_at.date().isoformat()}.",
        ),
    )


def refuse_unserved_empty_probe(
    blocked: UnBlockedPlaces,
    requests: Sequence[MaterialisationRequest],
    graph: GraphReader,
    *,
    availability: AvailabilityReader,
    deadline: float | None,
) -> None:
    """Call it inside the `recording_un_blocked_places` block of the materialisation, with its
    record. Raises `UnSystemUnavailable`, `ExcludedByRegistry` or a failed read's error.
    """
    for request in requests:
        if unavailable := _un_unavailable(blocked, request):
            raise unavailable
    scopes = _refusal_scopes(requests, graph, availability=availability, deadline=deadline)
    for entities, variables in scopes.items():
        _refuse_withheld(variables, _withheld_at(graph, variables, entities, deadline=deadline))


def refuse_unserved_selection(
    blocked: UnBlockedPlaces,
    request: MaterialisationRequest,
    graph: GraphReader,
    *,
    availability: AvailabilityReader,
    deadline: float | None,
) -> None:
    """`refuse_unserved_empty_probe` for the one member whose candidates left a facet axis without a
    default. Returning leaves the caller's `default_facet_undefined` refusal standing, and so
    does a failed re-read.
    """
    if unavailable := _un_unavailable(blocked, request):
        raise unavailable
    scopes = _refusal_scopes([request], graph, availability=availability, deadline=deadline)
    for entities, variables in scopes.items():
        _refuse_withheld(
            variables, _withheld_or_nothing(graph, variables, entities, deadline=deadline)
        )


def _un_unavailable(
    blocked: UnBlockedPlaces, request: MaterialisationRequest
) -> UnSystemUnavailable | None:
    variable = request.stat_var.removeprefix(_DCID_REF_PREFIX)
    if binds_no_place(request.role_bindings, request.declared_roles):
        places = _un_unserved(blocked, variable=variable, refused=False)
    elif (bound := _subject_binding(request)) is not None:
        places = _un_unserved(blocked, variable=variable, entities=bound[1])
    else:
        places = ()
    return UnSystemUnavailable(variable=variable, places=places) if places else None


def un_unavailable_warnings(blocked: UnBlockedPlaces) -> tuple[WarningModel, ...]:
    places = _un_unserved(blocked)
    return (un_system_unavailable_warning(places),) if places else ()


def un_system_unavailable_warning(places: Sequence[str]) -> WarningModel:
    _title, detail, severity = DATASETS_WARNING_CATALOGUE["un_system_unavailable"]
    return WarningModel(
        code="un_system_unavailable",
        severity=severity,
        message=f"{detail} No UN data was read for {len(places)} {_entities(len(places))}.",
        unserved_entities=_counted_refs(places),
    )


def un_unavailable_gaps(blocked: UnBlockedPlaces) -> tuple[OriginGap, ...]:
    places = _un_unserved(blocked)
    return (OriginGap(code="un_system_unavailable", entities=places),) if places else ()


def withheld_finding(
    graph: object,
    served: Sequence[tuple[MaterialisationRequest, Coverage]],
    *,
    default_scope: Sequence[str] = (),
    deadline: float | None,
) -> tuple[int, WarningModel, OriginGap] | None:
    """`withheld_by_registry` for the first request that left a subject entity without rows, with
    that request's index. At most one facet read runs.

    Role-bearing requests are skipped, since their groups are DFO's and always admitted, and so are
    `ContainedIn` scopes, whose members are unknown here.
    """
    if not isinstance(graph, WithheldReader):
        return None
    for index, (request, coverage) in enumerate(served):
        if binds_no_place(request.role_bindings, request.declared_roles):
            scope = (request.stat_var.removeprefix(_DCID_REF_PREFIX), list(default_scope))
        else:
            scope = _subject_binding(request)
        if scope is None:
            continue
        variable, entities = scope
        present = coverage.entity_refs.get(_SUBJECT_ROLE, frozenset())
        unserved = [entity for entity in entities if entity not in present]
        if not unserved:
            continue
        withheld = _withheld_or_nothing(graph, [variable], unserved, deadline=deadline)
        if not withheld:
            return None
        gap = OriginGap(
            code="withheld_by_registry",
            entities=tuple(withheld),
            variable=variable,
            provenances=tuple(
                dict.fromkeys(provenance for held in withheld.values() for provenance in held)
            ),
        )
        return index, withheld_by_registry_warning(variable, withheld), gap
    return None


def _withheld_at(
    graph: object, variables: Sequence[str], entities: Sequence[str], *, deadline: float | None
) -> Mapping[str, tuple[str, ...]]:
    if not isinstance(graph, WithheldReader):
        return {}
    try:
        return graph.withheld_at(
            variables, entities, deadline=deadline, max_bytes=WITHHELD_READ_MAX_BYTES
        )
    except GraphCapExceededError as exc:
        raise GraphReadError(
            f"the withheld-provenance re-read of {len(variables)} variables at "
            f"{len(entities)} entities passed its byte cap: {exc}"
        ) from exc


def _withheld_or_nothing(
    graph: object, variables: Sequence[str], entities: Sequence[str], *, deadline: float | None
) -> Mapping[str, tuple[str, ...]]:
    """`_withheld_at`, or nothing when the read fails, for an answer that stands without it."""
    try:
        return _withheld_at(graph, variables, entities, deadline=deadline)
    except GraphReadError as exc:
        logger.warning(
            "Withheld-provenance re-read for %s at %d entities failed; the answer carries no "
            "registry explanation: %s",
            ", ".join(variables),
            len(entities),
            exc,
        )
        return {}


def _refuse_withheld(variables: Sequence[str], withheld: Mapping[str, tuple[str, ...]]) -> None:
    if withheld:
        provenances = tuple(
            dict.fromkeys(provenance for held in withheld.values() for provenance in held)
        )
        raise ExcludedByRegistry(variables=tuple(variables), provenances=provenances)


def _subject_binding(request: MaterialisationRequest) -> tuple[str, list[str]] | None:
    bound = request.role_bindings.get(_SUBJECT_ROLE)
    if (
        request.declared_roles != (_SUBJECT_ROLE,)
        or bound is None
        or isinstance(bound, ContainedIn)
    ):
        return None
    refs = bound.members if isinstance(bound, Among) else bound
    return request.stat_var.removeprefix(_DCID_REF_PREFIX), list(dict.fromkeys(refs))


def _refusal_scopes(
    requests: Sequence[MaterialisationRequest],
    graph: GraphReader,
    *,
    availability: AvailabilityReader,
    deadline: float | None,
) -> dict[tuple[str, ...], list[str]]:
    """The variables of the subject-only requests, grouped by each distinct list of entities they
    cover.

    A request binding no entity has its scope read again. The countries fallback counts admitted
    data only, so a variable with all its data withheld has an empty one, and Earth and its
    countries stand in.
    """
    scopes: dict[tuple[str, ...], dict[str, None]] = {}
    unbound: dict[str, None] = {}
    for request in requests:
        if binds_no_place(request.role_bindings, request.declared_roles):
            unbound[request.stat_var.removeprefix(_DCID_REF_PREFIX)] = None
        elif (bound := _subject_binding(request)) is not None:
            variable, entities = bound
            scopes.setdefault(tuple(entities), {})[variable] = None
    if unbound:
        presence = read_default_presence(
            graph=graph,
            availability=availability,
            stat_vars=unbound,
            consulted=unbound,
            deadline=deadline,
            settle=True,
        )
        fallback: tuple[str, ...] | None = None
        for variable in unbound:
            scope = presence.scope(variable)
            if scope.every_place:
                places = tuple(scope.places)
            else:
                if fallback is None:
                    # A memoised scope comes without the countries read.
                    countries = presence.countries or earth_countries(graph, deadline=deadline)
                    fallback = (*countries, DEFAULT_SCOPE_PARENT)
                places = fallback
            scopes.setdefault(places, {})[variable] = None
    return {entities: list(variables) for entities, variables in scopes.items()}


def _un_unserved(
    blocked: UnBlockedPlaces,
    *,
    variable: str | None = None,
    entities: Sequence[str] | None = None,
    refused: bool = True,
) -> tuple[str, ...]:
    """The places the UN could not serve, in first-seen order."""
    if variable is not None and not is_un_dcid(variable):
        return ()
    places = dict.fromkeys(blocked.places() if refused else ())
    for failure in blocked.failures():
        if variable is None or variable in failure.variables:
            places.update(dict.fromkeys(failure.places))
    if entities is not None:
        wanted = set(entities)
        return tuple(place for place in places if place in wanted)
    return tuple(places)


def official_donors_warnings(
    requests: Sequence[MaterialisationRequest],
    *,
    coverage_index: CoverageIndex | None,
    code_index: CodeIndex,
) -> tuple[WarningModel, ...]:
    """`official_donors_read` where a provider side reads the official providers in place of a party
    it would otherwise read, since its variable counts official finance alone.
    """
    left_out: set[str] = set()
    for request in requests:
        left_out.update(
            _left_out_donors(request, coverage_index=coverage_index, code_index=code_index)
        )
    if not left_out:
        return ()
    members = [
        dcid
        for dcid in left_out
        if (party := code_index.parties.get(dcid)) is None or party.kind != "total"
    ]
    count = len(members)
    _title, _detail, severity = DATASETS_WARNING_CATALOGUE["official_donors_read"]
    return (
        WarningModel(
            code="official_donors_read",
            severity=severity,
            message=private_donors_left_out(count),
        ),
    )


def _left_out_donors(
    request: MaterialisationRequest,
    *,
    coverage_index: CoverageIndex | None,
    code_index: CodeIndex,
) -> frozenset[str]:
    """The providers left unread because the variable counts official finance alone under the
    dataset's member provenances.

    A total of official providers alone, such as that of DAC countries, leaves out nobody. A total
    from `CodeIndex.whole_total_sets` stands for a side read whole.
    """
    if request.dataset is None:
        return frozenset()
    variable = request.stat_var.removeprefix(_DCID_REF_PREFIX)
    provenances = request.dataset.provenances

    def withheld() -> frozenset[str]:
        if coverage_index is None:
            return frozenset()
        return frozenset(coverage_index.withheld_donors(variable, provenances))

    binding = next(
        (
            binding
            for role, binding in request.role_bindings.items()
            if axis_for_role(role) == "origin"
        ),
        None,
    )
    if binding is None or isinstance(binding, ContainedIn):
        return withheld()
    if isinstance(binding, Among):
        return withheld() & frozenset(binding.members)
    exclusions = provenance_exclusions(code_index)
    excluded = {
        donor
        for provenance in provenances
        if variable in (held := exclusions.get(provenance, {})).get("variables", ())
        for donor in held["donors"]
    }
    named = frozenset(binding) & excluded
    whole = {
        member
        for total_set in code_index.whole_total_sets
        if total_set.axis == "origin"
        for member in total_set.members
    }
    return named | withheld() if whole.intersection(binding) else named


def withheld_by_registry_warning(
    variable: str, withheld: Mapping[str, tuple[str, ...]]
) -> WarningModel:
    _title, detail, severity = DATASETS_WARNING_CATALOGUE["withheld_by_registry"]
    places = tuple(withheld)
    provenances = tuple(
        dict.fromkeys(provenance for held in withheld.values() for provenance in held)
    )
    holds = "holds" if len(provenances) == 1 else "hold"
    return WarningModel(
        code="withheld_by_registry",
        severity=severity,
        message=(
            f"{detail} No observations were served for {len(places)} {_entities(len(places))}, "
            f"where {len(provenances)} withheld "
            f"{'provenance' if len(provenances) == 1 else 'provenances'} {holds} data."
        ),
        unserved_entities=_counted_refs(places),
        withheld_members=_counted_refs((variable,)),
        withheld_provenances=_counted_refs(provenances),
    )


def _counted_refs(dcids: Sequence[str]) -> CountedRefsModel:
    return CountedRefsModel(
        count=len(dcids),
        refs=[f"{_DCID_REF_PREFIX}{dcid}" for dcid in dcids[:MAX_COUNTED_REFS]],
    )


def _entities(count: int) -> str:
    return "entity" if count == 1 else "entities"


__all__ = [
    "WITHHELD_READ_MAX_BYTES",
    "OriginGap",
    "WithheldReader",
    "catalogue_build_id",
    "official_donors_warnings",
    "refuse_unserved_empty_probe",
    "refuse_unserved_selection",
    "stale_warnings",
    "un_system_unavailable_warning",
    "un_unavailable_gaps",
    "un_unavailable_warnings",
    "withheld_by_registry_warning",
    "withheld_finding",
]
