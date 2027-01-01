"""Check that posted facet bindings are available on every resolved `StatVar`.

Each binding member needs a facet for every `StatVar`, pooling observations across entities but
never across `StatVar`s.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple, get_args

from dfo_apis.search.models.terms.identity import (
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityFacetBinding,
    IdentityFacetValueAbsent,
    IdentityFacetValueNationalCurrency,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
    binding_admits_value,
)
from dfo_apis.search.models.terms.vocab import (
    FacetAxis,
)
from dfo_apis.search.render.observations import facet_value_label
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import RoleFacetIndex
from dfo_apis.search.retrieval.plans.elected_dataset import NO_DATASETS, ElectedDatasets, published
from dfo_apis.search.retrieval.units import unit_refs as unit_refs
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.materialise.facets.candidates import nominal_currency, read_as_datasets
from dfo_data_tools.platform.wire.named import named_capped
from dfo_data_tools.platform.wire.problem import Alternative
from search.engine.region.facet_probe import NO_PINS, FacetPins, facet_pins
from search.engine.region.facets import _facet_source_dcid
from search.engine.region.refs import provenance_labels

RELEVANT_FACET_AXES = ("provenance", "measurementMethod", "unit")
"""The facet axes `facet_refusal` judges."""


def _axis_value(axis: str, facet: Facet) -> str | None:
    """`facet`'s value on `axis`. On provenance it is the declared dataset's id, so a refusal offers
    that as an alternative.
    """
    if axis == "provenance":
        return _facet_source_dcid(facet)
    return facet.measurement_method if axis == "measurementMethod" else facet.unit


def _admits(
    axis: str,
    binding: IdentityBindingValue | IdentityBindingSet | IdentityFacetValueAbsent,
    facet: Facet,
) -> bool:
    """On the provenance axis a ref admits its dataset's facets, or only its own where it names a
    member provenance.
    """
    if binding_admits_value(binding, _axis_value(axis, facet)):
        return True
    return (
        axis == "provenance"
        and facet.provenance_id is not None
        and binding_admits_value(binding, facet.provenance_id)
    )


def _unit_request_admits(
    graph: EngineGraphClient,
    request: IdentityUnitRequest,
    facet: Facet,
    sv: str | None,
    elected_units: Mapping[str, frozenset[str]] | None,
    *,
    deadline: float | None,
) -> bool:
    """Whether `facet` honours a request-form unit binding. With `elected_units` only a unit a mint
    would elect for `sv` passes, and an `sv` missing from the map admits nothing.
    """
    if facet.unit is None:
        return False
    if elected_units is not None:
        return facet.unit in elected_units.get(sv, frozenset())
    return unit_refs.satisfies(graph, request, facet.unit, deadline=deadline)


def _national_currency_admits(facet: Facet) -> bool:
    """Whether `facet` can serve a national-currency unit: nominal currency amounts only, so a
    constant price unit is excluded. Narrowing to each place's currency is the caller's job.
    """
    return nominal_currency(facet.unit) is not None


def _binding_admits(
    graph: EngineGraphClient,
    axis: str,
    binding: IdentityFacetBinding,
    facet: Facet,
    *,
    sv: str | None = None,
    elected_units: Mapping[str, frozenset[str]] | None = None,
    deadline: float | None,
) -> bool:
    if isinstance(binding, IdentityBindingValue | IdentityBindingSet | IdentityFacetValueAbsent):
        return _admits(axis, binding, facet)
    if isinstance(binding, IdentityFacetValueRequest):
        # `BaseIdentity`'s validator refuses the request form on any other axis.
        assert axis == "unit", f"request form reached a non-unit axis: {axis!r}"
        return _unit_request_admits(
            graph, binding.request, facet, sv, elected_units, deadline=deadline
        )
    if isinstance(binding, IdentityFacetValueNationalCurrency):
        return _national_currency_admits(facet)
    return True  # IdentityBindingUnbound never reaches this module (see facet_refusal)


def _other_axes_satisfied(
    graph: EngineGraphClient,
    facet: Facet,
    relevant: Mapping[str, IdentityFacetBinding],
    exclude_axis: str,
    *,
    sv: str | None = None,
    elected_units: Mapping[str, frozenset[str]] | None = None,
    deadline: float | None,
) -> bool:
    """Whether `facet` passes every relevant binding except `exclude_axis`'s, so a member is never
    judged missing by its own axis's filter.
    """
    return all(
        axis == exclude_axis
        or _binding_admits(
            graph, axis, binding, facet, sv=sv, elected_units=elected_units, deadline=deadline
        )
        for axis, binding in relevant.items()
    )


def facet_satisfies_bindings(
    graph: EngineGraphClient,
    facet: Facet,
    bindings: Mapping[str, IdentityFacetBinding],
    *,
    sv: str | None = None,
    elected_units: Mapping[str, frozenset[str]] | None = None,
    deadline: float | None,
) -> bool:
    """Whether this one facet honours every relevant binding, a set binding needing only one member.

    For counting per-option coverage only. Membership needs every member
    (`facets_satisfy_bindings`).
    """
    if facet.obs_count <= 0:
        return False
    return all(
        _binding_admits(
            graph, axis, binding, facet, sv=sv, elected_units=elected_units, deadline=deadline
        )
        for axis, binding in bindings.items()
        if axis in RELEVANT_FACET_AXES
    )


def _member_present(
    graph: EngineGraphClient,
    axis: str,
    member: IdentityBindingValue | IdentityFacetValueAbsent,
    facets_by_sv: Mapping[str, list[Facet]],
    relevant: Mapping[str, IdentityFacetBinding],
    *,
    elected_units: Mapping[str, frozenset[str]] | None = None,
    deadline: float | None,
) -> bool:
    """Whether every `StatVar` has a facet admitting `member` under the other axes' bindings."""
    return all(
        any(
            facet.obs_count > 0
            and _admits(axis, member, facet)
            and _other_axes_satisfied(
                graph, facet, relevant, axis, sv=sv, elected_units=elected_units, deadline=deadline
            )
            for facet in sv_facets
        )
        for sv, sv_facets in facets_by_sv.items()
    )


def pin_admitted(
    graph: EngineGraphClient,
    axis: str,
    value: str | None,
    facets_by_sv: Mapping[str, list[Facet]],
    pins: FacetPins = NO_PINS,
    *,
    deadline: float | None,
) -> bool:
    """Whether pinning `axis` to `value` (None for the null ref) with `pins`' other bindings passes
    the same check the refusal makes, so an offered option is never refused.
    """
    candidate = (
        IdentityFacetValueAbsent(ref=None) if value is None else IdentityBindingValue(ref=value)
    )
    relevant = {**_relevant(pins.bindings), axis: candidate}
    failing = _failing_axes(
        graph, facets_by_sv, relevant, elected_units=pins.elected_units, deadline=deadline
    )
    return not failing.axes


def pins_admit_facet(
    graph: EngineGraphClient,
    facet: Facet,
    pins: FacetPins,
    *,
    except_axis: str,
    sv: str,
    deadline: float | None,
) -> bool:
    """Whether `facet` honours every pin except `except_axis`'s."""
    return _other_axes_satisfied(
        graph,
        facet,
        _relevant(pins.bindings),
        except_axis,
        sv=sv,
        elected_units=pins.elected_units,
        deadline=deadline,
    )


def _national_currency_present(
    graph: EngineGraphClient,
    axis: str,
    facets_by_sv: Mapping[str, list[Facet]],
    relevant: Mapping[str, IdentityFacetBinding],
    *,
    elected_units: Mapping[str, frozenset[str]] | None = None,
    deadline: float | None,
) -> bool:
    return all(
        any(
            facet.obs_count > 0
            and _national_currency_admits(facet)
            and _other_axes_satisfied(
                graph, facet, relevant, axis, sv=sv, elected_units=elected_units, deadline=deadline
            )
            for facet in sv_facets
        )
        for sv, sv_facets in facets_by_sv.items()
    )


def _relevant(
    bindings: Mapping[str, IdentityFacetBinding] | None,
) -> dict[str, IdentityFacetBinding]:
    return {
        axis: binding for axis, binding in (bindings or {}).items() if axis in RELEVANT_FACET_AXES
    }


def _request_satisfied(
    graph: EngineGraphClient,
    axis: str,
    request: IdentityUnitRequest,
    facets_by_sv: Mapping[str, list[Facet]],
    relevant: Mapping[str, IdentityFacetBinding],
    *,
    elected_units: Mapping[str, frozenset[str]] | None = None,
    deadline: float | None,
) -> bool:
    """Whether every judged `StatVar` has a facet honouring `request`.

    With `elected_units` only the `StatVar`s the unit decision serves are judged, and serving none
    fails. A request-form unit elects one group and leaves other members unserved, as the mint does.
    """
    judged = (
        facets_by_sv.keys() if elected_units is None else facets_by_sv.keys() & elected_units.keys()
    )
    if elected_units is not None and not judged:
        return False
    return all(
        any(
            facet.obs_count > 0
            and _unit_request_admits(graph, request, facet, sv, elected_units, deadline=deadline)
            and _other_axes_satisfied(
                graph, facet, relevant, axis, sv=sv, elected_units=elected_units, deadline=deadline
            )
            for facet in facets_by_sv[sv]
        )
        for sv in judged
    )


def facets_satisfy_bindings(
    graph: EngineGraphClient,
    facets: list[Facet],
    bindings: Mapping[str, IdentityFacetBinding],
    *,
    sv: str | None = None,
    elected_units: Mapping[str, frozenset[str]] | None = None,
    deadline: float | None,
) -> bool:
    """Whether one `StatVar`'s facets honour every relevant binding, a set binding needing a facet
    for each member. The same all-or-nothing rule as `facet_refusal`.
    """
    relevant = {axis: binding for axis, binding in bindings.items() if axis in RELEVANT_FACET_AXES}
    facets_by_sv = {sv if sv is not None else "_": facets}
    for axis, binding in relevant.items():
        if isinstance(binding, IdentityBindingSet):
            if not all(
                _member_present(
                    graph,
                    axis,
                    IdentityBindingValue(ref=member),
                    facets_by_sv,
                    relevant,
                    elected_units=elected_units,
                    deadline=deadline,
                )
                for member in binding.refs
            ):
                return False
        elif isinstance(binding, IdentityBindingValue | IdentityFacetValueAbsent):
            if not _member_present(
                graph,
                axis,
                binding,
                facets_by_sv,
                relevant,
                elected_units=elected_units,
                deadline=deadline,
            ):
                return False
        elif (
            isinstance(binding, IdentityFacetValueRequest)
            and not _request_satisfied(
                graph,
                axis,
                binding.request,
                facets_by_sv,
                relevant,
                elected_units=elected_units,
                deadline=deadline,
            )
        ) or (
            isinstance(binding, IdentityFacetValueNationalCurrency)
            and not _national_currency_present(
                graph, axis, facets_by_sv, relevant, elected_units=elected_units, deadline=deadline
            )
        ):
            return False
    return True


def _alternatives(
    axis: str, all_facets: list[Facet], graph: EngineGraphClient, *, deadline: float | None
) -> list[Alternative]:
    """Every value `axis` does include, by observation count then dcid, capped at
    `settings().max_options`.
    """
    counts: dict[str, int] = {}
    for facet in all_facets:
        value = _axis_value(axis, facet)
        if value is not None and facet.obs_count > 0:
            counts[value] = counts.get(value, 0) + facet.obs_count
    if not counts:
        return []
    ranked = sorted(counts, key=lambda dcid: (-counts[dcid], dcid))[: settings().max_options]
    labels = (
        provenance_labels(ranked, graph, deadline=deadline)
        if axis == "provenance"
        else graph.node_labels_batch(ranked)
    )
    return [
        Alternative(ref=dcid, label=facet_value_label(axis, labels.get(dcid, dcid)))
        for dcid in ranked
    ]


class _FailingAxes(NamedTuple):
    axes: list[str]
    missing: dict[str, list[str]]
    requests: dict[str, IdentityUnitRequest]


def _failing_axes(
    graph: EngineGraphClient,
    facets_by_sv: Mapping[str, list[Facet]],
    relevant: Mapping[str, IdentityFacetBinding],
    *,
    provenance_facets_by_sv: Mapping[str, list[Facet]] | None = None,
    elected_units: Mapping[str, frozenset[str]] | None,
    deadline: float | None,
) -> _FailingAxes:
    """Check every relevant binding under the per-`StatVar` all-or-nothing rule.

    A source pin is judged on the lifetime candidates (`provenance_facets_by_sv`), method and unit
    on the requested window's.
    """
    failing = _FailingAxes([], {}, {})
    for axis in get_args(FacetAxis):
        binding = relevant.get(axis)
        if binding is None:
            continue
        candidates = (
            provenance_facets_by_sv
            if axis == "provenance" and provenance_facets_by_sv is not None
            else facets_by_sv
        )
        if isinstance(binding, IdentityBindingSet):
            missing = [
                member
                for member in binding.refs
                if not _member_present(
                    graph,
                    axis,
                    IdentityBindingValue(ref=member),
                    candidates,
                    relevant,
                    elected_units=elected_units,
                    deadline=deadline,
                )
            ]
            if missing:
                failing.axes.append(axis)
                failing.missing[axis] = missing
        elif isinstance(binding, IdentityBindingValue | IdentityFacetValueAbsent):
            if not _member_present(
                graph,
                axis,
                binding,
                candidates,
                relevant,
                elected_units=elected_units,
                deadline=deadline,
            ):
                failing.axes.append(axis)
                failing.missing[axis] = [
                    binding.ref if binding.ref is not None else f"a facet with no {axis}"
                ]
        elif isinstance(binding, IdentityFacetValueRequest):
            if not _request_satisfied(
                graph,
                axis,
                binding.request,
                candidates,
                relevant,
                elected_units=elected_units,
                deadline=deadline,
            ):
                failing.axes.append(axis)
                failing.requests[axis] = binding.request
        elif isinstance(
            binding, IdentityFacetValueNationalCurrency
        ) and not _national_currency_present(
            graph, axis, candidates, relevant, elected_units=elected_units, deadline=deadline
        ):
            failing.axes.append(axis)
            failing.missing[axis] = ["a facet in a national currency"]
    return failing


def _facet_refusal_from_candidates(
    graph: EngineGraphClient,
    facets_by_sv: Mapping[str, list[Facet]],
    facets: Mapping[str, IdentityFacetBinding] | None,
    *,
    provenance_facets_by_sv: Mapping[str, list[Facet]] | None = None,
    elected_units: Mapping[str, frozenset[str]] | None = None,
    deadline: float | None,
) -> EngineInputError | None:
    """`facet_refusal`'s contract over already-discovered facets. Every candidate source shares it,
    so a refusal and the options offered cannot drift.
    """
    relevant = _relevant(facets)
    if not relevant:
        return None

    unit_binding = relevant.get("unit")
    if isinstance(unit_binding, IdentityFacetValueRequest) and not unit_refs.expressible(
        unit_binding.request
    ):
        detail = (
            "the requested currency is neither an ISO 4217 code nor a role shape, "
            "so no conversion can express it."
        )
        return EngineInputError(
            detail,
            code="facet_binding_unsupported",
            status=501,
            pointer="/input/facets/unit",
        )

    all_facets = [f for sv_facets in facets_by_sv.values() for f in sv_facets]
    lifetime_by_sv = facets_by_sv if provenance_facets_by_sv is None else provenance_facets_by_sv
    provenance_facets = [f for sv_facets in lifetime_by_sv.values() for f in sv_facets]
    if not provenance_facets:
        return None

    failing = _failing_axes(
        graph,
        facets_by_sv,
        relevant,
        provenance_facets_by_sv=provenance_facets_by_sv,
        elected_units=elected_units,
        deadline=deadline,
    )
    if not failing.axes:
        return None

    pointed_axis = failing.axes[0]
    detail_parts: list[str] = []
    for axis in failing.axes:
        if axis in failing.requests:
            req = failing.requests[axis]
            basis = f"{req.currency}/{req.prices}" + (
                f"/{req.base_year}" if req.base_year is not None else ""
            )
            detail_parts.append(f"{axis}: no facet honours the requested {basis}")
        else:
            detail_parts.append(f"{axis}: missing {named_capped(failing.missing[axis])}")
    detail = "no observations are available under the requested facet binding(s) -- " + "; ".join(
        detail_parts
    )
    return EngineInputError(
        detail,
        code="facet_not_available",
        status=422,
        pointer=f"/input/facets/{pointed_axis}",
        alternatives=_alternatives(
            pointed_axis,
            provenance_facets if pointed_axis == "provenance" else all_facets,
            graph,
            deadline=deadline,
        )
        or None,
    )


def candidate_facet_refusal(
    graph: EngineGraphClient,
    facets_by_sv: Mapping[str, list[Facet]],
    facets: Mapping[str, IdentityFacetBinding] | None,
    *,
    provenance_facets_by_sv: Mapping[str, list[Facet]] | None = None,
    elected_units: Mapping[str, frozenset[str]] | None = None,
    deadline: float | None,
) -> EngineInputError | None:
    pins = facet_pins(facets)
    return _facet_refusal_from_candidates(
        graph,
        facets_by_sv,
        pins.bindings,
        provenance_facets_by_sv=provenance_facets_by_sv,
        elected_units=elected_units,
        deadline=deadline,
    )


def role_index_facets(role_index_by_sv: RoleFacetIndex) -> dict[str, list[Facet]]:
    """A discovered role scope's candidates as facets, with `obs_count` set to the pair count so
    alternatives rank by it. A role scope has no single entity to read observations for.
    """
    return {
        sv: read_as_datasets(
            Facet(
                earliest_date=None,
                latest_date=candidate.latest_date,
                obs_count=max(candidate.pair_count, 1),
                provenance_id=candidate.provenance_id,
                measurement_method=candidate.measurement_method,
                unit=candidate.unit,
                scaling_factor=candidate.scaling_factor,
                facet_id=candidate.facet_id,
            )
            for candidate in candidates
        )
        for sv, candidates in role_index_by_sv.items()
    }


def facet_refusal(
    graph: EngineGraphClient,
    sv_dcids: list[str],
    obs_entities: list[str],
    facets: Mapping[str, IdentityFacetBinding] | None,
    *,
    elected_units: Mapping[str, frozenset[str]] | None = None,
    datasets: ElectedDatasets = NO_DATASETS,
    deadline: float | None,
) -> EngineInputError | None:
    """Return a facet-availability refusal, or `None` when bindings pass.

    A `StatVar` with an elected dataset is judged on that dataset's facets alone, the ones a mint
    can serve. Empty inputs or no candidate facets return None, so callers handle `no_observations`
    first.
    """
    relevant = (facets or {}).keys() & RELEVANT_FACET_AXES
    if not relevant:
        return None
    unit_binding = (facets or {}).get("unit")
    if isinstance(unit_binding, IdentityFacetValueRequest) and not unit_refs.expressible(
        unit_binding.request
    ):
        # The unsupported-unit refusal does not depend on data and must precede the facet read.
        return _facet_refusal_from_candidates(
            graph, {}, facets, elected_units=elected_units, deadline=deadline
        )
    if not sv_dcids or not obs_entities:
        return _facet_refusal_from_candidates(
            graph, {}, facets, elected_units=elected_units, deadline=deadline
        )
    facets_batch = graph.observation_facets_batch(sv_dcids, obs_entities, needs_dates=False)
    facets_by_sv: dict[str, list[Facet]] = {
        sv: published(
            datasets,
            sv,
            (f for entity in obs_entities for f in facets_batch.get(sv, {}).get(entity, [])),
        )
        for sv in sv_dcids
    }
    return _facet_refusal_from_candidates(
        graph, facets_by_sv, facets, elected_units=elected_units, deadline=deadline
    )
