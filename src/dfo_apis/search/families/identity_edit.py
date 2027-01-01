"""Validate a resubmitted identity, for the resubmit and options doors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

from dfo_spec_kit import identity as _identity

from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingExact,
    IdentityShape,
    IdentityShapePin,
)
from dfo_apis.search.models.terms.vocab import (
    ScopeReasonCode,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.stores.specs.runtime import check_posted_identity, member_query
from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    CompositeNotServable,
    PopulationUnavailable,
    UnclassifiedDestinations,
    composite_ref,
    destination_population,
    population_check,
    table_identity,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import RolePopulation
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot, get_coverage_service
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    role_key_axis,
)
from dfo_data_tools.platform.wire.named import cut
from dfo_data_tools.platform.wire.problem import Alternative, Cause

_MULTILATERAL_DESTINATION: ScopeReasonCode = "multilateral_destination"
_PROVIDER_NOT_OFFERED: ScopeReasonCode = "provider_not_offered"


def check_no_exact_bindings(identity: BaseIdentity, *, pointer: str) -> None:
    """Search readers do not handle `exact`, and core validation accepts it, so run this first."""
    for i, slot in enumerate(identity.slots):
        if isinstance(slot.binding, IdentityBindingExact):
            raise EngineInputError(
                f"slot {cut(slot.property)!r} carries an 'exact' binding; no Search "
                "door serves it -- only the datasets doors read it",
                code="exact_binding_unsupported",
                status=501,
                pointer=f"{pointer}/slots/{i}/binding",
            )


def validate_edited_identity(identity: BaseIdentity, *, pointer: str = "/input/identity") -> None:
    """Validate a posted identity through the identity core before any door reads it.

    `BaseIdentity` does not duplicate cross-member invariants such as duplicate slot properties,
    which a dict build would silently collapse. An `exact` binding is refused first.
    """
    check_no_exact_bindings(identity, pointer=pointer)
    try:
        document = identity.model_dump(exclude_none=True)
        if identity.identity_version == 2:
            check_posted_identity(document)
        else:
            _identity.validate_identity_core(document)
    except ValueError as exc:
        raise EngineInputError(
            f"identity is not a well-formed identity document: {cut(str(exc))}",
            code="request_invalid",
            pointer=pointer,
        ) from exc


def open_requested_role(identity: BaseIdentity, *, role: str) -> BaseIdentity:
    """`identity` with the flow axis `role` names opened, so its options read the population that an
    edit binding the axis elects.
    Keys match by axis, since they keep the caller's spelling.
    """
    axis = role_key_axis(role)
    if axis is None:
        return identity
    named = {role_key_axis(key) for key in identity.entities} | set(identity.open_roles or ())
    if axis in named:
        return identity
    return BaseIdentity.model_validate(
        identity.model_dump(exclude_none=True)
        | {"open_roles": [*(identity.open_roles or ()), axis]}
    )


def population_members(
    populations: Mapping[str, RolePopulation],
) -> dict[RoleAxis, frozenset[str]]:
    return {
        axis: frozenset(population.members)
        for key, population in populations.items()
        if (axis := role_key_axis(key)) is not None
    }


def open_within(
    identity: BaseIdentity, populations: Mapping[str, RolePopulation]
) -> tuple[BaseIdentity, dict[RoleAxis, frozenset[str]]]:
    """Move each `entities` key in `populations` to `open_roles`, with the members it is open
    within.
    """
    keys = [key for key in identity.entities if key in populations]
    if not keys:
        return identity, {}
    within = population_members({key: populations[key] for key in keys})
    document = identity.model_dump(exclude_none=True)
    document["entities"] = {
        key: dcids for key, dcids in identity.entities.items() if key not in populations
    }
    document["open_roles"] = sorted({*(identity.open_roles or ()), *within})
    return BaseIdentity.model_validate(document), within


def refuse_over_place_bound(
    entities: Mapping[str, Sequence[str]], *, pointer: str = "/input/identity/entities"
) -> None:
    """Refuse more places than `SearchSettings.max_child_places`, counted per role and summed."""
    bound = settings().max_child_places
    counts = {role: len(set(dcids)) for role, dcids in entities.items()}
    for role, count in counts.items():
        if count > bound:
            raise EngineInputError(
                f"{count} places on {role} exceed the {bound}-place limit a dataset binds; "
                "re-post with fewer places",
                code="request_invalid",
                pointer=f"{pointer}/{role}",
            )
    if (total := sum(counts.values())) > bound:
        raise EngineInputError(
            f"{total} places across {len(counts)} roles exceed the {bound}-place limit a "
            "dataset binds; re-post with fewer places",
            code="request_invalid",
            pointer=pointer,
        )


@dataclass(frozen=True)
class TableRead:
    """The identity a Search door reads for a posted one.

    `populations` maps `entities` keys bound to a population rather than names. `sides` covers each
    axis the composite reads on one side only, even if the identity leaves it out.
    """

    identity: BaseIdentity
    populations: Mapping[str, RolePopulation] = field(default_factory=dict)
    sides: Mapping[RoleAxis, RolePopulation] = field(default_factory=dict)


def composite_table_identity(
    identity: BaseIdentity, *, pointer: str, coverage: CoverageSnapshot | None
) -> TableRead:
    """A composite is read as the identity its option was set on, with its role populations.

    Refuses with 422 `requested_option_unavailable` an unavailable population
    (`provider_not_offered`) or a destination off its side (`multilateral_destination`), and other
    underivable composites as `request_invalid`.
    """
    document = member_query(identity.model_dump(mode="json", exclude_none=True)).document
    index = get_index()
    try:
        table = table_identity(index, document)
    except PopulationUnavailable as exc:
        raise _population_unavailable(index, exc.ref, exc.unclassified, pointer=pointer) from exc
    except CompositeNotServable as exc:
        refused = _multilateral_destination(index, document, exc, pointer=pointer)
        raise (refused or _request_invalid(exc, pointer=pointer)) from exc
    if table.identity is document:
        return TableRead(identity=identity)
    ref = cast(str, composite_ref(document))
    if any(recipe.destinations is not None for recipe in DECLARED_COMPOSITES[ref].components):
        held = (coverage or get_coverage_service().snapshot()).index
        if (unclassified := population_check(index, held).refusal(ref)) is not None:
            raise _population_unavailable(index, ref, unclassified, pointer=pointer)
    return TableRead(
        identity=BaseIdentity.model_validate(table.identity),
        populations=table.populations,
        sides=_sides(index, document),
    )


def population_refusal(exc: PopulationUnavailable, *, pointer: str) -> EngineInputError:
    """For a reader of the composite's table that runs before or without `composite_table_identity`."""
    return _population_unavailable(get_index(), exc.ref, exc.unclassified, pointer=pointer)


def _population_unavailable(
    index: CodeIndex, ref: str, unclassified: UnclassifiedDestinations, *, pointer: str
) -> EngineInputError:
    """The total ODA dataset reads every destination, so it is the alternative."""
    dataset = unclassified.dataset
    label = index.datasets[dataset].label if dataset in index.datasets else dataset
    destinations = list(unclassified.destinations)
    return EngineInputError(
        f"composite {ref!r} is not offered (provider_not_offered, why "
        f"destination_unclassified): {unclassified.message()}; total ODA to every "
        f"destination reads from {label}: post this identity with facets.provenance bound to "
        f"{dataset!r} in place of {ref!r}",
        code="requested_option_unavailable",
        status=422,
        pointer=f"{pointer}/facets/provenance",
        alternatives=[Alternative(ref=dataset, label=label)],
        cause=Cause(
            code=_PROVIDER_NOT_OFFERED,
            entities=destinations[:10],
            truncated=len(destinations) > 10,
        ),
    )


def _request_invalid(exc: CompositeNotServable, *, pointer: str) -> EngineInputError:
    return EngineInputError(str(exc), code="request_invalid", pointer=f"{pointer}{exc.pointer}")


def _sides(index: CodeIndex, document: Mapping[str, object]) -> dict[RoleAxis, RolePopulation]:
    ref = composite_ref(document)
    if ref is None:
        return {}
    first = DECLARED_COMPOSITES[ref].components[0]
    if first.destinations is None:
        return {}
    return {"destination": destination_population(index, first.dataset, composite=ref)}


def _multilateral_destination(
    index: CodeIndex, document: Mapping[str, object], exc: CompositeNotServable, *, pointer: str
) -> EngineInputError | None:
    """`None` when `exc` refuses anything but destinations off the side read."""
    key = exc.key
    if key is None:
        return None
    population = _sides(index, document).get("destination")
    if population is None:
        return None
    dataset = population.source.dataset
    refused = list(exc.refs)
    label = index.datasets[dataset].label if dataset in index.datasets else dataset
    return EngineInputError(
        f"composite {exc.ref!r} reads {population.side} destinations alone, and "
        f"{', '.join(refused)} {'is' if len(refused) == 1 else 'are'} not on that side; total ODA "
        f"to {'it' if len(refused) == 1 else 'them'} reads from {label}: post this identity "
        f"with facets.provenance bound to {dataset!r} in place of {exc.ref!r}",
        code="requested_option_unavailable",
        status=422,
        pointer=f"{pointer}/entities/{key}",
        alternatives=[Alternative(ref=dataset, label=label)],
        cause=Cause(
            code=_MULTILATERAL_DESTINATION,
            entities=refused[:10],
            truncated=len(refused) > 10,
        ),
    )


def check_described_arm(shape: IdentityShape, *, pointer: str = "/input/shape") -> None:
    """Search doors resolve described asks only. The `stat_var` pin is a Datasets input."""
    if isinstance(shape, IdentityShapePin):
        raise EngineInputError(
            "a pinned StatVar identity (kind='stat_var') was posted to a Search "
            "door; Search doors resolve described asks only",
            code="request_invalid",
            pointer=pointer,
        )
