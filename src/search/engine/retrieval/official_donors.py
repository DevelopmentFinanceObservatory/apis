"""Official donors: the donor side of an ODA table read as the official providers it lists.

ODA is official finance, so a donor side the request asks for in full, on a table that lists
private donors (or a residual donor) beside official ones, stays open and is restricted to
the table's official donors (`role_classes: {"origin": ["official"]}`,
`region.place_roles.PlaceAssignment.role_classes`) where an open side would read every
provider. A request that asks for private donors keeps them: `"all donors including private"`,
`"private donors"` or a private donor named alone. The datasets and measures the rule reads
are declared in `code_index.scope_conventions.OFFICIAL_DONOR_MEASURES`.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING

from code_index.composites import CompositeNotServable, provenance_datasets
from code_index.role_classes import RoleClassUnserved, class_members, role_class_members
from code_index.scope_conventions import OFFICIAL_DONOR_MEASURES, OfficialDonorMeasure
from code_index.shared import get_index
from search.engine.errors import EngineInputError
from search.engine.retrieval.bound_values import identity_dataset

if TYPE_CHECKING:
    from search.engine.bind import SlotBindingDraft
    from search.models import BaseIdentity
    from search.models.vocab import RoleAxis

_MEASURES: dict[str, OfficialDonorMeasure] = {row.dataset: row for row in OFFICIAL_DONOR_MEASURES}


def official_parties(datasets: Collection[str]) -> tuple[str, ...]:
    """The official donors one of `datasets` lists on its donor side, totals aside, sorted
    (`code_index.role_classes.class_members`). Empty for no dataset."""
    return class_members(get_index(), axis="origin", datasets=datasets, classes=("official",))


def _origin_classes(datasets: Collection[str]) -> set[str]:
    side_classes = get_index().side_classes
    return {cls for dataset in datasets for cls in side_classes.get(("origin", dataset), ())}


def lists_private_donors(datasets: Collection[str]) -> bool:
    """Whether one of `datasets` lists private donors on its donor side."""
    return "private" in _origin_classes(datasets)


def lists_beside_official(datasets: Collection[str]) -> bool:
    """Whether `datasets` list official donors and a donor of another class beside them,
    private or residual, so an open donor side would read more than the official donors."""
    classes = _origin_classes(datasets)
    return "official" in classes and bool(classes - {"official"})


def counts_official_finance(datasets: Sequence[str], bindings: Sequence[SlotBindingDraft]) -> bool:
    """Whether every one of `datasets`, at least one, measures official finance alone under
    `bindings` (`OFFICIAL_DONOR_MEASURES`): a dataset every measure of which is ODA, or one
    whose flow binding binds ODA flows alone. A dataset the table does not declare, or a flow
    left open, counts no such finance, so its donor side stays open."""
    if not datasets:
        return False
    for dataset in datasets:
        row = _MEASURES.get(dataset)
        if row is None:
            return False
        if row.flow_system is None:
            continue
        flows = {
            value
            for binding in bindings
            if binding.property_dcid == row.flow_system
            for value in binding.value_dcids or ()
        }
        if not flows or not flows <= set(row.flows):
            return False
    return True


def official_donor_role(identity: BaseIdentity) -> tuple[RoleAxis, tuple[str, ...]] | None:
    """The donor side of `identity` where its `role_classes` restrict it to official donors
    alone, as Search restricts a donor side asked for in full on ODA
    (`region.place_roles.official_side`), with the tables the dataset reads
    (`code_index.composites.provenance_datasets`). `None` where no class restricts the side
    or another class joins `official`, or a composite cannot serve `identity`."""
    if (identity.role_classes or {}).get("origin") != ["official"]:
        return None
    try:
        dataset = identity_dataset(identity)
    except CompositeNotServable:
        # A composite that cannot serve `identity` reads no side of its own.
        return None
    if dataset is None:
        return None
    return "origin", provenance_datasets(dataset)


def class_within(identity: BaseIdentity) -> dict[RoleAxis, frozenset[str]]:
    """The parties each side `identity`'s `role_classes` restrict reads, by flow axis, on the
    dataset elected for `identity` (`code_index.role_classes.role_class_members`). Empty where
    no class restricts a side. Raises `code_index.role_classes.RoleClassUnserved` where a
    class is one the dataset does not serve on the side, or no dataset is elected."""
    if not identity.role_classes:
        return {}
    dataset = identity_dataset(identity)
    if dataset is None:
        role = next(iter(identity.role_classes))
        raise RoleClassUnserved(
            "role_classes restricts a side of an identity whose family the code index does "
            "not elect a dataset for, so its parties have no classes",
            role=role,
        )
    role_classes: dict[str, list[str]] = dict(identity.role_classes.items())
    members = role_class_members(get_index(), role_classes, dataset=dataset)
    return {axis: frozenset(parties) for axis, parties in members.items()}


def posted_class_within(identity: BaseIdentity) -> dict[RoleAxis, frozenset[str]]:
    """`class_within` for an identity a caller posted, which refuses a class its dataset
    does not serve as a request fault: 422 `request_invalid`, pointing at the role."""
    try:
        return class_within(identity)
    except RoleClassUnserved as exc:
        raise EngineInputError(
            str(exc),
            code="request_invalid",
            status=422,
            pointer=f"/input/identity/role_classes/{exc.role}",
        ) from exc
