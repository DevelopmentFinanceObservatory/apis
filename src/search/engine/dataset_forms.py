"""Every identity one dataset's content has, so that a withdrawal under any of its ids is seen.

`/api` issues the content at identity version 1. `/v2` issues it at version 2 in two ways: read
afresh, in the family of the datasets the engine elected and with party totals left out, and
imported from version 1, in the family the cutover taxonomy gives and with party totals kept
(`dfo_apis.v2.edits.public_base`). The set of withdrawn datasets can hold any one of the ids. No
table links them: a table that lacks one pair would show the withdrawn figures.

The forms are worked out from the identity alone, whichever version it is at. A version 2
identity names its family, whose schema gives back the slots version 1 states unbound
(`runtime.legacy_member_document`). One with no family has lost them, so a caller holding the
Spec names them (`unbound`).
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping
from typing import Any

from dfo_spec_kit import identity as identity_core

from dfo_apis.search.families.values.measure_election import identity_dataset
from dfo_apis.search.models.spec.spec_id import unrecorded_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity, IdentityShapePin
from dfo_apis.stores.specs.issued import issuing
from dfo_apis.stores.specs.runtime import (
    enabled_rules,
    legacy_member_document,
    search_projection,
)
from dfo_apis.stores.specs.v2 import (
    Family,
    FamilyUnplaced,
    IdentityRules,
    import_v1_slots,
    project_v1,
    provenance_refs,
    select_family,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import canonical_identity


class FormUnknown(Exception):
    """A version 2 identity with no family, whose version 1 form nothing given can tell."""


def dataset_forms(
    identity: BaseIdentity,
    *,
    sources: Collection[str] = (),
    unbound: Collection[str] | None = None,
) -> dict[str, BaseIdentity]:
    """Every identity of the content of `identity`, by id: its version 1 form first, then
    `identity` itself and the version 2 forms. `sources` are the datasets the engine read, where
    the code index elects none for it, and `unbound` the properties an answer with it leaves
    unbound.

    A family the content does not decide between is taken to be each of them, so the forms can
    include a dataset of the same measure that another source publishes.

    Raises:
        FormUnknown: `identity` is at version 2 with no family, and `unbound` is None.
        IdentityError: `identity` is no identity the rules read.
    """
    # A request on `/api` refuses to read a version 2 identity (`issued.admits_version_2`).
    with issuing(2):
        first = _version_1(identity, unbound)
        forms = [first] if first == identity else [first, identity]
        if identity.party_totals is not None:
            forms += (
                identity.model_copy(update={"party_totals": totals}) for totals in _PARTY_TOTALS
            )
        forms += _version_2(first, sources)
        return {unrecorded_spec_id(form): form for form in forms}


_PARTY_TOTALS = ("left_out", "kept")


def _version_1(identity: BaseIdentity, unbound: Collection[str] | None) -> BaseIdentity:
    """`identity` as `/api` states it."""
    document = dict(legacy_member_document(_document(identity)))
    if identity.identity_version == 2 and identity.family is None:
        if unbound is None and not isinstance(identity.shape, IdentityShapePin):
            raise FormUnknown
        stated = {slot["property"] for slot in document["slots"]}
        document["slots"] = [
            *document["slots"],
            *(
                {"property": prop, "binding": {"state": "unbound"}}
                for prop in sorted({*(unbound or ())} - stated)
            ),
        ]
    canonical = identity_core.build_projection(canonical_identity(get_index(), document))
    return BaseIdentity.model_validate(canonical)


def _version_2(first: BaseIdentity, sources: Collection[str]) -> Iterator[BaseIdentity]:
    """The version 2 forms of the version 1 identity `first`, read afresh from `sources` and
    imported, each with party totals left out and kept where a side is open."""
    rules = enabled_rules()
    query = project_v1(_document(first), rules)
    # A named provenance places the content by itself.
    if not provenance_refs(query) and (dataset := identity_dataset(first)):
        sources = (dataset,)
    for family in _families(query, sources, rules):
        draft = {**query, "identity_version": 2, "slots": list(query["slots"])}
        if family is not None:
            import_v1_slots(draft, family)
        for totals in _PARTY_TOTALS if first.open_roles else (None,):
            stated = draft if totals is None else {**draft, "party_totals": totals}
            try:
                projection = search_projection(stated)
            except identity_core.IdentityError:
                # The content binds a property the family lacks, so `/v2` stores no such dataset.
                break
            yield BaseIdentity.model_validate(projection)


def _families(
    query: Mapping[str, Any], sources: Collection[str], rules: IdentityRules
) -> list[Family | None]:
    """The families `/v2` places the version 1 `query` in, or None alone where its measure has
    none."""
    found: dict[str, Family] = {}
    for families, read in (
        (rules.mint_families(query, sources=sources), frozenset(sources)),
        (rules.baseline.families_for(query["shape"]), frozenset[str]()),
    ):
        if not families:
            continue
        try:
            placed = (select_family(dict(query), families, allow_composite=True, sources=read),)
        except FamilyUnplaced:
            placed = families
        found |= {family.id: family for family in placed}
    return list(found.values()) or [None]


def _document(identity: BaseIdentity) -> dict[str, Any]:
    return identity.model_dump(mode="json", exclude_none=True)


__all__ = ["FormUnknown", "dataset_forms"]
