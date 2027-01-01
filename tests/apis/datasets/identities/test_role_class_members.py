"""The mint resolves one role class for an identity whose five-tuple holds several.

A member lacking a role its sibling carries is the aggregate over that role, so a
recipient-only debt total answers a recipient and its by-creditor variant answers a named
creditor. `RoleSignatureIncompatible` is left for role sets the election cannot order.
"""

from __future__ import annotations

import time
from collections.abc import Mapping

import pytest

from dfo_apis.datasets.identities.adapter import (
    MemberReadBounds,
    check_reproducible,
    resolve_definition_members,
)
from dfo_apis.datasets.identities.surgery import open_roles_left_open
from dfo_apis.datasets.wire.codes.materialise import (
    DefinitionNotReproducible,
    RoleSignatureIncompatible,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import DatasetDeclaration, IndexStamp, StatVarRow
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.indexes.statvar_members.digest import member_digest
from tests.apis.datasets._graph_doubles import FakeMintGraphReader

_SPEC_ID = "spec_test"
_RECIPIENT = ("financingRecipient",)
_PAIR = ("financingProvider", "financingRecipient")
_PROVIDER = ("financingProvider",)


def _arcs(roles: tuple[str, ...], *, guarantee: str | None = None) -> dict[str, tuple[str, ...]]:
    arcs: dict[str, tuple[str, ...]] = {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("FinancialPosition",),
        "measuredProperty": ("amount",),
        "statType": ("measuredValue",),
        "measurementQualifier": ("Nominal",),
        "observationProperties": roles,
        "constraintProperties": ("positionType",),
        "positionType": ("AmountOutstanding",),
    }
    if guarantee is not None:
        arcs["constraintProperties"] = ("positionType", "guarantee")
        arcs["guarantee"] = (guarantee,)
    return arcs


_DEBT = {
    "Debt": _arcs(_RECIPIENT),
    "Debt_Guaranteed": _arcs(_RECIPIENT, guarantee="Public"),
    "Debt_ByCreditor": _arcs(_PAIR),
    "Debt_Guaranteed_ByCreditor": _arcs(_PAIR, guarantee="Public"),
}


def _identity(entities: Mapping[str, list[str]], open_roles: tuple[str, ...] = ()) -> dict:
    identity = {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "FinancialPosition",
            "measured_property": "amount",
            "stat_type": "measuredValue",
            "measurement_qualifier": "Nominal",
        },
        "slots": [
            {"property": "guarantee", "binding": {"state": "unbound"}},
            {"property": "positionType", "binding": {"state": "unbound"}},
        ],
        "entities": dict(entities),
        "requested_window": {"kind": "all"},
    }
    if open_roles:
        identity["open_roles"] = list(open_roles)
    return identity


def _resolve(identity: Mapping[str, object], arcs=_DEBT, **kwargs: object):
    """Resolve `identity` over `arcs`, under a mint's bounds unless `kwargs` names others."""
    kwargs.setdefault("bounds", _bounds())
    graph = FakeMintGraphReader(arcs=arcs)
    return resolve_definition_members(
        MemberQuery(identity),
        spec_id=_SPEC_ID,
        graph=graph,
        enumerator=MemberEnumerator(),
        code_index=get_index(),
        **kwargs,  # ty: ignore[invalid-argument-type]
    )


def _bounds() -> MemberReadBounds:
    return MemberReadBounds(subject_ceiling=20_000, deadline=time.monotonic() + 3_600)


def _members(resolved) -> list[tuple[str, tuple[str, ...]]]:
    return [(shape.stat_var, shape.declared_roles) for shape in resolved.shapes]


def test_a_recipient_alone_mints_the_recipient_only_total():
    resolved = _resolve(_identity({"destination": ["country/KEN"]}))

    assert _members(resolved) == [("dcid:Debt", _RECIPIENT)]
    assert resolved.family == {"Debt", "Debt_Guaranteed"}


def test_a_named_creditor_mints_the_by_creditor_rows():
    resolved = _resolve(_identity({"destination": ["country/KEN"], "origin": ["country/CHN"]}))

    assert _members(resolved) == [("dcid:Debt_ByCreditor", _PAIR)]
    assert resolved.family == {"Debt_ByCreditor", "Debt_Guaranteed_ByCreditor"}


def test_no_entity_mints_the_recipient_only_total():
    assert _members(_resolve(_identity({}))) == [("dcid:Debt", _RECIPIENT)]


def test_role_sets_the_election_cannot_order_refuse_role_signature_incompatible():
    arcs = {"Debt": _arcs(_RECIPIENT), "Debt_Line": _arcs(_PROVIDER)}

    with pytest.raises(RoleSignatureIncompatible) as exc_info:
        _resolve(_identity({}), arcs=arcs)

    assert exc_info.value.roles_by_stat_var == {"Debt": _RECIPIENT, "Debt_Line": _PROVIDER}
    assert _members(_resolve(_identity({"origin": ["country/FRA"]}), arcs=arcs)) == [
        ("dcid:Debt_Line", _PROVIDER)
    ]


def test_the_role_keys_argument_replaces_the_identitys_own():
    resolved = _resolve(
        _identity({"destination": ["country/KEN"]}), role_keys={"origin", "destination"}
    )

    assert _members(resolved) == [("dcid:Debt_ByCreditor", _PAIR)]


def test_an_open_role_no_member_declares_beside_the_bound_one_stays_soft():
    """A family no member of which declares both roles elects the recipient total. Made a role
    key every member must cover, the open creditor would leave both members standing and refuse
    the tie."""
    arcs = {"Debt": _arcs(_RECIPIENT), "Debt_Line": _arcs(_PROVIDER)}
    identity = _identity({"destination": ["country/GHA"]}, open_roles=("origin",))

    assert _members(_resolve(identity, arcs=arcs)) == [("dcid:Debt", _RECIPIENT)]


@pytest.mark.parametrize(
    ("role_keys", "expected"),
    [
        ({"destination"}, ["origin"]),
        ({"origin"}, []),
        ({"creditor"}, []),
        ({"financingProvider", "destination"}, []),
        ({}, ["origin"]),
    ],
)
def test_a_scope_closes_an_open_role_it_binds_by_axis(role_keys, expected):
    identity = _identity({"destination": ["country/NGA"]}, open_roles=("origin",))

    assert open_roles_left_open(identity, role_keys) == expected


def test_an_open_role_the_member_does_not_declare_is_not_reproducible():
    identity = _identity({"destination": ["country/NGA"]}, open_roles=("origin",))
    total, by_creditor = (
        _resolve(_identity({"destination": ["country/NGA"]}, open_roles=roles)).shapes[0]
        for roles in ((), ("origin",))
    )

    check_reproducible(MemberQuery(identity), spec_id=_SPEC_ID, shape=by_creditor)
    with pytest.raises(DefinitionNotReproducible) as exc_info:
        check_reproducible(MemberQuery(identity), spec_id=_SPEC_ID, shape=total)
    assert exc_info.value.undeclared_roles == ("origin",)


def test_one_enumerator_keeps_an_open_role_resolution_apart_from_the_total():
    """The shared enumerator keys a walk by its open role keys. The identity that asks for
    every creditor resolves the by-creditor family, the same identity without the open
    role resolves the recipient-only family, each states its own family digest, and the
    second total is served from the first total's entry. The by-creditor walk reads the
    page the total's walk stored, so the graph answers one reverse read."""
    graph = FakeMintGraphReader(arcs=_DEBT)
    enumerator = MemberEnumerator()

    def served(open_roles: tuple[str, ...]):
        (shape,) = resolve_definition_members(
            MemberQuery(_identity({"destination": ["country/NGA"]}, open_roles=open_roles)),
            spec_id=_SPEC_ID,
            graph=graph,
            enumerator=enumerator,
            code_index=get_index(),
            bounds=_bounds(),
        ).shapes
        assert shape.family is not None
        return shape.stat_var, shape.family.count, shape.family.digest

    total, by_creditor, total_again = served(()), served(("origin",)), served(())

    assert total == ("dcid:Debt", 2, member_digest(["Debt", "Debt_Guaranteed"]))
    assert by_creditor == (
        "dcid:Debt_ByCreditor",
        2,
        member_digest(["Debt_ByCreditor", "Debt_Guaranteed_ByCreditor"]),
    )
    assert total_again == total
    assert graph.calls["node_subjects"] == 1


# ---------------------------------------------------------------------------
# The index path
# ---------------------------------------------------------------------------

_PROVENANCE = "provenance/Debt"


def _row(dcid: str, roles: tuple[str, ...], **constraints: str) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type="FinancialPosition",
        measured_property="amount",
        stat_type="measuredValue",
        measurement_qualifier="Nominal",
        measurement_denominator=None,
        observation_properties=roles,
        constraint_properties={"positionType": "AmountOutstanding", **constraints},
        datasets=(_PROVENANCE,),
    )


def _debt_index(*rows: StatVarRow) -> CodeIndex:
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="test",
            code_counts={},
            statvar_shape_counts={},
            content_hash="test",
        ),
        declarations=(),
        codes=(),
        statvars=rows,
        datasets=(
            DatasetDeclaration(
                id=_PROVENANCE,
                label="Debt",
                description="A test table.",
                opt_in=False,
                absent_observation="zero",
                account="provider",
                rank=0,
            ),
        ),
    )


def _resolve_index(identity: Mapping[str, object], index: CodeIndex):
    graph = FakeMintGraphReader(arcs={})
    return resolve_definition_members(
        MemberQuery(identity),
        spec_id=_SPEC_ID,
        graph=graph,
        enumerator=MemberEnumerator(),
        code_index=index,
        bounds=_bounds(),
    )


_DEBT_ROWS = (
    _row("Debt", _RECIPIENT),
    _row("Debt_Guaranteed", _RECIPIENT, guarantee="Public"),
    _row("Debt_ByCreditor", _PAIR),
    _row("Debt_Guaranteed_ByCreditor", _PAIR, guarantee="Public"),
)


def test_the_index_path_elects_the_same_role_classes_as_the_walk():
    index = _debt_index(*_DEBT_ROWS)

    recipient = _resolve_index(_identity({"destination": ["country/KEN"]}), index)
    creditor = _resolve_index(
        _identity({"destination": ["country/KEN"], "origin": ["country/CHN"]}), index
    )

    assert _members(recipient) == [("dcid:Debt", _RECIPIENT)]
    assert recipient.family == {"Debt", "Debt_Guaranteed"}
    assert _members(creditor) == [("dcid:Debt_ByCreditor", _PAIR)]
    assert creditor.family == {"Debt_ByCreditor", "Debt_Guaranteed_ByCreditor"}


def test_the_index_path_refuses_role_sets_the_election_cannot_order():
    index = _debt_index(_row("Debt", _RECIPIENT), _row("Debt_Line", _PROVIDER))

    with pytest.raises(RoleSignatureIncompatible):
        _resolve_index(_identity({}), index)
