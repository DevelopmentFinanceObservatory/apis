"""A text edit's read becomes `set` and `clear` over the base's public definition
(`text_edit.edit_of`), with no model call."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from dfo_apis.datasets.identities.edit import apply_edit
from dfo_apis.search.reading.model_reads.edit_read import EditRead, RoleEdit, UnitEdit, WindowEdit
from dfo_apis.v2.answer.text_edit import (
    TextEditRefusal,
    edit_of,
    resolve_names,
    states_no_change,
)
from dfo_data_tools.indexes.entity_resolution.types import Ambiguous, Entity

DEU, FRA, KEN, UGA, TZA = (f"country/{c}" for c in ("DEU", "FRA", "KEN", "UGA", "TZA"))
NAMES = {"Germany": DEU, "France": FRA, "Kenya": KEN, "Uganda": UGA, "Tanzania": TZA}
SOURCES = ("dc/s/crs", "dc/s/dac2a")


def _base(**members: Any) -> dict[str, Any]:
    return {
        "identity_version": 1,
        "shape": {"variable": "Amount_ODA"},
        "roles": {"provider": [DEU], "recipient": [KEN, UGA]},
        "window": {"kind": "all"},
    } | members


def _read(**members: Any) -> EditRead:
    return EditRead.model_validate(
        {"roles": [], "window": None, "unit": None, "source": None, "other": []} | members
    )


def _role(role: str, change: str, *names: str) -> RoleEdit:
    return RoleEdit.model_validate({"role": role, "change": change, "names": list(names)})


@pytest.mark.parametrize(
    ("change", "base", "edit_set", "clear"),
    [
        pytest.param(
            _role("recipient", "only", "Kenya"),
            _base(),
            {"roles": {"recipient": [KEN]}},
            [],
            id="only",
        ),
        pytest.param(
            _role("recipient", "add", "Tanzania"),
            _base(),
            {"roles": {"recipient": [KEN, UGA, TZA]}},
            [],
            id="add",
        ),
        pytest.param(
            _role("recipient", "remove", "Uganda"),
            _base(),
            {"roles": {"recipient": [KEN]}},
            [],
            id="remove",
        ),
        pytest.param(
            _role("recipient", "each"),
            _base(),
            {"open_roles": ["recipient"]},
            ["roles.recipient"],
            id="each",
        ),
        pytest.param(_role("provider", "all"), _base(), {}, ["roles.provider"], id="all"),
        pytest.param(
            _role("provider", "only", "France"),
            _base(),
            {"roles": {"provider": [FRA]}},
            [],
            id="only-provider",
        ),
        pytest.param(
            _role("provider", "only", "Germany"),
            _base(roles={"recipient": [KEN]}, open_roles=["provider"]),
            {"roles": {"provider": [DEU]}},
            ["open_roles.provider"],
            id="bound-role-leaves-open-roles",
        ),
        pytest.param(
            _role("provider", "all"),
            _base(roles={"recipient": [KEN]}, open_roles=["provider"]),
            {},
            ["open_roles.provider"],
            id="all-on-an-open-role",
        ),
    ],
)
def test_each_change_on_a_role_edits_only_that_role(change, base, edit_set, clear):
    assert edit_of(_read(roles=[change]), base, NAMES) == (edit_set, clear)
    edited = apply_edit(base, set=edit_set or None, clear=clear or None)
    assert edited["shape"] == base["shape"]


def test_replacing_the_recipient_keeps_germany_the_provider():
    edit_set, clear = edit_of(_read(roles=[_role("recipient", "only", "Kenya")]), _base(), NAMES)
    edited = apply_edit(_base(), set=edit_set, clear=clear or None)
    assert edited["roles"] == {"provider": [DEU], "recipient": [KEN]}


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        pytest.param(
            WindowEdit(kind="range", start=2020, end=2020),
            {"kind": "range", "from": 2020, "to": 2020},
            id="year",
        ),
        pytest.param(
            WindowEdit(kind="range", start=2015, end=2020),
            {"kind": "range", "from": 2015, "to": 2020},
            id="range",
        ),
        pytest.param(
            WindowEdit(kind="range", start=2015, end=None),
            {"kind": "range", "from": 2015},
            id="since",
        ),
        pytest.param(
            WindowEdit(kind="latest", start=None, end=None), {"kind": "latest"}, id="latest"
        ),
    ],
)
def test_a_window_replaces_the_bases(window, expected):
    assert edit_of(_read(window=window), _base(), NAMES) == ({"window": expected}, [])


def test_all_years_on_a_base_of_all_years_is_no_change():
    read = _read(window=WindowEdit(kind="all", start=None, end=None))
    assert edit_of(read, _base(), NAMES) == ({}, [])


@pytest.mark.parametrize(
    ("unit", "base_unit", "expected"),
    [
        pytest.param(
            UnitEdit(currency="eur", prices=None, base_year=None),
            {"currency": "USD", "prices": "constant", "base_year": 2022},
            {"currency": "EUR", "prices": "constant", "base_year": 2022},
            id="currency-keeps-prices",
        ),
        pytest.param(
            UnitEdit(currency=None, prices="constant", base_year=2021),
            None,
            {"prices": "constant", "base_year": 2021},
            id="constant-prices",
        ),
        pytest.param(
            UnitEdit(currency=None, prices="current", base_year=None),
            {"currency": "USD", "prices": "constant", "base_year": 2022},
            {"currency": "USD", "prices": "current"},
            id="current-drops-base-year",
        ),
        pytest.param(
            UnitEdit(currency=None, prices=None, base_year=2021),
            {"currency": "USD", "prices": "current"},
            {"currency": "USD", "prices": "constant", "base_year": 2021},
            id="base-year-states-constant-prices",
        ),
    ],
)
def test_a_unit_merges_over_the_bases_unit(unit, base_unit, expected):
    base = _base(unit=base_unit) if base_unit else _base()
    assert edit_of(_read(unit=unit), base, NAMES) == ({"unit": expected}, [])


def test_a_listed_source_binds_the_provenance_facet():
    read = _read(source="dc/s/dac2a")
    assert edit_of(read, _base(), NAMES, sources=SOURCES) == (
        {"facets": {"provenance": "dc/s/dac2a"}},
        [],
    )


@pytest.mark.parametrize(
    ("read", "code"),
    [
        pytest.param(
            _read(source="dc/s/iati"), "requested_option_unavailable", id="unlisted-source"
        ),
        pytest.param(
            _read(roles=[_role("recipient", "remove", "Tanzania")]),
            "requested_option_unavailable",
            id="remove-a-member-not-named",
        ),
        pytest.param(
            _read(roles=[_role("recipient", "remove", "Kenya", "Uganda")]),
            "requested_option_unavailable",
            id="remove-every-member",
        ),
        pytest.param(
            _read(roles=[_role("recipient", "only", "Kenya")], other=["net disbursements"]),
            "edit_changes_shape",
            id="measure-change-refuses-the-whole-text",
        ),
    ],
)
def test_a_read_no_edit_states_is_refused_and_nothing_applies(read, code):
    with pytest.raises(TextEditRefusal) as refused:
        edit_of(read, _base(), NAMES, sources=SOURCES)
    assert refused.value.code == code


@pytest.mark.parametrize(
    ("change", "base"),
    [
        pytest.param(_role("provider", "only", "Germany"), _base(), id="only-the-bound-member"),
        pytest.param(
            _role("recipient", "add", "Germany"),
            _base(roles={"provider": [FRA]}),
            id="add-on-an-unbound-role",
        ),
        pytest.param(
            _role("recipient", "add", "Germany"),
            _base(roles={"provider": [FRA]}, open_roles=["recipient"]),
            id="add-on-an-open-role",
        ),
    ],
)
def test_a_change_the_base_already_has_is_no_change(change, base):
    assert edit_of(_read(roles=[change]), base, NAMES) == ({}, [])


@pytest.mark.parametrize(
    ("read", "empty"),
    [
        pytest.param(_read(), True, id="nothing"),
        pytest.param(_read(other=["health only"]), False, id="other"),
        pytest.param(_read(source="dc/s/crs"), False, id="source"),
    ],
)
def test_a_read_with_every_member_empty_states_no_change(read, empty):
    assert states_no_change(read) is empty


def test_the_alternatives_of_an_ambiguous_name_keep_the_source_the_text_names():
    congos = (
        Entity(dcid="country/COG", name="Congo", kind="country", graph_types=("Country",)),
        Entity(dcid="country/COD", name="DR Congo", kind="country", graph_types=("Country",)),
    )

    async def resolve(names):
        return [Ambiguous(candidates=congos) for _ in names]

    deps = SimpleNamespace(resolver=SimpleNamespace(resolve=resolve))
    read = _read(roles=[_role("recipient", "only", "Congo")], source="dc/s/dac2a")
    with pytest.raises(TextEditRefusal) as refused:
        asyncio.run(
            resolve_names(
                read,
                SimpleNamespace(),  # a part with no options: every candidate is offered
                deps=deps,
                base_id="spec_" + "a" * 32,
                base=_base(),
                sources=SOURCES,
            )
        )
    assert [a["edit"]["set"] for a in refused.value.alternatives] == [
        {"roles": {"recipient": [c.dcid]}, "facets": {"provenance": "dc/s/dac2a"}} for c in congos
    ]
