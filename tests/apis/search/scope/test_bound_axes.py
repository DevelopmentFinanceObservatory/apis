"""The axes a definite answer's variables differ on although its definition binds them: `/v2`
lists each in `open_axes`, marked `bound`, and the `/api` reply states none.

Each answer resubmits a definition of CRS or DAC1 aid from the United States to Kenya over
coverage that holds every member the definition binds. `summable` is held against the build: the
sum a `groupby` renders over the definition's own members."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import Any

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.search.families.shape import identity_shape_for
from dfo_apis.search.families.values.bound_values import served_members
from dfo_apis.search.models.response import RESOLVE_RESPONSE_ADAPTER, Resolution
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.base import ROW_IDENTITY_CONTEXT
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.v2 import edit_checks
from dfo_apis.v2.answer.projection import _open_axes, project, projection_context
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.apis.datasets.render.test_render_collapse_frame_columnar import _options, _render
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.scope import test_provider as provider
from tests.apis.search.support._base_identity import destination_entity, make_base, origin_entity
from tests.apis.search.support._builders import binding_set_slot, value_slot
from tests.apis.search.support._described import describe_request
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_CRS = "provenance/OECDCreditorReportingSystem"
_DAC1 = "provenance/OECDDAC1"
_PURPOSE, _FLOW = "crsPurpose", "crsTypeOfFlow"
_ODA, _OOF = "CRSTypeOfFlow10", "CRSTypeOfFlow21"
_HEALTH, _BASIC_CARE, _POPULATION = "CRSPurposeCode120", "CRSPurposeCode12220", "CRSPurposeCode130"
_CRS_SLOTS: Mapping[str, Sequence[str]] = {
    "financialFlowType": ["Disbursement"],
    "nettingBasis": ["Gross"],
    _FLOW: [_ODA],
    "crsTypeOfFinance": ["CRSTypeOfFinance110"],
    "crsCooperationModality": ["CRSCooperationModalityC01"],
}
_DAC1_SLOTS: Mapping[str, Sequence[str]] = {
    "financialFlowType": ["Disbursement"],
    "dac1AidType": ["DAC1AidType1010"],
}


def _identity(slots: Mapping[str, Sequence[str]], *, recipient: bool) -> BaseIdentity:
    """US aid that binds each property of `slots` to its codes, to Kenya with `recipient`."""
    return make_base(
        identity_shape_for(
            pop_type_dcid="FinancialFlow",
            meas_prop_dcid="amount",
            stat_type_dcid="measuredValue",
            meas_qual_dcid="Nominal",
            meas_denom_dcid=None,
        ),
        [
            value_slot("how", prop, prop, codes[0])
            if len(codes) == 1
            else binding_set_slot("how", prop, prop, list(codes))
            for prop, codes in slots.items()
        ],
        entities=[origin_entity(basis._USA), *([destination_entity(basis._KEN)] * recipient)],
    )[1]


def _answer(
    monkeypatch: pytest.MonkeyPatch, slots: Mapping[str, Sequence[str]], *, dac1: bool = False
) -> tuple[Resolution, tuple[str, ...]]:
    """The answer to the definition `slots` binds, with rows for every member a mint of it
    serves, and those members."""
    identity = _identity(slots, recipient=not dac1)
    members = tuple(sorted(served_members(identity) or ()))
    assert members
    source = _DAC1 if dac1 else _CRS
    recipient = ABSENT_ENTITY if dac1 else basis._KEN
    patch_coverage(
        monkeypatch,
        [(dcid, "facet", basis._USA, recipient, basis._YEARS) for dcid in members],
        role_names=dict.fromkeys(
            members,
            RoleNames(donor="financingProvider", recipient=None if dac1 else "financingRecipient"),
        ),
        facet_metadata={"facet": FacetMetadata(provenance_id=source, unit="USD")},
    )
    response = offline_resolve(
        describe_request(identity),
        graph=basis._graph("aid", members),
        llm=basis._PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    return response, members


def _bound_axes(response: Resolution) -> dict[str, dict[str, Any]]:
    """The bound entries of the `/v2` part's `open_axes`, by axis."""
    checks = edit_checks.edit_checks(code_index=get_index(), graph=FakeGraph())
    with edit_checks.checking(checks, subject="a test"):
        answer = project(
            response, context=projection_context(release="release", as_of=date(2025, 1, 1))
        )
    (part,) = answer["parts"]
    assert part["status"] == "definite", part
    return {axis["axis"]: axis for axis in part.get("open_axes", []) if axis.get("bound")}


def _codes(members: Sequence[str], prop: str) -> Counter[str]:
    """How many of `members` state each code of `prop`."""
    rows = [get_index().statvar_by_dcid(dcid) for dcid in members]
    return Counter(row.constraint_properties[prop] for row in rows if row is not None)


@pytest.mark.parametrize(
    ("axis", "bound_to"),
    [
        pytest.param(_PURPOSE, {_PURPOSE: [_HEALTH, _POPULATION]}, id="set"),
        pytest.param(_PURPOSE, {_PURPOSE: [_HEALTH]}, id="widened-code"),
        pytest.param(_PURPOSE, {_PURPOSE: [_HEALTH, _BASIC_CARE]}, id="code-and-its-child"),
        pytest.param(
            _FLOW, {_FLOW: [_ODA, _OOF], _PURPOSE: ["CRSPurposeCode11110"]}, id="oda-and-oof"
        ),
        pytest.param(
            _FLOW,
            {
                _FLOW: [_ODA, "CRSTypeOfFlow60"],
                "crsTypeOfFinance": ["CRSTypeOfFinance421"],
                _PURPOSE: ["CRSPurposeCode11110"],
            },
            id="oda-and-private-sector-instruments",
        ),
    ],
)
def test_a_bound_code_system_is_listed_and_its_build_adds_each_variable_once(
    monkeypatch: pytest.MonkeyPatch, axis: str, bound_to: dict[str, list[str]]
) -> None:
    response, members = _answer(monkeypatch, _CRS_SLOTS | bound_to)

    counts = _codes(members, axis)
    assert len(counts) > 1
    bound = _bound_axes(response)
    assert set(bound) == {axis}
    entry = bound[axis]
    assert (entry["distinct"], entry["unstated"], entry["summable"]) == (len(counts), 0, True)
    assert {v["value"]: v["count"] for v in entry["values"]}.items() <= counts.items()

    # Each member has one row of a distinct power of two, so the sum names the rows it added.
    refs = [f"dcid:{dcid}" for dcid in members]
    frame = Frame.build(
        role_keys=("financingProvider", "financingRecipient"),
        rows=[
            {
                "stat_var": ref,
                "financingProvider": basis._USA,
                "financingRecipient": basis._KEN,
                "time_period": "2020",
                "value": float(2**position),
                "unit": "dcid:USDollar",
                "measurementMethod": None,
                "provenance": _CRS,
            }
            for position, ref in enumerate(refs)
        ],
    )
    rendered, _body = _render(
        frame,
        _options("csv", ["time_period"]),
        code_index=get_index(),
        resolved=refs,
        provenance_refs=(_CRS,),
    )
    assert rendered.collapse is not None
    (total,) = rendered.collapse.frame.table.column("value").to_pylist()
    assert total == 2 ** len(refs) - 1


def test_a_code_inside_a_bound_code_adds_no_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    whole = _identity(_CRS_SLOTS | {_PURPOSE: [_HEALTH]}, recipient=True)
    both = _identity(_CRS_SLOTS | {_PURPOSE: [_HEALTH, _BASIC_CARE]}, recipient=True)
    assert served_members(both) == served_members(whole)


def test_one_leaf_code_is_no_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    response, members = _answer(monkeypatch, _CRS_SLOTS | {_PURPOSE: [_BASIC_CARE]})
    assert set(_codes(members, _PURPOSE)) == {_BASIC_CARE}
    assert _bound_axes(response) == {}


def test_a_bound_netting_basis_is_listed_and_not_summable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gross and net disbursements are two measures of one flow, which no build adds."""
    response, members = _answer(
        monkeypatch, _DAC1_SLOTS | {"nettingBasis": ["Gross", "Net"]}, dac1=True
    )
    assert _codes(members, "nettingBasis") == {"Gross": 1, "Net": 1}
    assert _bound_axes(response) == {
        "nettingBasis": {
            "axis": "nettingBasis",
            "values": [{"value": "Gross", "count": 1}, {"value": "Net", "count": 1}],
            "distinct": 2,
            "unstated": 0,
            "summable": False,
            "bound": True,
        }
    }


def _crs_inclusive(monkeypatch: pytest.MonkeyPatch) -> Spec:
    provider._cover(monkeypatch, provider._ALL_YEARS)
    return provider._ask(
        "total health aid from the United States to Kenya, 2015 to 2020", time="2015-2020"
    )


def _headline(monkeypatch: pytest.MonkeyPatch) -> Spec:
    basis._cover(monkeypatch, basis._DAC1_MEMBERS)
    return basis._ask("aid", time="2015-2020", recipient=False)


@pytest.mark.parametrize(
    ("answer", "source", "bound"),
    [
        pytest.param(_crs_inclusive, provider._INCLUSIVE_SOURCE, {_PURPOSE}, id="crs-inclusive"),
        pytest.param(
            provider._dac2a_inclusive_answer, provider._DAC2A_INCLUSIVE, set(), id="dac2a-inclusive"
        ),
        pytest.param(_headline, basis._HEADLINE, set(), id="oecd-headline"),
    ],
)
def test_a_composite_lists_no_bound_axis_that_is_not_summable(
    monkeypatch: pytest.MonkeyPatch,
    answer: Callable[[pytest.MonkeyPatch], Spec],
    source: str,
    bound: set[str],
) -> None:
    """A composite's build adds or splices its components whatever its slots bind, so an entry
    that is not summable would contradict its total."""
    spec = answer(monkeypatch)
    assert spec.resolved.facets["provenance"].ref == source
    stat_vars = spec.resolved.stat_vars
    assert stat_vars.sums_components or stat_vars.splices_components
    axes = _open_axes(spec.resolved.model_dump(mode="json", context=ROW_IDENTITY_CONTEXT))
    assert {axis["axis"] for axis in axes if axis.get("bound")} == bound
    assert all(axis["summable"] for axis in axes)


def test_the_api_reply_states_no_bound_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    """`/api` serves the bytes of an answer that holds no bound axis, and a stored answer keeps
    the axis for `/v2`."""
    response, _members = _answer(monkeypatch, _CRS_SLOTS | {_PURPOSE: [_HEALTH, _POPULATION]})
    served = response.model_dump_json()
    kept = response.model_dump_json(context=ROW_IDENTITY_CONTEXT)
    restored = RESOLVE_RESPONSE_ADAPTER.validate_json(kept)
    assert isinstance(restored, Resolution)
    assert _bound_axes(restored) == _bound_axes(response) != {}

    (part,) = response.parts
    resolved = part.spec.resolved  # type: ignore[union-attr]
    assert _PURPOSE not in {fact.property for fact in resolved.open_axis_facts or ()}
    resolved.bound_axis_facts = None
    assert response.model_dump_json() == served
