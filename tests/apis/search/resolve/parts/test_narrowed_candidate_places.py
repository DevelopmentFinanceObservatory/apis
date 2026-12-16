"""A candidate keeps the place binding it was admitted with after the role-class election
narrows it.

The election (`bound_values.elected_role_class_shape`) can narrow a debt shape holding a
recipient-only total and its by-creditor variants to the by-creditor class, which requires
both roles. Kenya, named with no direction, binds as the recipient on the shape as admitted
and would bind to no role on the narrowed one. Each candidate carries the place context it
was bound with into grounding (`candidates._Candidate.place`), and an alternate binds the
undirected place on the axis of the elected shape's binding as admitted
(`ResolveState.elected_place_roles`).
"""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from tests.apis.search.service.test_candidate_place_roles import GNI_PPP
from tests.apis.search.service.test_candidate_place_roles import NODES as _GNI_NODES
from tests.apis.search.service.test_role_class_shapes import (
    BY_CREDITOR,
    BY_CREDITOR_GUARANTEED,
    DEBT_NODES,
    PLACES,
    TOTAL,
    role_node,
)
from tests.apis.search.support._binders import ReplyBinder, elected_reply
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._quantity import NO_QUANTITY, NO_RATING
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_KEN = "country/KEN"
_CHN = "country/CHN"
_QUERY = "guaranteed debt of Kenya"
_NODES = {
    **PLACES,
    **{dcid: DEBT_NODES[dcid] for dcid in (TOTAL, BY_CREDITOR, BY_CREDITOR_GUARANTEED)},
    GNI_PPP: _GNI_NODES[GNI_PPP],
}
_PAIR = RoleNames(donor="financingProvider", recipient="financingRecipient")
_YEARS = list(range(2015, 2023))
_COVERAGE_ROWS = [
    (TOTAL, "f_total", "", _KEN, _YEARS),
    (BY_CREDITOR, "f_by_creditor", _CHN, _KEN, _YEARS),
    (BY_CREDITOR_GUARANTEED, "f_by_creditor_guaranteed", _CHN, _KEN, _YEARS),
]
_ROLE_NAMES = {
    TOTAL: RoleNames(donor=None, recipient="financingRecipient"),
    BY_CREDITOR: _PAIR,
    BY_CREDITOR_GUARANTEED: _PAIR,
}
_GUARANTEED = SlotBindingDraft(
    axis="how",
    property_dcid="guarantee",
    kind="value",
    value_dcids=["Public"],
    evidence="mentioned",
)


class _BindLLM:
    """Elects the first menu shape, binding `guarantee` when asked, and lists the second as
    also plausible."""

    def __init__(self, *, bind_guarantee: bool) -> None:
        self._bindings = [_GUARANTEED] if bind_guarantee else []

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        if schema is QuantityOutput:
            return NO_QUANTITY
        return (
            elected_reply(0, bindings=self._bindings, also_plausible=[1]),
            None,
        )


def _resolve(recalled: list[str], *, bind_guarantee: bool):
    graph = FakeGraph(
        nodes=_NODES,
        detect={_QUERY: {"svs": recalled, "cosine_scores": [0.9, 0.89, 0.88, 0.87]}},
        resolve={"Kenya": _KEN, "China": _CHN},
        obs={f"{GNI_PPP}|{_KEN}": [{"earliestDate": "1990", "latestDate": "2024", "obsCount": 35}]},
    )
    return asyncio.run(
        resolve_variable(
            _QUERY,
            entities=["Kenya"],
            date_request=None,
            detect_query=_QUERY,
            role_query=_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_BindLLM(bind_guarantee=bind_guarantee),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            base_timing={},
            coverage=FakeCoverageService(
                build_coverage_index(_COVERAGE_ROWS, role_names=_ROLE_NAMES)
            ).snapshot(),
        )
    )


@pytest.mark.parametrize(
    ("recalled", "bind_guarantee", "debt_member"),
    [
        pytest.param(
            [TOTAL, BY_CREDITOR, BY_CREDITOR_GUARANTEED, GNI_PPP],
            True,
            BY_CREDITOR_GUARANTEED,
            id="the-elected-shape-narrowed-by-a-bound-guarantee",
        ),
        pytest.param(
            # Recall order picks no member: the alternate settles the reply, which drafts
            # no guarantee, on its shape, and reads the total as a question electing it does.
            [GNI_PPP, BY_CREDITOR_GUARANTEED, BY_CREDITOR, TOTAL],
            False,
            TOTAL,
            id="an-alternate-recalled-by-a-narrow-member-reads-the-total",
        ),
        pytest.param(
            [GNI_PPP, TOTAL, BY_CREDITOR, BY_CREDITOR_GUARANTEED],
            False,
            TOTAL,
            id="an-alternate-the-election-leaves-on-the-total",
        ),
    ],
)
def test_a_narrowed_candidate_answers_under_its_admitted_places(
    recalled: list[str], bind_guarantee: bool, debt_member: str
):
    result = _resolve(recalled, bind_guarantee=bind_guarantee)

    assert result.status == "candidates"
    by_member = {
        tuple(sv.ref.ref for sv in spec.resolved.members): spec.definition.identity.entities
        for spec in result.specs
    }
    assert by_member == {
        (debt_member,): {"destination": [_KEN]},
        (GNI_PPP,): {"observationAbout": [_KEN]},
    }


_SERVICE = "DebtService_ByCreditor_Guaranteed"
_SERVICE_NODE = role_node(
    "Guaranteed debt service, by creditor",
    ["financingProvider", "financingRecipient"],
    population_type="DebtServicePayment",
    positionType="AmountOutstanding",
    guarantee="Public",
)


def test_a_two_role_alternate_binds_the_place_where_the_elected_shape_bound_it():
    """The bound guarantee narrows the elected debt shape to its by-creditor class, which
    requires both roles. The by-creditor debt-service alternate takes Kenya on the axis the
    elected shape bound it under before the narrowing, the destination, and stays a
    candidate."""
    recalled = [TOTAL, BY_CREDITOR, BY_CREDITOR_GUARANTEED, _SERVICE]
    graph = FakeGraph(
        nodes={**_NODES, _SERVICE: _SERVICE_NODE},
        detect={_QUERY: {"svs": recalled, "cosine_scores": [0.9, 0.89, 0.88, 0.87]}},
        resolve={"Kenya": _KEN, "China": _CHN},
        obs={},
    )
    coverage = FakeCoverageService(
        build_coverage_index(
            [*_COVERAGE_ROWS, (_SERVICE, "f_service", _CHN, _KEN, _YEARS)],
            role_names={**_ROLE_NAMES, _SERVICE: _PAIR},
        )
    ).snapshot()

    result = asyncio.run(
        resolve_variable(
            _QUERY,
            entities=["Kenya"],
            date_request=None,
            detect_query=_QUERY,
            role_query=_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_BindLLM(bind_guarantee=True),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            base_timing={},
            coverage=coverage,
            binder=ReplyBinder(),
        )
    )

    assert result.status == "candidates"
    assert {
        tuple(sv.ref.ref for sv in spec.resolved.members): spec.definition.identity.entities
        for spec in result.specs
    } == {
        (BY_CREDITOR_GUARANTEED,): {"destination": [_KEN]},
        (_SERVICE,): {"destination": [_KEN]},
    }
