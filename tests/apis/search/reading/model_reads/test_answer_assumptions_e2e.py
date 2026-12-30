"""End-to-end tests for a part's `assumptions` on the raw-text door and on a describe.

"aid flows to Kenya" leaves the flow slot open, so the election fixes it to its declared
default, official development assistance (CRSTypeOfFlow10, short name "ODA"). Kenya binds
the where slot, which the destination shares, so the heading names the recipient and reads
the providers open ("to Kenya from all providers").
A describe reads the identity whole, so the engine records the flow as posted and states no
default. A candidates part over the aid reading beside a loan reading, whose open creditors
read "every creditor", has readings that share no item, each reading's own list in
`reading_assumptions`.
"""

from __future__ import annotations

import pytest

from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.assumption import (
    Assumption,
)
from dfo_apis.search.models.request import (
    Operation,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    CandidatesPart,
    DefinitePart,
    ResolveResponse,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
)
from search.engine.assemble import build_candidates_part
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._described import described
from tests.apis.search.support._harness import make_request, offline_resolve
from tests.apis.search.support._reading import entity, target
from tests.apis.search.test_operations_e2e import (
    EMPTY_SDMX,
    QUERY,
    OpenFlowAndSectorBindLLM,
    ScriptedLLM,
    reading,
)
from tests.apis.search.test_qualifier_suppression_and_provenance import (
    E2E_NODES,
    E2E_OBS,
    E2E_SV_DCID,
    e2e_graph_for,
    e2e_sv_arcs,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_ASSUMED_ODA = Assumption(
    kind="declared_default",
    binding_ref="how:crsTypeOfFlow",
    text="official development assistance",
    refs=["CRSTypeOfFlow10"],
)
_ASSUMED_ROLES = [Assumption(kind="open_role", binding_ref="origin:", text="every provider")]
_ASSUMED_CLAUSE = " Assumed: official development assistance; every provider."


def _raw_text_answer(query: str, place: dict) -> ResolveResponse:
    """The raw-text answer to `query`, whose reading names `place` beside "aid flows"."""
    return offline_resolve(
        ResolveRequest(input=RawTextInput(query=query), response_options=ResolveOptions()),
        graph=e2e_graph_for("aid flows"),
        llm=OpenFlowAndSectorBindLLM(target(measures=["aid flows"], entities=[place])),
        sdmx=EMPTY_SDMX,
    )


def _first_answer() -> DefinitePart:
    response = _raw_text_answer("aid flows to Kenya", entity("Kenya"))
    assert response.rendered_sentence is not None
    assert response.rendered_sentence.startswith(
        "Test grant equivalent flow to Kenya from all providers in 2020."
    )
    assert response.rendered_sentence.endswith(_ASSUMED_CLAUSE)
    part = response.parts[0]
    assert isinstance(part, DefinitePart)
    return part


# The grant equivalent of private sector instruments in Kenya, the series a flow edit from
# ODA to private sector instruments reads, held beside the fixture's ODA series.
_PSI_SV_DCID = (
    "GrantEquivalent_FinancialFlow_Disbursement_CRSTypeOfFlow60_CRSTypeOfFinance1101_"
    "CRSCooperationModalityC01_CRSPurposeCode24030_Nominal"
)


def _graph_with_psi(detect: dict | None = None) -> FakeGraph:
    """The fixture graph with the private sector instruments series beside the ODA one,
    with ``detect`` as its detect entries."""
    return FakeGraph(
        nodes={
            **E2E_NODES,
            _PSI_SV_DCID: {
                "label": "test private sector instruments flow",
                "type": "StatisticalVariable",
                "arcs": e2e_sv_arcs(_PSI_SV_DCID),
            },
            "CRSTypeOfFlow60": {"label": "private sector instruments"},
        },
        detect=detect or {},
        resolve={"Kenya": "country/KEN"},
        obs={
            **E2E_OBS,
            f"{_PSI_SV_DCID}|country/KEN": [
                {"earliestDate": "2020", "latestDate": "2020", "obsCount": 3}
            ],
        },
    )


def _bound(identity: BaseIdentity, prop: str, ref: str) -> BaseIdentity:
    """`identity` with slot `prop` bound to `ref`."""
    slots = [
        slot.model_copy(update={"binding": IdentityBindingValue(ref=ref)})
        if slot.property == prop
        else slot
        for slot in identity.slots
    ]
    return identity.model_copy(update={"slots": slots})


def _described(identity: BaseIdentity, *, graph: FakeGraph | None = None) -> DefinitePart:
    part = described(
        identity,
        graph=graph or e2e_graph_for("aid flows"),
        llm=OpenFlowAndSectorBindLLM(reading()),
        sdmx=EMPTY_SDMX,
    )
    assert isinstance(part, DefinitePart)
    return part


def test_a_first_answer_lists_its_declared_default_and_every_open_role():
    """The flow default and the providers no request word named are the part's assumptions,
    in clause order, and the envelope sentence closes with them. The recipient the request
    named is no assumption."""
    assert _first_answer().assumptions == [_ASSUMED_ODA, *_ASSUMED_ROLES]


_KENYA_CORRECTED = Assumption(
    kind="name_corrected",
    binding_ref="where:",
    text='"Kenyaa" read as Kenya',
    refs=["country/KEN"],
    asked="Kenyaa",
)


@pytest.mark.parametrize(
    ("query", "span", "expected"),
    [
        pytest.param("aid flows to Kenyaa", "Kenyaa", [_KENYA_CORRECTED], id="misspelling"),
        # "Kenia" is a listed alias of Kenya: a translation, no correction.
        pytest.param("aid flows to Kenia", "Kenia", [], id="alias"),
        # A translation the query writes no words of carries a null span.
        pytest.param("aid flows to the Kenyan state", None, [], id="null-span translation"),
    ],
)
def test_a_misspelt_place_is_assumed_read_as_the_entity(
    query: str, span: str | None, expected: list[Assumption]
):
    """The extraction names Kenya. Typed words that list no name or alias of it lead the
    assumptions and the clause; an alias or a translation with no words of its own does
    not."""
    response = _raw_text_answer(query, entity("Kenya"))
    part = response.parts[0]
    assert isinstance(part, DefinitePart)
    assert part.assumptions == [*expected, _ASSUMED_ODA, *_ASSUMED_ROLES]
    clause = "; ".join(item.text for item in part.assumptions)
    assert response.rendered_sentence is not None
    assert response.rendered_sentence.endswith(f" Assumed: {clause}.")


class _NamedFlowBindLLM(OpenFlowAndSectorBindLLM):
    """Bind fixes the flow of the variable `phrase` to `flow` and leaves it open for every
    other phrase."""

    def __init__(self, reading: dict, *, phrase: str, flow: str) -> None:
        super().__init__(reading)
        self._phrase_bound, self._flow = phrase, flow

    async def generate_structured(self, *, prompt, system, schema):
        result, usage = await super().generate_structured(
            prompt=prompt, system=system, schema=schema
        )
        bound = f"Variable phrase: {self._phrase_bound}"
        if schema.__name__ == "_UniversalBindOutput" and bound in prompt:
            result.bindings = [
                SlotBindingDraft(
                    axis="how",
                    property_dcid="crsTypeOfFlow",
                    kind="value",
                    value_dcids=[self._flow],
                ),
                SlotBindingDraft(axis="how", property_dcid="crsPurpose", kind="unbound"),
            ]
        return result, usage


_MERGED_DETECT = {
    "aid flows": {"svs": [E2E_SV_DCID], "cosine_scores": [0.9]},
    "psi flows": {"svs": [_PSI_SV_DCID], "cosine_scores": [0.9]},
}


def _merged_answer() -> ResolveResponse:
    """ "aid flows and psi flows to Kenya", whose two parts merge into one Spec."""
    return offline_resolve(
        ResolveRequest(
            input=RawTextInput(query="aid flows and psi flows to Kenya"),
            response_options=ResolveOptions(),
        ),
        graph=_graph_with_psi(_MERGED_DETECT),
        llm=_NamedFlowBindLLM(
            target(measures=["aid flows", "psi flows"], entities=[entity("Kenya")]),
            phrase="psi flows",
            flow="CRSTypeOfFlow60",
        ),
        sdmx=EMPTY_SDMX,
    )


def test_a_merged_part_keeps_the_default_its_own_request_left():
    """ "aid flows" leaves the flow open and "psi flows" names private sector instruments.
    On grant equivalents the ODA default binds CRS flows 10 and 60, which already hold the
    private sector instruments, so the two parts stay separate Specs: merging them would
    count flow 60 twice. Each part keeps what its own request left: the first states the ODA
    default, the second asked for its flow and states none."""
    response = _merged_answer()
    first, second = response.parts
    assert isinstance(first, DefinitePart)
    assert isinstance(second, DefinitePart)
    assert first.spec.spec_id != second.spec.spec_id
    assert [_flow_refs(part.spec) for part in (first, second)] == [
        ["CRSTypeOfFlow10", "CRSTypeOfFlow60"],
        ["CRSTypeOfFlow60"],
    ]
    assert "slot_defaulted" in [warning.code for warning in first.warnings]
    assert "slot_defaulted" not in [warning.code for warning in second.warnings]
    assert [part.assumptions for part in response.parts] == [[_ASSUMED_ODA], []]


def _flow_refs(spec: Spec) -> list[str]:
    """The flow values `spec`'s trace records its flow slot as binding."""
    (flow,) = (
        slot_filter
        for slot_filter in spec.resolved.trace.slot_filters
        if slot_filter.key.as_ref() == "how:crsTypeOfFlow"
    )
    return [value.ref for value in flow.refs]


@pytest.mark.parametrize(
    ("ranked", "expected"),
    [
        # The reply leaves the flow open, so the CRS binds ODA by its declared default.
        pytest.param(None, [_ASSUMED_ODA, *_ASSUMED_ROLES], id="no-operation"),
        # "top 5 donors" ranks over the providers, so the request asked every one of them.
        pytest.param("top 5 donors", [_ASSUMED_ODA], id="rank-over-origin"),
        # A rank over the recipients leaves the providers open.
        pytest.param(
            "top 5 recipients", [_ASSUMED_ODA, *_ASSUMED_ROLES], id="rank-over-destination"
        ),
    ],
)
def test_a_role_an_operation_runs_over_is_asked(ranked: str | None, expected: list[Assumption]):
    """A rank over a flow axis asks every member of it, so that role is no open-role
    assumption, in the part's list or in the sentence's clause."""
    response = offline_resolve(
        make_request(f"{ranked or 'all'} for standard grants in Kenya"),
        graph=e2e_graph_for(QUERY),
        llm=ScriptedLLM(reading(qualifiers=[ranked] if ranked else [])),
        sdmx=EMPTY_SDMX,
    )
    part = response.parts[0]
    assert isinstance(part, DefinitePart)
    assert part.assumptions == expected
    assert response.rendered_sentence is not None
    clause = "; ".join(item.text for item in expected)
    assert response.rendered_sentence.endswith(f" Assumed: {clause}." if expected else ".")
    assert ("Assumed:" in response.rendered_sentence) == bool(expected)


def _provenance(part: DefinitePart) -> dict[str, str]:
    """Each slot's provenance in the part's trace, by its binding ref."""
    return {f.key.as_ref(): f.provenance for f in part.spec.resolved.trace.slot_filters}


def test_a_described_dataset_states_the_roles_alone():
    """The identity binds the flow, so the engine records it as posted and assumes only what the identity leaves open. The first answer bound the flow type,
    whose family holds one value, as its sole option, so the identity posts it and every
    posted slot reads `binder`."""
    first = _first_answer()
    part = _described(first.spec.definition.identity)
    assert part.assumptions == _ASSUMED_ROLES
    assert {ref: p for ref, p in _provenance(part).items() if p != "binder"} == {}


def test_an_edit_that_changes_the_defaulted_slot_states_no_default():
    """The flow slot edited to private sector instruments binds that value, so the described
    dataset states no flow default."""
    first = _first_answer()
    edited = _bound(first.spec.definition.identity, "crsTypeOfFlow", "CRSTypeOfFlow60")
    part = _described(edited, graph=_graph_with_psi())
    flow = next(
        f for f in part.spec.resolved.trace.slot_filters if f.key.as_ref() == "how:crsTypeOfFlow"
    )
    assert [value.ref for value in flow.refs] == ["CRSTypeOfFlow60"]
    assert [item.kind for item in part.assumptions if item.kind == "declared_default"] == []


def _graph_with_ghana() -> FakeGraph:
    """The fixture graph with the fixture's series also held at Ghana, recalled for "aid flows"
    and "oda flows"."""
    return FakeGraph(
        nodes={**E2E_NODES, "country/GHA": {"label": "Ghana", "type": "Country"}},
        detect={
            phrase: {"svs": [E2E_SV_DCID], "cosine_scores": [0.9]}
            for phrase in ("aid flows", "oda flows")
        },
        resolve={"Kenya": "country/KEN", "Ghana": "country/GHA"},
        obs={
            **E2E_OBS,
            **{key.replace("country/KEN", "country/GHA"): value for key, value in E2E_OBS.items()},
        },
    )


def test_a_folded_part_states_only_its_own_assumptions():
    """Aid to Kenya and the top 5 donors of ODA to Ghana fold into one Spec. The first leaves
    the flow and the providers open, the second asks for both. The clause names both items
    under the first part alone, and no token claims them for the second."""
    response = offline_resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="aid flows",
                        entities=[ParsedEntity(text="Kenya", role_text="to")],
                    ),
                    ParsedPart(
                        variable_text="oda flows",
                        entities=[ParsedEntity(text="Ghana", role_text="to")],
                        operations=[Operation(verb="rank", phrase="top 5 donors", over="origin")],
                    ),
                ]
            ),
            response_options=ResolveOptions(),
        ),
        graph=_graph_with_ghana(),
        llm=_NamedFlowBindLLM(reading(), phrase="oda flows", flow="CRSTypeOfFlow10"),
        sdmx=EMPTY_SDMX,
    )
    first, second = response.parts
    assert isinstance(first, DefinitePart)
    assert isinstance(second, DefinitePart)
    assert first.spec.spec_id == second.spec.spec_id
    assert "binding_folded" in [warning.code for warning in second.warnings]
    stated = [_ASSUMED_ODA, *_ASSUMED_ROLES]
    assert [first.assumptions, second.assumptions] == [stated, []]
    assert response.sentence_plan is not None
    items = {item.text for item in stated}
    assert [
        token.part_index
        for token in response.sentence_plan
        if token.segment == "assumption" and token.text in items
    ] == [0, 0]


# A loan disbursement series outside the code index. Its `financialFlowType` puts it in the
# debt lending family, whose open origin reads "every creditor" where the aid series reads
# "every provider".
_LOAN_SV_DCID = "TESTFIXTURE/AnswerAssumptionsE2E/LoanDisbursement"
_ASSUMED_LOAN_ROLES = [Assumption(kind="open_role", binding_ref="origin:", text="every creditor")]


_LOAN_NODE = {
    "label": "test loan disbursements",
    "type": "StatisticalVariable",
    "arcs": {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "populationType": {"nodes": [{"dcid": "FinancialFlow"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "constraintProperties": {"nodes": [{"dcid": "financialFlowType"}]},
        "financialFlowType": {"nodes": [{"dcid": "Disbursement"}]},
    },
}


def _graph_with_loans() -> FakeGraph:
    """The fixture graph with the loan series beside the aid one, both held at Kenya."""
    return FakeGraph(
        nodes={
            **E2E_NODES,
            _LOAN_SV_DCID: _LOAN_NODE,
            "Disbursement": {"label": "disbursement"},
        },
        detect={"loans": {"svs": [_LOAN_SV_DCID], "cosine_scores": [0.9]}},
        resolve={"Kenya": "country/KEN"},
        obs={
            **E2E_OBS,
            f"{_LOAN_SV_DCID}|country/KEN": [
                {"earliestDate": "2020", "latestDate": "2020", "obsCount": 3}
            ],
        },
    )


def _loan_identity() -> BaseIdentity:
    """The identity a fresh "loans to Kenya" answers with."""
    response = offline_resolve(
        make_request("loans to Kenya"),
        graph=_graph_with_loans(),
        llm=ScriptedLLM(target(measures=["loans"], entities=[entity("Kenya")])),
        sdmx=EMPTY_SDMX,
    )
    part = response.parts[0]
    assert isinstance(part, DefinitePart)
    assert part.assumptions == _ASSUMED_LOAN_ROLES
    return part.spec.definition.identity


def _candidates(identities: list[BaseIdentity], operations: list[Operation]) -> CandidatesPart:
    """The candidates part over the described readings `identities`."""
    specs = [_described(identity, graph=_graph_with_loans()).spec for identity in identities]
    return build_candidates_part(
        specs,
        variable_text="aid flows",
        warnings=[],
        operations=operations,
    )


@pytest.mark.parametrize(
    ("operations", "aid", "loans"),
    [
        pytest.param([], _ASSUMED_ROLES, _ASSUMED_LOAN_ROLES, id="no-operation"),
        # A rank over the origin asks it on every reading.
        pytest.param(
            [Operation(verb="rank", phrase="top 5 donors", over="origin")],
            [],
            [],
            id="rank-over-origin",
        ),
    ],
)
def test_a_candidates_part_lists_each_reading_s_own_assumptions(
    operations: list[Operation], aid: list[Assumption], loans: list[Assumption]
):
    """The aid reading assumes every provider where the loan reading assumes every creditor,
    so the readings share no item. The part states none, and
    reading_assumptions holds what each reading assumes once picked, read with the part's
    operations."""
    part = _candidates([_first_answer().spec.definition.identity, _loan_identity()], operations)
    assert part.assumptions == []
    aid_spec, loan_spec = part.candidates.specs
    assert part.reading_assumptions == {aid_spec.spec_id: aid, loan_spec.spec_id: loans}


def test_a_candidates_part_states_the_roles_its_readings_share():
    """Two aid readings, one binding the standard grant the other leaves to the series, both
    read every provider. The part states each item every reading's own list holds."""
    identity = _first_answer().spec.definition.identity
    part = _candidates([identity, _bound(identity, "crsTypeOfFinance", "CRSTypeOfFinance110")], [])
    assert list(part.reading_assumptions.values()) == [_ASSUMED_ROLES, _ASSUMED_ROLES]
    assert part.assumptions == _ASSUMED_ROLES


_MEDIAN_SV_DCID = "TESTFIXTURE/AnswerAssumptionsE2E/MedianFlow"


def _graph_with_median(*, lending: bool) -> FakeGraph:
    """The fixture graph with a median flow beside the loan series, both recalled for "loans" and
    held at Kenya: a loan disbursement where `lending`, else a flow of no stated type, whose
    heading names no creditor."""
    arcs = {**_LOAN_NODE["arcs"], "statType": {"nodes": [{"dcid": "medianValue"}]}}
    if not lending:
        del arcs["financialFlowType"]
        arcs["constraintProperties"] = {"nodes": []}
    return FakeGraph(
        nodes={
            **E2E_NODES,
            _LOAN_SV_DCID: _LOAN_NODE,
            _MEDIAN_SV_DCID: {**_LOAN_NODE, "label": "test median flows", "arcs": arcs},
            "Disbursement": {"label": "disbursement"},
        },
        detect={"loans": {"svs": [_LOAN_SV_DCID, _MEDIAN_SV_DCID], "cosine_scores": [0.9, 0.89]}},
        resolve={"Kenya": "country/KEN"},
        obs={
            f"{dcid}|country/KEN": [{"earliestDate": "2020", "latestDate": "2020", "obsCount": 3}]
            for dcid in (_LOAN_SV_DCID, _MEDIAN_SV_DCID)
        },
    )


class _BothReadingsLLM(ScriptedLLM):
    """Bind elects the second shape of the menu and nominates the first."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema.__name__ == "_UniversalBindOutput":
            return elected_reply(1, also_plausible=[0]), None
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


@pytest.mark.parametrize(
    ("lending", "shared"),
    [
        pytest.param(True, _ASSUMED_LOAN_ROLES, id="readings-share-the-creditors"),
        pytest.param(False, [], id="readings-share-no-item"),
    ],
)
def test_a_candidates_answer_s_sentence_states_what_its_readings_share(
    lending: bool, shared: list[Assumption]
):
    """ "loans to Kenya" answers two readings, one of which always reads every creditor. The
    sentence closes with the assumptions both readings make, and with no clause where they
    share none."""
    response = offline_resolve(
        make_request("loans to Kenya"),
        graph=_graph_with_median(lending=lending),
        llm=_BothReadingsLLM(target(measures=["loans"], entities=[entity("Kenya")])),
        sdmx=EMPTY_SDMX,
    )
    (part,) = response.parts
    assert isinstance(part, CandidatesPart)
    assert part.assumptions == shared
    assert list(part.reading_assumptions.values()) == [shared, _ASSUMED_LOAN_ROLES]
    assert response.rendered_sentence is not None
    if shared:
        assert response.rendered_sentence.endswith(" Assumed: every creditor.")
    else:
        assert "Assumed:" not in response.rendered_sentence
