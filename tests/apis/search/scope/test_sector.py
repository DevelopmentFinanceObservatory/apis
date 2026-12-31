"""The sector axis: a sector concept the request names binds its declared grouping and states a
sector choice, a code the request names stays a code binding and is recorded as explicit, and
a switch moves the binding and back.

The parts resolve through the parsed door over a fixture graph holding one CRS gross
disbursements member under education (110), health (120), population and reproductive
health (130), basic health (122) and emergency response (720), each with a series from France
to Kenya. Reconstruction relief (730) and disaster prevention (740) hold none, so the
humanitarian options binding them alone are unavailable.
"""

from __future__ import annotations

from typing import NamedTuple

import pytest

from dfo_apis.search.binding.bind import _UniversalBindOutput
from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    RawTextInput,
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    Resolution,
)
from dfo_apis.search.models.spec.scope import (
    ChoiceOrigin,
    Entry,
    PartScope,
    TextOrigin,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.models.terms.vocab import (
    EntryProvenance,
)
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.scope.axes.sector import read_sector, sector_concept, sector_rule
from dfo_apis.search.scope.build import build_part_scope
from dfo_apis.search.scope.compile import Refusal
from dfo_apis.search.scope.sources import SourceScope
from dfo_apis.search.scope.state import AxisRecord, ScopeState
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_data_tools.indexes.code_index.model.scope_conventions import SECTOR_GROUPINGS
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from search.engine.entry.parsed_fields import purpose_qualifier
from search.engine.fanout import _served_qualifiers
from search.engine.withheld_previews import can_have_one
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._described import describe_request, edited_scope
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.apis.search.support._interpreted import interpreted_part
from tests.apis.search.support._replies import NO_RATING
from tests.data_tools.indexes.code_index.aid_identity import CRS_PROVENANCE
from tests.fixtures import FakeGraph

_KEN = "country/KEN"
_GHA = "country/GHA"
_FRA = "country/FRA"
_PURPOSE = "crsPurpose"
_EDUCATION_MEMBER = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA01_CRSPurposeCode11330_Nominal"
)
_HEALTH = ("CRSPurposeCode120", "CRSPurposeCode130")
_HUMANITARIAN = ("CRSPurposeCode720", "CRSPurposeCode730", "CRSPurposeCode740")


def _member_under(code: str) -> str:
    """A member on the education member's five-tuple, flow, flow type and netting basis whose
    purpose is `code` or a code below it."""
    index = get_index()
    template = index.statvar_by_dcid(_EDUCATION_MEMBER)
    assert template is not None
    fixed = ("crsTypeOfFlow", "financialFlowType", "nettingBasis")
    return next(
        row.dcid
        for row in index.statvars
        if (row.population_type, row.measured_property, row.stat_type, row.measurement_qualifier)
        == (
            template.population_type,
            template.measured_property,
            template.stat_type,
            template.measurement_qualifier,
        )
        and all(
            row.constraint_properties.get(p) == template.constraint_properties[p] for p in fixed
        )
        and row.constraint_properties.get(_PURPOSE) in index.descendants(code)
    )


def _net_twin(dcid: str) -> str:
    """The member on `dcid`'s five-tuple and constraints whose netting basis is Net."""
    index = get_index()
    row = index.statvar_by_dcid(dcid)
    assert row is not None
    wanted = {**row.constraint_properties, "nettingBasis": "Net"}
    return next(
        twin.dcid
        for twin in index.statvars
        if twin.constraint_properties == wanted
        and (twin.population_type, twin.measured_property, twin.measurement_qualifier)
        == (row.population_type, row.measured_property, row.measurement_qualifier)
    )


# The education member's net twin serves a part that binds no sector, which a recipient's
# measure basis convention counts net.
_MEMBERS = (
    _EDUCATION_MEMBER,
    _net_twin(_EDUCATION_MEMBER),
    *(
        _member_under(code)
        for code in ("CRSPurposeCode120", "CRSPurposeCode130", "CRSPurposeCode122")
    ),
    _member_under("CRSPurposeCode720"),
)


def _arcs(dcid: str) -> dict:
    row = get_index().statvar_by_dcid(dcid)
    assert row is not None
    return {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": dcid}]},
        "populationType": {"nodes": [{"dcid": row.population_type}]},
        "measuredProperty": {"nodes": [{"dcid": row.measured_property}]},
        "statType": {"nodes": [{"dcid": row.stat_type}]},
        "measurementQualifier": {"nodes": [{"dcid": row.measurement_qualifier}]},
        "observationProperties": {"nodes": [{"dcid": p} for p in row.observation_properties]},
        "constraintProperties": {"nodes": [{"dcid": p} for p in row.constraint_properties]},
        **{p: {"nodes": [{"dcid": v}]} for p, v in row.constraint_properties.items()},
    }


def _graph(variable: str) -> FakeGraph:
    """Kenya and France, the CRS, and every member, which recall returns for `variable`
    with the education member first."""
    return FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            _GHA: {"label": "Ghana", "type": "Country"},
            _FRA: {"label": "France", "type": "Country"},
            CRS_PROVENANCE: {"label": "OECD Creditor Reporting System (CRS)"},
            **{
                dcid: {"label": dcid, "type": "StatisticalVariable", "arcs": _arcs(dcid)}
                for dcid in _MEMBERS
            },
        },
        detect={variable: {"svs": [_EDUCATION_MEMBER], "cosine_scores": [0.9]}},
        resolve={"Kenya": _KEN, "Ghana": _GHA},
    )


class _ElectingLLM:
    """Elects the first shape with no bindings of its own and rates no word, so every sector
    binding is the text's."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        assert issubclass(schema, _UniversalBindOutput), schema.__name__
        return elected_reply(0), None


class _SetLLM:
    """Elects the first shape with health and education bound together."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        both = SlotBindingDraft(
            axis="how",
            property_dcid=_PURPOSE,
            kind="set",
            value_dcids=["CRSPurposeCode120", "CRSPurposeCode110"],
        )
        return elected_reply(0, bindings=[both]), None


@pytest.fixture(autouse=True)
def _coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            (dcid, "crs", _FRA, recipient, [2019, 2020, 2021])
            for dcid in _MEMBERS
            for recipient in (_KEN, _GHA)
        ],
        role_names=dict.fromkeys(_MEMBERS, names),
        facet_metadata={"crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD")},
    )


def _resolve(request: ResolveRequest, variable: str) -> Spec:
    response = offline_resolve(
        request,
        graph=_graph(variable),
        llm=_ElectingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part.spec


def _ask(variable: str, *, carried: list[Entry] | None = None) -> Spec:
    return _resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text=variable,
                        entities=[ParsedEntity(text="Kenya", role_text="to")],
                    )
                ],
                carried_entries=carried,
            )
        ),
        variable,
    )


def _purpose(spec: Spec) -> tuple[list[str], str]:
    """The refs the spec's purpose slot binds and their provenance."""
    (purpose,) = (
        f
        for f in spec.resolved.trace.slot_filters
        if f.key.property is not None and f.key.property.ref == _PURPOSE
    )
    return [ref.ref for ref in purpose.refs], purpose.provenance


def _choice(spec: Spec) -> tuple | None:
    """The spec's sector choice: its rule, provenance, active option and every option with
    its status; None when the spec states no sector choice."""
    scope = spec.resolved.scope_choices
    return None if scope is None else _scope_choice(scope)


def _scope_choice(scope: PartScope) -> tuple | None:
    """`_choice` of a scope."""
    choice = next((c for c in scope.choices if c.axis == "sector"), None)
    if choice is None:
        return None
    return (
        choice.rule,
        choice.provenance,
        choice.active,
        [(o.option_id, o.availability.status) for o in choice.options],
    )


_HEALTH_OPTIONS = [
    ("sector:120+130", "available"),
    ("sector:120", "available"),
    ("sector:130", "available"),
]


class _Row(NamedTuple):
    refs: list[str]
    provenance: str
    choice: tuple | None
    entry_text: str | None
    concept: str


_MATRIX = {
    "health": _Row(
        list(_HEALTH),
        "declared_grouping",
        ("sector_grouping", "default", "sector:120+130", _HEALTH_OPTIONS),
        None,
        "health",
    ),
    "health aid": _Row(
        list(_HEALTH),
        "declared_grouping",
        ("sector_grouping", "default", "sector:120+130", _HEALTH_OPTIONS),
        None,
        "health",
    ),
    "basic health": _Row(
        ["CRSPurposeCode122"],
        "text_recognized",
        ("sector_code", "explicit", "sector:122", [("sector:122", "available")]),
        "basic health",
        "basic health",
    ),
    "reproductive health": _Row(
        ["CRSPurposeCode130"],
        "text_recognized",
        ("sector_grouping", "explicit", "sector:130", _HEALTH_OPTIONS),
        "reproductive health",
        "population policy, programme, and reproductive health",
    ),
    "purpose code 120": _Row(
        ["CRSPurposeCode120"],
        "text_recognized",
        ("sector_grouping", "explicit", "sector:120", _HEALTH_OPTIONS),
        "120",
        "health",
    ),
    "CRS 120": _Row(
        ["CRSPurposeCode120"],
        "text_recognized",
        ("sector_grouping", "explicit", "sector:120", _HEALTH_OPTIONS),
        "120",
        "health",
    ),
    "code 120": _Row(
        ["CRSPurposeCode120"],
        "text_recognized",
        ("sector_grouping", "explicit", "sector:120", _HEALTH_OPTIONS),
        "120",
        "health",
    ),
    "humanitarian aid": _Row(
        list(_HUMANITARIAN),
        "declared_grouping",
        (
            "sector_grouping",
            "default",
            "sector:720+730+740",
            [
                ("sector:720+730+740", "available"),
                ("sector:720", "available"),
                ("sector:730", "unavailable"),
                ("sector:740", "unavailable"),
            ],
        ),
        None,
        "humanitarian",
    ),
}


_BARE_CODE = pytest.mark.xfail(
    strict=True, reason="the matcher reads a bare code only after its system's name"
)


@pytest.mark.parametrize(
    "variable",
    [pytest.param(v, marks=_BARE_CODE) if v in ("CRS 120", "code 120") else v for v in _MATRIX],
)
def test_a_sector_phrase_binds_and_states_its_sector_choice(variable: str, search_settings):
    row = _MATRIX[variable]
    if variable == "purpose code 120":
        # The parsed door leaves "purpose code", the words naming the code system, uncovered,
        # so the part refuses on them unless uncovered words are only logged.
        search_settings(qualifier_coverage="log")

    spec = _ask(variable)

    assert _purpose(spec) == (row.refs, row.provenance)
    assert _choice(spec) == row.choice
    # What the series count, with no codes, and the table it is published in.
    assert spec.resolved.concept_label == row.concept
    assert spec.resolved.published_tables == get_index().datasets[CRS_PROVENANCE].label
    scope = spec.resolved.scope_choices
    texts = (
        [e.origin.text for e in scope.entries if isinstance(e.origin, TextOrigin)]
        if scope is not None
        else []
    )
    assert texts == ([] if row.entry_text is None else [row.entry_text])
    if scope is not None:
        # The choices state what the answer serves: its identity edited with the
        # scope's entries compiles to itself.
        again = _edited(spec.definition.identity, scope.entries)
        assert again.compiled.spec_id == spec.spec_id == _describe(again).spec_id
        assert _scope_choice(again) == row.choice


def _purpose_part(codes: list[str], *, recalled: str, message: str | None = None) -> DefinitePart:
    """The answer to "aid to Kenya" posted with the purpose codes `codes` and the question
    `message`, where recall reads `recalled`: the measure, then the label of each code read."""
    response = offline_resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="aid",
                        entities=[ParsedEntity(text="Kenya", role_text="to")],
                        purpose_codes=codes,
                    )
                ],
                raw_query=message,
            )
        ),
        graph=_graph(recalled),
        llm=_ElectingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


@pytest.mark.parametrize(
    ("code", "label"), [("120", "health"), ("122", "basic health")], ids=["sector", "purpose"]
)
def test_a_posted_purpose_code_binds_its_crs_purpose_without_a_warning(code, label):
    """A posted purpose code reads as the crsPurpose code with that number, binds as the
    text's code, and leaves no qualifier unapplied."""
    part = _purpose_part([code], recalled=f"aid {label}")

    assert _purpose(part.spec) == ([f"CRSPurposeCode{code}"], "text_recognized")
    assert not [w for w in part.warnings if w.code == QUERY_QUALIFIER_DROPPED]


@pytest.mark.parametrize(
    ("codes", "recalled", "bound"),
    [(["15120"], "aid", []), (["120", "15120"], "aid health", ["CRSPurposeCode120"])],
    ids=["alone", "beside-one-with-rows"],
)
def test_a_code_the_house_datasets_have_no_rows_for_changes_nothing(codes, recalled, bound):
    """The CRS has no rows for purpose 15120, so recall and the election read the part
    without it, and the warning names it."""
    part = _purpose_part(codes, recalled=recalled)

    refs = [
        ref.ref
        for f in part.spec.resolved.trace.slot_filters
        if f.key.property is not None and f.key.property.ref == _PURPOSE
        for ref in f.refs
    ]
    assert refs == bound
    assert [w.message for w in part.warnings if w.code == QUERY_QUALIFIER_DROPPED] == [
        'The requested qualifier "15120 (public sector financial management)" was not applied.'
    ]


@pytest.mark.parametrize(
    ("allowed", "named", "code", "kept"),
    [
        # Without the CRS the imputed multilateral ODA by sector still has energy.
        ({"provenance/ONEImputedMultilateralSectors", "provenance/OECDDAC1"}, False, "230", True),
        ({"provenance/OECDDAC1", "provenance/OECDDAC2A"}, False, "230", False),
        ({"provenance/OECDDAC1"}, True, "230", False),
        (None, False, "230", True),
        (None, False, "15120", False),
    ],
)
def test_a_code_is_kept_where_an_allowed_dataset_has_rows(allowed, named, code, kept) -> None:
    part = interpreted_part("aid", coded_qualifiers=(purpose_qualifier(code, get_index()),))
    scope = None if allowed is None else SourceScope(allowed=frozenset(allowed), named=named)
    assert bool(_served_qualifiers(part, scope)) is kept


@pytest.mark.parametrize(
    ("question", "status"),
    [
        ("Compare aid to Kenya for 120 and 110", "no_data"),
        ("Aid to Kenya for 120 and 110", "definite"),
    ],
)
def test_codes_the_question_compares_are_not_one_figure(question, status) -> None:
    response = offline_resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="aid",
                        entities=[ParsedEntity(text="Kenya", role_text="to")],
                        purpose_codes=["120", "110"],
                    )
                ],
                raw_query=question,
            )
        ),
        graph=_graph("aid health education"),
        llm=_SetLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert [part.status for part in response.parts] == [status]


class _ReadingLLM(_ElectingLLM):
    """Reads the question's measure as `measure`, for Kenya."""

    def __init__(self, measure: str) -> None:
        self.measure = measure

    async def generate_structured(self, *, prompt, system, schema):
        if schema is not Target:
            return await super().generate_structured(prompt=prompt, system=system, schema=schema)
        kenya = {"text": "Kenya", "role": "destination"}
        reading = {"kind": "resolution", "parts": [{"measure": self.measure}], "entities": [kenya]}
        return Target.model_validate(reading), {}


@pytest.mark.parametrize(
    ("sectors", "measure", "recalled", "bound"),
    [
        (
            "basic health care and secondary education",
            "aid for basic health care and secondary education",
            "aid for basic health care upper secondary education lower secondary education",
            {"113", "11260", "12220"},
        ),
        (
            "basic health care and secondary education",
            "aid for basic health care",
            "aid for basic health care upper secondary education lower secondary education",
            {"113", "11260", "12220"},
        ),
        # The question's sector stands in place of a reader's wider word.
        ("basic health care", "aid for health", "aid for basic health care", {"12220"}),
        (
            "basic health care, primery education and basic drinking water supply",
            "aid for basic health care",
            "aid for basic health care and primery education and basic drinking water supply",
            None,
        ),
    ],
    ids=["listed", "left-out", "wider-word", "misspelt"],
)
def test_the_words_of_the_question_add_no_sector_to_those_it_lists(
    sectors, measure, recalled, bound
) -> None:
    """The question's own "education" is a word of "secondary education", whose codes the part
    posts, and adds no 110 to them. "Primery" refuses the part."""
    response = offline_resolve(
        ResolveRequest(input=RawTextInput(query=f"Aid to Kenya for {sectors}")),
        graph=_graph(recalled),
        llm=_ReadingLLM(measure),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    (part,) = response.parts
    if bound is None:
        assert part.no_data.reason == "qualifier_not_bound"
        assert "primery" in {term.text for term in part.no_data.unbound_qualifiers}
        return
    refs, _ = _purpose(part.spec)
    assert set(refs) == {f"CRSPurposeCode{code}" for code in bound}


def test_an_unapplied_code_the_question_names_is_warned_by_its_name():
    """The question writes no 15120, so the warning has the purpose's name alone."""
    message = "aid to Kenya for public sector financial management"
    part = _purpose_part(["15120"], recalled="aid", message=message)

    (warning,) = [w for w in part.warnings if w.code == QUERY_QUALIFIER_DROPPED]
    assert "public sector financial management" in warning.message
    assert "15120" not in warning.message


def test_a_posted_code_within_another_answers_the_wider_and_says_so():
    """Basic health (122) is within health (120), so the two answer 120."""
    part = _purpose_part(["120", "122"], recalled="aid health basic health")

    assert _purpose(part.spec) == (["CRSPurposeCode120"], "text_recognized")
    (warning,) = [w for w in part.warnings if w.code == QUERY_QUALIFIER_DROPPED]
    assert warning.message.startswith("122 (basic health) is part of 120 (health)")


def test_a_purpose_code_crs_does_not_hold_warns():
    """A posted number crsPurpose holds no code for is reported as an unapplied qualifier,
    "purpose code <number>"."""
    part = _purpose_part(["99999"], recalled="aid")

    assert [w.message for w in part.warnings if w.code == QUERY_QUALIFIER_DROPPED] == [
        'The requested qualifier "purpose code 99999" was not applied.'
    ]


@pytest.mark.parametrize(
    "message",
    ["how much basic health aid went to Kenya", "how much  basic   health aid went to Kenya"],
    ids=["plain", "extra-spaces"],
)
def test_a_code_entry_points_at_its_words_in_the_message(message: str):
    """A part of a one-part request is read from the user's message with its whitespace
    collapsed, so the entry's offsets point at its words there, whatever spacing the
    message has."""
    spec = _resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="basic health",
                        entities=[ParsedEntity(text="Kenya", role_text="to")],
                    )
                ],
                user_message=message,
            )
        ),
        "basic health",
    )

    scope = spec.resolved.scope_choices
    assert scope is not None
    (origin,) = [e.origin for e in scope.entries if isinstance(e.origin, TextOrigin)]
    assert origin.model_dump() == {"kind": "text", "text": "basic health", "start": 9, "end": 21}


def test_a_carried_entry_for_the_concept_binds_on_a_new_part():
    """`sector:120` settled earlier for health binds CRS 120 alone on a new "health aid"
    part, and the scope states it as carried."""
    carried = Entry(
        axis="sector",
        option_id="sector:120",
        provenance="carried",
        concept="health",
        origin=ChoiceOrigin(choice_id="earlier:sector"),
    )

    spec = _ask("health aid", carried=[carried])

    assert _purpose(spec) == (["CRSPurposeCode120"], "declared_grouping")
    assert _choice(spec) == ("sector_grouping", "carried", "sector:120", _HEALTH_OPTIONS)
    assert spec.resolved.scope_choices is not None
    assert spec.resolved.scope_choices.entries == [carried]


def test_an_unavailable_option_states_why():
    scope = _ask("humanitarian aid").resolved.scope_choices
    assert scope is not None

    unavailable = [o for o in scope.choices[0].options if o.availability.status == "unavailable"]

    assert {o.availability.code for o in unavailable} == {"option_not_covered"}


def _edited(identity: BaseIdentity, entries: list[Entry]) -> PartScope:
    edited = edited_scope(identity, entries)
    assert isinstance(edited, PartScope), edited
    return edited


def _describe(scope: PartScope) -> Spec:
    """The Spec a describe answers for the dataset `scope` compiles."""
    return _resolve(describe_request(scope.compiled.identity), "health aid")


def _switch_entry(option_id: str, choice_id: str) -> Entry:
    return Entry(
        axis="sector",
        option_id=option_id,
        provenance="explicit",
        origin=ChoiceOrigin(choice_id=choice_id),
    )


def _switch(identity: BaseIdentity, option_id: str, choice_id: str) -> PartScope:
    return _edited(identity, [_switch_entry(option_id, choice_id)])


def test_a_switch_to_one_code_and_back_returns_the_first_spec_id():
    first = _ask("health aid")
    scope = first.resolved.scope_choices
    assert scope is not None
    base, choice_id = scope.base.identity, scope.choices[0].id

    narrowed_scope = _switch(base, "sector:120", choice_id)
    restored_scope = _switch(base, "sector:120+130", choice_id)
    narrowed, restored = _describe(narrowed_scope), _describe(restored_scope)

    assert narrowed.spec_id != first.spec_id
    assert _purpose(narrowed)[0] == ["CRSPurposeCode120"]
    assert _scope_choice(narrowed_scope) == (
        "sector_grouping",
        "explicit",
        "sector:120",
        _HEALTH_OPTIONS,
    )
    assert narrowed_scope.base.spec_id == first.spec_id
    assert restored.spec_id == first.spec_id
    assert _scope_choice(restored_scope) == (
        "sector_grouping",
        "explicit",
        "sector:120+130",
        _HEALTH_OPTIONS,
    )


def test_a_switch_replaces_the_entry_on_its_axis():
    """ "reproductive health aid" binds CRS 130 on an explicit entry of its words. The
    scope's entries with that entry replaced by the switch bring the grouping back; both on
    the one axis refuse."""
    first = _ask("reproductive health aid")
    scope = first.resolved.scope_choices
    assert scope is not None
    (stated,) = scope.entries
    assert stated.option_id == "sector:130"
    switch = _switch_entry("sector:120+130", scope.choices[0].id)

    grouped = _edited(
        scope.base.identity, [e for e in scope.entries if e.axis != "sector"] + [switch]
    )

    assert _purpose(_describe(grouped))[0] == list(_HEALTH)
    assert _scope_choice(grouped) == (
        "sector_grouping",
        "explicit",
        "sector:120+130",
        _HEALTH_OPTIONS,
    )
    refused = edited_scope(scope.base.identity, [*scope.entries, switch])
    assert isinstance(refused, Refusal)
    assert refused.code == "conflicting_requested_options"


def test_a_switch_with_no_concept_takes_its_axis_concept_and_carries_only_to_it():
    """A default "health" choice switched to CRS 120 with no concept echoes the entry with
    concept "health", so carried on to an "education aid" part it neither applies nor is
    reported."""
    first = _ask("health aid")
    scope = first.resolved.scope_choices
    assert scope is not None

    narrowed_scope = _switch(scope.base.identity, "sector:120", scope.choices[0].id)
    (entry,) = narrowed_scope.entries
    assert (entry.option_id, entry.concept) == ("sector:120", "health")

    carried = entry.model_copy(update={"provenance": "carried"})
    education = _ask("education aid", carried=[carried])

    assert _purpose(education)[0] == ["CRSPurposeCode110"]
    education_scope = education.resolved.scope_choices
    assert education_scope is not None
    assert carried not in education_scope.entries
    assert education_scope.dropped_entries == []


def test_parts_a_same_shape_merge_folds_state_the_merged_scope():
    """ "health aid" to Ghana and to Kenya fold into one Spec, whose scope every part states:
    the grouping, as a resubmit of the merged identity builds it."""
    response = offline_resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="health aid",
                        entities=[ParsedEntity(text=place, role_text="to")],
                    )
                    for place in ("Ghana", "Kenya")
                ]
            )
        ),
        graph=_graph("health aid"),
        llm=_ElectingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )

    assert isinstance(response, Resolution), response
    specs = [part.spec for part in response.parts if isinstance(part, DefinitePart)]
    assert len(specs) == 2
    assert specs[0].spec_id == specs[1].spec_id
    for spec in specs:
        assert _choice(spec) == ("sector_grouping", "default", "sector:120+130", _HEALTH_OPTIONS)
        scope = spec.resolved.scope_choices
        assert scope is not None
        assert scope.base.spec_id == scope.compiled.spec_id == spec.spec_id


# ---------------------------------------------------------------------------
# The binder's reading and the rule, on their own.
# ---------------------------------------------------------------------------


def _health_match(phrase: str = "health", code: str = "CRSPurposeCode120") -> QualifierMatch:
    return QualifierMatch(
        code_system=_PURPOSE,
        code_dcid=code,
        label=phrase,
        source="label",
        matched_text=phrase,
        start=0,
        end=len(phrase),
    )


def _entry(option_id: str, provenance: EntryProvenance, concept: str | None) -> Entry:
    return Entry(
        axis="sector",
        option_id=option_id,
        provenance=provenance,
        concept=concept,
        origin=ChoiceOrigin(choice_id="earlier:sector"),
    )


@pytest.mark.parametrize(
    ("entries", "codes", "provenance"),
    [
        pytest.param((), _HEALTH, "default", id="no-entry"),
        pytest.param(
            (_entry("sector:120", "carried", "health"),),
            ("CRSPurposeCode120",),
            "carried",
            id="carried",
        ),
        pytest.param(
            (_entry("sector:130", "carried", "health"), _entry("sector:120", "explicit", None)),
            ("CRSPurposeCode120",),
            "explicit",
            id="explicit-over-carried",
        ),
        pytest.param(
            (_entry("sector:120", "carried", "education"),),
            _HEALTH,
            "default",
            id="another-concepts-entry",
        ),
        pytest.param(
            (_entry("sector:110", "carried", "health"),),
            _HEALTH,
            "default",
            id="an-option-the-grouping-does-not-offer",
        ),
        pytest.param(
            (_entry("sector:130", "carried", None),),
            _HEALTH,
            "default",
            id="a-code-entry-the-part-does-not-name",
        ),
        pytest.param(
            (_entry("sector:110", "explicit", "health"), _entry("sector:120", "carried", "health")),
            ("CRSPurposeCode120",),
            "carried",
            id="a-later-entry-the-grouping-offers",
        ),
    ],
)
def test_an_entry_for_the_concept_wins_over_the_grouping(entries, codes, provenance):
    reading = read_sector(
        codes=["CRSPurposeCode120"],
        matches=[_health_match()],
        variable="health aid",
        scope=ScopeState(entries=entries),
    )

    assert (reading.codes, reading.grouped) == (codes, True)
    assert (reading.record.provenance, reading.record.concept) == (provenance, "health")


def test_a_concept_beside_another_code_binds_the_grouping_beside_it():
    education = QualifierMatch(
        code_system=_PURPOSE,
        code_dcid="CRSPurposeCode110",
        label="education",
        source="label",
        matched_text="education",
        start=11,
        end=20,
    )

    reading = read_sector(
        codes=["CRSPurposeCode120", "CRSPurposeCode110"],
        matches=[_health_match(), education],
        variable="health and education",
        scope=ScopeState(),
    )

    assert reading.codes == ("CRSPurposeCode110", *_HEALTH)
    assert (reading.record.active, reading.record.provenance) == ("sector:110+120+130", "default")


def test_every_declared_grouping_is_read_from_a_word_the_matcher_reads_on_its_system():
    from dfo_apis.search.reading.matches.qualifier_match import match_qualifiers

    for grouping in SECTOR_GROUPINGS:
        for word in grouping.words:
            matches = [m for m in match_qualifiers(word, get_index()) if m.phrase == word]
            if not matches:
                # A word whose span ties across systems is read on the elected shape's own
                # vocabulary: "humanitarian aid" names CRS 700 and a DAC2a aid type.
                continue
            assert {m.code_system for m in matches} == {grouping.code_system}


def _facts() -> ScopeFacts:
    return ScopeFacts(
        identity_version="spec1", index=get_index(), coverage=empty_coverage_snapshot()
    )


def _base(binding: dict | None) -> BaseIdentity:
    slots = [{"property": "nettingBasis", "binding": {"state": "value", "ref": "Gross"}}]
    if binding is not None:
        slots.append({"property": _PURPOSE, "binding": binding})
    return BaseIdentity.model_validate(
        {
            "identity_version": "spec1",
            "shape": {
                "kind": "statvar_schema",
                "population_type": "FinancialFlow",
                "measured_property": "amount",
                "stat_type": "measuredValue",
                "measurement_qualifier": "Nominal",
            },
            "slots": slots,
            "entities": {"destination": [_KEN]},
            "requested_window": {"kind": "all"},
        }
    )


@pytest.mark.parametrize(
    ("binding", "rule", "held", "options", "concept"),
    [
        pytest.param(
            {"state": "set", "refs": list(_HEALTH)},
            "sector_grouping",
            "sector:120+130",
            ["sector:120+130", "sector:120", "sector:130"],
            "health",
            id="grouping",
        ),
        pytest.param(
            {"state": "value", "ref": "CRSPurposeCode130"},
            "sector_grouping",
            "sector:130",
            ["sector:120+130", "sector:120", "sector:130"],
            "population policy, programme, and reproductive health",
            id="one-code-of-a-grouping",
        ),
        pytest.param(
            {"state": "value", "ref": "CRSPurposeCode122"},
            "sector_code",
            "sector:122",
            ["sector:122"],
            "basic health",
            id="a-code-no-grouping-holds",
        ),
        pytest.param(
            {"state": "set", "refs": ["CRSPurposeCode110", "CRSPurposeCode122"]},
            "sector_code",
            "sector:110+122",
            ["sector:110+122"],
            "education and basic health",
            id="codes-no-grouping-holds",
        ),
        pytest.param({"state": "unbound"}, None, None, None, None, id="unbound"),
        pytest.param(None, None, None, None, None, id="no-sector-slot"),
    ],
)
def test_the_rule_reads_the_base_alone_and_prefers_what_it_holds(
    binding, rule, held, options, concept
):
    base = _base(binding)
    record = AxisRecord(axis="sector", rule="any", active="sector:1", provenance="default")

    with_record, without = sector_rule(base, record, _facts()), sector_rule(base, None, _facts())

    assert with_record == without
    # What the codes name with no codes, as the answer's concept label reads it.
    assert sector_concept(base, get_index()) == concept
    if rule is None:
        assert without is None
        return
    assert without is not None
    assert (without.rule, without.held, without.preference[0]) == (rule, held, held)
    assert [o.option_id for o in without.options] == options
    statuses = {o.option_id: o.availability.status for o in without.options}
    # An empty coverage index covers nothing but the option the base resolved.
    assert statuses == {o: "available" if o == held else "unavailable" for o in options}


@pytest.mark.parametrize(
    "binding",
    [
        pytest.param({"state": "value", "ref": "CRSPurposeCode99999"}, id="one-code"),
        pytest.param(
            {"state": "set", "refs": ["CRSPurposeCode122", "CRSPurposeCode99999"]},
            id="beside-a-labelled-code",
        ),
    ],
)
def test_a_code_the_index_holds_no_label_for_leaves_the_concept_unnamed(binding):
    """The concept label names no code, so a sector binding holding a code the index has no
    row for names no concept at all."""
    assert sector_concept(_base(binding), get_index()) is None


def test_a_record_entry_joins_the_entries_only_while_the_base_holds_its_option():
    entry = Entry(
        axis="sector",
        option_id="sector:122",
        provenance="explicit",
        origin=TextOrigin(text="basic health", start=0, end=12),
    )
    record = AxisRecord(
        axis="sector", rule="sector_code", active="sector:122", provenance="explicit", entry=entry
    )

    held = build_part_scope(
        base=_base({"state": "value", "ref": "CRSPurposeCode122"}),
        entries=[],
        records={"sector": record},
        facts=_facts(),
        rules={"sector": sector_rule},
    )
    moved = build_part_scope(
        base=_base({"state": "value", "ref": "CRSPurposeCode110"}),
        entries=[],
        records={"sector": record},
        facts=_facts(),
        rules={"sector": sector_rule},
    )

    assert isinstance(held, PartScope)
    assert isinstance(moved, PartScope)
    assert [(c.active, c.provenance) for c in held.choices] == [("sector:122", "explicit")]
    assert held.entries == [entry]
    assert [(c.active, c.provenance) for c in moved.choices] == [("sector:110", "default")]
    assert moved.entries == []


def test_a_scope_build_scans_each_family_once_however_many_options_ask(monkeypatch):
    """The rules read the coverage index only through family scans (`ScopeFacts.family_values`),
    one per family and property set: the sector table's three options and the basis table's
    four ask more often than that, and the memo answers the rest, so the rows a build reads
    do not grow with its options."""
    asks: list[tuple[int, tuple[str, ...]]] = []
    scans: list[tuple[int, tuple[str, ...]]] = []
    scan = ScopeFacts.family_values

    def counted(self, family, properties):
        key = (id(family), properties)
        asks.append(key)
        if key not in self._scans:
            scans.append(key)
        return scan(self, family, properties)

    monkeypatch.setattr(ScopeFacts, "family_values", counted)

    built = build_part_scope(
        base=_base({"state": "set", "refs": list(_HEALTH)}),
        entries=[],
        records={},
        facts=_facts(),
        refuse=False,
    )

    assert isinstance(built, PartScope)
    assert [c.axis for c in built.choices] == ["sector", "measure_basis"]
    assert len(scans) == len(set(asks)) < len(asks)


@pytest.mark.parametrize(
    ("donor", "years"), [("country/DEU", [2019, 2017]), (_FRA, [2019, 2018, 2017])]
)
def test_a_closed_row_that_leaves_a_part_its_figures_counts_for_no_year_beside_its_own(
    monkeypatch, donor: str, years: list[int]
):
    """An operator closes the rows of a health variable that has data in 2018 alone. A part about
    2019 cannot show one, so it keeps its figures, and it counts no provider those rows alone
    have: 2018 is left out where they have Germany."""
    closed = _member_under("CRSPurposeCode122")
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            (closed, "crs", donor, _KEN, [2018]),
            *((dcid, "crs", _FRA, _KEN, [2017, 2018, 2019]) for dcid in _MEMBERS if dcid != closed),
        ],
        role_names=dict.fromkeys(_MEMBERS, names),
        facet_metadata={"crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD")},
    )
    part = ParsedPart(
        variable_text="health aid",
        entities=[ParsedEntity(text="Kenya", role_text="to")],
        time_text="2019",
    )
    with answering(AnswerProfile(counts_recent_parties=True)):
        spec = _resolve(ResolveRequest(input=ParsedInput(parts=[part])), "health aid")

    rows = [WithheldRows(version_id="cv_closed", stat_var=closed)]
    assert not can_have_one(spec.definition.identity, spec.resolved.served_variables, rows)
    assert spec.resolved.headline is not None
    assert spec.resolved.headline.recent_parties == {
        year: {"origin": 1, "destination": 1} for year in years
    }
