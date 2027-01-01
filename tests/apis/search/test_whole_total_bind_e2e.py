"""End-to-end tests for a side read as its whole population, each part as an outside client's
recorded `search` call sent it, with the recipient moved to Ethiopia.
"""

from __future__ import annotations

import copy
import dataclasses
import sys
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast

import pytest

import dfo_apis.search.models.terms.scope_window as scope_window_module
from dfo_apis.search.binding.binders.base import BindRequest, BindResult
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.whole_reading import YearsAsked, whole_reading
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import declared_datasets
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.departure import (
    role_ref,
)
from dfo_apis.search.models.request import ParsedInput, ParsedPart, RawTextInput, ResolveRequest
from dfo_apis.search.models.response import (
    CandidatesPart,
    DefinitePart,
    NoDataPart,
    Part,
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.models.spec.scope import (
    ChoiceOrigin,
    Entry,
    PartScope,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
    IdentityShapeSchema,
    IdentityWindowRange,
)
from dfo_apis.search.models.terms.scope_window import ScopeWindowSettings
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.retrieval.units.departures import OPERATIONS_NOT_RUN
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.axes.basis import BASIS_RULE, identity_basis_record
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A_BILATERAL
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from search.engine.entry import parsed as parsed_entry
from search.engine.region import (
    candidate_collapse,
    phase_answer,
    phase_election,
    phase_place_materialise,
    place_roles,
)
from search.engine.region import pipeline as pipeline_module
from search.engine.region import trailing as trailing_module
from search.engine.region.definition_request import DefinitionPayload, definition_named_groups
from search.engine.region.place_roles import group_request_names, query_role_axes
from search.engine.region.place_set import PlaceNode, PlaceSet
from search.engine.region.state import ResolveState
from search.engine.region.whole_totals import covers_unpublished
from tests.apis.search.support._alternate_replay import bound_slots
from tests.apis.search.support._binders import FixedBinder, ReplyBinder, elected_reply
from tests.apis.search.support._described import describe_request, edited_scope, roles_asked_as
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader, offline_resolve
from tests.apis.search.support._reading import entity
from tests.apis.search.test_aid_dataset_bind_e2e import (
    COMMITMENTS_MEMBER,
    CRS_MEMBER,
    DAC2A,
    DAC2A_MEMBER,
    IMPUTED_MEMBER,
    ScriptedLLM,
    arcs,
    source_catalogue,
)
from tests.data_tools.indexes.code_index.aid_identity import CRS_PROVENANCE, IMPUTED_PROVENANCE
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_DAC1 = "provenance/OECDDAC1"
_DAC2B = "provenance/OECDDAC2B"
_IDS = "provenance/WorldBankInternationalDebtStatistics"
ETH = "country/ETH"
FRA = "country/FRA"
DEU = "country/DEU"
IND = "country/IND"
_KOR = "country/KOR"
_TUR = "country/TUR"
OFFICIAL = "DACOfficialDonors"
PRIVATE = "DACPrivateDonors"
_OFFICIAL_LABEL = "official donors (DAC)"
ALL_RECIPIENTS = "DACAllRecipients"
_DEVELOPING = "DACDevelopingCountries"
VARIABLE = "official development assistance"


CRS_ONLY = (CRS_MEMBER,)
"""A recipient question whose binder elects the CRS beside DAC2a moves to DAC2a
(`phase_rank_bind._house_dataset_step`), so a test of the CRS reading offers it alone.
"""


def whole_total_graph(
    *,
    crs_first: bool = False,
    variable: str = VARIABLE,
    members: tuple[str, ...] | None = None,
) -> FakeGraph:
    if members is None:
        members = (CRS_MEMBER, DAC2A_MEMBER) if crs_first else (DAC2A_MEMBER, CRS_MEMBER)
    return FakeGraph(
        nodes={
            ETH: {"label": "Ethiopia", "type": "Country"},
            FRA: {"label": "France", "type": "Country"},
            DEU: {"label": "Germany", "type": "Country"},
            IND: {"label": "India", "type": "Country"},
            _KOR: {"label": "Korea", "type": "Country"},
            _TUR: {"label": "Turkey", "type": "Country"},
            **{
                dcid: {"label": dcid, "type": "Organization"}
                for dcid in (OFFICIAL, PRIVATE, ALL_RECIPIENTS, _DEVELOPING)
            },
            DAC2A: {"label": "OECD DAC2a"},
            _DAC1: {"label": "OECD DAC1"},
            CRS_PROVENANCE: {"label": "OECD Creditor Reporting System (CRS)"},
            IMPUTED_PROVENANCE: {"label": "ONE Imputed Multilateral Sectors"},
            **{
                dcid: {"label": dcid, "type": "StatisticalVariable", "arcs": arcs(dcid)}
                for dcid in members
            },
        },
        detect={
            variable: {
                "svs": list(members),
                "cosine_scores": [0.9 - 0.05 * rank for rank in range(len(members))],
            }
        },
        resolve={
            "Ethiopia": ETH,
            "France": FRA,
            "Germany": DEU,
            "India": IND,
            "Korea": _KOR,
            "Turkey": _TUR,
        },
        obs={},
    )


def coverage(
    monkeypatch: pytest.MonkeyPatch,
    *,
    official: bool = True,
    private: bool = True,
    years: tuple[int, ...] = (2019, 2020, 2021),
    total_years: tuple[int, ...] | None = None,
) -> None:
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    span = list(years)
    totals = span if total_years is None else list(total_years)
    patch_coverage(
        monkeypatch,
        [
            *([(DAC2A_MEMBER, "dac2a", OFFICIAL, ETH, totals)] if official else []),
            *([(DAC2A_MEMBER, "dac2a", PRIVATE, ETH, totals)] if private else []),
            (DAC2A_MEMBER, "dac2a", FRA, ETH, span),
            (DAC2A_MEMBER, "dac2a", FRA, ALL_RECIPIENTS, span),
            (CRS_MEMBER, "crs", FRA, ETH, span),
        ],
        role_names=dict.fromkeys((DAC2A_MEMBER, CRS_MEMBER), names),
        facet_metadata={
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
        },
    )


def parsed(part: dict[str, Any]) -> ResolveRequest:
    wire: dict[str, Any] = {"variable_text": part["variable"]}
    if "entities" in part:
        wire["entities"] = [
            {
                "text": entity["text"],
                **({"role_text": entity["role"]} if "role" in entity else {}),
                **({"members": entity["members"]} if "members" in entity else {}),
            }
            for entity in part["entities"]
        ]
    if "time" in part:
        wire["time_text"] = part["time"]
    for key in ("open_roles", "operations", "sources"):
        if key in part:
            wire[key] = part[key]
    return ResolveRequest(input=ParsedInput(parts=[ParsedPart.model_validate(wire)]))


def _resolve(
    part: dict[str, Any], *, drafted: tuple[SlotBindingDraft, ...] = (), **graph: Any
) -> ResolveResponse:
    return offline_resolve(
        parsed(part),
        graph=whole_total_graph(variable=part["variable"], **graph),
        llm=ScriptedLLM(part["variable"], drafted=drafted),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )


def _spec(response: ResolveResponse) -> Spec:
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part.spec


def _part(response: ResolveResponse) -> DefinitePart:
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


def _whole_read(part: DefinitePart) -> tuple[str, str | None] | None:
    found = [
        (departure.binding_ref, departure.asked)
        for departure in part.departures
        if departure.code == "whole_total_read"
    ]
    assert len(found) <= 1, found
    return found[0] if found else None


def _available(part: DefinitePart) -> list[dict[str, Any] | None]:
    return [warning.params for warning in part.warnings if warning.code == "whole_total_available"]


def _under_total_oda(spec: Spec) -> DefinitePart:
    """The answer to a describe of `spec`'s identity edited to `provider:contributions`,
    DAC2a's aid type 206 read bare, which counts the core contributions the bilateral reading
    leaves out."""
    switch = Entry(
        axis="provider",
        option_id="provider:contributions",
        provenance="explicit",
        origin=ChoiceOrigin(choice_id=f"{spec.spec_id}:provider"),
    )
    edited = edited_scope(spec.definition.identity, [switch])
    assert isinstance(edited, PartScope), edited
    return _described(edited.compiled.identity)


def _described(identity: BaseIdentity) -> DefinitePart:
    return _part(
        offline_resolve(
            describe_request(identity),
            graph=whole_total_graph(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )
    )


def _origin(spec: Spec) -> list[str] | None:
    return spec.definition.identity.entities.get("origin")


def _group(spec: Spec, role: str) -> dict[str, Any] | None:
    groups = spec.resolved.entity_groups or {}
    group = groups.get(role)
    return None if group is None else group.model_dump(mode="json", exclude_none=True)


TO_ETHIOPIA = {"role": "to", "text": "Ethiopia"}
FROM_FRANCE = {"role": "from", "text": "France"}
# DAC2a's private donors are not members of its ODA donor side.
_OFFICIAL_GROUP = {
    "label": "official donors (DAC)",
    "side_classes": ["official", "residual"],
    "total": OFFICIAL,
    "whole_of": ["official"],
}
_CRS_NAMED = [{"ref": CRS_PROVENANCE}]
# Both DAC2a and DAC2b publish IDA, a multilateral, as a donor in the fixture index.
_OFFICIAL_SERVED = {**_OFFICIAL_GROUP, "holds_multilaterals": True}


@pytest.mark.parametrize(
    ("part", "asked"),
    [
        pytest.param(
            {"entities": [TO_ETHIOPIA], "time": "2021", "variable": VARIABLE},
            None,
            id="no-donor-named",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA, {"role": "from", "text": "official donors"}],
                "time": "2021",
                "variable": VARIABLE,
            },
            "official donors",
            id="official-donors-named",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA, {"role": "from", "text": "All Donors, Total"}],
                "time": "2021",
                "variable": VARIABLE,
            },
            "All Donors, Total",
            id="all-donors-total-named",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA, {"role": "from", "text": "Official Donors, Total"}],
                "time": "2021",
                "variable": VARIABLE,
            },
            "Official Donors, Total",
            id="the-totals-label-named",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA],
                "operations": [{"phrase": "total aid from all donors", "verb": "aggregate"}],
                "time": "2021",
                "variable": VARIABLE,
            },
            None,
            id="aggregate-over-no-axis",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA],
                "operations": [{"phrase": "total from all donors", "verb": "report"}],
                "time": "2021",
                "variable": VARIABLE,
            },
            None,
            id="report-over-no-axis",
        ),
    ],
)
def test_a_totalled_or_whole_named_donor_side_binds_the_official_donors_total(
    monkeypatch: pytest.MonkeyPatch, part: dict[str, Any], asked: str | None
):
    coverage(monkeypatch)

    answer = _part(_resolve(part))

    spec = answer.spec
    assert _origin(spec) == [OFFICIAL]
    assert spec.definition.identity.entities["destination"] == [ETH]
    assert spec.definition.identity.open_roles is None
    assert _group(spec, "origin") == _OFFICIAL_SERVED
    assert _whole_read(answer) == ("origin:", asked)
    assert [
        departure.asked
        for departure in answer.departures
        if departure.code == "operation_not_applied"
    ] == [op["phrase"] for op in part.get("operations", ()) if op["verb"] in OPERATIONS_NOT_RUN]
    assert _available(answer) == []


@pytest.mark.parametrize(
    "part",
    [
        pytest.param(
            {
                "entities": [TO_ETHIOPIA],
                "open_roles": ["donor"],
                "time": "2021",
                "variable": VARIABLE,
            },
            id="open-donors",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA],
                "open_roles": ["from"],
                "time": "2021",
                "variable": VARIABLE,
            },
            id="open-from",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA],
                "open_roles": ["donor"],
                "operations": [{"over": "origin", "phrase": "top five donors", "verb": "rank"}],
                "time": "2021",
                "variable": VARIABLE,
            },
            id="donors-ranked",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA],
                "operations": [{"over": "origin", "phrase": "top five donors", "verb": "rank"}],
                "time": "2021",
                "variable": VARIABLE,
            },
            id="donors-ranked-without-open-roles",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA],
                "open_roles": ["donor"],
                "operations": [{"over": "origin", "phrase": "how many donors", "verb": "report"}],
                "time": "2021",
                "variable": VARIABLE,
            },
            id="donors-counted-in-a-report",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA],
                "open_roles": ["donor"],
                "operations": [
                    {"over": "origin", "phrase": "share of each donor", "verb": "share_of"}
                ],
                "time": "2021",
                "variable": VARIABLE,
            },
            id="donors-shared",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA],
                "open_roles": ["donor"],
                "operations": [
                    {"over": "origin", "phrase": "from all donors", "verb": "aggregate"}
                ],
                "time": "2021",
                "variable": VARIABLE,
            },
            id="open-donors-summed",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA],
                "open_roles": ["donor"],
                "operations": [
                    {
                        "over": "origin",
                        "phrase": "sum aid from donors giving more than 100 million",
                        "verb": "aggregate",
                    }
                ],
                "time": "2021",
                "variable": VARIABLE,
            },
            id="open-donors-summed-over-a-threshold",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA],
                "open_roles": ["donor"],
                "operations": [
                    {
                        "over": "origin",
                        "phrase": "number of donors giving more than 100 million",
                        "verb": "aggregate",
                    }
                ],
                "time": "2021",
                "variable": VARIABLE,
            },
            id="open-donors-counted",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA],
                "operations": [
                    {"over": "origin", "phrase": "total from all donors", "verb": "aggregate"}
                ],
                "time": "2021",
                "variable": VARIABLE,
            },
            id="donors-summed-without-open-roles",
        ),
    ],
)
def test_a_listed_donor_side_keeps_its_members(
    monkeypatch: pytest.MonkeyPatch, part: dict[str, Any]
):
    coverage(monkeypatch)

    answer = _part(_resolve(part))

    spec = answer.spec
    assert _origin(spec) is None
    assert spec.definition.identity.open_roles == ["origin"]
    assert _group(spec, "origin") is None
    assert _whole_read(answer) is None
    assert _available(answer) == [
        {"total": OFFICIAL, "total_label": "official donors (DAC)", "whole_of": "official"}
    ]
    assert "official_donors_read" in [departure.code for departure in answer.departures]
    over_donors = [
        op["phrase"]
        for op in part.get("operations", ())
        if op["over"] == "origin" and op["verb"] in OPERATIONS_NOT_RUN
    ]
    assert [
        departure.asked
        for departure in answer.departures
        if departure.code == "operation_not_applied"
    ] == over_donors


def test_official_donors_read_the_official_total_where_the_crs_holds_private_donors(
    monkeypatch: pytest.MonkeyPatch,
):
    """The CRS publishes no official donors' total and has private donors too, so its sum over every
    donor cannot stand in for it.
    """
    coverage(monkeypatch)
    named = {
        "entities": [TO_ETHIOPIA, {"role": "from", "text": "official donors"}],
        "time": "2021",
        "variable": VARIABLE,
    }

    answer = _part(_resolve(named, crs_first=True))

    spec = answer.spec
    assert [source.ref for source in spec.resolved.trace.resolved_sources] == [DAC2A]
    assert _origin(spec) == [OFFICIAL]
    assert _group(spec, "origin") == _OFFICIAL_SERVED
    assert _whole_read(answer) == ("origin:", "official donors")


@pytest.mark.parametrize("text", ["all donors including private", "all donors", "every donor"])
def test_all_donors_binds_the_official_donors_total_on_oda(
    monkeypatch: pytest.MonkeyPatch, text: str
):
    """Each phrase of the whole total set of official and private donors binds the official
    donors' total on DAC2a's ODA, whose donor side holds no private donor, and the role
    carries the official donors' population. The part departs `whole_total_read` and
    `official_donors_read` in the request's words."""
    coverage(monkeypatch)
    part = {
        "entities": [TO_ETHIOPIA, {"role": "from", "text": text}],
        "time": "2021",
        "variable": VARIABLE,
    }

    response = _resolve(part)

    spec = _spec(response)
    assert _origin(spec) == [OFFICIAL]
    assert _group(spec, "origin") == _OFFICIAL_SERVED
    assert [(departure.code, departure.asked) for departure in response.parts[0].departures] == [
        ("whole_total_read", text),
        ("official_donors_read", text),
    ]
    assert [(e.text, e.refs) for e in response.parts[0].entity_refs] == [
        ("Ethiopia", [ETH]),
        (text, [OFFICIAL]),
    ]


# The CRS's ODA donor side has no private donor, so the text names none.
_CRS_DONORS_COVERED = (
    "OECD Creditor Reporting System (CRS) publishes no total of every donor, so this covers "
    "every donor it holds with data."
)


@pytest.mark.parametrize(
    ("part", "side", "text"),
    [
        pytest.param(
            {
                "entities": [TO_ETHIOPIA, {"role": "from", "text": "all donors"}],
                "time": "2021",
                "variable": VARIABLE,
            },
            "origin",
            f"You asked for all donors. {_CRS_DONORS_COVERED}",
            id="all-donors-crs-first",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA, {"role": "from", "text": "all donors"}],
                "sources": _CRS_NAMED,
                "time": "2021",
                "variable": VARIABLE,
            },
            "origin",
            f"You asked for all donors. {_CRS_DONORS_COVERED}",
            id="all-donors-crs-named",
        ),
        pytest.param(
            {
                "entities": [
                    TO_ETHIOPIA,
                    {"role": "from", "text": "all donors including private"},
                ],
                "time": "2021",
                "variable": VARIABLE,
            },
            "origin",
            f"You asked for all donors including private. {_CRS_DONORS_COVERED}",
            id="all-donors-including-private-crs-first",
        ),
        pytest.param(
            {
                "entities": [FROM_FRANCE, {"role": "to", "text": "all recipients"}],
                "sources": _CRS_NAMED,
                "time": "2021",
                "variable": VARIABLE,
            },
            "destination",
            "You asked for all recipients. OECD Creditor Reporting System (CRS) publishes no "
            "total of every recipient, so this covers every recipient it holds with data, which "
            "includes aid not allocated to a country.",
            id="all-recipients-crs-named",
        ),
        *(
            pytest.param(
                {
                    "entities": [FROM_FRANCE, {"role": "to", "text": text}],
                    "sources": _CRS_NAMED,
                    "time": "2021",
                    "variable": VARIABLE,
                },
                "destination",
                f"You asked for {text}. OECD Creditor Reporting System (CRS) publishes no "
                "total of every recipient, so this covers every recipient it holds with data, "
                "which includes aid not allocated to a country.",
                id=f"{text}-crs-named",
            )
            for text in (
                "Total Recipients",
                "developing countries",
                "all developing countries",
                "Developing Countries, Total",
            )
        ),
    ],
)
def test_a_population_covering_its_side_on_the_crs_reads_as_every_party_it_holds(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    part: dict[str, Any],
    side: str,
    text: str,
):
    if "sources" in part:
        request.getfixturevalue(source_catalogue.__name__)
    coverage(monkeypatch)

    answer = _part(_resolve(part, members=CRS_ONLY))

    spec = answer.spec
    assert [source.ref for source in spec.resolved.trace.resolved_sources] == [CRS_PROVENANCE]
    assert spec.definition.identity.entities.get(side) is None
    assert _group(spec, side) is None
    assert [
        (departure.binding_ref, departure.text)
        for departure in answer.departures
        if departure.code == "whole_total_unpublished"
    ] == [(role_ref(side), text)]
    noun = "provider" if side == "origin" else "recipient"
    assert not [
        warning
        for warning in answer.warnings
        if warning.code == "role_scope_defaulted"
        and warning.message.startswith(f"no {noun} was named")
    ]


def _crs_and_imputed_answer(monkeypatch: pytest.MonkeyPatch, text: str) -> Any:
    """ "Education" names a sector only the imputed table breaks down, so a part naming no source
    keeps the opt-in shape (`_without_unasked_opt_in`).
    """
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            (COMMITMENTS_MEMBER, "crs", FRA, ETH, [2021]),
            (IMPUTED_MEMBER, "imputed", FRA, ETH, [2021]),
        ],
        role_names=dict.fromkeys((COMMITMENTS_MEMBER, IMPUTED_MEMBER), names),
        facet_metadata={
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
            "imputed": FacetMetadata(provenance_id=IMPUTED_PROVENANCE, unit="USD"),
        },
    )
    part = {
        "entities": [TO_ETHIOPIA, {"role": "from", "text": text}],
        "time": "2021",
        "variable": "education aid",
    }
    (answer,) = offline_resolve(
        parsed(part),
        graph=whole_total_graph(
            members=(COMMITMENTS_MEMBER, IMPUTED_MEMBER), variable="education aid"
        ),
        llm=ScriptedLLM("education aid", also_plausible=[1]),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        binder=ReplyBinder(),
    ).parts
    return answer


def _no_donor_named_warnings(answer: Any) -> list[Any]:
    return [
        warning
        for warning in answer.warnings
        if warning.code == "role_scope_defaulted"
        and warning.message.startswith("No provider was named")
    ]


def test_a_population_covering_its_side_states_so_beside_each_reading_of_a_candidate_set(
    monkeypatch: pytest.MonkeyPatch,
):
    """Neither the CRS nor the imputed multilateral dataset publishes a donor total, and
    "all donors" covers both datasets' donors, so each reading of the candidate set leaves
    its donor side unnamed. The set departs `whole_total_unpublished` once for each dataset
    its readings come from, and warns no `role_scope_defaulted` that no donor was named."""
    answer = _crs_and_imputed_answer(monkeypatch, "all donors")

    assert isinstance(answer, CandidatesPart), answer
    assert [
        departure.text
        for departure in answer.departures
        if departure.code == "whole_total_unpublished"
    ] == [
        f"You asked for all donors. {_CRS_DONORS_COVERED}",
        "You asked for all donors. ONE Imputed Multilateral Sectors publishes no total "
        "of every donor, so this covers every donor it holds with data.",
    ]
    assert _no_donor_named_warnings(answer) == []


def test_official_donors_on_oda_leave_each_reading_s_donor_side_unnamed(
    monkeypatch: pytest.MonkeyPatch,
):
    answer = _crs_and_imputed_answer(monkeypatch, "official donors")

    assert isinstance(answer, CandidatesPart), answer
    assert [
        (departure.binding_ref, departure.asked, departure.text)
        for departure in answer.departures
        if departure.code == "whole_total_unpublished"
    ] == [
        ("origin:", "official donors", f"You asked for official donors. {_CRS_DONORS_COVERED}"),
        (
            "origin:",
            "official donors",
            "You asked for official donors. ONE Imputed Multilateral Sectors publishes no total "
            "of every donor, so this covers every donor it holds with data.",
        ),
    ]
    assert _no_donor_named_warnings(answer) == []


def test_an_alternate_match_states_the_total_its_reading_lists_beside(
    monkeypatch: pytest.MonkeyPatch,
):
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            (DAC2A_MEMBER, "dac2a", OFFICIAL, ETH, [2021]),
            (DAC2A_MEMBER, "dac2a", FRA, ETH, [2021]),
        ],
        role_names=dict.fromkeys((COMMITMENTS_MEMBER, DAC2A_MEMBER), names),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD")},
    )
    part = {"entities": [TO_ETHIOPIA], "open_roles": ["donor"], "time": "2021", "variable": "aid"}

    response = offline_resolve(
        parsed(part),
        graph=whole_total_graph(members=(COMMITMENTS_MEMBER, DAC2A_MEMBER), variable="aid"),
        llm=ScriptedLLM("aid", also_plausible=[1]),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        binder=ReplyBinder(),
    )

    assert isinstance(response, Resolution), response
    (answer,) = response.parts
    assert isinstance(answer, NoDataPart), answer
    assert answer.no_data.gate == "only_alternate_has_data"
    match = answer.no_data.alternate_match
    assert match is not None
    assert match.definition.identity.entities == {"destination": [ETH]}
    assert (match.definition.identity.facets or {})["provenance"] == IdentityBindingValue(
        ref=DAC2A_BILATERAL
    )
    assert [
        (warning.spec_id, warning.params)
        for warning in answer.warnings
        if warning.code == "whole_total_available"
    ] == [
        (
            match.spec_id,
            {"total": OFFICIAL, "total_label": "official donors (DAC)", "whole_of": "official"},
        )
    ]
    assert [w.message for w in answer.warnings if w.code == "whole_total_available"] == [
        'The source also publishes a total for all official donors, "official donors (DAC)". '
        "Adding up the listed donors gives a different figure."
    ]


_BLOOMBERG = "BloombergPhilanthropies"


def test_oda_from_a_named_private_foundation_has_no_data_and_says_why(
    monkeypatch: pytest.MonkeyPatch,
):
    """The index drops a private foundation's publication because ODA counts official finance."""
    original = whole_total_graph

    def graph(**kwargs: Any) -> FakeGraph:
        held = original(**kwargs)
        held._nodes[_BLOOMBERG] = {"label": "Bloomberg Philanthropies", "type": "Organization"}
        return held

    monkeypatch.setattr(sys.modules[__name__], "whole_total_graph", graph)
    coverage(monkeypatch, private=False)

    (answer,) = _resolve(
        {
            "entities": [TO_ETHIOPIA, {"role": "from", "text": "Bloomberg Philanthropies"}],
            "time": "2021",
            "variable": VARIABLE,
        }
    ).parts

    assert isinstance(answer, NoDataPart), answer
    assert answer.no_data.reason == "no_observations"
    match = answer.no_data.flagged_match
    assert match is not None
    assert _origin(match) == [_BLOOMBERG]
    assert [(d.code, d.asked, d.shown) for d in answer.departures] == [
        ("official_donors_read", "Bloomberg Philanthropies", "OECD DAC2a")
    ]


def test_a_donor_named_alone_binds_no_whole_total(monkeypatch: pytest.MonkeyPatch):
    """ "Private donors" names the private donors' total, which holds private donors alone,
    as a party: it binds as named and carries no whole population. ODA counts official
    finance, so DAC2a holds no ODA from it: the part has no data and departs
    `official_donors_read` naming the total."""
    coverage(monkeypatch)
    part = {
        "entities": [TO_ETHIOPIA, {"role": "from", "text": "private donors"}],
        "time": "2021",
        "variable": VARIABLE,
    }

    (answer,) = _resolve(part).parts

    assert isinstance(answer, NoDataPart), answer
    assert answer.no_data.reason == "no_observations"
    match = answer.no_data.flagged_match
    assert match is not None
    assert _origin(match) == [PRIVATE]
    assert _group(match, "origin") is None
    assert [(d.code, d.asked) for d in answer.departures] == [
        ("official_donors_read", "private donors (DAC)")
    ]


@pytest.mark.parametrize(
    "part",
    [
        pytest.param(
            {"entities": [TO_ETHIOPIA], "time": "2021", "variable": VARIABLE},
            id="no-donor-named",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA],
                "open_roles": ["donor"],
                "time": "2021",
                "variable": VARIABLE,
            },
            id="open-donors",
        ),
    ],
)
def test_a_total_holding_no_series_leaves_the_side_to_its_parties(
    monkeypatch: pytest.MonkeyPatch, part: dict[str, Any]
):
    coverage(monkeypatch, official=False)

    answer = _part(_resolve(part))

    spec = answer.spec
    assert [source.ref for source in spec.resolved.trace.resolved_sources] == [DAC2A]
    assert _origin(spec) is None
    assert _group(spec, "origin") is None
    assert _available(answer) == []


@pytest.mark.parametrize(
    ("total_years", "time", "listed", "text"),
    [
        pytest.param(
            (2019, 2020),
            "2021",
            True,
            "You asked for 2021. The source's total for every official donor ends in 2020,"
            " so this covers each donor with data.",
            id="after-the-total-where-donors-hold-it",
        ),
        pytest.param(
            (2019, 2020),
            "2030",
            False,
            "You asked for 2030. The data covers only 2019 to 2020.",
            id="after-every-series",
        ),
        pytest.param(
            (2019, 2020),
            "2010",
            False,
            "You asked for 2010. The data covers only 2019 to 2020.",
            id="before-every-series",
        ),
        pytest.param(
            (2019, 2020),
            "2021 to 2022",
            True,
            "You asked for 2021 to 2022. The source's total for every official donor ends in"
            " 2020, so this covers each donor with data and shows 2021.",
            id="after-the-total-and-past-the-donors",
        ),
        pytest.param(
            (2019, 2021),
            "2020",
            True,
            "You asked for 2020. The source's total for every official donor holds no figure"
            " for that year, so this covers each donor with data.",
            id="in-a-gap-of-the-total",
        ),
        pytest.param(
            (2018, 2021),
            "2019 to 2020",
            True,
            "You asked for 2019 to 2020. The source's total for every official donor holds no"
            " figure for those years, so this covers each donor with data.",
            id="a-range-in-a-gap-of-the-total",
        ),
    ],
)
def test_a_total_missing_the_years_asked_states_its_years(
    monkeypatch: pytest.MonkeyPatch,
    total_years: tuple[int, ...],
    time: str,
    listed: bool,
    text: str,
):
    coverage(monkeypatch, total_years=total_years)

    (answer,) = _resolve({"entities": [TO_ETHIOPIA], "time": time, "variable": VARIABLE}).parts

    (year,) = [d for d in answer.departures if d.code == "year_unavailable"]
    assert year.asked == time
    assert year.text == text
    if listed:
        assert isinstance(answer, DefinitePart), answer
        assert _origin(answer.spec) is None
    else:
        assert isinstance(answer, NoDataPart), answer


def test_a_named_whole_population_holding_no_series_reads_the_crs_official_donors(
    monkeypatch: pytest.MonkeyPatch,
):
    coverage(monkeypatch, official=False)
    part = {
        "entities": [TO_ETHIOPIA, {"role": "from", "text": "official donors"}],
        "time": "2021",
        "variable": VARIABLE,
    }

    answer = _part(_resolve(part))

    spec = answer.spec
    assert [source.ref for source in spec.resolved.trace.resolved_sources] == [CRS_PROVENANCE]
    assert spec.definition.identity.entities == {"destination": [ETH]}
    assert [(d.code, d.asked) for d in answer.departures] == [
        ("whole_total_unpublished", "official donors")
    ]


_LISTED_OFFICIAL = {"role": "from", "text": "official donors", "members": True}


@pytest.mark.parametrize(
    ("text", "asked", "donors"),
    [
        pytest.param("official donors", {}, FROM_FRANCE, id="official-donors"),
        pytest.param("all donors", {}, FROM_FRANCE, id="all-donors"),
        pytest.param("Official Donors, Total", {}, FROM_FRANCE, id="official-donors-total"),
        pytest.param(
            "official donors", {"members": True}, FROM_FRANCE, id="official-donors-listed"
        ),
        pytest.param("all donors", {"members": True}, FROM_FRANCE, id="all-donors-listed"),
        pytest.param(
            "official donors",
            {"operations": [{"over": "origin", "phrase": "number of donors", "verb": "aggregate"}]},
            FROM_FRANCE,
            id="official-donors-counted",
        ),
        pytest.param(
            "all donors", {}, _LISTED_OFFICIAL, id="all-donors-beside-unlisted-official-donors"
        ),
        pytest.param(
            "all donors",
            {"members": True},
            _LISTED_OFFICIAL,
            id="all-donors-listed-beside-unlisted-official-donors",
        ),
    ],
)
def test_a_whole_population_directed_to_the_other_side_refuses(
    monkeypatch: pytest.MonkeyPatch, text: str, asked: dict[str, Any], donors: dict[str, Any]
):
    """A donor population the request directs to the recipient side ("from France to
    official donors") names parties the code index publishes on the donor side alone, so
    the part refuses `role_incompatible`, and binds neither the population beside France on
    the donor side nor leaves the recipient side unnamed. It refuses so however it is
    asked: posted with `members: true`, or under an operation over the donors, it lists no
    donor side in its place. The conflict is the request's own, so it refuses so before any
    shape is pruned, beside "official donors" posted with `members: true`, which no DAC2a or
    CRS shape lists. The refusal names the text, and only it."""
    coverage(monkeypatch)
    recipients = {"role": "to", "text": text, "members": asked.get("members", False)}
    part = {
        "entities": [donors, recipients],
        "time": "2021",
        "variable": VARIABLE,
        **{key: value for key, value in asked.items() if key != "members"},
    }

    (answer,) = _resolve(part).parts

    assert isinstance(answer, NoDataPart)
    assert answer.no_data.reason == "role_incompatible"
    assert answer.no_data.entity_terms == [text]
    assert answer.no_data.message == (
        f'No data for "{VARIABLE}" as a flow to or from any place named in this query. '
        f'"{text}" names providers, so it cannot be the receiving side of this flow.'
    )


def test_a_total_holding_series_only_for_another_aid_type_leaves_the_side_to_its_parties(
    monkeypatch: pytest.MonkeyPatch,
):
    aid_type = "dac2aAidType"
    bound = DAC2A_MEMBER.split("AidType")[1].split("_")[0]
    other = DAC2A_MEMBER.replace(f"AidType{bound}_", "AidType207_")
    assert other != DAC2A_MEMBER and bound != "207"
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            (other, "dac2a", OFFICIAL, ETH, [2021]),
            (DAC2A_MEMBER, "dac2a", FRA, ETH, [2021]),
            (CRS_MEMBER, "crs", FRA, ETH, [2021]),
        ],
        role_names=dict.fromkeys((other, DAC2A_MEMBER, CRS_MEMBER), names),
        facet_metadata={
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
        },
    )
    drafted = (
        SlotBindingDraft(
            axis="how",
            property_dcid=aid_type,
            kind="value",
            value_dcids=[f"DAC2aAidType{bound}"],
        ),
    )

    answer = _part(
        _resolve(
            {"entities": [TO_ETHIOPIA], "time": "2021", "variable": VARIABLE},
            drafted=drafted,
        )
    )

    assert _origin(answer.spec) is None
    assert _group(answer.spec, "origin") is None
    assert _whole_read(answer) is None
    assert _available(answer) == []


def test_a_declared_default_settles_the_bindings_before_the_places_bind(
    monkeypatch: pytest.MonkeyPatch,
):
    bound = DAC2A_MEMBER.split("AidType")[1].split("_")[0]
    other = DAC2A_MEMBER.replace(f"AidType{bound}_", "AidType207_")
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            (other, "dac2a", OFFICIAL, ETH, [2021]),
            (DAC2A_MEMBER, "dac2a", FRA, ETH, [2021]),
            (CRS_MEMBER, "crs", FRA, ETH, [2021]),
        ],
        role_names=dict.fromkeys((other, DAC2A_MEMBER, CRS_MEMBER), names),
        facet_metadata={
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
        },
    )

    left_open = SlotBindingDraft(
        axis="how", property_dcid="dac2aAidType", kind="unbound", value_dcids=[]
    )
    pinned_under: list[frozenset[str]] = []
    pin = phase_election.canonical_pin_bindings

    def recording_pin(shape: Any, bindings: Any, role_keys: Any) -> Any:
        pinned_under.append(role_keys.bound)
        return pin(shape, bindings, role_keys)

    monkeypatch.setattr(phase_election, "canonical_pin_bindings", recording_pin)

    answer = _part(
        _resolve(
            {"entities": [TO_ETHIOPIA], "time": "2021", "variable": "aid"},
            drafted=(left_open,),
        )
    )

    assert _origin(answer.spec) is None
    assert _whole_read(answer) is None
    assert pinned_under[:2] == [frozenset({"origin", "destination"}), frozenset({"destination"})]


def _never_offered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(place_roles, "whole_reading", lambda *_args, **_kwargs: None)


def test_a_total_the_measure_vote_leaves_without_series_settles_as_never_offered(
    monkeypatch: pytest.MonkeyPatch,
):
    net = DAC2A_MEMBER.replace("_Gross_", "_Net_")
    assert net != DAC2A_MEMBER
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            (DAC2A_MEMBER, "dac2a", OFFICIAL, ETH, [2021]),
            (net, "dac2a", FRA, ETH, [2021]),
            (CRS_MEMBER, "crs", FRA, ETH, [2021]),
        ],
        role_names=dict.fromkeys((net, DAC2A_MEMBER, CRS_MEMBER), names),
        facet_metadata={
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
        },
    )
    pinned_under: list[frozenset[str]] = []
    pin = phase_election.canonical_pin_bindings

    def recording_pin(shape: Any, bindings: Any, role_keys: Any) -> Any:
        # The guard settles the CRS alternate too.
        if DAC2A_MEMBER in (shape.sv_arc_facts or {}):
            pinned_under.append(role_keys.bound)
        return pin(shape, bindings, role_keys)

    monkeypatch.setattr(phase_election, "canonical_pin_bindings", recording_pin)
    part = {"entities": [TO_ETHIOPIA], "time": "2021", "variable": VARIABLE}

    members = (DAC2A_MEMBER, net, CRS_MEMBER)

    answer = _part(_resolve(part, members=members))
    settled_under = list(pinned_under)
    _never_offered(monkeypatch)
    unoffered = _part(_resolve(part, members=members))

    assert _origin(answer.spec) is None
    assert _whole_read(answer) is None
    assert {slot.property: slot.binding for slot in answer.spec.definition.identity.slots}[
        "nettingBasis"
    ].model_dump() == {"state": "value", "ref": "Net"}
    assert settled_under == [frozenset({"origin", "destination"}), frozenset({"destination"})]
    assert answer.spec.model_dump(mode="json") == unoffered.spec.model_dump(mode="json")
    assert [w.code for w in answer.warnings] == [w.code for w in unoffered.warnings]


def test_the_election_names_its_dataset_from_the_named_places_alone(
    monkeypatch: pytest.MonkeyPatch,
):
    coverage(monkeypatch)
    read_under: list[frozenset[str]] = []
    name = phase_election._name_served_dataset

    def recording_name(*args: Any) -> Any:
        read_under.append(args[-1]().bound)
        return name(*args)

    monkeypatch.setattr(phase_election, "_name_served_dataset", recording_name)

    answer = _part(_resolve({"entities": [TO_ETHIOPIA], "time": "2021", "variable": VARIABLE}))

    assert _origin(answer.spec) == [OFFICIAL]
    assert read_under[0] == frozenset({"destination"})


def field_copies(state: ResolveState) -> dict[str, Any]:
    copies: dict[str, Any] = {}
    for item in dataclasses.fields(state):
        value = getattr(state, item.name)
        try:
            by_value = type(value).__eq__ is not object.__eq__
            copies[item.name] = copy.deepcopy(value) if by_value else value
        except (TypeError, copy.Error):
            copies[item.name] = value
    return copies


def test_settling_the_elected_shape_writes_nothing_to_the_state(
    monkeypatch: pytest.MonkeyPatch,
):
    """The election's binding pipeline reads the part's state and writes nothing to it
    (`settle_shape`), on a part whose places bind the official donors' total once binding
    repair settles them. Every field holds what it held before, save the held codes read
    once per shape (`ResolveState.held_codes_of`), and installing the result answers as the
    election does."""
    coverage(monkeypatch)
    changed: list[set[str]] = []

    async def settle(state: ResolveState) -> Any:
        state.pre_election = state.fork()
        await phase_election.read_held_families(state.capped_shapes)
        phase_election._elect(state)
        before = field_copies(state)
        settled = phase_election.settle_shape(
            state,
            state.shape_draft,
            state.bind_result.bindings,
            phase_election._place_binder(state),
        )
        after = field_copies(state)
        changed.append({name for name in before if before[name] != after[name]})
        assert settled.repair is not None
        assert isinstance(settled.repair.place_roles, place_roles.PlaceAssignment)
        assert settled.repair.place_roles.whole is not None
        return phase_election._install(state, settled)

    monkeypatch.setattr(
        pipeline_module,
        "_PHASES",
        tuple(
            settle if phase is phase_election._phase_settle else phase
            for phase in pipeline_module._PHASES
        ),
    )

    answer = _part(_resolve({"entities": [TO_ETHIOPIA], "time": "2021", "variable": VARIABLE}))

    (fields,) = changed
    assert fields <= {"shape_held_codes"}
    assert _origin(answer.spec) == [OFFICIAL]


@pytest.mark.parametrize(
    ("official", "origin"),
    [
        pytest.param(True, [OFFICIAL], id="total-held"),
        pytest.param(False, None, id="no-total-series"),
    ],
)
def test_a_place_named_without_a_direction_reads_the_total_its_direction_leaves(
    monkeypatch: pytest.MonkeyPatch, official: bool, origin: list[str] | None
):
    coverage(monkeypatch, official=official)

    answer = _part(
        _resolve({"entities": [{"text": "Ethiopia"}], "time": "2021", "variable": VARIABLE})
    )

    spec = answer.spec
    assert spec.definition.identity.entities["destination"] == [ETH]
    assert _origin(spec) == origin
    assert "direction_inferred" in [departure.code for departure in answer.departures]
    assert (_whole_read(answer) is not None) == official


_DAC2A_NET = DAC2A_MEMBER.replace("_Gross_", "_Net_")
DAC1_ODA = (
    "GrantEquivalent_FinancialFlow_Disbursement_DAC1AidType1010_Nominal",
    "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType1010_Nominal",
    "Amount_FinancialFlow_Net_Disbursement_DAC1AidType1010_Nominal",
)
_FLOW_ROLES = RoleNames(donor="financingProvider", recipient="financingRecipient")


def _both_tables_coverage(monkeypatch: pytest.MonkeyPatch, year: int) -> None:
    dac2a = (DAC2A_MEMBER, _DAC2A_NET)
    patch_coverage(
        monkeypatch,
        [
            *((member, "dac1", DEU, ABSENT_ENTITY, [year]) for member in DAC1_ODA),
            *(
                (member, "dac2a", donor, ETH, [year])
                for member in dac2a
                for donor in (OFFICIAL, FRA, DEU)
            ),
            *((CRS_MEMBER, "crs", donor, ETH, [year]) for donor in (FRA, DEU)),
        ],
        role_names={
            **dict.fromkeys(DAC1_ODA, RoleNames(donor="financingProvider", recipient=None)),
            **dict.fromkeys((*dac2a, CRS_MEMBER), _FLOW_ROLES),
        },
        facet_metadata={
            "dac1": FacetMetadata(provenance_id=_DAC1, unit="USD"),
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
        },
    )


def _basis_choice(spec: Spec) -> tuple[str, str] | None:
    scope = spec.resolved.scope_choices
    return next(
        ((c.active, c.rule) for c in (scope.choices if scope else ()) if c.axis == "measure_basis"),
        None,
    )


@pytest.mark.parametrize(
    ("place", "directed", "year", "measured", "netting", "side", "reason"),
    [
        pytest.param(
            "Ethiopia",
            "to",
            2020,
            "amount",
            "Net",
            "recipient",
            "Only the data with Ethiopia as the recipient holds values",
            id="recipient-ethiopia",
        ),
        pytest.param(
            "Germany",
            "from",
            2023,
            "grantEquivalent",
            None,
            "provider",
            "Only the data with Germany as the provider holds values",
            id="donor-germany",
        ),
    ],
)
def test_a_place_named_without_a_direction_answers_as_its_directed_twin(
    monkeypatch: pytest.MonkeyPatch,
    place: str,
    directed: str,
    year: int,
    measured: str,
    netting: str | None,
    side: str,
    reason: str,
):
    _both_tables_coverage(monkeypatch, year)
    members = (DAC2A_MEMBER, _DAC2A_NET, *DAC1_ODA, CRS_MEMBER)
    undirected, twin = (
        _part(
            _resolve(
                {"entities": [entity], "time": str(year), "variable": VARIABLE}, members=members
            )
        )
        for entity in ({"text": place}, {"text": place, "role": directed})
    )

    assert undirected.spec.model_dump(mode="json") == twin.spec.model_dump(mode="json")
    identity = undirected.spec.definition.identity
    assert isinstance(identity.shape, IdentityShapeSchema)
    assert identity.shape.measured_property == measured
    slots = {slot.property: slot.binding.model_dump() for slot in identity.slots}
    assert slots.get("nettingBasis", {}).get("ref") == netting
    assert [(d.code, d.text) for d in undirected.departures if d.code == "direction_inferred"] == [
        (
            "direction_inferred",
            f"You named {place} without a direction. {reason}, so this reads it as the {side}.",
        )
    ]
    # A resubmit runs no binder.
    resubmitted = identity_basis_record(identity, get_index(), [])
    assert _basis_choice(undirected.spec) == (
        f"measure_basis:{'net' if netting else 'grant_equivalent'}",
        resubmitted.rule if resubmitted is not None else BASIS_RULE,
    )


DAC2A_PAIR = (DAC2A_MEMBER, _DAC2A_NET)


def _both_sides_coverage(monkeypatch: pytest.MonkeyPatch, place: str, *, gives_in_dac2a: bool):
    given = [
        *((member, "dac2a", place, ETH, [2023]) for member in DAC2A_PAIR),
        (CRS_MEMBER, "crs", place, ETH, [2023]),
    ]
    patch_coverage(
        monkeypatch,
        [
            *((member, "dac1", place, ABSENT_ENTITY, [2023]) for member in DAC1_ODA),
            *(
                (member, "dac2a", donor, place, [2023])
                for member in DAC2A_PAIR
                for donor in (OFFICIAL, FRA)
            ),
            *(given if gives_in_dac2a else ()),
        ],
        role_names={
            **dict.fromkeys(DAC1_ODA, RoleNames(donor="financingProvider", recipient=None)),
            **dict.fromkeys((*DAC2A_PAIR, CRS_MEMBER), _FLOW_ROLES),
        },
        facet_metadata={
            "dac1": FacetMetadata(provenance_id=_DAC1, unit="USD"),
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
        },
    )


def _oda_2023(name: str) -> Part:
    response = _resolve(
        {"entities": [{"text": name}], "time": "2023", "variable": VARIABLE},
        members=(*DAC2A_PAIR, *DAC1_ODA, CRS_MEMBER),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    return part


@pytest.mark.parametrize(
    ("name", "dcid"),
    [
        pytest.param("India", IND, id="no-provider-group"),
        pytest.param("Turkey", _TUR, id="non-dac-provider"),
    ],
)
def test_a_place_holding_data_on_both_sides_offers_each_direction(
    monkeypatch: pytest.MonkeyPatch, name: str, dcid: str
):
    _both_sides_coverage(monkeypatch, dcid, gives_in_dac2a=True)

    part = _oda_2023(name)

    assert isinstance(part, CandidatesPart), part
    sides = [
        {axis for axis, places in spec.definition.identity.entities.items() if dcid in places}
        for spec in part.candidates.specs
    ]
    assert sides == [{"origin"}, {"destination"}]


def test_a_declared_provider_holding_data_on_both_sides_reads_as_the_donor(
    monkeypatch: pytest.MonkeyPatch,
):
    _both_sides_coverage(monkeypatch, _KOR, gives_in_dac2a=True)

    part = _oda_2023("Korea")

    assert isinstance(part, DefinitePart), part
    identity = part.spec.definition.identity
    assert identity.entities == {"origin": [_KOR]}
    assert isinstance(identity.shape, IdentityShapeSchema)
    assert identity.shape.measured_property == "grantEquivalent"
    assert [(d.code, d.text) for d in part.departures if d.code == "direction_inferred"] == [
        (
            "direction_inferred",
            "You named Korea without a direction. OECD DAC1 lists Korea among its providers, so "
            "this reads it as the provider.",
        )
    ]


def korea_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    given, received = list(range(1987, 2025)), list(range(1960, 2000))
    patch_coverage(
        monkeypatch,
        [
            *((member, "dac1", _KOR, ABSENT_ENTITY, given) for member in DAC1_ODA),
            *((member, "dac2a", _KOR, ETH, given) for member in DAC2A_PAIR),
            *(
                (member, "dac2a", donor, _KOR, received)
                for member in DAC2A_PAIR
                for donor in (OFFICIAL, FRA)
            ),
        ],
        role_names={
            **dict.fromkeys(DAC1_ODA, RoleNames(donor="financingProvider", recipient=None)),
            **dict.fromkeys(DAC2A_PAIR, _FLOW_ROLES),
        },
        facet_metadata={
            "dac1": FacetMetadata(provenance_id=_DAC1, unit="USD"),
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
        },
    )


@pytest.mark.parametrize(
    ("year", "side", "reason"),
    [
        pytest.param(
            1980,
            "destination",
            "Only the data with Korea as the recipient holds values, so this reads it as the "
            "recipient",
            id="receipts-alone",
        ),
        pytest.param(
            1995,
            "origin",
            "OECD DAC1 lists Korea among its providers, so this reads it as the provider",
            id="both-sides",
        ),
        pytest.param(
            2005,
            "origin",
            "Only the data with Korea as the provider holds values, so this reads it as the "
            "provider",
            id="giving-alone",
        ),
    ],
)
def test_a_declared_provider_reads_on_the_side_its_data_holds_in_the_years_asked(
    monkeypatch: pytest.MonkeyPatch, year: int, side: str, reason: str
):
    korea_coverage(monkeypatch)

    response = _resolve(
        {"entities": [{"text": "Korea"}], "time": str(year), "variable": VARIABLE},
        members=(*DAC2A_PAIR, *DAC1_ODA),
    )

    part = _part(response)
    assert part.spec.definition.identity.entities[side] == [_KOR]
    assert [
        (d.code, d.text, d.shown) for d in part.departures if d.code == "direction_inferred"
    ] == [("direction_inferred", f"You named Korea without a direction. {reason}.", None)]


def test_a_place_only_one_table_holds_as_a_donor_settles_no_direction_before_election(
    monkeypatch: pytest.MonkeyPatch,
):
    _both_sides_coverage(monkeypatch, IND, gives_in_dac2a=False)

    part = _oda_2023("India")

    assert isinstance(part, DefinitePart), part
    identity = part.spec.definition.identity
    assert identity.entities["destination"] == [IND]
    slots = {slot.property: slot.binding.model_dump() for slot in identity.slots}
    assert slots["nettingBasis"] == {"state": "value", "ref": "Gross"}
    assert [(d.code, d.text) for d in part.departures if d.code == "direction_inferred"] == [
        (
            "direction_inferred",
            "You named India without a direction. Only the data with India as the "
            "recipient holds values, so this reads it as the recipient.",
        )
    ]
    resubmitted = identity_basis_record(identity, get_index(), [])
    assert _basis_choice(part.spec) == (
        "measure_basis:gross",
        resubmitted.rule if resubmitted is not None else BASIS_RULE,
    )


class _MemberPickBinder(GeminiBinder):
    def __init__(self, member: str) -> None:
        self._member = member
        self.offered: list[bool] = []
        self.menus: list[set[str]] = []

    async def bind(self, request: BindRequest, *, llm) -> tuple[BindResult, dict | None]:
        self.menus.append({m for shape in request.shapes for m in shape.sv_arc_facts or {}})
        index = next(
            (
                i
                for i, shape in enumerate(request.shapes)
                if self._member in (shape.sv_arc_facts or {})
            ),
            None,
        )
        self.offered.append(index is not None)
        return await FixedBinder(elected_reply(index or 0)).bind(request, llm=llm)


@pytest.mark.parametrize(
    ("pick", "offered"), [(m, False) for m in DAC1_ODA] + [(m, True) for m in DAC2A_PAIR]
)
def test_a_place_without_a_direction_beside_a_donor_offers_no_donor_only_table(
    monkeypatch: pytest.MonkeyPatch, pick: str, offered: bool
):
    _both_tables_coverage(monkeypatch, 2020)
    binder = _MemberPickBinder(pick)
    variable = VARIABLE
    response = offline_resolve(
        parsed(
            {
                "entities": [{"text": "Germany", "role": "from"}, {"text": "Ethiopia"}],
                "time": "2020",
                "variable": variable,
            }
        ),
        graph=whole_total_graph(variable=variable, members=(*DAC2A_PAIR, *DAC1_ODA)),
        llm=ScriptedLLM(variable),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        binder=binder,
    )

    spec = _part(response).spec
    assert spec.definition.identity.entities == {"destination": [ETH], "origin": [DEU]}
    assert spec.resolved.members[0].ref.ref in DAC2A_PAIR
    assert set(binder.offered) == {offered}


def test_a_place_without_a_direction_and_no_directed_place_keeps_every_table(
    monkeypatch: pytest.MonkeyPatch,
):
    _both_tables_coverage(monkeypatch, 2020)
    menus = []
    for posted in ({"text": "Ethiopia"}, {"text": "Ethiopia", "role": "to"}):
        binder = _MemberPickBinder(DAC2A_MEMBER)
        offline_resolve(
            parsed({"entities": [posted], "time": "2020", "variable": VARIABLE}),
            graph=whole_total_graph(variable=VARIABLE, members=(*DAC2A_PAIR, *DAC1_ODA)),
            llm=ScriptedLLM(VARIABLE),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            binder=binder,
        )
        menus.append(binder.menus[0])

    undirected, twin = menus
    assert twin <= undirected
    assert DAC1_ODA[0] in undirected - twin


# A sole-option claim that only a recall sample backs. The walk refutes it, and the official donors'
# total has a series only with the slot open.
_SAMPLED_CLAIM = SlotBindingDraft(
    axis="how",
    property_dcid="dac2aAidType",
    kind="value",
    value_dcids=["AidType207"],
    evidence="sole_option",
    sampled=True,
)
_NAMED = place_roles.PlaceAssignment()
_WHOLE = place_roles.PlaceAssignment(open_axes=frozenset({"origin"}))


def _holds_only_open(_state: Any, _shape: Any, whole: Any, bindings: Any) -> bool:
    assert whole is _WHOLE
    return not any(b.sampled for b in bindings)


def _reaches_only_open(
    _state: Any, _shape: Any, sets: Any, *, bindings: Any, window: Any
) -> tuple[bool, None]:
    assert sets is _WHOLE.sets
    return not any(b.sampled for b in bindings), None


def test_binding_repair_judges_a_whole_total_on_the_bindings_without_their_sampled_claims(
    monkeypatch: pytest.MonkeyPatch,
):
    """The settled bindings carry the claim back to its slot, and the total is judged on
    them read without it, so the donor side binds the total its answer reads."""
    settled = SimpleNamespace(served=True, shape=None, bindings=[_SAMPLED_CLAIM])
    monkeypatch.setattr(phase_election, "whole_total_candidates", lambda *_args: [_WHOLE])
    monkeypatch.setattr(phase_election, "_settle_role_bindings", lambda *_a, **_k: settled)
    monkeypatch.setattr(phase_election, "series_reach", _reaches_only_open)
    state = SimpleNamespace(shape_draft=None, query_place_roles=None, date_request=None)
    open_slot = SlotBindingDraft(axis="how", property_dcid="dac2aAidType", kind="unbound")

    place_roles, _settled = phase_election._settle_query_places(
        cast(ResolveState, state),
        cast(ShapeDraft, None),
        _NAMED,
        [open_slot],
        {"dac2aAidType": _SAMPLED_CLAIM},
        None,
    )

    assert place_roles is _WHOLE


def test_a_direction_settled_after_repair_judges_its_whole_total_without_sampled_claims(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        phase_place_materialise, "series_at_places", lambda _state: lambda *_args: True
    )
    monkeypatch.setattr(
        phase_place_materialise,
        "direction_assignments",
        lambda *_args: [("destination", _NAMED)],
    )
    monkeypatch.setattr(phase_place_materialise, "undirected_place_name", lambda _state: "Ethiopia")
    monkeypatch.setattr(phase_place_materialise, "whole_total_candidates", lambda *_args: [_WHOLE])
    monkeypatch.setattr(phase_place_materialise, "holds_whole_total", _holds_only_open)
    state = SimpleNamespace(
        shape_draft=None,
        bindings=[_SAMPLED_CLAIM],
        inferred_facts=[],
        direction_rivals={},
        capped_shapes=[],
    )

    assert phase_place_materialise._settle_direction(cast(ResolveState, state)) is _WHOLE


def test_an_alternate_judges_its_whole_total_without_the_sampled_claims_its_bindings_keep(
    monkeypatch: pytest.MonkeyPatch,
):
    """A breakdown copy of the elected shape keeps its sampled claim, and the alternate
    binds the total its bindings hold read without it."""
    monkeypatch.setattr(phase_place_materialise, "whole_total_candidates", lambda *_args: [_WHOLE])
    monkeypatch.setattr(
        phase_place_materialise,
        "_served_alternate",
        lambda shape, _keys, bindings, **_k: (shape, list(bindings)),
    )
    monkeypatch.setattr(
        phase_place_materialise, "canonical_pin_bindings", lambda _shape, bindings, _keys: bindings
    )
    monkeypatch.setattr(phase_place_materialise, "holds_whole_total", _holds_only_open)
    state = SimpleNamespace(
        alternate_place_roles={1: _NAMED},
        capped_shapes=[None, None],
        scope=None,
        breakdown_rivals={1: [_SAMPLED_CLAIM]},
    )

    walked = phase_place_materialise._judged_assignment(
        cast(ResolveState, state), 1, cast(Any, None), [_SAMPLED_CLAIM]
    )

    assert walked is _WHOLE


def test_a_place_without_a_direction_beside_a_named_population_takes_the_other_side(
    monkeypatch: pytest.MonkeyPatch,
):
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(monkeypatch, [], role_names={DAC2A_MEMBER: names})
    part = {
        "entities": [{"text": "official donors"}, {"text": "Ethiopia"}],
        "time": "2021",
        "variable": VARIABLE,
    }

    (answer,) = _resolve(part).parts

    assert isinstance(answer, NoDataPart)
    assert answer.no_data.reason == "role_not_resolved"
    assert answer.no_data.entity_terms == ["Ethiopia"]
    assert [option.label for option in answer.no_data.options or ()] == ["To Ethiopia"]


def _india_coverage(
    monkeypatch: pytest.MonkeyPatch, *, aid_type: str = "own", developing: bool = False
) -> None:
    bound = DAC2A_MEMBER.split("AidType")[1].split("_")[0]
    held = (
        DAC2A_MEMBER
        if aid_type == "own"
        else DAC2A_MEMBER.replace(f"AidType{bound}_", f"AidType{aid_type}_")
    )
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            (held, "dac2a", OFFICIAL, IND, [2021]),
            (DAC2A_MEMBER, "dac2a", "country/DEU", IND, [2021]),
            (DAC2A_MEMBER, "dac2a", IND, ALL_RECIPIENTS, [2021]),
            (DAC2A_MEMBER, "dac2a", IND, ETH, [2021]),
            *([(DAC2A_MEMBER, "dac2a", IND, _DEVELOPING, [2021])] if developing else []),
            (CRS_MEMBER, "crs", IND, ETH, [2021]),
        ],
        role_names=dict.fromkeys((held, DAC2A_MEMBER, CRS_MEMBER), names),
        facet_metadata={
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
        },
    )


@pytest.mark.parametrize(
    ("aid_type", "origin"),
    [
        pytest.param("own", [OFFICIAL], id="total-held-for-its-aid-type"),
        pytest.param("207", None, id="total-held-for-another-aid-type"),
    ],
)
def test_an_alternate_judges_the_total_under_its_own_bindings(
    monkeypatch: pytest.MonkeyPatch, aid_type: str, origin: list[str] | None
):
    _india_coverage(monkeypatch, aid_type=aid_type)

    response = _resolve({"entities": [{"text": "India"}], "time": "2021", "variable": VARIABLE})

    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, CandidatesPart), part
    entities = [spec.definition.identity.entities for spec in part.candidates.specs]
    assert entities == [
        {"destination": [ALL_RECIPIENTS], "origin": [IND]},
        {"destination": [IND], **({} if origin is None else {"origin": origin})},
    ]


@pytest.mark.parametrize(
    ("open_role", "listed", "params"),
    [
        pytest.param(
            "donor",
            {"destination": [IND]},
            {
                "total": OFFICIAL,
                "total_label": "official donors (DAC)",
                "whole_of": "official",
            },
            id="donors-listed",
        ),
        pytest.param(
            "recipient",
            {"origin": [IND]},
            {"total": _DEVELOPING, "total_label": "developing countries (DAC)", "whole_of": ""},
            id="recipients-listed",
        ),
    ],
)
def test_a_candidate_set_states_the_total_beside_the_reading_that_lists_its_side(
    monkeypatch: pytest.MonkeyPatch,
    open_role: str,
    listed: dict[str, list[str]],
    params: dict[str, str],
):
    _india_coverage(monkeypatch, developing=True)

    response = _resolve(
        {
            "entities": [{"text": "India"}],
            "open_roles": [open_role],
            "time": "2021",
            "variable": VARIABLE,
        }
    )

    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, CandidatesPart), part
    (reading,) = [
        spec for spec in part.candidates.specs if spec.definition.identity.entities == listed
    ]
    assert (reading.definition.identity.facets or {})["provenance"] == IdentityBindingValue(
        ref=DAC2A_BILATERAL
    )
    stated = [
        (warning.spec_id, warning.params)
        for warning in part.warnings
        if warning.code == "whole_total_available"
    ]
    assert stated == [(reading.spec_id, params)]


def test_a_recipients_reading_under_total_oda_states_the_total_beside_its_recipients(
    monkeypatch: pytest.MonkeyPatch,
):
    _india_coverage(monkeypatch)
    response = _resolve(
        {
            "entities": [{"text": "India"}],
            "open_roles": ["recipient"],
            "time": "2021",
            "variable": VARIABLE,
        }
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, CandidatesPart), part
    (reading,) = [
        spec
        for spec in part.candidates.specs
        if spec.definition.identity.entities == {"origin": [IND]}
    ]

    answer = _under_total_oda(reading)

    assert (answer.spec.definition.identity.facets or {}).get("provenance") is None
    assert [warning["total"] for warning in _available(answer) if warning] == [ALL_RECIPIENTS]


# DAC2a's gross imputed multilateral aid, a shape of its own beside the official
# development assistance member's, whose one member binds another aid type.
DAC2A_ATTRIBUTED = "AttributedAmount_FinancialFlow_Gross_Disbursement_DAC2aAidType106_Nominal"


_ETH_PART = {"entities": [TO_ETHIOPIA], "time": "2021", "variable": "aid"}
_UNNAMED_PART = {"time": "2021", "variable": "aid"}


@pytest.mark.parametrize(
    ("part", "series"),
    [
        pytest.param(
            _ETH_PART,
            [(DAC2A_ATTRIBUTED, OFFICIAL, ETH)],
            id="total-held-for-the-alternate",
        ),
        pytest.param(
            _ETH_PART,
            [(DAC2A_MEMBER, OFFICIAL, ETH)],
            id="total-held-for-the-elected",
        ),
        pytest.param(
            _UNNAMED_PART,
            [(DAC2A_MEMBER, OFFICIAL, FRA), (DAC2A_ATTRIBUTED, FRA, ALL_RECIPIENTS)],
            id="second-total-held-for-the-alternate",
        ),
    ],
)
def test_an_alternate_no_member_of_which_holds_the_drafted_aid_type_leaves_it_open(
    monkeypatch: pytest.MonkeyPatch, part: dict[str, Any], series: list[tuple[str, str, str]]
):
    """The bind elects DAC2a's official development assistance shape for "aid to Ethiopia",
    drafting that aid type, and nominates its imputed multilateral aid shape beside it. The
    alternate settles the reply on its own shape as a question electing it does
    (`phase_election.settle_shape`). No member of its family holds official development
    assistance and no word of the question names it, so the drafted value is the reply's
    claim for the elected shape, and the alternate leaves the aid type open
    (`phase_place_materialise._alternate_drafts`), where its one member binds 106. It is
    offered beside the elected reading wherever coverage holds a total for it. The same
    reply with its election switched to the imputed shape is moved back to a shape holding
    the drafted value (`binders.election`), so no switched replay compares the two."""
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            *((variable, "dac2a", origin, dest, [2021]) for variable, origin, dest in series),
            (DAC2A_MEMBER, "dac2a", FRA, ETH, [2021]),
            (DAC2A_ATTRIBUTED, "dac2a", FRA, ETH, [2021]),
        ],
        role_names=dict.fromkeys((DAC2A_MEMBER, DAC2A_ATTRIBUTED), names),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD")},
    )
    grounded: list[tuple[list[str], object]] = []
    ground = candidate_collapse.ground_candidates

    def recording_ground(*args: Any) -> Any:
        result = ground(*args)
        grounded.extend(
            (
                [member.ref.ref for member in spec.resolved.members],
                bound_slots(spec).get("dac2aAidType"),
            )
            for spec in result.specs
        )
        return result

    monkeypatch.setattr(candidate_collapse, "ground_candidates", recording_ground)

    offline_resolve(
        parsed(part),
        graph=whole_total_graph(members=(DAC2A_MEMBER, DAC2A_ATTRIBUTED), variable="aid"),
        llm=ScriptedLLM(
            "aid",
            drafted=(
                SlotBindingDraft(
                    axis="how",
                    property_dcid="dac2aAidType",
                    kind="value",
                    value_dcids=["DAC2aAidType206"],
                ),
            ),
            also_plausible=[1],
        ),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )

    assert grounded == [
        ([DAC2A_MEMBER], {"state": "value", "ref": "DAC2aAidType206"}),
        ([DAC2A_ATTRIBUTED], {"state": "value", "ref": "DAC2aAidType106"}),
    ]


def test_imputed_aid_drafted_with_another_aid_type_binds_its_own_and_departs_the_other(
    monkeypatch: pytest.MonkeyPatch,
):
    """Grounding narrows the drafted set to 106 (`bind.grounded_drafts`)."""
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [(DAC2A_ATTRIBUTED, "dac2a", FRA, ETH, [2021])],
        role_names={DAC2A_ATTRIBUTED: names},
        facet_metadata={"dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD")},
    )
    variable = "imputed multilateral aid"
    answer = _part(
        offline_resolve(
            parsed({**_ETH_PART, "variable": variable}),
            graph=whole_total_graph(members=(DAC2A_ATTRIBUTED,), variable=variable),
            llm=ScriptedLLM(
                variable,
                drafted=(
                    SlotBindingDraft(
                        axis="how",
                        property_dcid="dac2aAidType",
                        kind="set",
                        value_dcids=["DAC2aAidType106", "DAC2aAidType206"],
                    ),
                ),
            ),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )
    )

    (aid_type,) = [
        slot for slot in answer.spec.definition.identity.slots if slot.property == "dac2aAidType"
    ]
    assert aid_type.binding.model_dump(mode="json") == {
        "state": "value",
        "ref": "DAC2aAidType106",
    }
    assert [
        (departure.code, departure.binding_ref)
        for departure in answer.departures
        if departure.code == "measure_not_applied"
    ] == [("measure_not_applied", "how:dac2aAidType")]


def test_a_resubmit_refusing_its_posted_aid_type_states_the_total_beside_its_flagged_match(
    monkeypatch: pytest.MonkeyPatch,
):
    coverage(monkeypatch)
    opened = {
        "entities": [TO_ETHIOPIA],
        "open_roles": ["donor"],
        "time": "2021",
        "variable": VARIABLE,
    }
    posted = _spec(_resolve(opened))
    graph = whole_total_graph()
    graph._nodes[DAC2A_MEMBER]["arcs"]["dac2aAidType"] = {"nodes": [{"dcid": "DAC2aAidType999"}]}

    response = offline_resolve(
        describe_request(posted.definition.identity),
        graph=graph,
        llm=ScriptedLLM(VARIABLE),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )

    assert isinstance(response, Resolution), response
    (answer,) = response.parts
    assert isinstance(answer, NoDataPart), answer
    assert answer.no_data.reason == "qualifier_not_bound"
    match = answer.no_data.flagged_match
    assert match is not None
    assert [
        (warning.spec_id, warning.params)
        for warning in answer.warnings
        if warning.code == "whole_total_available"
    ] == [
        (
            match.spec_id,
            {"total": OFFICIAL, "total_label": "official donors (DAC)", "whole_of": "official"},
        )
    ]


@pytest.mark.parametrize(
    ("beside", "origin"),
    [
        pytest.param(FROM_FRANCE, [OFFICIAL, FRA], id="france-directed"),
        pytest.param({"text": "France"}, [OFFICIAL, FRA], id="france-undirected"),
        pytest.param(
            {"role": "from", "text": "private donors"},
            [OFFICIAL, PRIVATE],
            id="private-donors",
        ),
    ],
)
def test_a_whole_total_named_beside_another_donor_binds_as_a_named_party(
    monkeypatch: pytest.MonkeyPatch, beside: dict[str, str], origin: list[str]
):
    """ "France and official donors to Ethiopia" names two donors: the official donors'
    total binds beside France as a party the request names, and no side reads whole. So do
    "official donors" beside "private donors", though their totals together are the whole
    total set "all donors including private": the request named them side by side, so the
    Spec states no whole population it did not read."""
    coverage(monkeypatch)
    part = {
        "entities": [TO_ETHIOPIA, beside, {"role": "from", "text": "official donors"}],
        "time": "2021",
        "variable": VARIABLE,
    }

    answer = _part(_resolve(part))

    assert [source.ref for source in answer.spec.resolved.trace.resolved_sources] == [DAC2A]
    assert sorted(_origin(answer.spec) or ()) == sorted(origin)
    assert _group(answer.spec, "origin") is None
    assert _whole_read(answer) is None


@pytest.mark.parametrize(
    ("crs_first", "official"),
    [
        pytest.param(True, True, id="crs"),
        pytest.param(False, False, id="dac2a-without-the-total-series"),
    ],
)
def test_a_whole_total_named_beside_another_donor_departs_where_no_series_holds_it(
    monkeypatch: pytest.MonkeyPatch, crs_first: bool, official: bool
):
    coverage(monkeypatch, official=official)
    part = {
        "entities": [TO_ETHIOPIA, FROM_FRANCE, {"role": "from", "text": "official donors"}],
        "time": "2021",
        "variable": VARIABLE,
    }

    answer = _part(_resolve(part, members=CRS_ONLY if crs_first else None))

    spec = answer.spec
    source = CRS_PROVENANCE if crs_first else DAC2A
    assert [source.ref for source in spec.resolved.trace.resolved_sources] == [source]
    assert sorted(_origin(spec) or ()) == [OFFICIAL, FRA]
    assert _group(spec, "origin") is None
    assert _whole_read(answer) is None
    assert [
        (departure.binding_ref, departure.asked)
        for departure in answer.departures
        if departure.code == "entity_unavailable"
    ] == [("origin:", OFFICIAL)]


_BESIDE_A_NAMED_PLACE = [
    pytest.param(
        [TO_ETHIOPIA, FROM_FRANCE, {"role": "from", "text": text}],
        "origin",
        [OFFICIAL, PRIVATE, FRA],
        sources,
        id=f"france-and-{slug}-crs-{how}",
    )
    for text, slug in (
        ("all donors", "all-donors"),
        ("all donors including private", "all-donors-including-private"),
    )
    for sources, how in ((None, "first"), (_CRS_NAMED, "named"))
] + [
    pytest.param(
        [
            TO_ETHIOPIA,
            FROM_FRANCE,
            {"role": "from", "text": "official donors"},
            {"role": "from", "text": "all donors"},
        ],
        "origin",
        [OFFICIAL, PRIVATE, FRA],
        None,
        id="france-official-donors-and-all-donors-crs-first",
    ),
    pytest.param(
        [FROM_FRANCE, TO_ETHIOPIA, {"role": "to", "text": "all recipients"}],
        "destination",
        [ALL_RECIPIENTS, ETH],
        _CRS_NAMED,
        id="ethiopia-and-all-recipients-crs-named",
    ),
]


@pytest.mark.parametrize(("entities", "side", "bound", "sources"), _BESIDE_A_NAMED_PLACE)
def test_a_population_covering_its_side_beside_a_named_place_binds_as_named_parties(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    entities: list[dict[str, str]],
    side: str,
    bound: list[str],
    sources: list[dict[str, str]] | None,
):
    """A population that covers its side on the CRS reads as the side left unnamed only
    where no place is named there. Beside France, "all donors" names its totals as parties,
    and beside Ethiopia so does "all recipients": the CRS holds no series at them, so the
    answer departs `entity_unavailable` for them on that side, as for any named party with
    no data, and states no `whole_total_unpublished`."""
    part: dict[str, Any] = {"entities": entities, "time": "2021", "variable": VARIABLE}
    if sources is not None:
        part["sources"] = sources
        request.getfixturevalue(source_catalogue.__name__)
    coverage(monkeypatch)

    answer = _part(_resolve(part, members=CRS_ONLY))

    spec = answer.spec
    assert [source.ref for source in spec.resolved.trace.resolved_sources] == [CRS_PROVENANCE]
    assert sorted(spec.definition.identity.entities.get(side) or ()) == bound
    assert [
        departure.binding_ref
        for departure in answer.departures
        if departure.code == "entity_unavailable"
    ] == [role_ref(side)]
    assert "whole_total_unpublished" not in [departure.code for departure in answer.departures]


@pytest.mark.parametrize(
    ("sources", "dataset", "origin", "departures"),
    [
        pytest.param(
            None,
            DAC2A,
            [OFFICIAL],
            [("whole_total_read", "official donors"), ("official_donors_read", "all donors")],
            id="crs-first",
        ),
        pytest.param(
            _CRS_NAMED,
            CRS_PROVENANCE,
            None,
            [
                ("whole_total_unpublished", "official donors"),
                ("whole_total_unpublished", "all donors"),
            ],
            id="crs-named",
        ),
    ],
)
def test_official_donors_beside_all_donors_read_the_official_donors_on_oda(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    sources: list[dict[str, str]] | None,
    dataset: str,
    origin: list[str] | None,
    departures: list[tuple[str, str]],
):
    part: dict[str, Any] = {
        "entities": [
            TO_ETHIOPIA,
            {"role": "from", "text": "official donors"},
            {"role": "from", "text": "all donors"},
        ],
        "time": "2021",
        "variable": VARIABLE,
    }
    if sources is not None:
        part["sources"] = sources
        request.getfixturevalue(source_catalogue.__name__)
    coverage(monkeypatch)

    answer = _part(_resolve(part, crs_first=True))

    spec = answer.spec
    assert [source.ref for source in spec.resolved.trace.resolved_sources] == [dataset]
    assert _origin(spec) == origin
    assert [(departure.code, departure.asked) for departure in answer.departures] == departures


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("all donors", id="all-donors"),
        pytest.param("all donors including private", id="all-donors-including-private"),
    ],
)
def test_a_whole_population_asked_member_by_member_lists_its_members(
    monkeypatch: pytest.MonkeyPatch, text: str
):
    coverage(monkeypatch)
    part = {
        "entities": [TO_ETHIOPIA, {"role": "from", "text": text, "members": True}],
        "time": "2021",
        "variable": VARIABLE,
    }
    opened = {
        "entities": [TO_ETHIOPIA],
        "open_roles": ["donor"],
        "time": "2021",
        "variable": VARIABLE,
    }

    answer = _part(_resolve(part))

    spec = answer.spec
    assert _origin(spec) is None
    assert spec.definition.identity.open_roles == ["origin"]
    assert spec.spec_id == _spec(_resolve(opened, members=CRS_ONLY)).spec_id
    assert _group(spec, "origin") is None
    assert _whole_read(answer) is None


def _off_official_finance(monkeypatch: pytest.MonkeyPatch, *members: str) -> None:
    """Call before the coverage is patched, which reads the exclusions."""
    index = get_index()
    monkeypatch.setattr(
        index,
        "official_exclusions",
        MappingProxyType(
            {
                key: donors
                for key, donors in index.official_exclusions.items()
                if key[0] not in members
            }
        ),
    )


@pytest.mark.parametrize(
    "asked",
    [
        pytest.param({"members": True}, id="members"),
        pytest.param(
            {
                "operations": [
                    {
                        "over": "origin",
                        "phrase": "sum from official donors giving more than 100 million",
                        "verb": "aggregate",
                    }
                ]
            },
            id="summed-over-a-threshold",
        ),
        pytest.param(
            {
                "operations": [
                    {
                        "over": "origin",
                        "phrase": "number of official donors giving more than 100 million",
                        "verb": "aggregate",
                    }
                ]
            },
            id="counted",
        ),
    ],
)
@pytest.mark.parametrize(
    ("variable", "members", "off_official", "listed", "unread", "held"),
    [
        pytest.param(
            "education aid",
            (COMMITMENTS_MEMBER, IMPUTED_MEMBER),
            (COMMITMENTS_MEMBER,),
            IMPUTED_PROVENANCE,
            False,
            None,
            id="imputed",
        ),
        pytest.param("aid", (DAC2A_MEMBER, CRS_MEMBER), (), DAC2A, False, None, id="dac2a-and-crs"),
        pytest.param(
            VARIABLE,
            (CRS_MEMBER,),
            (CRS_MEMBER,),
            None,
            False,
            'private donors, which "official donors" leaves out',
            id="crs-off-official-finance",
        ),
        pytest.param(
            "education aid",
            (COMMITMENTS_MEMBER, IMPUTED_MEMBER),
            (COMMITMENTS_MEMBER,),
            None,
            True,
            None,
            id="imputed-donors-unread",
        ),
    ],
)
def test_official_donors_asked_member_by_member_list_where_no_private_donor_stands_beside(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    members: tuple[str, ...],
    off_official: tuple[str, ...],
    listed: str | None,
    unread: bool,
    held: str | None,
    asked: dict[str, Any],
):
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    _off_official_finance(monkeypatch, *off_official)
    patch_coverage(
        monkeypatch,
        [
            (COMMITMENTS_MEMBER, "crs", FRA, ETH, [2021]),
            (IMPUTED_MEMBER, "imputed", FRA, ETH, [2021]),
            (DAC2A_MEMBER, "dac2a", FRA, ETH, [2021]),
            (CRS_MEMBER, "crs", FRA, ETH, [2021]),
        ],
        role_names=dict.fromkeys(members, names),
        facet_metadata={
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
            "imputed": FacetMetadata(provenance_id=IMPUTED_PROVENANCE, unit="USD"),
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
        },
    )
    if unread:
        monkeypatch.delitem(get_index().side_classes, ("origin", IMPUTED_PROVENANCE))
    donors = {"role": "from", "text": "official donors", "members": asked.get("members", False)}
    part = {
        "entities": [TO_ETHIOPIA, donors],
        "time": "2021",
        "variable": variable,
        **{key: value for key, value in asked.items() if key != "members"},
    }

    def _answer(part: dict[str, Any]) -> Any:
        (answer,) = offline_resolve(
            parsed(part),
            graph=whole_total_graph(members=members, variable=variable),
            llm=ScriptedLLM(variable),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        ).parts
        return answer

    answer = _answer(part)

    if listed is None:
        assert isinstance(answer, NoDataPart), answer
        assert answer.no_data.reason == "entity_role_not_admitted"
        if held is None:
            assert "leaves out" not in answer.no_data.message, answer.no_data.message
            return
        assert answer.no_data.message == (
            f'"official donors" cannot be listed donor by donor: every source of the "{variable}" '
            f"data also holds {held}. Ask for its total, or name the donors to list."
        )
        return
    assert isinstance(answer, DefinitePart), answer
    identity = answer.spec.definition.identity
    assert identity.open_roles == ["origin"]
    assert identity.entities == {"destination": [ETH]}
    assert [source.ref for source in answer.spec.resolved.trace.resolved_sources] == [listed]
    if off_official:
        return
    opened = {
        "entities": [TO_ETHIOPIA],
        "open_roles": ["donor"],
        "time": "2021",
        "variable": variable,
        **{key: value for key, value in asked.items() if key != "members"},
    }
    assert answer.spec.spec_id == _answer(opened).spec.spec_id


@pytest.mark.parametrize(
    ("beside", "opened"),
    [
        pytest.param(
            {"role": "to", "text": "all recipients", "members": True},
            {"open_roles": ["donor", "recipient"]},
            id="all-recipients",
        ),
        pytest.param(
            {"role": "from", "text": "all donors", "members": True},
            {"entities": [TO_ETHIOPIA], "open_roles": ["donor"]},
            id="all-donors",
        ),
    ],
)
def test_official_donors_listed_beside_a_listing_population_open_as_open_roles_does(
    monkeypatch: pytest.MonkeyPatch, beside: dict[str, Any], opened: dict[str, Any]
):
    coverage(monkeypatch)
    part = {
        "entities": [
            _LISTED_OFFICIAL,
            beside,
            *([TO_ETHIOPIA] if beside["role"] == "from" else []),
        ],
        "time": "2021",
        "variable": VARIABLE,
    }

    (answer,) = _resolve(part).parts
    (expected,) = _resolve(
        {**opened, "time": "2021", "variable": VARIABLE},
        **({"members": CRS_ONLY} if beside["role"] == "from" else {}),
    ).parts

    assert type(answer) is type(expected)
    if isinstance(expected, NoDataPart):
        assert answer.no_data.reason == expected.no_data.reason
        assert answer.no_data.message == expected.no_data.message
        return
    assert answer.spec.spec_id == expected.spec.spec_id


def test_populations_each_listed_alone_refuse_together(monkeypatch: pytest.MonkeyPatch):
    _off_official_finance(monkeypatch, COMMITMENTS_MEMBER)
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    members = (COMMITMENTS_MEMBER, IMPUTED_MEMBER)
    patch_coverage(
        monkeypatch,
        [
            (COMMITMENTS_MEMBER, "crs", FRA, ETH, [2021]),
            (IMPUTED_MEMBER, "imputed", FRA, ETH, [2021]),
        ],
        role_names=dict.fromkeys(members, names),
        facet_metadata={
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
            "imputed": FacetMetadata(provenance_id=IMPUTED_PROVENANCE, unit="USD"),
        },
    )
    monkeypatch.setitem(
        get_index().side_classes,
        ("destination", IMPUTED_PROVENANCE),
        frozenset({"official", "private", "residual"}),
    )
    part = {
        "entities": [
            _LISTED_OFFICIAL,
            {"role": "to", "text": "all recipients", "members": True},
        ],
        "time": "2021",
        "variable": "aid",
    }

    (answer,) = offline_resolve(
        parsed(part),
        graph=whole_total_graph(members=members, variable="aid"),
        llm=ScriptedLLM("aid"),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    ).parts

    assert isinstance(answer, NoDataPart), answer
    assert answer.no_data.reason == "entity_role_not_admitted"
    assert answer.no_data.message == (
        'No source of the "aid" data can list "official donors" and "all recipients" member '
        "by member together, though each can be listed alone. Search for them separately, or "
        "ask for their totals."
    )


def _index_declared_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    """A member the fake graph has no arcs for would read as declaring no role, and a side opened
    with no place named elects its role class over the whole index family.
    """
    rows = {row.dcid: row for row in get_index().statvars}
    recorded = FakeGraph.node_observation_properties_batch

    def declared(graph: FakeGraph, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        held = recorded(graph, dcids)
        return {
            dcid: held.get(dcid)
            or (tuple(rows[dcid].observation_properties) if dcid in rows else ())
            for dcid in dcids
        }

    monkeypatch.setattr(FakeGraph, "node_observation_properties_batch", declared)


@pytest.mark.parametrize(
    "official",
    [pytest.param(True, id="with-official-donors"), pytest.param(False, id="without")],
)
def test_three_populations_each_take_their_own_outcome(
    monkeypatch: pytest.MonkeyPatch, official: bool
):
    coverage(monkeypatch)
    _index_declared_roles(monkeypatch)
    part = {
        "entities": [
            *([_LISTED_OFFICIAL] if official else []),
            {"role": "from", "text": "all donors", "members": True},
            {"role": "to", "text": "all recipients"},
        ],
        "time": "2021",
        "variable": VARIABLE,
    }

    (answer,) = _resolve(part).parts

    assert isinstance(answer, DefinitePart), answer
    spec = answer.spec
    assert [source.ref for source in spec.resolved.trace.resolved_sources] == [CRS_PROVENANCE]
    assert spec.definition.identity.entities == {}
    assert spec.definition.identity.open_roles == ["origin"]
    assert [(departure.code, departure.asked) for departure in answer.departures] == [
        ("whole_total_unpublished", "all recipients")
    ]
    assert [w.code for w in answer.warnings if w.code == "role_scope_defaulted"] == []


@pytest.mark.parametrize(
    ("listed", "named", "side"),
    [
        pytest.param(
            {"role": "to", "text": "all recipients", "members": True},
            FROM_FRANCE,
            "destination",
            id="all-recipients",
        ),
        pytest.param(
            {"role": "from", "text": "all donors", "members": True},
            TO_ETHIOPIA,
            "origin",
            id="all-donors",
        ),
    ],
)
def test_a_side_a_listed_population_opens_warns_no_role_scope_defaulted(
    monkeypatch: pytest.MonkeyPatch, listed: dict[str, Any], named: dict[str, Any], side: str
):
    coverage(monkeypatch)
    part = {"entities": [named, listed], "time": "2021", "variable": VARIABLE}
    role = "donor" if side == "origin" else "recipient"
    opened = {"entities": [named], "open_roles": [role], "time": "2021", "variable": VARIABLE}

    def defaulted(part: dict[str, Any]) -> list[str]:
        answer = _part(_resolve(part, crs_first=True))
        assert answer.spec.definition.identity.open_roles == [side]
        return [w.code for w in answer.warnings if w.code == "role_scope_defaulted"]

    assert defaulted(part) == []
    assert defaulted(opened) != []


def test_a_whole_population_asked_member_by_member_beside_a_named_donor_warns(
    monkeypatch: pytest.MonkeyPatch,
):
    coverage(monkeypatch)
    listed = {
        "entities": [
            TO_ETHIOPIA,
            {"text": "France"},
            {"role": "from", "text": "all donors", "members": True},
        ],
        "time": "2021",
        "variable": VARIABLE,
    }
    opened = {
        "entities": [TO_ETHIOPIA, {"text": "France"}],
        "open_roles": ["donor"],
        "time": "2021",
        "variable": VARIABLE,
    }

    def dropped(part: dict[str, Any]) -> list[str]:
        answer = _part(_resolve(part))
        assert _origin(answer.spec) == [FRA]
        return [w.message for w in answer.warnings if w.code == "query_qualifier_dropped"]

    assert dropped(listed) == dropped(opened) != []


# The text names no donor outside the total, since DAC2a's ODA donor side has no private donor.
_OFFICIAL_SHOWN = "official donors (DAC), the source's total for every official donor."


@pytest.mark.parametrize(
    ("part", "text"),
    [
        pytest.param(
            {"entities": [TO_ETHIOPIA], "time": "2021", "variable": VARIABLE},
            f"No donor was named, so this shows {_OFFICIAL_SHOWN} To list each donor, search "
            "again with open_roles ['donor'].",
            id="no-donor-named",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA, {"role": "from", "text": "all donors"}],
                "time": "2021",
                "variable": VARIABLE,
            },
            f"You asked for all donors. This shows {_OFFICIAL_SHOWN} To list each donor, "
            "search again with open_roles ['donor'] in place of all donors.",
            id="all-donors-named",
        ),
        pytest.param(
            {
                "entities": [
                    TO_ETHIOPIA,
                    {"role": "from", "text": "all donors including private"},
                ],
                "time": "2021",
                "variable": VARIABLE,
            },
            f"You asked for all donors including private. This shows {_OFFICIAL_SHOWN} To list "
            "each donor, search again with open_roles ['donor'] in place of all donors including "
            "private.",
            id="all-donors-including-private",
        ),
        pytest.param(
            {"entities": [FROM_FRANCE], "time": "2021", "variable": VARIABLE},
            "No recipient was named, so this shows all recipients (DAC), the source's total for "
            "every recipient, which includes aid not allocated to a country. To list each "
            "recipient, search again with open_roles ['recipient'].",
            id="no-recipient-named",
        ),
    ],
)
def test_a_side_read_whole_departs_with_the_way_back_to_its_members(
    monkeypatch: pytest.MonkeyPatch, part: dict[str, Any], text: str
):
    coverage(monkeypatch)

    departures = _part(_resolve(part)).departures
    (departure,) = [departure for departure in departures if departure.code == "whole_total_read"]

    assert departure.text == text
    assert ("official_donors_read" in [d.code for d in departures]) is (
        departure.binding_ref == "origin:"
    )


@pytest.mark.parametrize("private", [True, False], ids=["donor-left-out", "none-left-out"])
def test_official_donors_read_departs_only_where_coverage_left_a_donor_out(
    monkeypatch: pytest.MonkeyPatch, private: bool
):
    """An unnamed donor side of DAC2a's ODA departs `official_donors_read` where the coverage
    view left a private donor's rows out of the variable, and not where it left none."""
    coverage(monkeypatch, private=private)

    departures = _part(
        _resolve({"entities": [TO_ETHIOPIA], "time": "2021", "variable": VARIABLE})
    ).departures

    assert ("official_donors_read" in [d.code for d in departures]) is private


_EXTRACTED_ETHIOPIA = entity("Ethiopia", "destination")


def _raw(
    query: str,
    *,
    dropped: tuple[str, ...] = (),
    breakdowns: tuple[str, ...] = (),
    entities: tuple[dict, ...] = (),
    members: tuple[str, ...] = (),
) -> DefinitePart:
    part = {
        "measure": VARIABLE,
        "qualifiers": list(dropped),
        "breakdowns": list(breakdowns),
        "members": list(members),
    }
    return _part(
        offline_resolve(
            ResolveRequest(input=RawTextInput(query=query)),
            graph=whole_total_graph(),
            llm=ScriptedLLM(parts=[part], entities=(_EXTRACTED_ETHIOPIA, *entities)),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )
    )


@pytest.mark.parametrize(
    ("query", "extracted"),
    [
        pytest.param(
            "official development assistance to Ethiopia by donor",
            {"breakdowns": ("donor",)},
            id="by-donor-read-as-a-breakdown",
        ),
        pytest.param(
            "official development assistance to Ethiopia by donor",
            {"dropped": ("by donor",)},
            id="by-donor-dropped",
        ),
        pytest.param(
            "official development assistance to Ethiopia for each donor",
            {"breakdowns": ("donor",)},
            id="each-donor-read-as-a-breakdown",
        ),
        pytest.param(
            "official development assistance to Ethiopia from each donor",
            {"dropped": ("from each donor",)},
            id="each-donor-dropped",
        ),
        pytest.param(
            "official development assistance to Ethiopia from every donor",
            {"entities": (entity("every donor", "origin"),), "members": ("origin",)},
            id="every-donor-read-as-a-place",
        ),
    ],
)
def test_a_raw_text_breakdown_by_a_role_lists_its_members(
    monkeypatch: pytest.MonkeyPatch, query: str, extracted: dict[str, Any]
):
    coverage(monkeypatch)

    answer = _raw(query, **extracted)

    spec = answer.spec
    assert spec.definition.identity.open_roles == ["origin"]
    assert _origin(spec) is None
    assert _whole_read(answer) is None
    assert [d.code for d in answer.departures if d.code == "operation_not_applied"] == []
    assert [w.code for w in answer.warnings if w.code == "query_qualifier_dropped"] == []


@pytest.mark.parametrize(
    ("query", "phrase"),
    [
        pytest.param(
            "total official development assistance to Ethiopia across donors",
            "across donors",
            id="sum-across-donors",
        ),
        pytest.param(
            "official development assistance to Ethiopia by donor",
            "by donor",
            id="sum-by-donor",
        ),
    ],
)
def test_a_sum_tagged_with_breakdown_words_keeps_its_operation(
    monkeypatch: pytest.MonkeyPatch, query: str, phrase: str
):
    """ "By" or "across" a role reads as a breakdown only on a rank. A parsed part's sum
    tagged with either keeps its operation on the part and departs as not applied, as any
    operation Search does not run."""
    coverage(monkeypatch)

    answer = _part(
        _resolve(
            {
                "entities": [TO_ETHIOPIA],
                "operations": [{"over": "origin", "phrase": phrase, "verb": "aggregate"}],
                "variable": VARIABLE,
            }
        )
    )

    assert [(op.verb, op.phrase) for op in answer.operations] == [("aggregate", phrase)]
    assert [
        departure.asked
        for departure in answer.departures
        if departure.code == "operation_not_applied"
    ] == [phrase]


def test_a_raw_text_side_read_whole_names_the_words_that_list_its_members(
    monkeypatch: pytest.MonkeyPatch,
):
    coverage(monkeypatch)

    answer = _raw("official development assistance to Ethiopia")

    (departure,) = [d for d in answer.departures if d.code == "whole_total_read"]
    assert departure.text.endswith('To list each donor, add "for each donor" to the question.')


# DAC2b's net other official flows member, a family DAC2a and the CRS do not publish, with
# the bindings that settle it to one StatVar. "Other official flows" names its aid type.
_DAC2B_MEMBER = "Amount_FinancialFlow_Net_Disbursement_DAC2bAidType972_Nominal"
_DAC2B_DRAFTED = tuple(
    SlotBindingDraft(axis="how", property_dcid=prop, kind="value", value_dcids=[value])
    for prop, value in (
        ("dac2bAidType", "DAC2bAidType972"),
        ("financialFlowType", "Disbursement"),
        ("nettingBasis", "Net"),
    )
)


def _dac2b_part(
    monkeypatch: pytest.MonkeyPatch, part: dict[str, Any], *, origin: str, destination: str
) -> DefinitePart:
    patch_coverage(
        monkeypatch,
        [(_DAC2B_MEMBER, "dac2b", origin, destination, [2020])],
        role_names={
            _DAC2B_MEMBER: RoleNames(donor="financingProvider", recipient="financingRecipient")
        },
        facet_metadata={"dac2b": FacetMetadata(provenance_id=_DAC2B, unit="USD")},
    )
    response = offline_resolve(
        parsed(part),
        graph=whole_total_graph(members=(_DAC2B_MEMBER,), variable=part["variable"]),
        llm=ScriptedLLM(part["variable"], drafted=_DAC2B_DRAFTED),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    return _part(response)


def test_a_total_dac2b_publishes_unmarked_binds_as_a_named_party(
    monkeypatch: pytest.MonkeyPatch,
):
    part = {
        "entities": [FROM_FRANCE, {"role": "to", "text": "all recipients"}],
        "time": "2020",
        "variable": "other official flows",
    }

    answer = _dac2b_part(monkeypatch, part, origin=FRA, destination=ALL_RECIPIENTS)

    spec = answer.spec
    assert spec.definition.identity.entities == {
        "destination": [ALL_RECIPIENTS],
        "origin": [FRA],
    }
    assert _group(spec, "destination") is None
    assert [
        departure.code
        for departure in answer.departures
        if departure.code in ("whole_total_read", "whole_total_unpublished")
    ] == []


@pytest.mark.parametrize(
    ("elected", "menu", "official_keyed"),
    [
        pytest.param(_DAC2B, (), False, id="dac2b-alone"),
        pytest.param(_DAC2B, (DAC2A,), True, id="dac2b-with-a-dac2a-alternate"),
        pytest.param(DAC2A, (), True, id="dac2a"),
    ],
)
def test_all_donors_keys_the_official_label_where_some_shape_reads_official_donors_alone(
    elected: str, menu: tuple[str, ...], official_keyed: bool
):
    state = SimpleNamespace(
        entities=[],
        place_sets={},
        whole_named={"all donors": (OFFICIAL, PRIVATE)},
        shape_draft=SimpleNamespace(named_dataset=elected),
        capped_shapes=[SimpleNamespace(named_dataset=dataset) for dataset in menu],
    )

    words = group_request_names(state)  # ty: ignore[invalid-argument-type]

    assert (_OFFICIAL_LABEL in words) is official_keyed
    assert "all donors including private" in words
    assert set(words.values()) == {"all donors"}


def test_the_official_donors_total_departs_official_donors_read_on_oda_alone(
    monkeypatch: pytest.MonkeyPatch,
):
    coverage(monkeypatch)
    dac2a = _part(_resolve({"entities": [TO_ETHIOPIA], "time": "2021", "variable": VARIABLE}))
    dac2b = _dac2b_part(
        monkeypatch,
        {"entities": [TO_ETHIOPIA], "time": "2020", "variable": "other official flows"},
        origin=OFFICIAL,
        destination=ETH,
    )

    def read(answer: DefinitePart) -> str:
        (text,) = [d.text for d in answer.departures if d.code == "whole_total_read"]
        return text

    assert _group(dac2a.spec, "origin") == _OFFICIAL_SERVED
    assert _group(dac2b.spec, "origin") == _OFFICIAL_SERVED
    assert "Private donors" not in read(dac2a)
    assert "Private donors" not in read(dac2b)
    assert [d.code for d in dac2a.departures if d.code == "official_donors_read"] == [
        "official_donors_read"
    ]
    assert "official_donors_read" not in [d.code for d in dac2b.departures]


def test_a_describe_restores_the_whole_population_from_the_identity(
    monkeypatch: pytest.MonkeyPatch,
):
    coverage(monkeypatch)
    first = _spec(_resolve({"entities": [TO_ETHIOPIA], "time": "2021", "variable": VARIABLE}))

    answer = _described(first.definition.identity)
    assert answer.spec.spec_id == first.spec_id
    assert _group(answer.spec, "origin") == _OFFICIAL_SERVED
    (departure,) = [d for d in answer.departures if d.code == "whole_total_read"]
    assert departure.asked is None
    assert departure.text.startswith(f"This shows {_OFFICIAL_SHOWN}")
    assert "official_donors_read" in [d.code for d in answer.departures]


@pytest.mark.parametrize(
    ("dcids", "datasets", "years", "reading"),
    [
        pytest.param([OFFICIAL], [DAC2A], None, ("origin", ("official",)), id="official-dac2a"),
        pytest.param([OFFICIAL], [_DAC2B], None, ("origin", ("official",)), id="official-dac2b"),
        pytest.param([OFFICIAL], [CRS_PROVENANCE], None, None, id="official-crs"),
        pytest.param([PRIVATE], [DAC2A], None, None, id="private-alone"),
        pytest.param(
            [PRIVATE, OFFICIAL], [DAC2A], None, ("origin", ("official", "private")), id="set"
        ),
        pytest.param([PRIVATE, OFFICIAL], [_DAC2B], None, None, id="set-dac2b"),
        pytest.param(
            [ALL_RECIPIENTS],
            [DAC2A],
            (2021, 2021),
            ("destination", ("official", "residual")),
            id="recipients-2021",
        ),
        pytest.param([ALL_RECIPIENTS], [DAC2A], (1983, 1983), None, id="recipients-1983"),
        pytest.param([ALL_RECIPIENTS], [DAC2A], None, None, id="recipients-no-period"),
        pytest.param([ALL_RECIPIENTS], [_DAC2B], (2021, 2021), None, id="recipients-dac2b"),
        pytest.param([ALL_RECIPIENTS], [], (2021, 2021), None, id="no-dataset"),
    ],
)
def test_a_side_reads_whole_where_every_dataset_marks_its_parties(dcids, datasets, years, reading):
    asked = None if years is None else YearsAsked(*years)
    result = whole_reading(dcids, datasets=datasets, years=asked)

    assert (None if result is None else (result.axis, result.whole_of)) == reading


@pytest.mark.parametrize(
    ("dcids", "datasets", "covers"),
    [
        pytest.param([ALL_RECIPIENTS], [CRS_PROVENANCE], True, id="crs-recipients"),
        pytest.param([OFFICIAL, PRIVATE], [CRS_PROVENANCE], True, id="crs-all-donors"),
        pytest.param([OFFICIAL], [CRS_PROVENANCE], False, id="crs-official-donors"),
        pytest.param([OFFICIAL], [_DAC1], True, id="dac1-official-donors"),
        pytest.param([ALL_RECIPIENTS], [DAC2A], False, id="dac2a-marks-the-recipients"),
        pytest.param(
            [ALL_RECIPIENTS], [_DAC2B], False, id="dac2b-publishes-the-recipients-unmarked"
        ),
        pytest.param([_DEVELOPING], [CRS_PROVENANCE], True, id="crs-developing-countries"),
        pytest.param([_DEVELOPING], [IMPUTED_PROVENANCE], True, id="imputed-developing-countries"),
        pytest.param([_DEVELOPING], [DAC2A], False, id="dac2a-publishes-the-developing-countries"),
        pytest.param(
            [_DEVELOPING],
            [CRS_PROVENANCE, _DAC2B],
            False,
            id="dac2b-publishes-the-developing-countries",
        ),
        pytest.param([_DEVELOPING], [_DAC1], False, id="dac1-names-no-recipient-list"),
        pytest.param([_DEVELOPING], [_IDS], False, id="ids-lists-its-debtors"),
        pytest.param([ALL_RECIPIENTS], ["provenance/Unindexed"], False, id="no-party-held"),
        pytest.param([ALL_RECIPIENTS], [], False, id="no-dataset"),
    ],
)
def test_a_population_covers_a_side_its_datasets_publish_no_total_of(dcids, datasets, covers):
    assert covers_unpublished(dcids, datasets=datasets) is covers


_RECIPIENTS_GROUP = {
    "label": "all recipients (DAC)",
    "side_classes": ["official", "residual"],
    "total": ALL_RECIPIENTS,
    "whole_of": ["official", "residual"],
}


@pytest.mark.parametrize(
    ("part", "whole", "destination", "listed"),
    [
        pytest.param(
            {
                "entities": [FROM_FRANCE, {"role": "to", "text": "all recipients"}],
                "time": "2021",
                "variable": VARIABLE,
            },
            True,
            [ALL_RECIPIENTS],
            [],
            id="all-recipients-named",
        ),
        pytest.param(
            {"entities": [FROM_FRANCE], "time": "2021", "variable": VARIABLE},
            True,
            [ALL_RECIPIENTS],
            [],
            id="no-recipient-named",
        ),
        pytest.param(
            {
                "entities": [FROM_FRANCE, {"role": "to", "text": "all recipients"}],
                "time": "1983",
                "variable": VARIABLE,
            },
            False,
            [ALL_RECIPIENTS],
            [],
            id="all-recipients-named-before-the-window",
        ),
        pytest.param(
            {"entities": [FROM_FRANCE], "variable": VARIABLE},
            False,
            None,
            [],
            id="no-period",
        ),
        pytest.param(
            {
                "entities": [FROM_FRANCE],
                "operations": [
                    {"over": "destination", "phrase": "top 10 recipients", "verb": "rank"}
                ],
                "time": "2021",
                "variable": VARIABLE,
            },
            False,
            None,
            [],
            id="recipients-ranked",
        ),
    ],
)
def test_a_recipient_side_reads_whole_inside_the_window(
    monkeypatch: pytest.MonkeyPatch,
    part: dict[str, Any],
    destination: list[str] | None,
    whole: bool,
    listed: list[dict[str, str]],
):
    coverage(monkeypatch, years=(1983, 2021))

    answer = _part(_resolve(part))

    spec = answer.spec
    assert spec.definition.identity.entities.get("destination") == destination
    assert _origin(spec) == [FRA]
    assert _group(spec, "destination") == (_RECIPIENTS_GROUP if whole else None)
    assert (_whole_read(answer) is not None) == whole
    assert _available(answer) == listed


def test_ranked_recipients_under_total_oda_state_the_total_beside_them(
    monkeypatch: pytest.MonkeyPatch,
):
    coverage(monkeypatch, years=(1983, 2021))
    ranked = _part(
        _resolve(
            {
                "entities": [FROM_FRANCE],
                "operations": [
                    {"over": "destination", "phrase": "top 10 recipients", "verb": "rank"}
                ],
                "time": "2021",
                "variable": VARIABLE,
            }
        )
    )

    answer = _under_total_oda(ranked.spec)

    assert (answer.spec.definition.identity.facets or {}).get("provenance") is None
    assert [warning["total"] for warning in _available(answer) if warning] == [ALL_RECIPIENTS]


@pytest.mark.parametrize(
    ("official", "entities"),
    [
        pytest.param(True, {"origin": [OFFICIAL]}, id="donors-total-held"),
        pytest.param(False, {"destination": [ALL_RECIPIENTS]}, id="no-donors-total-series"),
    ],
)
def test_both_sides_unnamed_bind_one_total(
    monkeypatch: pytest.MonkeyPatch, official: bool, entities: dict[str, list[str]]
):
    coverage(monkeypatch, official=official)

    answer = _part(_resolve({"time": "2021", "variable": VARIABLE}))

    assert answer.spec.definition.identity.entities == entities
    assert _available(answer) == []


def test_a_named_whole_population_leaves_the_other_side_without_a_total(
    monkeypatch: pytest.MonkeyPatch,
):
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            (DAC2A_MEMBER, "dac2a", OFFICIAL, ALL_RECIPIENTS, [2021]),
            (DAC2A_MEMBER, "dac2a", OFFICIAL, ETH, [2021]),
        ],
        role_names={DAC2A_MEMBER: names},
        facet_metadata={"dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD")},
    )
    part = {
        "entities": [{"role": "from", "text": "official donors"}],
        "time": "2021",
        "variable": VARIABLE,
    }

    answer = _part(_resolve(part))

    spec = answer.spec
    assert spec.definition.identity.entities == {"origin": [OFFICIAL]}
    assert _group(spec, "origin") == _OFFICIAL_SERVED
    assert _group(spec, "destination") is None
    assert _whole_read(answer) == ("origin:", "official donors")


def test_a_named_whole_population_asks_for_its_side():
    france = PlaceSet(
        name="France", kind="place", node=PlaceNode(dcid=FRA, graph_types=("Country",))
    )
    state = SimpleNamespace(
        entities=["France", "all recipients"],
        place_sets={"France": france},
        whole_named={"all recipients": (ALL_RECIPIENTS,)},
        entity_roles={
            "France": [DoorRole(axis="origin", span="from")],
            "all recipients": [DoorRole(axis="destination", span="to")],
        },
        operations=(),
    )

    assert query_role_axes(cast(ResolveState, state)) == {"origin", "destination"}


def _answers_for(response: ResolveResponse, text: str, side: str) -> bool:
    (part,) = response.parts
    if not isinstance(part, DefinitePart):
        return True
    if part.spec.definition.identity.entities.get(side):
        return True
    return any(departure.asked == text for departure in part.departures)


_ALL_RECIPIENTS_NAMED = [FROM_FRANCE, {"role": "to", "text": "all recipients"}]


@pytest.mark.parametrize(
    ("part", "text", "side", "crs_first"),
    [
        pytest.param(
            {"entities": _ALL_RECIPIENTS_NAMED, "variable": VARIABLE},
            "all recipients",
            "destination",
            False,
            id="all-recipients-no-period",
        ),
        pytest.param(
            {"entities": _ALL_RECIPIENTS_NAMED, "time": "1983", "variable": VARIABLE},
            "all recipients",
            "destination",
            False,
            id="all-recipients-before-the-window",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA, {"role": "from", "text": "all donors"}],
                "time": "2021",
                "variable": VARIABLE,
            },
            "all donors",
            "origin",
            True,
            id="crs-first-all-donors",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA, {"role": "from", "text": "official donors"}],
                "time": "2021",
                "variable": VARIABLE,
            },
            "official donors",
            "origin",
            True,
            id="crs-first-official-donors",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA, {"role": "from", "text": "official donors"}],
                "sources": _CRS_NAMED,
                "time": "2021",
                "variable": VARIABLE,
            },
            "official donors",
            "origin",
            True,
            id="crs-named-official-donors",
        ),
        pytest.param(
            {
                "entities": [TO_ETHIOPIA, {"role": "from", "text": "all donors"}],
                "sources": _CRS_NAMED,
                "time": "2021",
                "variable": VARIABLE,
            },
            "all donors",
            "origin",
            True,
            id="crs-named-all-donors",
        ),
        pytest.param(
            {
                "entities": [
                    TO_ETHIOPIA,
                    {"role": "from", "text": "all donors including private"},
                ],
                "time": "2021",
                "variable": VARIABLE,
            },
            "all donors including private",
            "origin",
            True,
            id="crs-first-all-donors-including-private",
        ),
        pytest.param(
            {
                "entities": _ALL_RECIPIENTS_NAMED,
                "sources": _CRS_NAMED,
                "time": "2021",
                "variable": VARIABLE,
            },
            "all recipients",
            "destination",
            True,
            id="crs-named-all-recipients",
        ),
    ],
)
def test_a_whole_population_no_total_reads_still_answers_for_its_text(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    part: dict[str, Any],
    text: str,
    side: str,
    crs_first: bool,
):
    if "sources" in part:
        request.getfixturevalue(source_catalogue.__name__)
    coverage(monkeypatch, years=(1983, 2021))

    response = _resolve(part, crs_first=crs_first)

    assert _answers_for(response, text, side)


def test_an_alternate_is_walked_once_under_the_assignment_judged_before_its_walk(
    monkeypatch: pytest.MonkeyPatch,
):
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            (DAC2A_MEMBER, "dac2a", OFFICIAL, FRA, [2021]),
            (DAC2A_MEMBER, "dac2a", FRA, ETH, [2021]),
            (DAC2A_ATTRIBUTED, "dac2a", FRA, ETH, [2021]),
        ],
        role_names=dict.fromkeys((DAC2A_MEMBER, DAC2A_ATTRIBUTED), names),
        facet_metadata={"dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD")},
    )
    judged: list[int] = []
    walked: list[frozenset[str]] = []
    judge = phase_place_materialise.settle_shape
    walk = phase_place_materialise.walk_alternate

    def recording_judge(state: Any, shape: Any, *args: Any, **kwargs: Any) -> Any:
        if shape.meas_prop_dcid == "attributedAmount":
            judged.append(id(shape))
        return judge(state, shape, *args, **kwargs)

    def recording_walk(**kwargs: Any) -> Any:
        if kwargs["shape"].meas_prop_dcid == "attributedAmount":
            walked.append(frozenset(kwargs["role_keys"].bound))
        return walk(**kwargs)

    monkeypatch.setattr(phase_place_materialise, "settle_shape", recording_judge)
    monkeypatch.setattr(phase_place_materialise, "walk_alternate", recording_walk)
    graph = whole_total_graph(members=(DAC2A_MEMBER, DAC2A_ATTRIBUTED), variable="aid")

    offline_resolve(
        parsed(_UNNAMED_PART),
        graph=graph,
        llm=ScriptedLLM(
            "aid",
            drafted=(
                SlotBindingDraft(
                    axis="how",
                    property_dcid="dac2aAidType",
                    kind="value",
                    value_dcids=["DAC2aAidType206"],
                ),
            ),
            also_plausible=[1],
        ),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        materialise_graph=member_walk_reader(graph),
    )

    assert len(judged) == 1, judged
    assert walked == [frozenset()], walked


def test_naming_the_served_dataset_leaves_the_declared_datasets_as_they_were():
    """Binding repair reads the shape's declared datasets before the served one is named, which is
    safe only while every family of the packaged index has one publisher.
    """
    families = [family for found in get_index().families_by_five_tuple.values() for family in found]

    assert families
    assert [family.datasets for family in families if len(family.datasets) != 1] == []


# Each grid entry: the all-recipients marker's last year, the years asked, how stale the newest year
# may be, and how far before the marker's last year France's series ends.
_TRAILING_GRID = [
    pytest.param(
        named,
        last,
        years,
        stale,
        lag,
        1960,
        id=f"{label}-last{last}-n{years}-s{stale}-lag{lag}",
    )
    for named, label in ((True, "named"), (False, "unnamed"))
    for last in (2023, 2024, 2025)
    for years in (5, 40, 41, 42)
    for stale in (0, 3)
    for lag in (0, 1)
] + [
    # The read's first year falls after the span would start (`dates.TrailingSpan.settled`).
    pytest.param(
        named,
        last,
        years,
        3,
        0,
        first,
        id=f"{label}-last{last}-n{years}-from{first}",
    )
    for named, label in ((True, "named"), (False, "unnamed"))
    for last in (2024, 2025)
    for years in (40, 41, 42, 45)
    for first in (1983, 1984, 1990)
]


@pytest.mark.parametrize(("named", "last", "years", "stale", "lag", "first"), _TRAILING_GRID)
def test_a_trailing_ask_and_the_describe_of_its_spec_read_the_whole_total_alike(
    monkeypatch: pytest.MonkeyPatch,
    named: bool,
    last: int,
    years: int,
    stale: int,
    lag: int,
    first: int,
):
    _with_recipients_marker(monkeypatch, (1984, last))
    _in_2026(monkeypatch, stale=stale, min_year=first)
    coverage(monkeypatch, years=tuple(range(1960, last - lag + 1)))
    entities = _ALL_RECIPIENTS_NAMED if named else [FROM_FRANCE]

    ask = _part(
        _resolve({"entities": entities, "time": f"last {years} years", "variable": VARIABLE})
    )
    again = _described(ask.spec.definition.identity)

    assert again.spec.definition.identity == ask.spec.definition.identity
    assert _group(again.spec, "destination") == _group(ask.spec, "destination")
    assert (_whole_read(again) is None) == (_whole_read(ask) is None)


def _with_private_donors_marker(monkeypatch: pytest.MonkeyPatch, years: tuple[int, int]) -> None:
    party = get_index().parties[PRIVATE]
    monkeypatch.setitem(
        get_index().parties,
        PRIVATE,
        dataclasses.replace(
            party,
            whole=tuple(
                dataclasses.replace(marker, years=years) if marker.dataset == DAC2A else marker
                for marker in party.whole
            ),
        ),
    )


def _described_over(ask: DefinitePart, year: int | None) -> DefinitePart:
    identity = ask.spec.definition.identity
    if year is not None:
        identity = identity.model_copy(
            update={"requested_window": IdentityWindowRange(start_year=year, end_year=year)}
        )
    return _described(identity)


@pytest.mark.parametrize(
    ("asked", "moved_to"),
    [
        pytest.param(2021, None, id="read-whole"),
        pytest.param(1995, None, id="before-the-private-marker"),
        pytest.param(1995, 2021, id="moved-into-the-private-marker"),
        pytest.param(2021, 1995, id="moved-out-of-the-private-marker"),
    ],
)
def test_a_whole_total_set_and_the_describe_of_its_spec_state_the_donor_group_alike(
    monkeypatch: pytest.MonkeyPatch, asked: int, moved_to: int | None
):
    _with_private_donors_marker(monkeypatch, (2009, 2024))
    coverage(monkeypatch, years=tuple(range(1990, 2024)))
    entities = [TO_ETHIOPIA, {"role": "from", "text": "all donors including private"}]

    ask = _part(_resolve({"entities": entities, "time": str(asked), "variable": VARIABLE}))
    again = _described_over(ask, moved_to)

    assert _origin(ask.spec) == [OFFICIAL]
    assert _group(ask.spec, "origin") == _OFFICIAL_SERVED
    assert _group(again.spec, "origin") == _OFFICIAL_SERVED


_RETIRED_DONOR_GROUP = EntityGroup(
    label="all donors including private", group_id="groups/G7", whole_of=["official"]
)


_ALL_DONORS_INCLUDING_PRIVATE = {"role": "from", "text": "all donors including private"}


@pytest.mark.parametrize(
    ("donors", "posted", "year", "refused"),
    [
        pytest.param(
            FROM_FRANCE,
            EntityGroup(
                label="all donors including private", ref="dc/g/Africa", whole_of=["official"]
            ),
            1995,
            False,
            id="ref-whose-members-differ",
        ),
        pytest.param(
            _ALL_DONORS_INCLUDING_PRIVATE, _RETIRED_DONOR_GROUP, 1995, True, id="retired-group-id"
        ),
        pytest.param(
            _ALL_DONORS_INCLUDING_PRIVATE,
            _RETIRED_DONOR_GROUP,
            2021,
            True,
            id="retired-group-id-read-whole",
        ),
    ],
)
def test_a_whole_group_posted_on_a_role_not_read_whole_is_checked_as_any_group(
    monkeypatch: pytest.MonkeyPatch,
    donors: dict[str, str],
    posted: EntityGroup,
    year: int,
    refused: bool,
):
    _with_private_donors_marker(monkeypatch, (2009, 2024))
    coverage(monkeypatch, years=tuple(range(1990, 2024)))
    entities = [TO_ETHIOPIA, donors]
    ask = _part(_resolve({"entities": entities, "time": str(year), "variable": VARIABLE}))
    payload = DefinitionPayload(
        identity=ask.spec.definition.identity, entity_groups={"origin": posted}
    )

    if refused:
        with pytest.raises(EngineInputError) as raised:
            definition_named_groups(payload, graph=whole_total_graph(), deadline=None)
        assert raised.value.code == "request_invalid"
        return
    assert definition_named_groups(payload, graph=whole_total_graph(), deadline=None) == ()


def test_a_trailing_ask_naming_all_recipients_reads_them_whole_as_its_resubmit_does(
    monkeypatch: pytest.MonkeyPatch,
):
    _with_recipients_marker(monkeypatch, (1984, 2024))
    _in_2026(monkeypatch)
    coverage(monkeypatch, years=tuple(range(1960, 2025)))
    settle = phase_answer.settle_trailing

    def passed_over_in_1989(mat, filtered, **kwargs):
        return settle(dataclasses.replace(mat, passed_over_newest_year=1989), filtered, **kwargs)

    monkeypatch.setattr(phase_answer, "settle_trailing", passed_over_in_1989)

    ask = _part(
        _resolve({"entities": _ALL_RECIPIENTS_NAMED, "time": "last 45 years", "variable": VARIABLE})
    )
    again = _described(ask.spec.definition.identity)

    window = ask.spec.definition.identity.requested_window
    assert (window.start_year, window.end_year) == (1990, 2024)
    whole = _group(ask.spec, "destination")
    assert whole is not None and whole["whole_of"] == ["official", "residual"]
    assert _group(again.spec, "destination") == whole
    assert _whole_read(ask) is not None and _whole_read(again) is not None


def _with_recipients_marker(monkeypatch: pytest.MonkeyPatch, years: tuple[int, int]) -> None:
    party = get_index().parties[ALL_RECIPIENTS]
    monkeypatch.setitem(
        get_index().parties,
        ALL_RECIPIENTS,
        dataclasses.replace(
            party,
            whole=tuple(
                dataclasses.replace(marker, years=years) if marker.dataset == DAC2A else marker
                for marker in party.whole
            ),
        ),
    )


def _in_2026(monkeypatch: pytest.MonkeyPatch, *, stale: int = 3, min_year: int = 1960) -> None:
    monkeypatch.setattr(
        scope_window_module,
        "SETTINGS",
        ScopeWindowSettings(trailing_stale_years=stale, scope_min_year=min_year),
    )
    monkeypatch.setattr(parsed_entry, "current_year", lambda: 2026)
    monkeypatch.setattr(trailing_module, "current_year", lambda: 2026)


@pytest.mark.parametrize(
    "entities",
    [
        pytest.param(_ALL_RECIPIENTS_NAMED, id="named"),
        pytest.param([FROM_FRANCE], id="unnamed"),
    ],
)
def test_a_trailing_span_whose_series_runs_past_the_marker_binds_the_total_as_a_party(
    monkeypatch: pytest.MonkeyPatch, entities: list[dict[str, str]]
):
    _with_recipients_marker(monkeypatch, (1984, 2024))
    _in_2026(monkeypatch)
    coverage(monkeypatch, years=tuple(range(1960, 2026)))

    answer = _part(_resolve({"entities": entities, "time": "last 5 years", "variable": VARIABLE}))

    identity = answer.spec.definition.identity
    assert identity.entities.get("destination") == [ALL_RECIPIENTS]
    assert (identity.requested_window.start_year, identity.requested_window.end_year) == (
        2021,
        2025,
    )
    assert _group(answer.spec, "destination") is None
    assert _whole_read(answer) is None
    # The heading has one where token, the recipient side's.
    (named,) = [
        token.text
        for token in answer.spec.resolved.sentence_plan or []
        if token.segment == "heading" and token.binding_ref == "where:"
    ]
    assert named


@pytest.mark.parametrize(
    "entities",
    [
        pytest.param(_ALL_RECIPIENTS_NAMED, id="named"),
        pytest.param([FROM_FRANCE], id="unnamed"),
    ],
)
def test_a_trailing_span_whose_newest_year_precedes_the_judged_years_answers_no_data(
    monkeypatch: pytest.MonkeyPatch, entities: list[dict[str, str]]
):
    _with_recipients_marker(monkeypatch, (1984, 2024))
    _in_2026(monkeypatch)
    coverage(monkeypatch, years=tuple(range(1960, 2018)))

    response = _resolve({"entities": entities, "time": "last 5 years", "variable": VARIABLE})

    (part,) = response.parts
    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "no_observations"
    assert [(departure.code, departure.binding_ref) for departure in part.departures] == [
        ("year_unavailable", "when:")
    ]


@pytest.mark.parametrize(
    "beside",
    [pytest.param({"role": "from", "text": "private donors"}, id="private-donors")],
)
def test_two_named_donor_totals_read_as_the_whole_set_on_a_describe_of_their_identity(
    monkeypatch: pytest.MonkeyPatch, beside: dict[str, str]
):
    coverage(monkeypatch)
    ask = _part(
        _resolve(
            {
                "entities": [TO_ETHIOPIA, beside, {"role": "from", "text": "official donors"}],
                "time": "2021",
                "variable": VARIABLE,
            }
        )
    )
    again = _described(ask.spec.definition.identity)

    for answer in (ask, again):
        assert sorted(_origin(answer.spec) or ()) == [OFFICIAL, PRIVATE]
    assert ask.spec.resolved.entity_groups is None
    assert _whole_read(ask) is None
    whole_set = _group(again.spec, "origin")
    assert whole_set is not None and whole_set["whole_of"] == ["official", "private"]
    assert _whole_read(again) is not None


@pytest.mark.parametrize(
    ("part", "role", "window", "posted", "whole"),
    [
        pytest.param(
            [
                TO_ETHIOPIA,
                {"role": "from", "text": "official donors"},
                {"role": "from", "text": "private donors"},
            ],
            "origin",
            None,
            EntityGroup(label="official and private donors"),
            "all donors including private",
            id="plain-group-posted-on-a-whole-set",
        ),
        pytest.param(
            _ALL_RECIPIENTS_NAMED,
            "destination",
            (1970, 1971),
            None,
            None,
            id="whole-group-posted-before-the-marker",
        ),
    ],
)
def test_a_role_is_read_whole_only_where_its_group_and_identity_do(
    monkeypatch: pytest.MonkeyPatch,
    part: list[dict[str, str]],
    role: str,
    window: tuple[int, int] | None,
    posted: EntityGroup | None,
    whole: str | None,
):
    coverage(monkeypatch, years=(1970, 1971, 2019, 2020, 2021))
    first = _spec(_resolve({"entities": part, "time": "2021", "variable": VARIABLE}))
    identity = first.definition.identity
    if window is not None:
        identity = identity.model_copy(
            update={
                "requested_window": IdentityWindowRange(start_year=window[0], end_year=window[1])
            }
        )
    if posted is None:
        served = (first.resolved.entity_groups or {})[role]
        assert served.whole_of
    with roles_asked_as({role: served if posted is None else posted}):
        answer = _described(identity)

    group = _group(answer.spec, role)
    assert (None if group is None else (group["label"], bool(group.get("whole_of")))) == (
        None if whole is None else (whole, True)
    )
    assert (_whole_read(answer) is not None) is (whole is not None)


_DEVELOPING_TEXTS = (
    "developing countries",
    "all developing countries",
    "Developing Countries, Total",
)


def _developing_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            (DAC2A_MEMBER, "dac2a", donor, recipient, [2021])
            for donor in (FRA, OFFICIAL)
            for recipient in (ETH, _DEVELOPING)
        ]
        + [(CRS_MEMBER, "crs", FRA, ETH, [2021])],
        role_names=dict.fromkeys((DAC2A_MEMBER, CRS_MEMBER), names),
        facet_metadata={
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
        },
    )


@pytest.mark.parametrize("text", _DEVELOPING_TEXTS)
def test_developing_countries_bind_dac2a_s_own_total_and_leave_the_crs_unnamed(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, text: str
):
    request.getfixturevalue(source_catalogue.__name__)
    _developing_coverage(monkeypatch)
    destinations: dict[tuple[str, ...], list[str] | None] = {}
    named = place_roles._named_wholes

    def recording(state: Any, shape: Any, assignment: Any) -> Any:
        result = named(state, shape, assignment)
        datasets = tuple(row.id for row in declared_datasets(shape, get_index()))
        sets = result.sets.get("destination")
        destinations[datasets] = None if sets is None else sorted(s.node.dcid for s in sets)
        return result

    monkeypatch.setattr(place_roles, "_named_wholes", recording)
    entities = [FROM_FRANCE, {"role": "to", "text": text}]

    _resolve({"entities": entities, "time": "2021", "variable": VARIABLE})
    _resolve(
        {"entities": entities, "sources": _CRS_NAMED, "time": "2021", "variable": VARIABLE},
        crs_first=True,
    )

    assert destinations[(DAC2A,)] == [_DEVELOPING]
    assert destinations[(CRS_PROVENANCE,)] is None


@pytest.mark.parametrize("text", ["ODA recipients", "low and middle income countries"])
def test_a_recipient_phrase_naming_no_dac_total_stays_unresolved(
    monkeypatch: pytest.MonkeyPatch, text: str
):
    _developing_coverage(monkeypatch)

    (part,) = _resolve(
        {
            "entities": [FROM_FRANCE, {"role": "to", "text": text}],
            "time": "2021",
            "variable": VARIABLE,
        }
    ).parts

    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "entity_not_resolved"


def test_aid_to_developing_countries_from_no_donor_named_reads_the_official_donors_total(
    monkeypatch: pytest.MonkeyPatch,
):
    _developing_coverage(monkeypatch)

    answer = _part(
        _resolve(
            {
                "entities": [{"role": "to", "text": "developing countries"}],
                "time": "2021",
                "variable": VARIABLE,
            }
        )
    )

    assert _origin(answer.spec) == [OFFICIAL]
    assert _whole_read(answer) == (role_ref("origin"), None)


@pytest.mark.parametrize(
    "asked",
    [
        pytest.param(
            {
                "entities": [
                    FROM_FRANCE,
                    {"role": "to", "text": "developing countries", "members": True},
                ]
            },
            id="members",
        ),
        pytest.param(
            {
                "entities": [FROM_FRANCE, {"role": "to", "text": "developing countries"}],
                "operations": [
                    {"over": "destination", "phrase": "top developing countries", "verb": "rank"}
                ],
            },
            id="top-developing-countries-receiving-french-aid",
        ),
    ],
)
@pytest.mark.parametrize(
    ("sources", "source"),
    [
        pytest.param(None, DAC2A_BILATERAL, id="dac2a"),
        pytest.param(_CRS_NAMED, CRS_PROVENANCE, id="crs"),
    ],
)
def test_developing_countries_listed_read_the_bilateral_recipients(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    asked: dict[str, Any],
    sources: list[dict[str, str]] | None,
    source: str,
):
    _developing_coverage(monkeypatch)
    extra: dict[str, Any] = {"time": "2021", "variable": VARIABLE}
    if sources is not None:
        request.getfixturevalue(source_catalogue.__name__)
        extra["sources"] = sources
    opened = {"entities": [FROM_FRANCE], "open_roles": ["recipient"], **extra}

    spec = _spec(_resolve({**asked, **extra}, crs_first=sources is not None))

    identity = spec.definition.identity
    assert identity.open_roles == ["destination"]
    pin = (identity.facets or {}).get("provenance")
    assert pin == IdentityBindingValue(ref=source)
    assert spec.spec_id == _spec(_resolve(opened, crs_first=sources is not None)).spec_id


def test_developing_countries_listed_under_total_oda_list_off_dac2a(
    monkeypatch: pytest.MonkeyPatch,
):
    _developing_coverage(monkeypatch)
    request = parsed(
        {
            "entities": [
                FROM_FRANCE,
                {"role": "to", "text": "developing countries", "members": True},
            ],
            "time": "2021",
            "variable": VARIABLE,
        }
    )
    carried = Entry(
        axis="provider",
        option_id="provider:contributions",
        provenance="carried",
        origin=ChoiceOrigin(choice_id="spec_earlier:provider"),
    )
    assert isinstance(request.input, ParsedInput)
    request = ResolveRequest(input=request.input.model_copy(update={"carried_entries": [carried]}))

    spec = _spec(
        offline_resolve(
            request,
            graph=whole_total_graph(variable=VARIABLE),
            llm=ScriptedLLM(VARIABLE),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )
    )

    assert spec.definition.identity.open_roles == ["destination"]
    assert [source.ref for source in spec.resolved.trace.resolved_sources] == [CRS_PROVENANCE]


@pytest.mark.parametrize("text", _DEVELOPING_TEXTS[:2])
def test_developing_countries_on_the_raw_door_name_one_population_read_whole_or_listed(
    monkeypatch: pytest.MonkeyPatch, text: str
):
    _developing_coverage(monkeypatch)
    france = entity("France", "origin")
    recipient = entity(text, "destination")

    def answer(members: bool) -> DefinitePart:
        part = {"measure": VARIABLE, "members": ["destination"] if members else []}
        return _part(
            offline_resolve(
                ResolveRequest(input=RawTextInput(query=f"{VARIABLE} from France to {text}")),
                graph=whole_total_graph(variable=VARIABLE),
                llm=ScriptedLLM(parts=[part], entities=(france, recipient)),
                sdmx=FakeSdmxClient(observations={}, availability={}),
            )
        )

    whole, listed = answer(members=False), answer(members=True)

    for part in (whole, listed):
        assert [(e.text, e.refs) for e in part.entity_refs] == [
            ("France", [FRA]),
            (text, [_DEVELOPING]),
        ]
    assert whole.spec.definition.identity.entities.get("destination") == [_DEVELOPING]
    assert listed.spec.definition.identity.open_roles == ["destination"]
    assert listed.spec.definition.identity.entities.get("destination") is None


def test_developing_countries_as_the_donor_refuse_as_misdirected(
    monkeypatch: pytest.MonkeyPatch,
):
    _developing_coverage(monkeypatch)

    (part,) = _resolve(
        {
            "entities": [
                {"role": "from", "text": "developing countries"},
                {"role": "to", "text": "Africa"},
            ],
            "time": "2021",
            "variable": VARIABLE,
        }
    ).parts

    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "role_incompatible"
    assert part.no_data.entity_terms == ["developing countries"]
    assert part.no_data.message.endswith(
        '"developing countries" names recipients, so it cannot be the providing side of this flow.'
    )
