"""The sources a part lists on the wire and the requests they post (`Part.sources`,
`sources.wire.with_sources`).

The offline tests read `test_minted_sources`' release and coverage: DAC2a's net and gross ODA
from the UK and France to Kenya, the CRS's basic nutrition and humanitarian disbursements,
and the FCDO's IATI disbursements to Kenya and Uganda, each in 2022 to 2025. The unit tests
build parts by hand and mint each from a fixed menu.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pytest

from code_index.shared import get_index
from search.engine import core as search_core
from search.engine import enrichment
from search.engine.envelope import make_query_echo
from search.engine.events import FacetOptionsEvent, serialize_sse
from search.engine.extract import ExtractedEntity
from search.engine.sources import mint as mint_module
from search.engine.sources.mint import MintedSource, SourceOffer
from search.engine.sources.wire import with_sources
from search.models import (
    BaseIdentity,
    DatasetResubmitInput,
    DefinitePart,
    NoDataPart,
    Part,
    PartAsked,
    PartOrigin,
    PartSource,
    Resolution,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityEntry,
    SlotOption,
)
from tests.conftest import base_response, minimal_spec
from tests.engine._fake_sdmx import FakeSdmxClient
from tests.engine._harness import offline_resolve
from tests.engine.test_iati_dataset import (
    _CRS,
    _DAC2A,
    _DAC2A_NET_ODA,
    _IATI,
    _IATI_DISBURSEMENTS,
    _UGA,
    _DefaultSeatLLM,
    _resolve,
)
from tests.engine.test_minted_sources import (
    _IN_2024,
    _TO_KENYA,
    _asked_part,
    _coverage,  # noqa: F401  # autouse fixture
    _crs_humanitarian,
    _dac2a,
    _extender_release,  # noqa: F401  # autouse fixture
    _graph,
    listing,  # noqa: F401  # fixture
)

pytestmark = pytest.mark.usefixtures("listing")

_DAC1 = "provenance/OECDDAC1"
_DAC2B = "provenance/OECDDAC2B"
_TO_UGANDA = ExtractedEntity(text="Uganda", span="Uganda", role="recipient", cue="to")


def _respond(request: DatasetResubmitInput) -> list[Part]:
    """The parts the resolve entry point answers for `request`, offline."""
    response = offline_resolve(
        ResolveRequest(input=request, response_options=ResolveOptions()),
        graph=_graph("ODA"),
        llm=_DefaultSeatLLM("ODA", date=_IN_2024, entities=(_TO_KENYA,)),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    return list(response.parts)


def _definite(parts: Sequence[Part]) -> list[DefinitePart]:
    for part in parts:
        assert isinstance(part, DefinitePart), part
    return list(parts)  # type: ignore[arg-type]  # each asserted definite above


def _posted(*documents: dict) -> list[DefinitePart]:
    """The parts the dataset_resubmit door answers for one identity entry per document."""
    return _definite(
        _respond(
            DatasetResubmitInput(
                entries=[
                    ResubmitIdentityEntry(
                        variable_text="aid", identity=BaseIdentity.model_validate(document)
                    )
                    for document in documents
                ]
            )
        )
    )


def _menu(part: Part) -> list[tuple[str, str, str, bool]]:
    """Each row's key, kind, status and whether it is current."""
    return [(row.key, row.kind, row.status, row.current) for row in part.sources]


def _row(part: Part, key: str) -> PartSource:
    (row,) = (row for row in part.sources if row.key == key)
    return row


def _minted(part: DefinitePart) -> dict[str, SourceOffer]:
    """The mint's offers for `part`, by dataset, from the origin its sources read."""
    asked = part.asked
    assert asked is not None
    origin = part.origin or PartOrigin(
        identity=part.spec.definition.identity,
        entity_groups=part.spec.resolved.entity_groups,
        assumptions=part.assumptions,
        asked=asked,
    )
    menu = mint_module.mint_sources(
        origin,
        variable_text=part.variable_text or "",
        coverage=search_core.get_coverage_service().snapshot(),
    )
    return {row.dataset: row for row in menu if isinstance(row, SourceOffer)}


def _assert_every_request_answers_its_row(parts: list[DefinitePart], at: int) -> None:
    """Each offered row of the part at `at` with a request, posted unchanged, answers the
    Spec the mint names for it on the row's measure label, marks that row current, keeps
    every other part's Spec and lists the same rows."""
    part = parts[at]
    minted = _minted(part)
    offered = [row for row in part.sources if row.request is not None]
    assert offered
    for row in offered:
        assert row.request is not None
        clicked = _definite(_respond(row.request))
        assert clicked[at].spec.spec_id == minted[row.key].spec_id, row.key
        assert clicked[at].spec.resolved.measure_label == row.measure_label, row.key
        assert [p.spec.spec_id for i, p in enumerate(clicked) if i != at] == [
            p.spec.spec_id for i, p in enumerate(parts) if i != at
        ]
        assert [(r.key, r.status) for r in clicked[at].sources] == [
            (r.key, r.status) for r in part.sources
        ]
        assert _row(clicked[at], row.key).current, row.key


def test_every_offered_row_of_a_question_answers_its_spec_and_measure():
    """ "ODA to Kenya in 2024" lists every dataset of its quantity in serving order. The
    answer's own DAC2a row is current and posts nothing; IATI is offered on its gross
    disbursements, marked as another measure; the others are greyed with their reason and no
    request. Each offered row's request answers the row."""
    (part,) = [_asked_part("ODA", _IN_2024, (_TO_KENYA,), _DAC2A_NET_ODA, _IATI_DISBURSEMENTS)]

    assert _menu(part) == [
        (_CRS, "equivalent", "greyed", False),
        (_DAC1, "equivalent", "greyed", False),
        (_DAC2A, "equivalent", "offered", True),
        (_DAC2B, "equivalent", "greyed", False),
        (_IATI, "equivalent", "offered", False),
    ]
    for row in part.sources:
        assert (row.request is None) is (row.status == "greyed" or row.current), row.key
        assert (row.reason is None) is (row.status == "offered"), row.key
        assert row.label == get_index().datasets[row.key].label
    assert _row(part, _DAC2B).reason == "no_counterpart"
    iati = _row(part, _IATI)
    assert (iati.measure_differs, iati.caveats) == (True, ["overlapping_reporters"])
    assert iati.years is not None and (iati.years.first, iati.years.last) == (2024, 2024)
    _assert_every_request_answers_its_row([part], 0)


def test_every_offered_row_of_a_two_part_answer_answers_its_spec_and_keeps_the_other():
    """Two parts, DAC2a's humanitarian aid and the CRS's: each part's rows post the other
    part as the identity entry that keeps its answer."""
    parts = _posted(_dac2a("DAC2aAidType216"), _crs_humanitarian())

    for at in (0, 1):
        _assert_every_request_answers_its_row(parts, at)
    (request,) = (row.request for row in parts[0].sources if row.request is not None)
    assert request.entries[1] == ResubmitIdentityEntry(
        variable_text="aid",
        identity=parts[1].spec.definition.identity,
        entity_groups=parts[1].spec.resolved.entity_groups,
        assumptions=parts[1].assumptions,
    )


def test_the_origin_row_reproduces_the_first_answer_after_a_switch():
    """A switch to IATI rebuilds the part with its origin and lists the same rows, IATI
    current. The origin's own row then posts the first answer back, which lists the first
    menu again."""
    first = _asked_part("ODA", _IN_2024, (_TO_KENYA,), _DAC2A_NET_ODA, _IATI_DISBURSEMENTS)
    switch = _row(first, _IATI).request
    assert switch is not None

    (switched,) = _definite(_respond(switch))
    back = _row(switched, _DAC2A).request
    assert back is not None
    (returned,) = _definite(_respond(back))

    assert switched.origin is not None
    assert switched.origin.identity == first.spec.definition.identity
    assert [row.key for row in switched.sources if row.current] == [_IATI]
    assert returned.spec.spec_id == first.spec.spec_id
    assert returned.spec.resolved.measure_label == first.spec.resolved.measure_label
    assert _menu(returned) == _menu(first)


def test_a_no_observations_refusal_lists_the_sources_of_its_flagged_series():
    """DAC2a holds no ODA to Uganda, so the part finds no observations and flags DAC2a's
    series. IATI holds the FCDO's disbursements to Uganda in 2024 and is offered, and its
    request answers."""
    response = _resolve(
        "ODA to Uganda in 2024",
        _DefaultSeatLLM("ODA", date=_IN_2024, entities=(_TO_UGANDA,)),
        _graph("ODA", _DAC2A_NET_ODA, _IATI_DISBURSEMENTS),
    )
    (part,) = response.parts
    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "no_observations"

    iati = _row(part, _IATI)
    assert iati.status == "offered" and iati.request is not None
    (clicked,) = _definite(_respond(iati.request))
    assert clicked.spec.definition.identity.entities["destination"] == [_UGA]
    assert clicked.spec.resolved.measure_label == iati.measure_label


# ---------------------------------------------------------------------------
# Unit tests: rows and requests built from fixed menus
# ---------------------------------------------------------------------------

_QUERY = "ODA to Kenya in 2022 and health aid"
_ASKED = PartAsked(window="named")
_EU = {"ref": "EuropeanUnion", "label": "European Union", "entity_type": "Organization"}
_RANK = {"verb": "rank", "phrase": "top 5", "over": "origin"}
_ASSUMED = {"kind": "open_role", "binding_ref": "origin:", "text": "every provider"}
_HEALTH = {"variable_text": "health aid", "entities": [{"text": "Kenya", "dcid": "country/KEN"}]}


def _identity(population: str) -> dict:
    identity = minimal_spec()["definition"]["identity"]
    return {**identity, "shape": {**identity["shape"], "population_type": population}}


def _spec(spec_id: str, population: str = "sh1", **resolved: Any) -> dict:
    spec = minimal_spec(spec_id)
    spec["definition"]["identity"] = _identity(population)
    spec["resolved"].update(resolved)
    return spec


def _definite_payload(variable_text: str, spec: dict, **extra: Any) -> dict:
    return {
        "status": "definite",
        "variable_text": variable_text,
        "spec": spec,
        "asked": {"window": "named"},
        **extra,
    }


def _parts(*payloads: dict) -> list[Part]:
    return Resolution.model_validate(base_response(parts=list(payloads))).parts


def _own_origin(part: Part) -> PartOrigin:
    assert isinstance(part, DefinitePart)
    return PartOrigin(
        identity=part.spec.definition.identity,
        entity_groups=part.spec.resolved.entity_groups,
        assumptions=part.assumptions,
        asked=_ASKED,
    )


def _offer(origin: PartOrigin, dataset: str, *, home: bool) -> SourceOffer:
    identity = origin.identity if home else BaseIdentity.model_validate(_identity(f"in-{dataset}"))
    return SourceOffer(
        dataset=dataset,
        entry=ResubmitIdentityEntry(variable_text="ODA", identity=identity, origin=origin),
        spec_id=f"s-{dataset}",
        origin=home,
        measure_label="gross disbursements",
        measure_differs=not home,
        years=(2022, 2022),
        series=1,
        caveats=(),
    )


@pytest.fixture
def fixed_menu(monkeypatch: pytest.MonkeyPatch) -> list[PartOrigin]:
    """Mints DAC2a (the origin's own) and IATI for every origin, recording each origin."""
    seen: list[PartOrigin] = []

    def mint(origin: PartOrigin, **_kwargs: object) -> tuple[MintedSource, ...]:
        seen.append(origin)
        return (_offer(origin, _DAC2A, home=True), _offer(origin, _IATI, home=False))

    monkeypatch.setattr(mint_module, "mint_sources", mint)
    return seen


def _with_sources(parts: list[Part], origins: Sequence[PartOrigin | None]) -> list[Part]:
    return with_sources(
        parts,
        origins,
        echo=make_query_echo(_QUERY, extract_skipped=False),
        coverage=search_core.get_coverage_service().snapshot(),
    )


@pytest.mark.usefixtures("fixed_menu")
def test_every_other_part_posts_the_entry_that_keeps_or_restates_its_answer():
    """A definite part of another spec posts its identity with its groups, operations,
    assumptions and origin; a part folded into this one posts the identity it was asked for
    before the merge; a no_data part posts its restatement as a parsed entry, and a
    placeholder with its operations when it has none."""
    carried = _own_origin(_parts(_definite_payload("debt", _spec("s-debt", "debt")))[0])
    parts = _parts(
        _definite_payload("ODA", _spec("s-ODA")),
        _definite_payload(
            "health aid",
            _spec("s-health", "health", entity_groups={"origin": _EU}),
            operations=[_RANK],
            assumptions=[_ASSUMED],
            separate=True,
            origin=carried.model_dump(mode="json"),
        ),
        _definite_payload("ODA to Uganda", _spec("s-ODA")),
        {
            "status": "no_data",
            "variable_text": "debt",
            "no_data": {"reason": "no_observations"},
            "restatement": _HEALTH,
            "operations": [_RANK],
        },
        {
            "status": "no_data",
            "variable_text": "grants",
            "no_data": {"reason": "no_observations"},
            "operations": [_RANK],
        },
    )
    folded_own = PartOrigin(
        identity=BaseIdentity.model_validate(_identity("uganda")), entity_groups=None, asked=_ASKED
    )
    origins = [_own_origin(parts[0]), None, folded_own, None, None]

    built = _with_sources(parts, origins)

    request = _row(built[0], _IATI).request
    assert request is not None and request.raw_query == _QUERY
    expected = DatasetResubmitInput.model_validate(
        {
            "entries": [
                request.entries[0].model_dump(mode="json"),
                {
                    "entry_kind": "identity",
                    "variable_text": "health aid",
                    "identity": _identity("health"),
                    "entity_groups": {"origin": _EU},
                    "separate": True,
                    "operations": [_RANK],
                    "assumptions": [_ASSUMED],
                    "origin": carried.model_dump(mode="json"),
                },
                {
                    "entry_kind": "identity",
                    "variable_text": "ODA to Uganda",
                    "identity": _identity("uganda"),
                    "assumptions": [],
                },
                {"entry_kind": "parsed", "part": _HEALTH},
                {
                    "entry_kind": "placeholder",
                    "variable_text": "grants",
                    "status": "no_data",
                    "reason": "no_observations",
                    "operations": [_RANK],
                },
            ],
            "raw_query": _QUERY,
        }
    )
    assert request == expected
    assert ResolveRequest.model_validate({"input": request.model_dump(mode="json")})
    assert [bool(part.sources) for part in built] == [True, False, True, False, False]


@pytest.mark.usefixtures("fixed_menu")
def test_a_part_whose_folded_sibling_has_no_entry_lists_nothing():
    """A part folded into this one, switched before and with no restatement, has no entry
    that keeps it apart, so the part lists no sources."""
    parts = _parts(
        _definite_payload("ODA", _spec("s-ODA")),
        _definite_payload(
            "ODA to Uganda",
            _spec("s-ODA"),
            origin=_own_origin(_parts(_definite_payload("x", _spec("s-x")))[0]).model_dump(
                mode="json"
            ),
        ),
    )

    built = _with_sources(parts, [_own_origin(parts[0]), None])

    assert built[0].sources == []


def test_same_series_rows_project_the_provenance_facet_options(monkeypatch: pytest.MonkeyPatch):
    """The Spec's provenance facet options become same_series rows after the minted rows,
    leaving out a publisher a minted row names. The answer's own provenance is current;
    another posts the origin's identity with that provenance pinned, carrying the origin.
    Other facet axes stay in facet_options alone."""
    wdi = {"ref": "dataset/WDI", "label": "World Development Indicators"}
    weo = {"ref": "dataset/WEO", "label": "World Economic Outlook"}
    options = [
        {"value": {"ref": ref, "value_kind": "source"}}
        for ref in (wdi, weo, {"ref": _IATI, "label": "IATI"})
    ]
    spec = _spec(
        "s-gdp",
        facets={"provenance": {"basis": "fallback", "ref": wdi["ref"], "label": wdi["label"]}},
        facet_options=[
            {"axis": "provenance", "options": options, "truncated": False, "source": "observed"},
            {"axis": "unit", "options": options[:1], "truncated": False, "source": "observed"},
        ],
        measure_label="current US dollars",
    )
    parts = _parts(_definite_payload("GDP", spec))
    origin = _own_origin(parts[0])
    monkeypatch.setattr(
        mint_module, "mint_sources", lambda origin, **_: (_offer(origin, _IATI, home=False),)
    )

    (built,) = _with_sources(parts, [origin])

    assert _menu(built) == [
        (_IATI, "equivalent", "offered", False),
        (wdi["ref"], "same_series", "offered", True),
        (weo["ref"], "same_series", "offered", False),
    ]
    assert [row.label for row in built.sources[1:]] == [wdi["label"], weo["label"]]
    assert _row(built, wdi["ref"]).request is None
    (entry,) = _row(built, weo["ref"]).request.entries  # type: ignore[union-attr]
    assert isinstance(entry, ResubmitIdentityEntry)
    assert entry.origin == origin
    assert entry.identity.model_dump(mode="json", exclude_none=True)["facets"] == {
        "provenance": {"state": "value", "ref": weo["ref"]}
    }
    assert _row(built, weo["ref"]).measure_label == "current US dollars"


def test_a_streamed_provenance_event_carries_each_answering_parts_complete_sources(
    monkeypatch: pytest.MonkeyPatch,
):
    """On SSE the Spec's facet options stream after the response, so its parts list no
    same_series rows. The provenance facet_options event carries the complete list of each
    part answering with the event's Spec, built with the streamed options, and names no
    other part."""
    wdi = {"ref": "dataset/WDI", "label": "World Development Indicators"}
    weo = {"ref": "dataset/WEO", "label": "World Economic Outlook"}
    spec = _spec(
        "s-gdp",
        facets={"provenance": {"basis": "fallback", "ref": wdi["ref"], "label": wdi["label"]}},
    )
    response = Resolution.model_validate(
        base_response(
            parts=[
                _definite_payload("GDP", spec),
                _definite_payload("debt", _spec("s-debt", "debt")),
            ]
        )
    )
    origins = {id(part): _own_origin(part) for part in response.parts}
    monkeypatch.setattr(enrichment, "sources_origin", lambda _region, part: origins[id(part)])
    monkeypatch.setattr(
        mint_module, "mint_sources", lambda origin, **_: (_offer(origin, _IATI, home=False),)
    )
    event = FacetOptionsEvent(
        spec_id="s-gdp",
        axis="provenance",
        options=[SlotOption(value={"ref": ref, "value_kind": "source"}) for ref in (wdi, weo)],
        truncated=False,
    )

    carried = enrichment._with_part_sources(
        event,
        response=response,
        answered=[object(), object()],  # type: ignore[list-item]  # read only by sources_origin
        coverage=search_core.get_coverage_service().snapshot(),
    )

    assert carried.sources is not None
    ((part_index, rows),) = [(entry.part_index, entry.sources) for entry in carried.sources]
    assert part_index == 0
    assert [(row.key, row.kind, row.current) for row in rows] == [
        (_IATI, "equivalent", False),
        (wdi["ref"], "same_series", True),
        (weo["ref"], "same_series", False),
    ]
    assert "sources" not in json.loads(serialize_sse(event).split("data: ")[1])
