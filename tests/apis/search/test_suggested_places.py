"""A refusal of a name offers the places the name may mean, or the country the place is in."""

import asyncio
import dataclasses
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.models.request import ParsedEntity, ParsedPart
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_data_tools.indexes.entity_resolution.types import Ambiguous, Entity, NotFound, NotHeld
from search.engine import conjoin
from search.engine.region.result import AmbiguousEntity, RegionResult, RoleNotAdmittedEntity
from search.engine.region.state import ResolveState
from search.engine.region.suggested_places import with_suggested_places

_ABOVE = {
    "wikidataId/Q39760": ("country/PSE",),
    "wikidataId/Q3870": ("wikidataId/Q3335223",),
    "wikidataId/Q3335223": ("country/KEN",),
    "border/town": ("country/KEN", "country/UGA"),
}
_LABELS = {"country/PSE": "State of Palestine", "country/KEN": "Kenya", "country/UGA": "Uganda"}


class _Graph:
    def node_arcs_many(self, dcids: list[str], *, properties: tuple[str, ...], deadline) -> dict:
        return {d: {"containedInPlace": _ABOVE[d]} if d in _ABOVE else None for d in dcids}

    def node_types_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        return {d: ("Country",) for d in dcids if d in _LABELS}

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        return {d: _LABELS[d] for d in dcids}


class _DownGraph(_Graph):
    def node_arcs_many(self, dcids: list[str], *, properties: tuple[str, ...], deadline) -> dict:
        raise GraphInfraError("down")


def _refused(reason: Any, part: ParsedPart, **fields: Any) -> RegionResult:
    return RegionResult(
        variable_text="aid",
        status="no_data",
        specs=(),
        warnings=(),
        timing_by_step={},
        no_data_reason=reason,
        parsed_form=part,
        **fields,
    )


def _options(
    result: RegionResult,
    *,
    graph: Any = None,
    near: dict | None = None,
    deadline: float | None = None,
) -> list[dict]:
    """The mentions, label and entity rows of each option `result` offers."""
    state = SimpleNamespace(
        graph=graph or _Graph(),
        rcl=SimpleNamespace(resolutions=near or {}),
        place_sets={},
        deadline=deadline,
    )
    stated = asyncio.run(with_suggested_places(result, cast(ResolveState, state)))
    return [
        {
            "mentions": option.mentions,
            "label": option.label,
            "rows": [(e.text, e.dcid) for e in option.data_query.parts[0].entities or ()],
        }
        for option in conjoin._options(stated, asked=conjoin._asked_words(stated))
    ]


def _part(*entities: ParsedEntity) -> ParsedPart:
    return ParsedPart(variable_text="aid", entities=list(entities))


_GAZA = ParsedEntity(text="Gaza", role_text="to")
_PALESTINE = Entity("country/PSE", "Palestinian Territories", "country", ("Country",))


def test_an_unknown_name_offers_the_resolvers_near_matches():
    part = _part(ParsedEntity(text="Norway", role_text="from"), _GAZA)
    refused = _refused("entity_not_resolved", part, unresolved_entity_names=("Gaza",))

    assert _options(refused, near={"Gaza": NotFound(near_matches=(_PALESTINE,))}) == [
        {
            "mentions": ["Gaza"],
            "label": "Palestinian Territories",
            "rows": [("Norway", None), ("Palestinian Territories", "country/PSE")],
        }
    ]


def test_every_refused_name_is_answered_by_one_option_or_none():
    part = _part(_GAZA, ParsedEntity(text="Kenia"), ParsedEntity(text="Congo", name="DR Congo"))
    names = ("Gaza", "Kenia", "DR Congo")
    refused = _refused(
        "entity_not_resolved",
        part,
        unresolved_entity_names=names,
        ambiguous_entities=(AmbiguousEntity(text="DR Congo", candidates=()),),
        entity_surfaces={"DR Congo": "Congo"},
    )
    kenya = Entity("country/KEN", "Kenya", "country", ("Country",))
    unknown = Entity("country/XXX", "Kenyaland", "country", ("Country",))
    ambiguous = Ambiguous(candidates=())
    gaza = NotFound(near_matches=(_PALESTINE,))

    def offered(*places: Entity) -> list[dict]:
        near = {"Gaza": gaza, "Kenia": NotFound(near_matches=places), "DR Congo": ambiguous}
        return _options(refused, near=near)

    assert offered(unknown, kenya) == [
        {
            "mentions": ["Gaza", "Kenia"],
            "label": "Palestinian Territories and Kenya",
            "rows": [
                ("Palestinian Territories", "country/PSE"),
                ("Kenya", "country/KEN"),
                ("Congo", None),
            ],
        }
    ]
    # The graph lacks the one place left, so the question would be refused again.
    assert not offered(unknown)
    # "Narnia" is no reason to offer Denmark.
    assert not offered(dataclasses.replace(kenya, only_alike=True))
    # Nor is one offered beside a name refused for another reason.
    for other in (NotHeld(dcid="country/XXX", name="Kenyaland"), None):
        near = {"Gaza": gaza, "Kenia": other, "DR Congo": ambiguous}
        assert not _options(refused, near=near)


@pytest.mark.parametrize("asks", [{"excluded": True}, {"members": True}])
def test_a_name_left_out_or_asked_for_its_members_offers_no_place(asks):
    part = _part(ParsedEntity(text="Norway"), _GAZA.model_copy(update=asks))
    refused = _refused("entity_not_resolved", part, unresolved_entity_names=("Gaza",))

    assert not _options(refused, near={"Gaza": NotFound(near_matches=(_PALESTINE,))})


@pytest.mark.parametrize(
    ("dcid", "country"),
    [
        pytest.param("wikidataId/Q39760", "State of Palestine", id="in-a-country"),
        pytest.param("wikidataId/Q3870", "Kenya", id="in-a-county"),
        pytest.param("undata-geo/G00001160", "State of Palestine", id="a-declared-part"),
        pytest.param("border/town", None, id="in-two-countries"),
        pytest.param("nowhere", None, id="in-none"),
        pytest.param("country/KEN", None, id="a-country"),
    ],
)
def test_a_place_the_data_is_not_reported_for_offers_its_country(dcid, country):
    place = RoleNotAdmittedEntity(text="Gaza", dcid=dcid, graph_type="City")
    refused = _refused(
        "entity_role_not_admitted", _part(_GAZA), role_not_admitted_entities=(place,)
    )

    assert [option["label"] for option in _options(refused)] == ([country] if country else [])


@pytest.mark.parametrize(
    "failing", [{"graph": _DownGraph()}, {"deadline": 0.0}], ids=["down", "out-of-time"]
)
def test_a_graph_that_does_not_answer_leaves_the_refusal_as_it_is(failing):
    place = RoleNotAdmittedEntity(text="Gaza", dcid="wikidataId/Q39760", graph_type="City")
    refused = _refused(
        "entity_role_not_admitted", _part(_GAZA), role_not_admitted_entities=(place,)
    )

    assert not _options(refused, **failing)
