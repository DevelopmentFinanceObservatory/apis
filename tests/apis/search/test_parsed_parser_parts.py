"""Pins how the parsed door reads a request the parser service read from a raw_text query,
so it reaches the engine state the raw-text door's extraction of the same query reaches:
an unplaced party class stays in the measure (`parser_parts._unplaced`), a group named as a
party of its side reads as the total the source publishes for it (`parser_parts._reads_whole`),
and a role is stated only where the query words one (`role_text.states_direction`).

Each request is the parser service's recorded reply for the corpus case it names."""

from __future__ import annotations

import asyncio
import time

import pytest

from dfo_apis.search.models.doors.request import ParsedInput, ParsedPart
from dfo_data_tools.indexes.entity_resolution.types import Entity, Group, NotFound, Resolved
from search.engine.entry import parsed as parsed_entry
from search.engine.entry.parsed import interpret_parts
from search.engine.entry.parser_parts import parser_name_corrections, read_parser_parts

_COUNTRY = Entity(dcid="country/GHA", name="Ghana", kind="country", graph_types=("Country",))
_KENYA = Entity(dcid="country/KEN", name="Kenya", kind="country", graph_types=("Country",))
_IDA = Entity(
    dcid="InternationalDevelopmentAssociation",
    name="International Development Association",
    kind="organisation",
    graph_types=("Organization",),
)
_MEMBERS = (
    Entity(dcid="country/FRA", name="France", kind="country", graph_types=("Country",)),
    Entity(dcid="country/DEU", name="Germany", kind="country", graph_types=("Country",)),
)
# The fixture code index holds `DACCountriesTotal` as the total of `groups/OECD.DAC`,
# published on the origin side, and no total of the European Union.
_DAC = Group(members=_MEMBERS, entity=None, dcid="groups/OECD.DAC", label="DAC")
_EU = Group(members=_MEMBERS, entity=None, dcid="EuropeanUnion", label="European Union")


class _Resolver:
    """Answers each text from `answers`, recording the texts of each call."""

    def __init__(self, answers: dict[str, object]) -> None:
        self.answers = answers
        self.calls: list[list[str]] = []

    async def resolve(self, texts, **_: object):
        self.calls.append(list(texts))
        return [self.answers[text] for text in texts]


def _request(query: str, part: dict) -> ParsedInput:
    return ParsedInput.model_validate(
        {"kind": "parsed", "raw_query": query, "user_message": query, "parts": [part]}
    )


def _read(request: ParsedInput, resolver: _Resolver) -> list[ParsedPart]:
    return asyncio.run(
        read_parser_parts(
            request.parts,
            query=request.raw_query or "",
            resolver=resolver,  # ty: ignore[invalid-argument-type]
            deadline=time.monotonic() + 5,
        )
    )


@pytest.mark.parametrize(
    ("query", "words", "measure"),
    [
        (
            "Ghana debt service to multilateral creditors",
            "multilateral creditors",
            "debt service to multilateral creditors",
        ),
        (
            "Ghana debt service to commercial banks",
            "commercial banks",
            "debt service to commercial banks",
        ),
    ],
    ids=["dq-ids-009", "dq-ids-015"],
)
def test_a_party_class_with_no_place_stays_in_the_measure(query, words, measure) -> None:
    request = _request(
        query,
        {
            "variable_text": "debt service",
            "entities": [
                {"text": "Ghana", "role_text": "destination"},
                {"text": words, "role_text": "origin"},
            ],
        },
    )
    (part,) = _read(request, _Resolver({"Ghana": Resolved(_COUNTRY), words: NotFound()}))
    assert part.variable_text == measure
    assert [(e.text, e.role_text) for e in part.entities or ()] == [("Ghana", "destination")]


def test_a_misspelt_place_stays_an_entity() -> None:
    """A name the resolver offers a near match for is a place, and refuses as one."""
    request = _request(
        "debt service to Keyna",
        {"variable_text": "debt service", "entities": [{"text": "Keyna", "role_text": "origin"}]},
    )
    (part,) = _read(request, _Resolver({"Keyna": NotFound(near_matches=(_KENYA,))}))
    assert part == request.parts[0]


@pytest.mark.parametrize(
    ("query", "text", "group", "members"),
    [
        ("Imputed multilateral ODA from DAC donors", "DAC", _DAC, False),
        ("Imputed multilateral ODA from EU members", "EU", _EU, True),
        ("ODA from DAC countries", "DAC", _DAC, True),
    ],
    ids=["dq-mls-006", "dq-mls-007", "dq-crs-005"],
)
def test_a_group_named_as_a_party_reads_as_its_published_total(query, text, group, members) -> None:
    """ "DAC donors" names the DAC as the donor and asks for the DAC countries' total; "EU
    members", whose group has no total, and "DAC countries" name the members."""
    request = _request(
        query,
        {
            "variable_text": "imputed multilateral ODA",
            "entities": [{"text": text, "role_text": "origin", "members": True}],
        },
    )
    (part,) = _read(request, _Resolver({text: group}))
    assert part.entities is not None
    (entity,) = part.entities
    assert bool(entity.members) is members
    interpreted = interpret_parts([part], pointer_prefixes=["/input/parts/0"], query=query)
    assert (text in interpreted.member_entities[0]) is members


def test_a_group_whose_side_is_listed_keeps_its_members() -> None:
    """A rank over the donors lists them, so "top DAC donors" ranks the members."""
    request = _request(
        "top 5 DAC donors of imputed multilateral ODA",
        {
            "variable_text": "imputed multilateral ODA",
            "entities": [{"text": "DAC", "role_text": "origin", "members": True}],
            "qualifiers": ["top 5 donors"],
        },
    )
    (part,) = _read(request, _Resolver({"DAC": _DAC}))
    assert part == request.parts[0]


@pytest.mark.parametrize(
    ("query", "part", "stated"),
    [
        (
            "World Bank IDA concessional flows to Kenya",
            {
                "variable_text": "concessional flows",
                "entities": [
                    {"text": "World Bank IDA", "role_text": "origin"},
                    {"text": "Kenya", "role_text": "destination"},
                ],
            },
            {"World Bank IDA": False, "Kenya": True},
        ),
        (
            "Ghana debt service to multilateral creditors",
            {
                "variable_text": "debt service to multilateral creditors",
                "entities": [{"text": "Ghana", "role_text": "destination"}],
            },
            {"Ghana": False},
        ),
        (
            "Imputed multilateral ODA from DAC donors",
            {
                "variable_text": "imputed multilateral ODA",
                "entities": [{"text": "DAC", "role_text": "origin"}],
            },
            {"DAC": True},
        ),
        (
            "World Bank debt service from Kenya to the IMF",
            {
                "variable_text": "debt service",
                "entities": [
                    {"text": "Kenya", "role_text": "destination"},
                    {"text": "IMF", "role_text": "origin"},
                ],
            },
            {"Kenya": True, "IMF": True},
        ),
    ],
    ids=["dq-crs-008", "dq-ids-009", "dq-mls-006", "dq-ids-066"],
)
def test_a_parser_role_is_stated_only_where_the_query_words_it(query, part, stated) -> None:
    """A client's role text always states its direction; a role the parser read is stated
    only where a direction word stands beside the place's words."""
    (posted,) = _request(query, part).parts
    read = interpret_parts([posted], pointer_prefixes=["/input/parts/0"], parser_query=query)
    posted_by_client = interpret_parts([posted], pointer_prefixes=["/input/parts/0"])
    roles = read.entity_roles[0]
    assert {name: occurrences[0].stated for name, occurrences in roles.items()} == stated
    assert all(o.stated for os in posted_by_client.entity_roles[0].values() for o in os)


@pytest.mark.parametrize(
    ("qualifiers", "dropped"),
    [([], ["Kenya census"]), (["Kenya census 2019"], ["Kenya census 2019"])],
    ids=["disclosed", "held-by-a-qualifier"],
)
def test_a_source_the_parser_read_drops_is_disclosed(monkeypatch, qualifiers, dropped) -> None:
    """A source the query writes that no part reads (`source_scan.unread_posted_sources`)
    joins a parser-read part's dropped phrases, which warn as not applied, unless a phrase
    the part drops holds its words; a client's post scans nothing."""
    monkeypatch.setattr(parsed_entry, "unread_posted_sources", lambda *_, **__: ("Kenya census",))
    (part,) = _request(
        "Kenya census 2019",
        {"variable_text": "population", "entities": [{"text": "Kenya"}], "qualifiers": qualifiers},
    ).parts
    read = interpret_parts(
        [part], pointer_prefixes=["/input/parts/0"], parser_query="Kenya census 2019"
    )
    posted = interpret_parts([part], pointer_prefixes=["/input/parts/0"])
    assert read.dropped_phrases == [dropped]
    assert posted.dropped_phrases == [qualifiers]


_GERMANY = Entity(dcid="country/DEU", name="Germany", kind="country", graph_types=("Country",))


@pytest.mark.parametrize(
    ("query", "answers", "corrections"),
    [
        (
            "GDP of Germny",
            {"Germany": Resolved(_GERMANY), "Germny": NotFound(near_matches=(_GERMANY,))},
            [("Germny", "country/DEU")],
        ),
        # The resolver lists "Deutschland" as Germany's own name: a translation corrects nothing.
        ("Deutschland GDP", {"Germany": Resolved(_GERMANY), "Deutschland": Resolved(_GERMANY)}, []),
        # Words that do not offer the entity are no words for it.
        ("GDP of Germny", {"Germany": Resolved(_GERMANY), "Germny": NotFound()}, []),
        # A name the query writes is its own words, and nothing is resolved.
        ("GDP of Germany", {}, []),
    ],
    ids=["misspelt", "translated", "no-near-match", "written"],
)
def test_a_name_the_parser_corrected_is_stated(query, answers, corrections) -> None:
    (part,) = _request(query, {"variable_text": "GDP", "entities": [{"text": "Germany"}]}).parts
    resolver = _Resolver(answers)
    read = asyncio.run(
        parser_name_corrections(
            [part],
            query=query,
            resolver=resolver,  # ty: ignore[invalid-argument-type]
            deadline=time.monotonic() + 5,
        )
    )
    assert [(c.asked, c.ref) for c in read] == corrections
    assert bool(resolver.calls) is bool(answers)
