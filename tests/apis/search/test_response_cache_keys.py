"""Pins the request and scope fields that distinguish response-cache keys.

A collision serves one query's cached answer to a different query."""

from __future__ import annotations

from typing import Literal

import pytest

from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveOptions,
)
from dfo_apis.search.models.spec.scope import (
    ChoiceOrigin,
    Entry,
)
from dfo_apis.search.reading.matches.stated_scope import intake_key_document, part_scope_intakes
from dfo_apis.search.reading.words.normalise import (
    normalise_query,
)
from dfo_apis.search.runtime.answer_profile import AnswerProfile
from dfo_apis.search.runtime.config import settings
from dfo_apis.stores.specs.issued import IdentityVersion
from search.engine.entry.parsed import interpret_parts
from search.engine.response_cache_keys import (
    interpreted_key,
    layer1_key,
    parsed_key,
    scope_document,
)
from tests.apis.search.support._reading import reader_of

# The reader every raw_text lookup here is keyed on (`CacheScope.lookup_raw`).
READER = "parser:test-model"

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _scope(
    profile: AnswerProfile | None = None,
    /,
    *,
    schema_version: int = 1,
    options: ResolveOptions | None = None,
    max_candidates: int = 6,
    seam_default: bool = True,
    qualifier_coverage: Literal["log", "refuse"] = "log",
    stated_word_bar: float = 0.5,
    build_commit: str = "commit-a",
    binder: str = "gemini",
    model: str = "model-a",
    engine_model: str = "model-a",
    move_decision_model: str = "decision-a",
    seed: int | None = 1,
    today: str = "2026-09-20",
    graph_generation: str = "gen-a",
    coverage_stamp: str = "coverage-a",
    conversion_catalogue: str | None = "catalogue-a",
    origin_catalogue: str = "build-a",
    un_system_enabled: bool = True,
    definition_rows: bool = False,
    party_totals_left_out: bool = False,
    unshown_left_out: bool = False,
    slot_menus_left_out: bool = False,
    unread_base_warned: bool = False,
    identity_version: IdentityVersion = "spec1",
    base_years_settled: bool = False,
    counts_recent_parties: bool = False,
) -> dict:
    return scope_document(
        schema_version=schema_version,
        options=options,
        max_candidates=max_candidates,
        seam_default=seam_default,
        qualifier_coverage=qualifier_coverage,
        stated_word_bar=stated_word_bar,
        build_commit=build_commit,
        binder=binder,
        model=model,
        engine_model=engine_model,
        move_decision_model=move_decision_model,
        seed=seed,
        today=today,
        graph_generation=graph_generation,
        coverage_stamp=coverage_stamp,
        conversion_catalogue=conversion_catalogue,
        origin_catalogue=origin_catalogue,
        un_system_enabled=un_system_enabled,
        definition_rows=definition_rows,
        profile=profile
        or AnswerProfile(
            party_totals_left_out=party_totals_left_out,
            unshown_left_out=unshown_left_out,
            slot_menus_left_out=slot_menus_left_out,
            unread_base_warned=unread_base_warned,
            base_years_settled=base_years_settled,
            counts_recent_parties=counts_recent_parties,
        ),
        identity_version=identity_version,
    )


def _parsed_key(*, scope: dict) -> str:
    """The layer-2 key of one parsed part over `scope`."""
    return parsed_key(parsed=ParsedInput(parts=[ParsedPart(variable_text="gdp")]), scope=scope)


def test_normalise_query_collapses_whitespace_and_nfkc_but_preserves_case() -> None:
    """Layer 1 preserves case because the reading can change with it; whitespace collapses."""
    a = normalise_query("What is  GDP   in Kenya?")
    b = normalise_query("What is GDP in Kenya?")
    assert a == b  # only whitespace differs

    assert normalise_query("Show US aid") != normalise_query("show us aid")


def test_the_parsed_key_states_the_scope_the_message_and_carried_entries_post() -> None:
    """The parsed door keys the scope each part is posted with, not the message's words:
    two messages that state no scope share a key, and a stated or carried entry keys apart."""
    part = ParsedPart(variable_text="health aid")
    carried = Entry(
        axis="measure_basis",
        option_id="measure_basis:net",
        provenance="carried",
        origin=ChoiceOrigin(choice_id="spec:measure_basis"),
    )

    def key(*, user_message: str | None = None, carried: list[Entry] | None = None) -> str:
        parsed = ParsedInput(parts=[part], user_message=user_message, carried_entries=carried)
        intakes = part_scope_intakes(
            message=user_message, part_texts=[part.variable_text], carried=carried or ()
        )
        return parsed_key(
            parsed=parsed,
            scope=_scope(),
            stated_scopes=[intake_key_document(intake) for intake in intakes],
        )

    plain = key(user_message="health aid to Kenya in 2023?")
    assert plain == key(user_message="what about health aid to Kenya in 2023") == key()
    keys = {
        plain,
        key(user_message="bilateral health aid to Kenya in 2023"),
        key(carried=[carried]),
    }
    assert len(keys) == 3


def test_both_spellings_of_a_series_code_share_the_parsed_key() -> None:
    def key(code: str | None) -> str:
        part = ParsedPart(variable_text="debt service", source_code=code)
        return parsed_key(parsed=ParsedInput(parts=[part]), scope=_scope())

    assert key(" dt.tds.degg.cd") == key("DT.TDS.DEGG.CD") != key(None)
    assert key(" ") == key(None)


_PARSER = "parser:exp8-test"
_FALLBACK = "fallback:gemini-test@0123456789ab"


def test_each_reader_keys_its_reading_apart_on_both_layers() -> None:
    """A raw_text query keys layer 1 on the reader expected to read it, and a reading keys
    layer 2 on the reader that made it (`interpreted_key`), apart from a parsed client's
    same post (`parsed_key`), so a fallback reading never serves a parser request, nor the
    reverse."""
    part = ParsedPart(variable_text="ODA")
    request = interpret_parts([part], pointer_prefixes=["/input/parts/0"], reader=reader_of("ODA"))
    layer2: dict[str | None, str] = {
        reader: interpreted_key(
            request=request,
            scope=_scope(),
            reader=reader,
            sources_alone=False,
            read_warnings=(),
        )
        for reader in (_PARSER, _FALLBACK)
    }
    layer2[None] = parsed_key(parsed=ParsedInput(parts=[part]), scope=_scope())
    assert len(set(layer2.values())) == 3
    layer1 = {
        reader: layer1_key(reader=reader, query="gdp kenya", scope=_scope())
        for reader in (_PARSER, _FALLBACK)
    }
    assert len(set(layer1.values())) == 2


def test_a_separate_part_changes_the_parsed_key() -> None:
    """A part marked separate answers unfolded, so it keys apart from the same part
    unmarked, and an unmarked part keys as a part that omits the field."""

    def key(*, separate: bool) -> str:
        parts = [
            ParsedPart(variable_text="health ODA"),
            ParsedPart(variable_text="education ODA", separate=separate),
        ]
        return parsed_key(parsed=ParsedInput(parts=parts), scope=_scope())

    assert key(separate=True) != key(separate=False)
    assert key(separate=False) == parsed_key(
        parsed=ParsedInput.model_validate(
            {"parts": [{"variable_text": "health ODA"}, {"variable_text": "education ODA"}]}
        ),
        scope=_scope(),
    )


def test_an_entitys_members_flag_changes_the_parsed_key() -> None:
    """Two parsed requests alike but for one entity's `members` ask for different places:
    true lists the set, false reads it whole, and a flag left out leaves the reading to its
    words, which may name members."""

    def key(*, members: bool | None) -> str:
        entity = ParsedEntity(text="Africa", members=members)
        part = ParsedPart(variable_text="population", entities=[entity])
        return parsed_key(parsed=ParsedInput(parts=[part]), scope=_scope())

    assert len({key(members=True), key(members=False), key(members=None)}) == 3
    assert key(members=None) == parsed_key(
        parsed=ParsedInput.model_validate(
            {"parts": [{"variable_text": "population", "entities": [{"text": "Africa"}]}]}
        ),
        scope=_scope(),
    )


def test_include_observations_changes_key() -> None:
    """Requests with different observation options produce different keys."""
    off = layer1_key(reader=READER, query="gdp kenya", scope=_scope(options=None))
    on = layer1_key(
        reader=READER,
        query="gdp kenya",
        scope=_scope(options=ResolveOptions(include_observations=True)),
    )
    assert off != on


def test_include_skills_changes_key() -> None:
    off = layer1_key(reader=READER, query="gdp kenya", scope=_scope(options=None))
    on = layer1_key(
        reader=READER,
        query="gdp kenya",
        scope=_scope(options=ResolveOptions(include_skills=True)),
    )
    assert off != on


def test_different_max_candidates_changes_key() -> None:
    """The key folds in the server's candidate cap (`SEARCH_MAX_CANDIDATES`), which
    changes answers without moving the build commit."""
    lower = layer1_key(reader=READER, query="gdp kenya", scope=_scope(max_candidates=2))
    higher = layer1_key(
        reader=READER, query="gdp kenya", scope=_scope(max_candidates=settings().max_candidates)
    )
    assert lower != higher


def test_different_seam_default_changes_key() -> None:
    """SEARCH_SEAM_DEFAULT gates directional binding on every request with no
    per-request override on the wire, so it changes the answer without
    moving build_commit. It must be part of the key."""
    on = layer1_key(reader=READER, query="gdp kenya", scope=_scope(seam_default=True))
    off = layer1_key(reader=READER, query="gdp kenya", scope=_scope(seam_default=False))
    assert on != off


def test_different_qualifier_coverage_changes_key() -> None:
    """SEARCH_QUALIFIER_COVERAGE decides whether an uncovered word refuses, with no
    per-request override, so it changes the answer without moving build_commit."""
    log = layer1_key(reader=READER, query="gdp kenya", scope=_scope(qualifier_coverage="log"))
    refuse = layer1_key(reader=READER, query="gdp kenya", scope=_scope(qualifier_coverage="refuse"))
    assert log != refuse


def test_different_stated_word_bar_changes_key() -> None:
    """SEARCH_STATED_WORD_BAR decides which rated word refuses, with no per-request
    override, so it changes the answer without moving build_commit."""
    low = layer1_key(reader=READER, query="gdp kenya", scope=_scope(stated_word_bar=0.4))
    high = layer1_key(reader=READER, query="gdp kenya", scope=_scope(stated_word_bar=0.6))
    assert low != high


def test_different_today_changes_key() -> None:
    """The current day changes an open-ended window's result and belongs in the key."""
    day_one = layer1_key(reader=READER, query="gdp kenya", scope=_scope(today="2026-09-20"))
    day_two = layer1_key(reader=READER, query="gdp kenya", scope=_scope(today="2026-09-21"))
    assert day_one != day_two


def test_different_build_commit_changes_key() -> None:
    a = layer1_key(reader=READER, query="gdp kenya", scope=_scope(build_commit="commit-a"))
    b = layer1_key(reader=READER, query="gdp kenya", scope=_scope(build_commit="commit-b"))
    assert a != b


def test_different_model_changes_key() -> None:
    a = layer1_key(reader=READER, query="gdp kenya", scope=_scope(model="model-a"))
    b = layer1_key(reader=READER, query="gdp kenya", scope=_scope(model="model-b"))
    assert a != b


def test_two_binders_never_share_a_key() -> None:
    """The binder a request resolved to keys both layers, even when the two binders name
    the same model, so each binder's answers are served only to its own requests."""
    gemini = _scope(binder="gemini", model="model-a")
    other = _scope(binder="jev", model="model-a")
    assert layer1_key(reader=READER, query="gdp kenya", scope=gemini) != layer1_key(
        reader=READER, query="gdp kenya", scope=other
    )
    assert _parsed_key(scope=gemini) != _parsed_key(scope=other)


@pytest.mark.parametrize("field", ["engine_model", "move_decision_model"])
def test_a_model_beside_the_binder_s_keys_the_answer(field: str) -> None:
    """Model calls outside the binder run on the engine's Gemini model whichever binder answers, and the
    decision model answers the house move's questions on the Gemini route, so a change of
    either changes the key under a binder whose own model stays the same."""
    a = _scope(binder="jev", model="jev-1.13.0", **{field: "model-x"})
    b = _scope(binder="jev", model="jev-1.13.0", **{field: "model-y"})
    assert layer1_key(reader=READER, query="gdp kenya", scope=a) != layer1_key(
        reader=READER, query="gdp kenya", scope=b
    )
    assert _parsed_key(scope=a) != _parsed_key(scope=b)


def test_different_seed_changes_key() -> None:
    a = layer1_key(reader=READER, query="gdp kenya", scope=_scope(seed=1))
    b = layer1_key(reader=READER, query="gdp kenya", scope=_scope(seed=2))
    assert a != b


def test_different_graph_generation_changes_key() -> None:
    """Known and unreadable generation stamps each produce distinct keys."""
    known = layer1_key(reader=READER, query="gdp kenya", scope=_scope(graph_generation="gen-a"))
    known_other = layer1_key(
        reader=READER, query="gdp kenya", scope=_scope(graph_generation="gen-b")
    )
    unknown = layer1_key(reader=READER, query="gdp kenya", scope=_scope(graph_generation="unknown"))
    assert known != known_other
    assert known != unknown
    assert known_other != unknown


def test_different_coverage_stamp_changes_key() -> None:
    """A new coverage stamp changes both keys for role-bearing answers."""
    a = layer1_key(reader=READER, query="gdp kenya", scope=_scope(coverage_stamp="stamp-a"))
    b = layer1_key(reader=READER, query="gdp kenya", scope=_scope(coverage_stamp="stamp-b"))
    assert a != b


@pytest.mark.parametrize(
    "changed",
    [{"origin_catalogue": "build-b"}, {"un_system_enabled": False}],
    ids=["origin_catalogue", "un_system_enabled"],
)
def test_a_different_origin_catalogue_changes_both_keys(changed: dict) -> None:
    """The origin catalogue decides which provenances an answer admits, and it reloads
    without a new graph generation, so its build and UN System setting key both layers."""
    assert layer1_key(reader=READER, query="gdp kenya", scope=_scope(**changed)) != layer1_key(
        reader=READER, query="gdp kenya", scope=_scope()
    )
    assert _parsed_key(scope=_scope(**changed)) != _parsed_key(scope=_scope())


def test_layer1_and_layer2_keys_never_collide_for_the_same_scope() -> None:
    scope = _scope()
    l1 = layer1_key(reader=READER, query="gdp kenya", scope=scope)
    l2 = _parsed_key(scope=scope)
    assert l1 != l2
    assert l1.startswith("l1_")
    assert l2.startswith("l2_")


def test_keys_are_stable_across_independently_built_equal_inputs() -> None:
    """Equal scope documents hash identically despite nested dictionary order."""
    scope_forward = scope_document(
        schema_version=1,
        options=ResolveOptions(include_skills=True),
        max_candidates=5,
        seam_default=True,
        qualifier_coverage="log",
        stated_word_bar=0.5,
        build_commit="commit-a",
        binder="gemini",
        model="model-a",
        engine_model="model-a",
        move_decision_model="decision-a",
        seed=1,
        today="2026-09-20",
        graph_generation="gen-a",
        coverage_stamp="coverage-a",
        conversion_catalogue="catalogue-a",
        origin_catalogue="build-a",
        un_system_enabled=True,
        definition_rows=False,
        profile=AnswerProfile(),
        identity_version="spec1",
    )
    scope_reversed = scope_document(
        today="2026-09-20",
        seed=1,
        binder="gemini",
        model="model-a",
        engine_model="model-a",
        move_decision_model="decision-a",
        build_commit="commit-a",
        seam_default=True,
        qualifier_coverage="log",
        stated_word_bar=0.5,
        max_candidates=5,
        options=ResolveOptions(include_skills=True),
        schema_version=1,
        graph_generation="gen-a",
        coverage_stamp="coverage-a",
        conversion_catalogue="catalogue-a",
        origin_catalogue="build-a",
        un_system_enabled=True,
        definition_rows=False,
        profile=AnswerProfile(),
        identity_version="spec1",
    )
    key_forward = layer1_key(reader=READER, query="gdp kenya", scope=scope_forward)
    key_reversed = layer1_key(reader=READER, query="gdp kenya", scope=scope_reversed)
    assert key_forward == key_reversed


@pytest.mark.parametrize(
    ("member", "on"),
    [
        pytest.param("definition_rows", _scope(definition_rows=True), id="definition_rows"),
        pytest.param(
            "party_totals_left_out",
            _scope(party_totals_left_out=True),
            id="party_totals_left_out",
        ),
        pytest.param("unshown_left_out", _scope(unshown_left_out=True), id="unshown_left_out"),
        pytest.param(
            "slot_menus_left_out", _scope(slot_menus_left_out=True), id="slot_menus_left_out"
        ),
        pytest.param(
            "unread_base_warned", _scope(unread_base_warned=True), id="unread_base_warned"
        ),
        pytest.param("identity_version", _scope(identity_version=2), id="identity_version"),
        pytest.param(
            "base_years_settled", _scope(base_years_settled=True), id="base_years_settled"
        ),
        pytest.param(
            "counts_recent_parties", _scope(counts_recent_parties=True), id="counts_recent_parties"
        ),
    ],
)
def test_a_request_without_a_switch_keys_as_without_its_member(member: str, on: dict) -> None:
    """A switch a version 1 request leaves off adds nothing to the scope, so its key is the
    one it had before the switch existed; a request that turns it on keys apart."""
    off = _scope()
    assert member not in off
    value = 2 if member == "identity_version" else True
    assert on == {**off, member: value}
    assert layer1_key(reader=READER, query="gdp", scope=off) != layer1_key(
        reader=READER, query="gdp", scope=on
    )
