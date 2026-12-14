"""Pins layer-2 signal values and guards against adding unkeyed state readers."""

from __future__ import annotations

import ast
from dataclasses import fields
from pathlib import Path

import pytest

from dfo_apis.search.reading.model_reads.extracted import ExtractedEntity
from dfo_apis.search.reading.words.role_text import DoorRole
from search.engine.response_cache_flow import Layer2Signals, compute_layer2_signals
from search.engine.response_cache_keys import layer2_key
from tests.apis.search.support._entity_roles import linked, part_roles

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SRC = Path(__file__).parents[4] / "src"
# The region and binder packages, in whichever of src/search and src/dfo_apis/search each now
# sits; an entry follows its package when the package moves.
_READER_DIRS = (
    _SRC / "dfo_apis" / "search" / "resolve",
    _SRC / "dfo_apis" / "search" / "binding" / "binders",
)
_RAW_TEXT_ATTRIBUTES = ("query_text", "role_query")

# How the response cache covers each read of the request's own text in the region and
# binder packages, by (module, function, expression): the read count and the reason.
# - "whole text": a single-variable request's `ResolveState.query_text`, which the layer-2
#   key holds whole (`Layer2Signals.query_text_value_source`).
# - "role signal": the role contradictions computed from the text
#   (`Layer2Signals.role_contradictions`).
# - "jev": a request field only Jev reads, and a binder that reads the query's text looks
#   up nothing on layer 2 (`Binder.reads_query_text`).
# - "words read": the house move's questions, which note the text they read
#   (`degraded_reads.note_words_read`), so layer 2 stores none of the answer where its key
#   lacks that text (`CacheScope._unkeyed_words`).
# - "request": building a binder request (`BindRequest.query_text`,
#   `QuantityRequest.query_text`), each of whose readers is listed here.
_COVERED = {
    ("binder.py", "quantity", "request.query_text"): (1, "jev"),
    ("request.py", "bind_request", "request.query_text"): (3, "jev"),
    ("phase_election.py", "_part_basis", "state.query_text"): (1, "whole text"),
    ("phase_election.py", "_default_disclosures", "state.query_text"): (1, "whole text"),
    ("phase_election.py", "_query_rule_facts", "state.query_text"): (1, "whole text"),
    ("phase_election.py", "_settle_role_bindings", "state.query_text"): (1, "whole text"),
    ("phase_election.py", "query_rule_bindings", "facts.query_text"): (1, "whole text"),
    ("phase_rank_bind.py", "_completed_frame", "state.query_text"): (1, "whole text"),
    ("phase_rank_bind.py", "_house_dataset_step", "request.query_text"): (1, "words read"),
    ("phase_rank_bind.py", "_phase_bind", "state.query_text"): (2, "whole text"),
    ("phase_rank_bind.py", "_phase_bind", "state.role_query"): (1, "request"),
    ("phase_rank_bind.py", "_phase_prune_and_rank", "state.query_text"): (1, "whole text"),
    ("phase_rank_bind.py", "_query_records", "state.query_text"): (1, "whole text"),
    ("phase_rank_bind.py", "_quantity_request", "state.query_text"): (1, "request"),
    ("phase_rank_bind.py", "_quantity_request", "state.role_query"): (1, "request"),
    ("pipeline.py", "_run_phases", "state.role_query"): (1, "role signal"),
    ("place_roles.py", "_contradicted_names", "state.role_query"): (1, "role signal"),
    ("value_labels.py", "_worded_values", "state.query_text"): (1, "whole text"),
}


def _raw_text_reads() -> dict[tuple[str, str | None, str], int]:
    """Each loaded `<name>.query_text` and `<name>.role_query` reference in the region and
    binder packages, counted by module, enclosing function and expression."""
    reads: dict[tuple[str, str | None, str], int] = {}

    def walk(node: ast.AST, path: Path, function: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            inner = (
                child.name
                if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef)
                else function
            )
            if (
                isinstance(child, ast.Attribute)
                and isinstance(child.ctx, ast.Load)
                and isinstance(child.value, ast.Name)
                and child.attr in _RAW_TEXT_ATTRIBUTES
            ):
                key = (path.name, function, f"{child.value.id}.{child.attr}")
                reads[key] = reads.get(key, 0) + 1
            walk(child, path, inner)

    for directory in _READER_DIRS:
        for path in sorted(directory.rglob("*.py")):
            walk(ast.parse(path.read_text(), filename=str(path)), path, None)
    return reads


def test_every_read_of_the_request_s_text_is_covered_by_the_response_cache() -> None:
    """Every read of the request's own text in the region and binder packages is one the
    response cache covers (`_COVERED`): the layer-2 key holds the text or a signal computed
    from it, the binder that reads it looks up nothing on layer 2, or the read is noted so
    layer 2 stores nothing of the request. A read added anywhere else, or a reader moved,
    fails here until it is covered and listed."""
    found = _raw_text_reads()

    assert found == {key: count for key, (count, _reason) in _COVERED.items()}


@pytest.mark.parametrize(
    "texts",
    [
        pytest.param(("ODA to Kenya", "ODA to Kenya by sector"), id="a-breakdown-phrase"),
        pytest.param(("ODA to Kenya", "ODA to Kenya, please"), id="words-no-signal-reads"),
    ],
)
def test_single_variable_texts_that_differ_key_apart_on_one_extraction(
    texts: tuple[str, str],
) -> None:
    """Two single-variable requests with one extraction whose texts differ key apart on
    layer 2, whatever the words, since the key holds the text whole
    (`Layer2Signals.query_text_value_source`): every read of `ResolveState.query_text`,
    the breakdown words the bind's house policies read among them
    (`phase_rank_bind._asked_breakdown_properties`), reads text the key holds."""
    keys = set()
    for text in texts:
        signals = compute_layer2_signals(
            query=text, entity_roles=(), query_text=text, variables=["ODA"]
        )
        keys.add(
            layer2_key(
                variables=["ODA"],
                entities=[ExtractedEntity(text="Kenya")],
                dates=[],
                dropped_qualifiers=[],
                variable_qualifiers=[()],
                operations=[()],
                sources=[()],
                scope={},
                **{f.name: getattr(signals, f.name) for f in fields(signals)},
            )
        )

    assert len(keys) == 2


def test_no_role_bearing_entities_yields_no_role_contradictions() -> None:
    signals = compute_layer2_signals(query="gdp in kenya", entity_roles=(), query_text=None)
    assert signals.role_contradictions == ()


def test_supporting_preposition_does_not_contradict() -> None:
    """ "aid to Kenya": "to" immediately precedes the destination-axis span,
    supporting the door-supplied axis."""
    entity_roles = {"Kenya": [DoorRole(axis="destination", span="Kenya")]}
    signals = compute_layer2_signals(
        query="aid to Kenya", entity_roles=[entity_roles], query_text=None
    )
    assert signals.role_contradictions == (
        {
            "part": 0,
            "name": "Kenya",
            "span": "Kenya",
            "axis": "destination",
            "stated": True,
            "contradicts": False,
        },
    )


def test_opposing_preposition_contradicts() -> None:
    """ "aid from Kenya": "from" contradicts the door-supplied destination
    axis, with no supporting occurrence anywhere in the query."""
    entity_roles = {"Kenya": [DoorRole(axis="destination", span="Kenya")]}
    signals = compute_layer2_signals(
        query="aid from Kenya", entity_roles=[entity_roles], query_text=None
    )
    assert signals.role_contradictions == (
        {
            "part": 0,
            "name": "Kenya",
            "span": "Kenya",
            "axis": "destination",
            "stated": True,
            "contradicts": True,
        },
    )


@pytest.mark.parametrize(
    ("query", "entities", "contradicts"),
    [
        (
            "aid to Kenya and Kenya's exports",
            [
                linked("Kenya", "recipient", "to", parts=(0,)),
                linked("Kenya", "source", "Kenya's", parts=(1,)),
            ],
            [False, False],
        ),
        ("aid to Kenya from France", [linked("Kenya", "source", "from")], [True]),
    ],
)
def test_the_signal_reads_the_occurrences_the_door_ties_a_role_to(
    query: str, entities: list[ExtractedEntity], contradicts: list[bool]
) -> None:
    """The signal reads the roles the raw-text door derives (`extracted.veto_words`), as the
    pipeline's veto does (`role_text.role_contradicted`): the exports part's Kenya, tied to
    "Kenya's", is not contradicted by the aid clause's "to Kenya", and a source Kenya after
    "to" is."""
    entity_roles = part_roles(entities, query=query, measures=["aid", "exports"][: len(entities)])
    signals = compute_layer2_signals(query=query, entity_roles=entity_roles, query_text=None)
    assert [signal["contradicts"] for signal in signals.role_contradictions] == contradicts


def test_role_contradictions_cover_every_role_bearing_entity() -> None:
    """Return one contradiction verdict per role-bearing entity, in input order."""
    entity_roles = {
        "Kenya": [DoorRole(axis="destination", span="Kenya")],
        "Norway": [DoorRole(axis="origin", span="Norway")],
    }
    signals = compute_layer2_signals(
        query="aid from Norway to Kenya", entity_roles=[entity_roles], query_text=None
    )
    assert signals.role_contradictions == (
        {
            "part": 0,
            "name": "Kenya",
            "span": "Kenya",
            "axis": "destination",
            "stated": True,
            "contradicts": False,
        },
        {
            "part": 0,
            "name": "Norway",
            "span": "Norway",
            "axis": "origin",
            "stated": True,
            "contradicts": False,
        },
    )


def test_role_contradictions_cover_every_occurrence_of_one_name() -> None:
    """Keep both role occurrences when one entity appears on both axes."""
    entity_roles = {
        "Kenya": [
            DoorRole(axis="origin", span="Kenya"),
            DoorRole(axis="destination", span="Kenya"),
        ],
    }
    signals = compute_layer2_signals(
        query="aid from Kenya to Kenya", entity_roles=[entity_roles], query_text=None
    )
    assert signals.role_contradictions == (
        {
            "part": 0,
            "name": "Kenya",
            "span": "Kenya",
            "axis": "origin",
            "stated": True,
            "contradicts": False,
        },
        {
            "part": 0,
            "name": "Kenya",
            "span": "Kenya",
            "axis": "destination",
            "stated": True,
            "contradicts": False,
        },
    )


def test_query_text_none_yields_no_qualifier_or_unsupported_signals() -> None:
    """A missing raw-text signal yields no qualifier or default-trigger signals."""
    signals = compute_layer2_signals(
        query="funding for agriculture with non-concessional terms",
        entity_roles=(),
        query_text=None,
    )
    assert signals.query_text_qualifier_matches == ()
    assert signals.query_text_qualifier_ties == ()
    assert signals.query_text_qualifier_readings == ()
    assert signals.unsupported_qualifier_phrases == ()
    assert signals.declared_default_trigger_words == ()
    assert signals.declared_default_slots_named == ()
    assert signals.query_text_value_source is None


def test_query_text_qualifier_match_against_the_real_index() -> None:
    """The index maps the word "agriculture" to `CRSPurposeCode311`."""
    signals = compute_layer2_signals(
        query="funding for agriculture in Ethiopia", entity_roles=(), query_text="agriculture"
    )
    assert len(signals.query_text_qualifier_matches) == 1
    match = signals.query_text_qualifier_matches[0]
    assert match["code_dcid"] == "CRSPurposeCode311"
    assert match["matched_text"] == "agriculture"


def test_query_text_qualifier_tie_against_the_real_index() -> None:
    """The index maps "budget support" to codes in separate systems: two CRS ones and two
    DAC1 aid types. The cache signals read the index before any shape exists."""
    signals = compute_layer2_signals(
        query="budget support", entity_roles=(), query_text="budget support"
    )
    assert len(signals.query_text_qualifier_ties) == 1
    tie = signals.query_text_qualifier_ties[0]
    assert tie["matched_text"] == "budget support"
    assert {row["code_dcid"] for row in tie["rows"]} == {
        "CRSCooperationModalityA",
        "CRSPurposeCode510",
        "DAC1AidType1100",
        "DAC1AidType2210",
    }


def test_query_text_qualifier_reading_against_the_real_index() -> None:
    """ "PPP" names one code row and one measure value, so `match_qualifiers` refuses it and
    only the two-reading signal records it."""
    signals = compute_layer2_signals(
        query="GDP PPP in Kenya", entity_roles=(), query_text="GDP PPP in Kenya"
    )
    assert signals.query_text_qualifier_matches == ()
    # A match of the query text carries no offsets.
    match = {"source": "synonym", "matched_text": "PPP", "start": None, "end": None}
    assert signals.query_text_qualifier_readings == (
        {
            "matched_text": "PPP",
            "code": {
                **match,
                "code_system": "crsPurpose",
                "code_dcid": "CRSPurposeCode25010",
                "label": "business policy and administration",
            },
            "measure": {
                **match,
                "code_system": "measurementQualifier",
                "code_dcid": "PurchasingPowerParity",
                "label": "purchasing power parity",
            },
        },
    )


def test_unsupported_qualifier_phrase_against_the_real_index() -> None:
    """ "non-concessional" is qualifier_match's own closed unsupported-term
    set, found in `query_text`."""
    signals = compute_layer2_signals(
        query="non-concessional loans", entity_roles=(), query_text="non-concessional loans"
    )
    assert signals.unsupported_qualifier_phrases == ("non-concessional",)


def test_query_text_matches_no_vocabulary_yields_empty_signals() -> None:
    """An ordinary query_text with no code-index or unsupported vocabulary
    match yields empty tuples, not an error."""
    signals = compute_layer2_signals(
        query="fertility rate in Kenya", entity_roles=(), query_text="fertility rate in Kenya"
    )
    assert signals.query_text_qualifier_matches == ()
    assert signals.query_text_qualifier_ties == ()
    assert signals.query_text_qualifier_readings == ()
    assert signals.unsupported_qualifier_phrases == ()


def test_declared_default_trigger_word_against_the_real_index() -> None:
    """The real index declares crsTypeOfFlow's CRSTypeOfFlow10 default with
    `when_named=("aid",)`; a raw query naming "aid" carries that word, and
    one naming it only negated ("non-aid") carries nothing, the same
    unnegated whole-word test `apply_declared_defaults` applies."""
    named = compute_layer2_signals(
        query="How much aid did Kenya get?",
        entity_roles=(),
        query_text="How much aid did Kenya get?",
    )
    negated = compute_layer2_signals(
        query="non-aid financing to Kenya",
        entity_roles=(),
        query_text="non-aid financing to Kenya",
    )
    assert named.declared_default_trigger_words == (
        {"code_system": "crsTypeOfFlow", "word": "aid"},
    )
    assert negated.declared_default_trigger_words == ()


def test_declared_default_slot_named_against_the_real_index() -> None:
    """The real index declares a default on crsTypeOfFlow, whose plain name is "flow";
    a raw query naming "flows" carries it, and one naming no slot carries nothing."""
    named = compute_layer2_signals(
        query="aid flows to Kenya", entity_roles=(), query_text="aid flows to Kenya"
    )
    unnamed = compute_layer2_signals(
        query="aid to Kenya", entity_roles=(), query_text="aid to Kenya"
    )
    assert named.declared_default_slots_named == ("crsTypeOfFlow",)
    assert unnamed.declared_default_slots_named == ()


def test_layer2_signals_carries_one_field_per_numbered_signal() -> None:
    """The dataclass has one field for each cache signal."""
    field_names = {f.name for f in fields(Layer2Signals)}
    assert field_names == {
        "role_contradictions",
        "query_text_qualifier_matches",
        "query_text_qualifier_ties",
        "query_text_qualifier_readings",
        "query_text_qualifier_occurrences",
        "unsupported_qualifier_phrases",
        "declared_default_trigger_words",
        "declared_default_slots_named",
        "written_variable_phrases",
        "every_member_axes",
        "query_text_value_source",
    }


def test_a_dropped_phrase_of_place_nouns_takes_its_axis_from_the_query() -> None:
    """Two queries that extract "all countries" alike key apart by the preposition before
    it, on a request of several variables too."""

    def axes(query: str) -> tuple[str | None, ...]:
        return compute_layer2_signals(
            query=query,
            entity_roles=(),
            query_text=None,
            dropped_qualifiers=["all countries", "in all sectors"],
        ).every_member_axes

    assert axes("aid to Ethiopia from all countries in all sectors") == ("origin", None)
    assert axes("aid from Ethiopia to all countries in all sectors") == ("destination", None)


def test_graph_value_grounding_keeps_the_query_outside_indexed_vocabulary() -> None:
    query = "female population in Kenya"
    signals = compute_layer2_signals(query=query, entity_roles=(), query_text=query)
    assert not any(
        match["matched_text"].casefold() == "female"
        for match in signals.query_text_qualifier_matches
    )
    assert signals.query_text_value_source == query


def test_each_variable_carries_the_stretch_of_the_query_that_writes_it() -> None:
    """Two wordings that extract alike key apart when they write the phrase differently,
    and a request with no query text carries none."""

    def written(query: str, query_text: str | None) -> tuple[str | None, ...]:
        return compute_layer2_signals(
            query=query,
            entity_roles=(),
            query_text=query_text,
            variables=["external debt net flows"],
        ).written_variable_phrases

    assert written(
        "net flows on external debt for Kenya", "net flows on external debt for Kenya"
    ) == ("net flows on external debt",)
    assert written("Kenya external debt net flows", "Kenya external debt net flows") == (
        "external debt net flows",
    )
    assert written("net flows on external debt for Kenya and Ghana", None) == ()
