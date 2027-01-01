"""A reader's parts, posted back as their restatements with no reader and no query, read
as the reader's request read them (`corrections.normalise_read`).

Each recorded reading in the banks is read as the parsed door reads a raw_text query a
reader read (`parsed.read_request`, short of the resolver's party read, whose parts are
the restatement's input), then its restatements are interpreted as a client's post. Every
field of each `InterpretedPart` but `pointer` must match, apart from the facts only the
query states, which `_GAPS` names with their miss counts over the banks.
"""

from __future__ import annotations

import collections
import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.models.request import ParsedInput, ParsedPart
from dfo_apis.search.render.parts.departures import departure_text
from dfo_apis.search.runtime.clients.parser_contract import (
    Target,
    door_request,
    fallback_message,
)
from dfo_apis.search.runtime.clients.parser_fallback import SYSTEM_PROMPT
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.state import ScopeIntake
from search.engine.entry.corrections import read_parser_query
from search.engine.entry.interpreted import (
    InterpretedPart,
    InterpretedRequest,
    ReaderContext,
    Reading,
    finished_region,
)
from search.engine.entry.parsed import (
    _dedupe_parts_with_indices,
    interpret_parts,
    query_reads,
    refuse_unanswerable,
)
from search.engine.entry.parsed_fields import negated_words
from search.engine.entry.parser_parts import parsed_sources_alone
from search.engine.entry.parser_read import clamped
from search.engine.region.result import RegionResult, with_dropped_open_roles
from search.engine.region.state import PartExclusions
from tests.apis.search.support._assemble_fixtures import make_spec
from tests.fixtures import PINNED_DATE
from tests.fixtures.keys import fixture_key

_ROOT = Path(__file__).resolve().parents[3]

# The facts a restatement cannot carry, since only the query states them, and how many
# parts over the banks miss each. A count that falls is a gap closing: lower it.
_GAPS = {
    # A reader's role the query does not word is unstated (`DoorRole.stated`); a client's
    # role text states its direction.
    "stated roles": 350,
    # Scope words the query writes outside every field of the part.
    "scope entries": 24,
    # The words before an entity the query leaves out ("excluding North Africa"); a repost
    # quotes "except North Africa" (`parsed_fields.part_words`). It leaves out the same.
    "excluded entity wording": 10,
    # The word a query asks for givers by where the part opens no side for it. An answer that
    # notes it restates it (`interpreted._restated_givers`).
    "giving_role": 6,
    # Whether the query asks for each of them, which that answer restates too.
    "each_giver": 3,
    # The forecast a part falls back to where no source projects its future year. An answer
    # from that forecast restates it (`operations.with_forecast`), and a client's year is its
    # window alone.
    "unprojected": 17,
    # Whether it asks for its answer giver by giver, which is noted on one total alone.
    "by_giver": 3,
}

# Readings in the banks, and those the parsed door reads as a resolution and answers.
_READ = 1518
_COMPARED = 1449


def _corpus_queries() -> set[str]:
    queries: set[str] = set()
    for path in sorted((_ROOT / "corpus").glob("*.yaml")):
        for case in yaml.safe_load(path.read_text()) or []:
            if isinstance(case, dict) and isinstance(case.get("query"), str):
                queries.add(case["query"])
    return queries


def _readings() -> Iterator[tuple[str, str, dict]]:
    """Each recorded reading as (reader, query, target): the fallback's in the fixture
    bank, keyed by its prompt for each corpus query, and the parser service's in the
    reader bank."""
    bank = json.loads((_ROOT / "tests/fixtures/llm_responses.json").read_text())
    for query in sorted(_corpus_queries()):
        key = fixture_key(Target, SYSTEM_PROMPT, fallback_message(query, year=PINNED_DATE.year))
        if key in bank:
            yield "fallback", query, bank[key]
    for line in (_ROOT / "corpus/readers.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("stage") != "parser":
            continue
        target = (row.get("value") or {}).get("target")
        if target is not None:
            yield "parser", row["query"], target


def _read(reader: str, query: str, target: dict) -> InterpretedRequest | None:
    """`target` read as the parsed door reads `reader`'s reading of `query`, None for a
    reading that is no resolution or that the door refuses."""
    body, _ = clamped(door_request(Target.model_validate(target), query=query))
    try:
        inp = ParsedInput.model_validate(body)
        refuse_unanswerable(inp)
    except (ValidationError, EngineInputError):
        return None
    if inp.target_kind != "resolution":
        return None
    deduped = _dedupe_parts_with_indices(inp.parts)
    parts = [part for _, part in deduped]
    exclusions, intakes = query_reads(inp, parts)
    reading = read_parser_query(parts, query=exclusions.text)
    alone = parsed_sources_alone(reading.parts, query=query)
    try:
        return interpret_parts(
            reading.parts,
            pointer_prefixes=[f"/input/parts/{i}" for i, _ in deduped],
            query=query,
            exclusions=exclusions,
            reader=ReaderContext(
                query=query,
                reader=reader,
                reading=Reading(unclaimed=reading.unclaimed, every_place=reading.every_place),
            ),
            scope_intakes=intakes,
            table_words=alone.table_words if alone is not None else None,
        )
    except EngineInputError:
        return None


def _intake(intake: ScopeIntake) -> ScopeIntake:
    """`intake` without its text and where in it its entries' words sit."""
    entries = tuple(
        entry.model_copy(
            update={
                "origin": entry.origin.model_copy(
                    update={"text": entry.origin.text.casefold(), "start": 0, "end": 0}
                )
            }
        )
        if entry.origin is not None and entry.origin.kind == "text"
        else entry
        for entry in intake.entries
    )
    return dataclasses.replace(intake, entries=entries, text="")


def _unplaced(exclusions: PartExclusions) -> PartExclusions:
    """`exclusions` with no stretch placed in the text it was read from."""
    return PartExclusions(
        stretches=tuple(dataclasses.replace(s, at=()) for s in exclusions.stretches),
        requirements=exclusions.requirements,
    )


def _unworded(exclusions: PartExclusions) -> PartExclusions:
    """`exclusions` with no stretch placed or worded."""
    return PartExclusions(
        stretches=tuple(
            dataclasses.replace(s, at=(), phrase="", shown="") for s in exclusions.stretches
        ),
        requirements=exclusions.requirements,
    )


def _misses(read: InterpretedPart, repost: InterpretedPart) -> set[str]:
    """The name of each field `repost` reads otherwise than `read`, a field a gap covers
    under the gap's name."""
    names: set[str] = set()
    for field in dataclasses.fields(InterpretedPart):
        name = field.name
        x, y = getattr(read, name), getattr(repost, name)
        if name == "pointer" or x == y:
            continue
        match name:
            case "entity_roles":
                stated = {
                    key: [dataclasses.replace(role, stated=True, preceding=None) for role in roles]
                    for key, roles in x.items()
                }
                names.add("stated roles" if stated == y else name)
            case "exclusions" if _unplaced(x) == _unplaced(y):
                # `LeftOut.at` places a blank in the text the read blanked: the query on the
                # reader's request, the part's own words on a repost (`part_words`). Nothing
                # after the read reads it.
                continue
            case "exclusions" if _unworded(x) == _unworded(y):
                names.add("excluded entity wording")
            case "scope_intake":
                # The text is only what the entries' origins index; the entries and flags
                # are what the intake decides.
                if _intake(x) != _intake(y):
                    names.add("scope entries")
            case "warnings":
                missed = collections.Counter(w.model_dump_json() for w in y)
                missed.subtract(w.model_dump_json() for w in x)
                posted = read.restatement
                negated = bool(read.exclusions.stretches) or (
                    posted is not None
                    and (
                        any(negated_words(phrase) for phrase in posted.qualifiers)
                        or any(entity.excluded for entity in posted.entities or ())
                    )
                )
                for warning in (*x, *y):
                    # Door policy: a client is told its window defaulted, a reader is not.
                    # The window itself is compared as `dates` and `date_request`.
                    if warning.code == "time_window_defaulted":
                        continue
                    if not missed[warning.model_dump_json()]:
                        continue
                    if warning.code == "query_qualifier_dropped" and negated:
                        names.add("exclusions")
                    else:
                        names.add(warning.code)
            case _:
                names.add(name)
    return names


def _role_note(
    part: InterpretedPart, request: InterpretedRequest
) -> tuple[list[str], ParsedPart | None]:
    """What `part` of `request` says of its open roles where a series that declares none answers
    it, and how that answer restates it."""
    region = RegionResult(
        variable_text=part.variable_text,
        status="definite",
        specs=(make_spec(sv_dcid="Count_Person", purpose_dcid="p", place_dcid="country/KEN"),),
        no_data_reason=None,
        warnings=(),
        timing_by_step={},
        answered_roles=("observationAbout",),
    )
    noted = with_dropped_open_roles(
        region,
        part.open_axes,
        giving_role=part.giving_role,
        every_place=part.every_place,
        each_giver=part.each_giver,
        by_giver=part.by_giver,
    )
    note = [
        departure_text(fact, family=None, shows_data=True)
        for fact in noted.departure_facts.values()
    ]
    return note, finished_region(noted, part, request=request).restatement


@pytest.mark.usefixtures("_pin_extract_date")
def test_a_restatement_reposted_reads_as_its_reader_read_it() -> None:
    """Over every recorded reading, about 6 seconds. A repost also states the same note on the
    donors or creditors a series does not mark."""
    read_count = compared = noted = 0
    misses: collections.Counter[str] = collections.Counter()
    for reader, query, target in _readings():
        read_count += 1
        request = _read(reader, query, target)
        if request is None:
            continue
        restatements = [part.restatement for part in request.parts]
        assert None not in restatements, query
        repost = interpret_parts(
            [r for r in restatements if r is not None],
            pointer_prefixes=[f"/input/parts/{i}" for i in range(len(restatements))],
        )
        compared += 1
        for read, again in zip(request.parts, repost.parts, strict=True):
            misses.update(_misses(read, again))
            note, posted = _role_note(read, request)
            if note and posted is not None:
                noted += 1
                answered = interpret_parts([posted], pointer_prefixes=["/input/parts/0"])
                assert _role_note(answered.parts[0], answered)[0] == note, query
    assert (read_count, compared) == (_READ, _COMPARED)
    assert noted
    assert dict(misses) == _GAPS


def test_a_part_the_normal_form_grows_past_a_cap_still_restates() -> None:
    """A part posting the most qualifiers the door admits, whose source names no admitted
    source, keeps the door's cap in its normal form: the source's words join the
    qualifiers past the cap and are not applied, with a warning, so the part still
    restates, and its restatement reposts as it was read."""
    qualifiers = ["bilateral", "net", "gross", "total", "core", "grant", "loan", "humanitarian"]
    query = f"{' '.join(qualifiers)} ODA to Kenya from the Ministry of Magic statistics"
    target = {
        "kind": "resolution",
        "parts": [
            {
                "measure": "ODA",
                "qualifiers": qualifiers,
                "sources": [{"name": "Ministry of Magic statistics"}],
            }
        ],
        "entities": [{"text": "Kenya", "role": "destination"}],
    }
    request = _read("parser", query, target)
    assert request is not None
    (part,) = request.parts
    assert part.restatement is not None
    assert part.restatement.qualifiers == qualifiers
    assert part.restatement.sources == []
    assert QUERY_QUALIFIER_DROPPED in {warning.code for warning in part.warnings}
    (again,) = interpret_parts([part.restatement], pointer_prefixes=["/input/parts/0"]).parts
    assert again.restatement == part.restatement


@pytest.mark.parametrize(
    ("query", "measure", "side", "notes"),
    [
        ("government debt by creditor", "government debt", "origin", 1),
        ("which countries receive the most remittances", "remittances", "destination", 0),
    ],
)
def test_only_a_giving_role_the_question_words_is_noted_on_either_read(
    query, measure, side, notes
) -> None:
    target = {"kind": "resolution", "parts": [{"measure": measure, "members": [side]}]}
    request = _read("parser", query, target)
    assert request is not None
    (part,) = request.parts
    assert part.open_axes == {side}
    assert part.restatement is not None
    note, posted = _role_note(part, request)
    assert posted is not None and len(note) == notes
    repost = interpret_parts([posted], pointer_prefixes=["/input/parts/0"])
    assert _role_note(repost.parts[0], repost) == (note, posted)
