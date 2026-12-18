"""A reader's parts, posted back as their restatements with no reader and no query, read
as the reader's request read them (`normal_form.normalise_read`).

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

import yaml
from pydantic import ValidationError

from dfo_apis.search.models.doors.request import ParsedInput
from dfo_apis.search.runtime.clients.parser_contract import (
    PROMPT,
    Target,
    door_request,
    fallback_message,
)
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.state import ScopeIntake
from search.engine.entry.interpreted import InterpretedPart, InterpretedRequest, ReaderContext
from search.engine.entry.parsed import (
    _dedupe_parts_with_indices,
    interpret_parts,
    query_reads,
    refuse_unanswerable,
)
from search.engine.entry.parsed_fields import negated_words
from search.engine.entry.parser_parts import parsed_sources_alone, read_parser_query
from search.engine.entry.parser_read import clamped
from tests.fixtures import PINNED_DATE
from tests.fixtures.keys import fixture_key

_ROOT = Path(__file__).resolve().parents[3]

# The facts a restatement cannot carry, since only the query states them, and how many
# parts over the banks miss each. A count that falls is a gap closing: lower it.
_GAPS = {
    # A reader's role the query does not word is unstated (`DoorRole.stated`); a client's
    # role text states its direction.
    "stated roles": 349,
    # The text the stated scope reads: the user's message on the reader's request, the
    # part's own words on a repost.
    "scope text": 1277,
    # Scope words the query writes outside every field of the part.
    "scope entries": 26,
    # A reader's request asking for no years does not warn that the window defaulted, as
    # the raw-text door does not; a client's post does.
    "time_window_defaulted": 1123,
    # What the query leaves out is read from the query (`parsed_fields.parsed_exclusions`);
    # a repost with no query warns each negated qualifier dropped.
    "exclusions": 59,
}

# Readings in the banks, and those the parsed door reads as a resolution and answers.
_READ = 1511
_COMPARED = 1443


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
        key = fixture_key(Target, PROMPT, fallback_message(query, year=PINNED_DATE.year))
        if key in bank:
            yield "fallback", query, bank[key]
    for line in (_ROOT / "corpus/readers.jsonl").read_text().splitlines():
        row = json.loads(line)
        target = (row.get("value") or {}).get("target")
        if row.get("stage") == "parser" and target is not None:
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
    reading = read_parser_query(parts, query=exclusions.text if exclusions.read else query)
    alone = parsed_sources_alone(reading.parts, query=query)
    try:
        return interpret_parts(
            reading.parts,
            pointer_prefixes=[f"/input/parts/{i}" for i, _ in deduped],
            query=query,
            exclusions=exclusions,
            reader=ReaderContext(query=query, reader=reader, unclaimed=tuple(reading.unclaimed)),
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
            case "scope_intake":
                names.add("scope text" if _intake(x) == _intake(y) else "scope entries")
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
                    if not missed[warning.model_dump_json()]:
                        continue
                    if warning.code == "query_qualifier_dropped" and negated:
                        names.add("exclusions")
                    else:
                        names.add(warning.code)
            case _:
                names.add(name)
    return names


def test_a_restatement_reposted_reads_as_its_reader_read_it() -> None:
    """Over every recorded reading, about 6 seconds."""
    read_count = compared = 0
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
    assert (read_count, compared) == (_READ, _COMPARED)
    assert dict(misses) == _GAPS
