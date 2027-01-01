from __future__ import annotations

from typing import Any

from dfo_apis.search.scope.state import ScopeIntake
from search.engine.entry.interpreted import InterpretedPart, InterpretedRequest
from search.engine.region.state import PartExclusions


def interpreted_part(variable_text: str, **fields: Any) -> InterpretedPart:
    bare: dict[str, Any] = {
        "pointer": "/input/parts/0",
        "variable_text": variable_text,
        "source_code": None,
        "quantity": None,
        "entities": (),
        "entity_surfaces": {},
        "entity_words": {},
        "entity_roles": {},
        "member_entities": frozenset(),
        "whole_entities": frozenset(),
        "role_query": "",
        "bind_query": "",
        "open_axes": frozenset(),
        "giving_role": None,
        "pins": {},
        "dates": (),
        "date_request": None,
        "unit_text": None,
        "unit_best_effort": False,
        "source_scope": None,
        "coded_qualifiers": (),
        "bind_phrases": (),
        "unread_sectors": (),
        "measure_qualifiers": (),
        "exclusions": PartExclusions(),
        "organisation_exclusions": (),
        "operations": (),
        "scope_intake": ScopeIntake(),
        "separate": False,
        "warnings": (),
        "restatement": None,
        "table_words": None,
    }
    return InterpretedPart(**{**bare, **fields})


def interpreted_request(*parts: InterpretedPart, **fields: Any) -> InterpretedRequest:
    bare: dict[str, Any] = {
        "parts": parts,
        "door": "parsed",
        "query_text": None,
        "unclaimed": (),
        "members_in_words": False,
        "name_corrections": (),
        "timing": {},
    }
    return InterpretedRequest(**{**bare, **fields})
