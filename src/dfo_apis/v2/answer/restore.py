"""Reopen an edited search link against the entries of a fresh reading."""

from __future__ import annotations

from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from dfo_apis.search.models.request import (
    PARSED_MAX_CODE_PARTS,
    PARSED_MAX_RAW_QUERY_CHARS,
    DatasetResubmitInput,
    ResolveRequest,
    ResubmitIdentityEntry,
    ResubmitParsedEntry,
)
from dfo_apis.search.models.response import Resolution, ResolveResponse
from dfo_apis.v2.problems import ProblemError

_IDENTITY_FIELDS = {
    "entry_kind",
    "variable_text",
    "identity",
    "entity_groups",
    "operations",
    "assumptions",
}


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    part: int = Field(strict=True, ge=0, lt=PARSED_MAX_CODE_PARTS)
    variable_text: str | None = Field(alias="variableText")
    entry: Annotated[ResubmitIdentityEntry | ResubmitParsedEntry, Field(discriminator="entry_kind")]


class SavedSearch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=PARSED_MAX_RAW_QUERY_CHARS)
    edits: list[Edit] = Field(min_length=1, max_length=PARSED_MAX_CODE_PARTS)

    @model_validator(mode="after")
    def check_edits(self) -> Self:
        if len({edit.part for edit in self.edits}) != len(self.edits):
            raise ValueError("An answer part can be edited only once.")
        for edit in self.edits:
            if isinstance(edit.entry, ResubmitIdentityEntry) and (
                edit.entry.model_fields_set - _IDENTITY_FIELDS
            ):
                raise ValueError("The question supplies the original sources and assumptions.")
        return self

    @classmethod
    def read(cls, body: object) -> Self:
        try:
            return cls.model_validate(body)
        except ValidationError:
            raise ProblemError("request_invalid", detail="Invalid saved search.") from None

    def apply(self, response: ResolveResponse) -> tuple[ResolveRequest | None, list[int]]:
        """Replay the matching edits together and report the original indices we skipped."""
        if not isinstance(response, Resolution):
            return None, [edit.part for edit in self.edits]
        entries = [part.entry for part in response.parts]
        stale = []
        for edit in self.edits:
            if (
                edit.part >= len(entries)
                or response.parts[edit.part].variable_text != edit.variable_text
            ):
                stale.append(edit.part)
                continue
            current = entries[edit.part]
            entry = edit.entry
            if isinstance(current, ResubmitIdentityEntry) and isinstance(
                entry, ResubmitIdentityEntry
            ):
                changes = {name: getattr(entry, name) for name in entry.model_fields_set}
                entry = current.model_copy(update=changes)
            entries[edit.part] = entry
        if len(stale) == len(self.edits):
            return None, stale
        # The engine needs every entry to rebuild the combined answer. Never drop
        # a part or shift the saved indices if the fresh reading cannot be replayed.
        if None in entries:
            return None, [edit.part for edit in self.edits]
        try:
            posted = DatasetResubmitInput.model_validate(
                {"entries": entries, "raw_query": self.query}
            )
            return ResolveRequest(input=posted), stale
        except ValidationError:
            raise ProblemError(
                "request_invalid", detail="Invalid saved edits.", pointer="/edits"
            ) from None


def warn_stale_edits(answer: dict[str, Any], stale: list[int]) -> None:
    """Attach the warning to the part, or the answer if the part disappeared."""
    parts = answer["parts"]
    for index in stale:
        holder = parts[index] if index < len(parts) else answer
        holder.setdefault("warnings", []).append(
            {
                "code": "saved_edit_stale",
                "severity": "warn",
                "detail": f"The saved edit for part {index + 1} no longer matches the question.",
                "params": {"part_index": index},
            }
        )
