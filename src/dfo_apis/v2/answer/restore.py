"""Open a saved search link that has edits: answer its question and say the edits were dropped."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from dfo_apis.search.models.request import PARSED_MAX_CODE_PARTS, PARSED_MAX_RAW_QUERY_CHARS
from dfo_apis.v2.problems import ProblemError


class Edit(BaseModel):
    """One edit of a saved link: the index of the part it changed and what the link stored for
    it. `variable_text` is the words the part asked, null or empty where it had none. `entry` is
    not read."""

    model_config = ConfigDict(extra="forbid")
    part: int = Field(strict=True, ge=0, lt=PARSED_MAX_CODE_PARTS)
    variable_text: str | None = Field(alias="variableText")
    entry: dict[str, Any]


class SavedSearch(BaseModel):
    """A saved link: its question and the edits made to the answer's parts."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=PARSED_MAX_RAW_QUERY_CHARS)
    edits: list[Edit] = Field(min_length=1, max_length=PARSED_MAX_CODE_PARTS)

    @model_validator(mode="after")
    def check_edits(self) -> Self:
        if len({edit.part for edit in self.edits}) != len(self.edits):
            raise ValueError("An answer part can be edited only once.")
        return self

    @classmethod
    def read(cls, body: object) -> Self:
        """Raises `ProblemError` (`request_invalid`) for a malformed link."""
        try:
            return cls.model_validate(body)
        except ValidationError:
            raise ProblemError("request_invalid", detail="Invalid saved search.") from None


def _edited_part(parts: Sequence[Mapping[str, Any]], edit: Edit) -> int | None:
    """The part `edit` changed, found by its words and by the saved index first, since a new reading
    can order the parts differently.
    """
    asked = [part.get("question") for part in parts]
    if edit.part < len(parts) and (
        not edit.variable_text or asked[edit.part] == edit.variable_text
    ):
        return edit.part
    return (
        asked.index(edit.variable_text)
        if edit.variable_text and edit.variable_text in asked
        else None
    )


def warn_dropped_edits(answer: dict[str, Any], dropped: Sequence[Edit]) -> None:
    parts = answer["parts"]
    for edit in dropped:
        found = _edited_part(parts, edit)
        holder, reads = (
            (parts[found], "part answers") if found is not None else (answer, "answer reads")
        )
        index = edit.part if found is None else found
        holder.setdefault("warnings", []).append(
            {
                "code": "saved_edit_stale",
                "severity": "warn",
                "detail": f"The saved change to part {index + 1} was dropped. "
                f"The {reads} the question as written.",
                "params": {"part_index": index},
            }
        )
