"""Map a v1 engine request to the body of `POST /v2/search/resolve`."""

from __future__ import annotations

from typing import Any

from dfo_apis.search.models.doors.request import ParsedInput, RawTextInput


def ask_body(request: ParsedInput | RawTextInput) -> dict[str, Any]:
    """The v2 request body that asks `request` again: `{"question"}` for raw text and
    `{"parts"}` for parsed parts, as an `AnswerRequest` of the contract."""
    raise NotImplementedError("The request mapper owns this translation")
