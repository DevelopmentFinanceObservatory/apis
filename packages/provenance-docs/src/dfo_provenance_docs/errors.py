"""The error every decoder and parser in this package raises, and its reasons."""

from __future__ import annotations

from enum import StrEnum


class DocumentErrorReason(StrEnum):
    """Why a stored value or document breaks the provenance documentation grammar.

    The values are permanent once published. A changed meaning gets a new
    reason. The vector record schema beside the vector suite lists the same
    values, and the package tests check that the two sets match.
    """

    UNDECODABLE = "undecodable"
    DOCUMENT_TOO_LARGE = "document_too_large"
    EMPTY_DOCUMENT = "empty_document"
    CONTENT_OUTSIDE_SECTION = "content_outside_section"
    UNEXPECTED_HEADING_LEVEL = "unexpected_heading_level"
    HEADING_NOT_PLAIN_TEXT = "heading_not_plain_text"
    """The text, after character references are decoded, must contain no control or separator
    character.
    """

    EMPTY_HEADING = "empty_heading"
    EMPTY_SECTION = "empty_section"
    DISALLOWED_BLOCK = "disallowed_block"
    NESTING_TOO_DEEP = "nesting_too_deep"
    RAW_HTML = "raw_html"
    HARD_BREAK = "hard_break"
    INVALID_RELEASE_HEADING = "invalid_release_heading"
    MISSING_RELEASE_TITLE = "missing_release_title"
    RELEASE_DATES_NOT_DESCENDING = "release_dates_not_descending"
    DUPLICATE_RELEASE_DATE = "duplicate_release_date"
    UNKNOWN_CHANGE_KIND = "unknown_change_kind"
    DUPLICATE_CHANGE_KIND = "duplicate_change_kind"
    NOT_SINGLE_BULLET_LIST = "not_single_bullet_list"
    LIST_ITEM_NOT_SINGLE_PARAGRAPH = "list_item_not_single_paragraph"


class DocumentError(ValueError):
    """`line` is 1-based in the decoded document, `None` when the error has no line. `detail` is for
    logs.
    """

    def __init__(
        self, *, reason: DocumentErrorReason, line: int | None, detail: str
    ) -> None:
        where = "" if line is None else f" at line {line}"
        super().__init__(f"{reason}{where}: {detail}")
        self.reason = reason
        self.line = line
        self.detail = detail
