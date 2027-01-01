"""Presentation refusal codes and retry modes.

Each response's `retryable` value is authoritative, since `schema_invalid` and `frame_unavailable`
vary by cause. `CODE_RETRY_MODE` mirrors the release manifest, which lists neither
`SHARE_CODE_CATALOGUE` nor `WRITE_SERVED_PLATFORM_CODES`, so those stay out of it.
"""

from __future__ import annotations

from dfo_data_tools.platform.wire.codes import (
    PLATFORM_CODE_CATALOGUE,
    CodeCatalogue,
    RetryMode,
    merge_catalogues,
)

__all__ = [
    "CODE_CATALOG",
    "CODE_RETRY_MODE",
    "PRESENTATION_CODE_CATALOGUE",
    "PRESENTATION_SERVED_CODES",
    "PRESENTATION_SERVED_PLATFORM_CODES",
    "SHARE_CODE_CATALOGUE",
    "UNCHANGED_RETRY_MODES",
    "WRITE_SERVED_PLATFORM_CODES",
    "retryable_for",
]

PRESENTATION_CODE_CATALOGUE: dict[str, tuple[str, str]] = {
    "schema_invalid": (
        "Schema Invalid",
        "The submitted intent does not satisfy the catalogue's schema for its type.",
    ),
    "binding_invalid": (
        "Binding Invalid",
        "A selector could not be resolved against the frame.",
    ),
    "constraint_violation": (
        "Constraint Violation",
        "The resolved component fails one of the catalogue's blocking constraints.",
    ),
    "edit_conflict": (
        "Edit Conflict",
        "The component or composition moved between this call's own read and its write.",
    ),
    "write_refused": (
        "Write Refused",
        "The x-dfo-write-token sent does not grant writing this component or composition.",
    ),
    "frame_unavailable": (
        "Frame Unavailable",
        "The referenced frame is not held in a state Presentation can load.",
    ),
    "resource_exhausted": (
        "Resource Exhausted",
        "The request exceeds one of this deployment's resource maximums.",
    ),
    "release_mismatch": (
        "Release Mismatch",
        "This component's head was minted under a newer catalog_version than this deployment "
        "writes, or its stored payload carries a shape the release's schema does not "
        "recognise, a row a migration has not yet rewritten.",
    ),
    "render_target_mismatch": (
        "Render Target Mismatch",
        "The target frame may not stand in for the frame this revision is stored on: it is "
        "another dataset or rendering, or a derived frame of another recipe.",
    ),
}

SHARE_CODE_CATALOGUE: dict[str, tuple[str, str]] = {
    "write_token_required": (
        "Write Token Required",
        "A replace or delete of a share carries no x-dfo-write-token.",
    ),
    "write_token_invalid": (
        "Write Token Invalid",
        "The x-dfo-write-token sent is not the share's, or the share was made without one, "
        "which no token can change.",
    ),
    "share_not_convertible": (
        "Share Not Convertible",
        "A snapshot conversion names a live share of a v2 answer, whose parts keep no version. "
        "A snapshot of the answer is a new create naming each part's version.",
    ),
    "version_required": (
        "Version Required",
        "A snapshot share of a v2 answer names a part without the version it was drawn from.",
    ),
    "payload_too_large": (
        "Payload Too Large",
        "A share's request body is larger than the share routes accept.",
    ),
    "share_id_taken": (
        "Share Id Taken",
        "A share create names an id that holds another share.",
    ),
    "frame_not_served": (
        "Frame Not Served",
        "A share slot read names a frame the slot's history never recorded for the card the "
        "slot holds now, its component id and revision, which includes a frame recorded for a "
        "card a replace took out of the slot, or names a card the slot no longer holds.",
    ),
    "frame_expired": (
        "Frame Expired",
        "A share slot read names a frame the slot's card served that is past the share "
        "route's retention, so the share route refuses it. When only its held_until has "
        "passed, a dataset file read can renew the frame's rows while their stored bytes "
        "exist. Read the slot without a frame for the newest version it serves.",
    ),
}

CODE_CATALOG: dict[str, tuple[str, str]] = merge_catalogues(
    PLATFORM_CODE_CATALOGUE, PRESENTATION_CODE_CATALOGUE, SHARE_CODE_CATALOGUE
)

# `resource_exhausted` is the request's to correct: every limit a drawing crosses grows with its
# select, window or intent.
CODE_RETRY_MODE: dict[str, RetryMode] = {
    "schema_invalid": "correct_and_retry",
    "binding_invalid": "correct_and_retry",
    "constraint_violation": "correct_and_retry",
    "edit_conflict": "refresh_then_retry",
    "write_refused": "do_not_retry",
    "not_found": "do_not_retry",
    "request_invalid": "correct_and_retry",
    "resource_exhausted": "correct_and_retry",
    "frame_unavailable": "refresh_then_retry",
    "release_mismatch": "retry_after_delay",
    "render_target_mismatch": "do_not_retry",
    "service_unavailable": "retry_after_delay",
    "timeout": "retry_after_delay",
    "internal_error": "do_not_retry",
}

PRESENTATION_SERVED_PLATFORM_CODES: frozenset[str] = frozenset(
    {
        "not_found",
        "request_invalid",
        "service_unavailable",
        "timeout",
        "internal_error",
        "unsupported_schema_version",
    }
)

# The daily limit's refusal, which the component catalogue's manifest does not list.
WRITE_SERVED_PLATFORM_CODES: frozenset[str] = frozenset({"allowance_exhausted"})

PRESENTATION_SERVED_CODES: frozenset[str] = (
    frozenset(PRESENTATION_CODE_CATALOGUE)
    | PRESENTATION_SERVED_PLATFORM_CODES
    | frozenset(SHARE_CODE_CATALOGUE)
    | WRITE_SERVED_PLATFORM_CODES
)

_expected_codes = set(PRESENTATION_CODE_CATALOGUE) | (
    PRESENTATION_SERVED_PLATFORM_CODES - {"unsupported_schema_version"}
)
if set(CODE_RETRY_MODE) != _expected_codes:
    raise AssertionError(
        f"CODE_RETRY_MODE {sorted(CODE_RETRY_MODE)} does not match the expected code set "
        f"{sorted(_expected_codes)} (PRESENTATION_CODE_CATALOGUE plus the platform codes this "
        "surface renders, less unsupported_schema_version) -- every code either side declares "
        "needs a matching entry on the other"
    )

_served_platform_codes = PRESENTATION_SERVED_PLATFORM_CODES | WRITE_SERVED_PLATFORM_CODES
if not frozenset(PLATFORM_CODE_CATALOGUE) >= _served_platform_codes:
    raise AssertionError(
        f"the served platform codes name code(s) "
        f"{sorted(_served_platform_codes - frozenset(PLATFORM_CODE_CATALOGUE))} "
        "absent from PLATFORM_CODE_CATALOGUE"
    )


UNCHANGED_RETRY_MODES: frozenset[RetryMode] = frozenset({"retry_after_delay", "refresh_then_retry"})


def retryable_for(code: str) -> bool:
    """Whether the same request, sent again unchanged, may succeed."""
    return CODE_RETRY_MODE[code] in UNCHANGED_RETRY_MODES


def _catalogue_covers(catalogue: CodeCatalogue) -> None:
    missing = set(CODE_RETRY_MODE) - set(catalogue)
    if missing:
        raise AssertionError(
            f"CODE_RETRY_MODE names code(s) {sorted(missing)} absent from CODE_CATALOG"
        )


_catalogue_covers(CODE_CATALOG)
