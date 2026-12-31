"""Shared refusal codes and the response body for `GET /codes/{code}`.

Each API owns its surface-specific catalogue. This module defines codes shared across
surfaces. The response combines an entry of the code registry
(`dfo_spec_kit.registry.REGISTRY`) with the catalogue's title and detail for the code.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from dfo_spec_kit.registry import REGISTRY, Classification, CodeEntry
from pydantic import BaseModel

# code -> (title, default_detail).
CodeCatalogue = Mapping[str, tuple[str, str]]

PLATFORM_CODE_CATALOGUE: dict[str, tuple[str, str]] = {
    # Clients depend on the titles and default details in `/codes/{code}` bodies.
    "request_invalid": ("Bad Request", "Bad request"),
    "unsupported_schema_version": (
        "Unsupported Schema Version",
        "This deployment does not support the requested schema_version.",
    ),
    "upstream_error": (
        "Bad Gateway",
        "Bad gateway: upstream returned an error",
    ),
    "service_unavailable": (
        "Service Unavailable",
        "Service temporarily unavailable",
    ),
    "timeout": (
        "Request Timeout",
        "Request timed out",
    ),
    "internal_error": (
        "Internal Server Error",
        "Internal error",
    ),
    "code_not_found": (
        "Code Not Found",
        "This registry has no entry for the requested code.",
    ),
    "not_found": ("Not Found", "No route exists for the requested path."),
    "method_not_allowed": (
        "Method Not Allowed",
        "The requested method is not allowed for this path; the Allow header lists the methods that are.",
    ),
    "facet_not_available": (
        "Facet Not Available",
        "The requested facet does not resolve to any observations.",
    ),
    "resolution_ambiguous": (
        "Resolution Ambiguous",
        "Several native facet tuples satisfy this definition, and none is a declared discriminator.",
    ),
    "facet_binding_unsupported": (
        "Facet Binding Unsupported",
        "This facet axis is recognised, but this deployment cannot honour it yet.",
    ),
    "invalid_role_ref": (
        "Invalid Role Reference",
        "A posted entity role cannot be bound: the matched StatVar declares no such role, "
        "its origin or destination alias names more than one declared role, or an entity "
        "posted under it is absent from the graph or of a kind the role does not take.",
    ),
    "role_incompatible": (
        "Role Incompatible",
        "The posted role cannot be bound on the matched StatVar(s): it is a graph property "
        "they do not declare, a flow axis or observationAbout their role shape does not "
        "take, or a role they pin to a fixed value.",
    ),
    "role_signature_incompatible": (
        "Role Signature Incompatible",
        "The matched StatVars disagree on (or this shape cannot host) the requested "
        "directional role signature.",
    ),
    "recipe_not_declared": (
        "Recipe Not Declared",
        "No declared conversion recipe satisfies the requested unit natively.",
    ),
    "rate_coverage_gap": (
        "Rate Coverage Gap",
        "The declared conversion recipe is missing rate or deflator inputs for part of this slice.",
    ),
    "capability_unavailable": (
        "Capability Unavailable",
        "This format, enrichment, or conversion class is not enabled on this deployment.",
    ),
    "upstream_version_changed": (
        "Upstream Version Changed",
        "The upstream source refreshed mid-materialisation and the retry did not converge.",
    ),
    # Served by the Datasets frame refresh and the Presentation render routes.
    "refresh_not_permitted": (
        "Refresh Not Permitted",
        "The authenticated caller is not the live-refresh principal, or live refresh is "
        "not configured on this deployment.",
    ),
    # Served by the Datasets analysis route's `verify` mode and the Presentation share sample.
    "verify_not_permitted": (
        "Verify Not Permitted",
        "The caller did not send the verify principal, or no verify principal is set on this "
        "deployment.",
    ),
    # Served by the Datasets pin door and the Presentation share routes.
    "allowance_exhausted": (
        "Allowance Exhausted",
        "The caller has spent today's allowance for this kind of write; Retry-After names the "
        "next UTC midnight, when it resets.",
    ),
}


class CodeMappingEntry(BaseModel):
    """One endpoint/channel combination a registered code is permitted on.
    Mirrors `dfo_spec_kit.registry.CodeMapping`'s fields. `http_status` is null when the
    registry entry omits it.
    """

    endpoint: str
    channel: str
    http_status: int | None


# What a caller does with a refusal, stated on a problem body as `retry_mode`.
RetryMode = Literal["correct_and_retry", "refresh_then_retry", "retry_after_delay", "do_not_retry"]

# The limit a `resource_exhausted` refusal crossed, stated on its problem body as `limit_name`:
# the names registered in `dfo_spec_kit.registry.LIMIT_NAMES`, spelled out so the type checker
# checks each raise site against them. `tests/data_tools/assembler/test_limit_names.py` checks the two match.
RegisteredLimitName = Literal[
    "MAX_ENVELOPE_BYTES",
    "MAX_INTENT_BYTES",
    "MAX_LINE_CHART_SERIES",
    "MAX_POINTS_PER_SERIES",
    "MAX_SELECTORS",
    "MAX_SERIES_PER_COMPONENT",
    "MAX_TABLE_ROWS",
]


class CodeRegistryEntry(BaseModel):
    """The wire shape of a successful `GET /codes/{code}` lookup, not the
    `ProblemDetails`/`Envelope` shape that carries `capability_version`,
    `trace_id`, and `type`.

    `classification`, `definition` and `mappings` come from
    `dfo_spec_kit.registry.REGISTRY`. `title` and `detail` come from the
    merged refusal catalogue, and are null for a code it does not carry (a
    warning, for example).
    """

    code: str
    classification: Classification
    definition: str
    mappings: list[CodeMappingEntry]
    title: str | None
    detail: str | None


def registry_entry_body(
    entry: CodeEntry, catalogue_entry: tuple[str, str] | None
) -> CodeRegistryEntry:
    """The `GET /codes/{code}` body of a registry entry and its catalogue title and detail."""
    title, detail = catalogue_entry if catalogue_entry is not None else (None, None)
    return CodeRegistryEntry(
        code=entry.code,
        classification=entry.classification,
        definition=entry.definition,
        mappings=[
            CodeMappingEntry(
                endpoint=mapping.endpoint,
                channel=mapping.channel,
                http_status=mapping.http_status,
            )
            for mapping in entry.mappings
        ],
        title=title,
        detail=detail,
    )


class CodeCollision(Exception):
    """Raised when a code appears in multiple catalogues, even with identical entries.

    Put shared codes in `PLATFORM_CODE_CATALOGUE`. Surface catalogues list
    surface-specific codes."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(
            f"code {code!r} is declared in more than one catalogue passed to "
            "merge_catalogues. A code minted by more than one API surface belongs in "
            "PLATFORM_CODE_CATALOGUE, not duplicated into a surface's own catalogue -- "
            "check that Surface.codes carries only that surface's own codes, not an "
            "already-merged view that also includes the platform's."
        )


def merge_catalogues(*catalogues: CodeCatalogue) -> dict[str, tuple[str, str]]:
    """Merge catalogues. Raise `CodeCollision` for any duplicate code."""
    merged: dict[str, tuple[str, str]] = {}
    for catalogue in catalogues:
        for code, entry in catalogue.items():
            if code in merged:
                raise CodeCollision(code)
            merged[code] = entry
    return merged


_PROBLEM_STATUSES: Mapping[str, int] = {
    entry.code: mapping.http_status
    for entry in REGISTRY.entries
    for mapping in entry.mappings
    if mapping.http_status is not None
}


def registered_status(code: str) -> int:
    """The HTTP status the code registry gives a problem of `code`. A code has one status,
    whichever endpoints it maps to (`contract/tools/validate_registry.py`).

    Raises:
        LookupError: The registry gives `code` no problem status.
    """
    status = _PROBLEM_STATUSES.get(code)
    if status is None:
        raise LookupError(f"the code registry gives {code!r} no problem status")
    return status
