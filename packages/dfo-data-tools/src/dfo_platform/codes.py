"""Shared refusal codes and the response body for `GET /codes/{code}`.

Each API owns its surface-specific catalogue. This module holds codes shared across
surfaces. The response combines catalogue titles and details with optional metadata from
`dfo_spec_kit.registry.REGISTRY`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from typing import Literal

from dfo_spec_kit.registry import REGISTRY, Classification, CodeEntry, Lifecycle
from pydantic import BaseModel, Field

# code -> (title, default_detail).
CodeCatalogue = Mapping[str, tuple[str, str]]

# The code registry endpoint whose mappings apply to every route.
ANY_ENDPOINT = "platform.any"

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
    """One place a code may appear: an endpoint, the channel that carries the code there,
    and the HTTP status of the response when the channel is a problem body."""

    # Mirrors `dfo_spec_kit.registry.CodeMapping`'s fields.
    endpoint: str = Field(
        description="the endpoint the code may appear on, as `<surface>.<endpoint>`, such as "
        "`datasets.mint` or `search.resolve`. `mcp.tools` means the DFO MCP tools and "
        "`platform.any` any route"
    )
    channel: str = Field(
        description="where the code appears in the response: `problem_details` for an error "
        "body, or a warning or reason list such as `manifest_warning`, "
        "`diagnostics_warning` or `no_data_reason`"
    )
    doors: tuple[str, ...] | None = Field(
        description="the request forms the mapping is limited to, such as `raw_text` or "
        "`parsed` on Search. Null when it applies to every form"
    )
    http_status: int | None = Field(
        description="the HTTP status of a response carrying the code. Null unless `channel` "
        "is `problem_details`"
    )
    operations: tuple[str, ...] | None = Field(
        description="the routes of `endpoint` the code may appear on, each as its method and "
        "its path as the OpenAPI document spells it, such as "
        "`GET /api/graph/node/{dcid}`. Null on `platform.any` and `mcp.tools`, which name "
        "no route"
    )


# What a caller does with a refusal, stated on a problem body as `retry_mode`.
RetryMode = Literal["correct_and_retry", "refresh_then_retry", "retry_after_delay", "do_not_retry"]

# The limit a `resource_exhausted` refusal crossed, stated on its problem body as `limit_name`:
# the names `dfo_spec_kit.registry.LIMIT_NAMES` registers, spelled out so a type checker holds
# every raise site to them. `tests/assembler/test_limit_names.py` holds the two equal.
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
    """A code's entry in the DFO code registry: what it means, whether it refuses a request
    or warns about a result, and where it can appear. The registry and the refusal
    catalogue each supply some members, and a code can be missing from either, so a member
    whose source lacks the code is null (or an empty list for `mappings`)."""

    # `dfo_platform.version` hashes the bodies `registry_entry_body` builds, so a change to
    # this shape moves `PLATFORM_CAPABILITY_VERSION`. `classification`, `definition`,
    # `lifecycle` and `mappings` come from `dfo_spec_kit.registry.REGISTRY`. `title` and
    # `detail` come from the merged refusal catalogue.
    code: str = Field(description="the code, as a problem body's `code` member carries it")
    classification: Classification | None = Field(
        description="`refusal` for a code that fails a request, `warning` for one that flags "
        "a result the API still serves. Null when the registry lacks the code"
    )
    definition: str | None = Field(
        description="what the code means and when the API sends it. Null when the registry "
        "lacks the code"
    )
    lifecycle: Lifecycle | None = Field(
        description="`active` for a code the API sends, `retired` for one it does not send, "
        "whose spelling stays reserved. Null when the registry lacks the code"
    )
    mappings: list[CodeMappingEntry] = Field(
        description="each endpoint and channel the code may appear on. Empty when the "
        "registry lacks the code"
    )
    title: str | None = Field(
        description="the code's short readable name, as a problem body's `title` carries "
        "it. Null for a code that never heads a problem body, such as a warning"
    )
    detail: str | None = Field(
        description="the default explanation a problem body with this code carries when the "
        "refusal gives no more specific one. Null for a code that never heads a problem body"
    )


def registry_entry_body(
    *,
    code: str,
    registry_entry: CodeEntry | None,
    catalogue_entry: tuple[str, str] | None,
) -> CodeRegistryEntry:
    """Build a code entry from optional registry and catalogue data.

    An absent registry entry yields null registry fields and empty mappings. An absent catalogue
    entry yields null `title` and `detail`."""
    title, detail = catalogue_entry if catalogue_entry is not None else (None, None)
    if registry_entry is None:
        return CodeRegistryEntry(
            code=code,
            classification=None,
            definition=None,
            lifecycle=None,
            mappings=[],
            title=title,
            detail=detail,
        )
    mappings = [
        CodeMappingEntry(
            endpoint=mapping.endpoint,
            channel=mapping.channel,
            doors=mapping.doors,
            http_status=mapping.http_status,
            operations=mapping.operations,
        )
        for mapping in registry_entry.mappings
    ]
    return CodeRegistryEntry(
        code=code,
        classification=registry_entry.classification,
        definition=registry_entry.definition,
        lifecycle=registry_entry.lifecycle,
        mappings=mappings,
        title=title,
        detail=detail,
    )


class CodeCollision(Exception):
    """Raised when a code appears in multiple catalogues, even with identical entries.

    Put shared codes in `PLATFORM_CODE_CATALOGUE`. Surface catalogues hold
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


_registry_endpoint: ContextVar[str | None] = ContextVar("registry_endpoint", default=None)


@contextmanager
def bound_registry_endpoint(endpoint: str | None) -> Iterator[None]:
    """Bind the code registry endpoint, such as `datasets.mint`, whose statuses
    `registered_status` reads while the block runs. `None` binds no endpoint."""
    token = _registry_endpoint.set(endpoint)
    try:
        yield
    finally:
        _registry_endpoint.reset(token)


def bound_endpoint() -> str | None:
    """The code registry endpoint `bound_registry_endpoint` binds, or `None` where none is
    bound."""
    return _registry_endpoint.get()


@cache
def _problem_statuses(code: str) -> Mapping[str, frozenset[int]]:
    """The statuses the code registry gives `code` on each endpoint's problem details."""
    statuses: dict[str, set[int]] = {}
    for entry in REGISTRY.entries:
        if entry.code != code:
            continue
        for mapping in entry.mappings:
            if mapping.channel == "problem_details" and mapping.http_status is not None:
                statuses.setdefault(mapping.endpoint, set()).add(mapping.http_status)
    return {endpoint: frozenset(found) for endpoint, found in statuses.items()}


@cache
def endpoint_statuses(prefix: str) -> Mapping[str, Mapping[str, tuple[int, ...]]]:
    """The statuses the code registry gives each active code's problem details, sorted, on each
    endpoint whose name starts with `prefix`. A tuple of more than one is a code
    `registered_status` refuses to pick for."""
    statuses: dict[str, dict[str, tuple[int, ...]]] = {}
    for entry in sorted(REGISTRY.entries, key=lambda entry: entry.code):
        if entry.lifecycle != "active":
            continue
        for endpoint, found in _problem_statuses(entry.code).items():
            if endpoint.startswith(prefix):
                statuses.setdefault(endpoint, {})[entry.code] = tuple(sorted(found))
    return {endpoint: statuses[endpoint] for endpoint in sorted(statuses)}


@cache
def endpoint_refusals(
    endpoint: str, *, operation: str | None
) -> Mapping[int, Mapping[str, tuple[str, ...] | None]]:
    """The active codes the code registry binds to `endpoint`'s problem details, by status, then
    by code, each with the doors it applies on: `None` when it applies on every door an active
    code's mapping on `endpoint` names, on any channel. Statuses and codes are sorted.

    `operation`, a method and path as the OpenAPI document spells it
    (`"GET /api/graph/node/{dcid}"`), keeps only the mappings whose `operations` list it.
    `None` keeps every mapping, for `platform.any`, whose mappings name no route."""
    found: dict[int, dict[str, set[str] | None]] = {}
    endpoint_doors: set[str] = set()
    for entry in REGISTRY.entries:
        if entry.lifecycle != "active":
            continue
        for mapping in entry.mappings:
            if mapping.endpoint != endpoint:
                continue
            if operation is not None and operation not in (mapping.operations or ()):
                continue
            endpoint_doors.update(mapping.doors or ())
            if mapping.channel != "problem_details" or mapping.http_status is None:
                continue
            by_code = found.setdefault(mapping.http_status, {})
            if mapping.doors is None:
                by_code[entry.code] = None
                continue
            doors = by_code.setdefault(entry.code, set())
            if doors is not None:
                doors.update(mapping.doors)
    return {
        status: {
            code: None if doors is None or doors >= endpoint_doors else tuple(sorted(doors))
            for code, doors in sorted(found[status].items())
        }
        for status in sorted(found)
    }


def registered_status(code: str) -> int:
    """The HTTP status the code registry gives `code` on the bound endpoint
    (`bound_registry_endpoint`), or, with no endpoint bound, the one status it gives `code` on
    every endpoint.

    Raises:
        LookupError: The registry maps `code` to no status or to more than one on the bound
            endpoint, or, with none bound, to no status or to more than one across endpoints.
    """
    by_endpoint = _problem_statuses(code)
    endpoint = _registry_endpoint.get()
    statuses = (
        by_endpoint.get(endpoint, frozenset())
        if endpoint is not None
        else frozenset().union(*by_endpoint.values())
    )
    if len(statuses) != 1:
        raise LookupError(
            f"the code registry gives {code!r} the statuses {sorted(statuses)}"
            f" (bound endpoint {endpoint!r})"
        )
    (status,) = statuses
    return status
