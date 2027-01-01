"""Skills-index graph vocabulary, bounds, attachment rules, and id and path grammar."""

from __future__ import annotations

import re

from dfo_data_tools.indexes.skills_index.types import (
    AttachmentKind,
    ConstraintPropertyAttachment,
    ConstraintValueAttachment,
    RejectedAttachment,
    TupleMemberAttachment,
)

HIERARCHY_PROPERTIES: frozenset[str] = frozenset({"specializationOf", "isPartOf", "subClassOf"})

TUPLE_PROPERTIES: frozenset[str] = frozenset(
    {
        "populationType",
        "measuredProperty",
        "statType",
        "measurementQualifier",
        "measurementDenominator",
    }
)

CONSTRAINT_PROPERTIES_ARC = "constraintProperties"

# The universal root spans every platform spec, so it is excluded by name.
EXCLUDED_ROOTS: frozenset[str] = frozenset({"Thing"})

# Incoming schema arcs describe permitted use, not graph usage.
SCHEMA_ARC_PROPERTIES: frozenset[str] = frozenset({"domainIncludes", "rangeIncludes", "typeOf"}) | (
    HIERARCHY_PROPERTIES
)

# The walk probes one level past this bound and excludes deeper reaches.
DEFAULT_MAX_DEPTH = 4

# Above the few hundred nodes of a CRS purpose hierarchy, below the widest tuple-position reverse
# arcs.
DEFAULT_MAX_NODES = 500

# Targets are classified by their incoming arcs and reach downward through `HIERARCHY_PROPERTIES`.
SKILL_APPLIES_TO_ARC = "skillAppliesTo"

# Targets are `ProvenanceAttachment`s by arc alone, matched by dcid equality.
SKILL_APPLIES_TO_PROVENANCE_ARC = "skillAppliesToProvenance"

# Each target is one hop-0 node, so this also caps the input list before any read.
SKILLS_APPLIES_TO_MAX_TARGETS = DEFAULT_MAX_NODES

# Matches the largest observed unbounded arc.
DEFAULT_MAX_RESULTS_PER_LEAD = 1000

# A wider reach warns but stays eligible. Counting far beyond it takes minutes.
SKILLS_BREADTH_WARN_STATVARS = 5000

SKILLS_BREADTH_COUNT_MAX_RESULTS = SKILLS_BREADTH_WARN_STATVARS + 1

# Far above the expected roster.
SKILLS_ROSTER_MAX_RESULTS = 10_000

# Measures decoded Markdown; the publishing pipeline applies the same limit.
SKILL_BODY_MAX_BYTES = 256 * 1024

# Decoded bytes retained per build. Two index generations may coexist in a 1 GiB container.
SKILLS_CORPUS_CONTENT_BUDGET_BYTES = 128 * 1024 * 1024

# Only timeouts, transport errors, 5xx and 429 are retried. A graph cold start answers slowly, and
# retrying keeps builds from omitting skills until the next one.
SKILLS_GRAPH_READ_ATTEMPTS = 3
SKILLS_GRAPH_READ_RETRY_INITIAL_SECONDS = 1.0

# Bounds the retry waits and tries of one read, so a long serial chain of reads still fits the
# first-build wait.
SKILLS_GRAPH_READ_RETRY_BUDGET_SECONDS = 5.0

# Doors return 503 until a generation binds; later failures keep the last one serving.
SKILLS_INDEX_FIRST_BUILD_RETRY_INITIAL_SECONDS = 2.0

# The service runs at most two instances, so jitter offers little.
SKILLS_INDEX_FIRST_BUILD_RETRY_CEILING_SECONDS = 60.0

# Counted from the index's creation, so acquirers waiting in turn wait once.
SKILLS_INDEX_FIRST_BUILD_WAIT_SECONDS = 120.0

# A request in flight keeps Cloud Run's CPU allocated, so the build runs while it waits.
SKILLS_INDEX_REQUEST_WAIT_SECONDS = 30.0


def classify_attachment(properties: frozenset[str]) -> AttachmentKind:
    """Classify observed incoming arcs, ignoring schema and publisher arcs. Empty or ambiguous sets
    are rejected.
    """
    relevant = properties - SCHEMA_ARC_PROPERTIES - SKILL_PUBLISHER_ARCS
    if CONSTRAINT_PROPERTIES_ARC in relevant:
        return ConstraintPropertyAttachment()
    if len(relevant) == 1:
        (only,) = relevant
        if only in TUPLE_PROPERTIES:
            return TupleMemberAttachment(tuple_property=only)
        return ConstraintValueAttachment(property=only)
    if not relevant:
        return RejectedAttachment(reason="no accepted incoming arc")
    return RejectedAttachment(reason=f"ambiguous incoming arcs: {', '.join(sorted(relevant))}")


# Literal Skills API routes take precedence over `{skill_id}` routes.
RESERVED_SKILL_IDS: frozenset[str] = frozenset({"healthz"})

SKILL_TYPE = "AgentSkill"

SKILL_DCID_PREFIX = "skill/"

# The Agent Skills name rule, also applied to every path segment.
SKILL_ID_PATTERN = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")

SKILL_ID_GRAMMAR_MAX_LENGTH = 64


def skill_id_from_dcid(dcid: str) -> str | None:
    skill_id = dcid.removeprefix(SKILL_DCID_PREFIX)
    if (
        skill_id == dcid
        or len(skill_id) > SKILL_ID_GRAMMAR_MAX_LENGTH
        or skill_id in RESERVED_SKILL_IDS
        or not SKILL_ID_PATTERN.fullmatch(skill_id)
    ):
        return None
    return skill_id


REFERENCE_TYPE = "AgentSkillReference"

# Read with the front matter, since reverse arcs are writable by anyone.
SKILL_REFERENCES_ARC = "agentSkillReferences"

CONTENT_ARC = "text"

REFERENCE_PATH_ARC = "name"

SKILL_FILE_PATH = "SKILL.md"

# Added by `DecodedTextGraph` when `text` does not decode; no graph read requests it.
UNDECODABLE_CONTENT_ARC = "textUndecodable"

# Added by `DecodedTextGraph` when stored `text` is too long to decode; no graph read requests it.
OVERSIZED_CONTENT_ARC = "textOversized"

# JSON escaping spells one byte in at most six characters.
JSON_ESCAPE_EXPANSION_FACTOR = 6

# The front matter comes from the head of `text`, so `name` and `description` are not read.
SKILL_NODE_ARCS: tuple[str, ...] = (
    "url",
    CONTENT_ARC,
    SKILL_APPLIES_TO_ARC,
    SKILL_APPLIES_TO_PROVENANCE_ARC,
    SKILL_REFERENCES_ARC,
)

# The publisher's arcs are no evidence of an attachment kind: `Provenance <-rangeIncludes` returns
# `skillAppliesToProvenance`, which would classify a provenance as a constraint value.
# `classify_attachment` reads this name at call time.
SKILL_PUBLISHER_ARCS: frozenset[str] = frozenset(
    {SKILL_APPLIES_TO_ARC, SKILL_APPLIES_TO_PROVENANCE_ARC, SKILL_REFERENCES_ARC}
)

# Bound the list before `node_arcs_many` reads every entry.
SKILL_REFERENCES_MAX_ENTRIES = 50

# The publishing pipeline enforces the same limit.
SKILL_REFERENCE_MAX_BYTES = 256 * 1024

# The Skills API resource door rejects longer paths, so every listed path is one it accepts.
RESOURCE_PATH_MAX_LENGTH = 512

BUNDLE_PATH_EXTENSION = ".md"

REFERENCES_DIRECTORY = "references"


def reference_path_rejection(path: str) -> str | None:
    """Why `path` is not a valid reference path, or `None`. The segment rule also excludes `.` and
    `..`.
    """
    if not path:
        return "is empty"
    if len(path) > RESOURCE_PATH_MAX_LENGTH:
        return f"is {len(path)} characters, past the {RESOURCE_PATH_MAX_LENGTH}-character ceiling"
    if "\\" in path:
        return "carries a backslash"
    if path.startswith("/"):
        return "starts with a slash"
    if not path.endswith(BUNDLE_PATH_EXTENSION):
        return f"does not end in {BUNDLE_PATH_EXTENSION!r}"
    segments = path.removesuffix(BUNDLE_PATH_EXTENSION).split("/")
    if ".." in segments:
        return "carries a '..' segment"
    if segments[0] != REFERENCES_DIRECTORY or len(segments) < 2:
        return f"does not sit under {REFERENCES_DIRECTORY + '/'!r}"
    if not all(SKILL_ID_PATTERN.fullmatch(segment) for segment in segments):
        return f"has a segment outside {SKILL_ID_PATTERN.pattern!r}"
    return None
