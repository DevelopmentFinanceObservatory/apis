from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

type FrontMatterValue = str | list[FrontMatterValue] | dict[str, FrontMatterValue]


@dataclass(frozen=True, slots=True)
class SkillFrontMatter:
    """`content_version` is the `sha256:` digest of the manifest."""

    id: str
    name: str
    description: str
    content_version: str


@dataclass(frozen=True, slots=True)
class TupleMemberAttachment:
    tuple_property: str


@dataclass(frozen=True, slots=True)
class ConstraintPropertyAttachment:
    """The target is listed in a class's `constraintProperties`."""


@dataclass(frozen=True, slots=True)
class ConstraintValueAttachment:
    property: str


@dataclass(frozen=True, slots=True)
class ProvenanceAttachment:
    """The arc alone sets this kind, and the target reaches only itself."""


@dataclass(frozen=True, slots=True)
class RejectedAttachment:
    reason: str


@dataclass(frozen=True, slots=True)
class UnconfirmedAttachment:
    """Classification ran out of page budget, so the target is not matched and the reach may be
    understated.
    """


AttachmentKind = (
    TupleMemberAttachment
    | ConstraintPropertyAttachment
    | ConstraintValueAttachment
    | ProvenanceAttachment
    | RejectedAttachment
    | UnconfirmedAttachment
)


@dataclass(frozen=True, slots=True)
class Attachment:
    dcid: str
    kind: AttachmentKind


@dataclass(frozen=True, slots=True)
class ReachedNode:
    dcid: str
    hop: int
    via_property: str | None


@dataclass(frozen=True, slots=True)
class SkillReach:
    """A bound breach sets `excluded` and empties `nodes`. `capped` means `nodes` may miss
    descendants.
    """

    skill_id: str
    nodes: tuple[ReachedNode, ...]
    excluded: bool
    capped: bool = False


SkillIssueCode = Literal[
    "skills_roster_truncated",
    "skills_roster_entry_unaddressable",
    "skill_attachment_rejected",
    "skill_attachment_kind_unconfirmed",
    "skill_build_unconfirmed",
    "skill_reach_read_truncated",
    "skill_reach_too_deep",
    "skill_reach_too_large",
    "skill_breadth_high",
    "skill_resource_rejected",
    "skill_content_absent",
    "skill_content_too_large",
    "skill_content_undecodable",
    "skill_frontmatter_invalid",
    "skills_corpus_budget_exhausted",
]
SkillIssueSeverity = Literal["rejection", "warning"]
SKILL_ISSUE_SEVERITY: Mapping[SkillIssueCode, SkillIssueSeverity] = MappingProxyType(
    {
        "skills_roster_truncated": "warning",
        "skills_roster_entry_unaddressable": "rejection",
        "skill_attachment_rejected": "rejection",
        "skill_attachment_kind_unconfirmed": "warning",
        "skill_build_unconfirmed": "rejection",
        "skill_reach_read_truncated": "warning",
        "skill_reach_too_deep": "rejection",
        "skill_reach_too_large": "rejection",
        "skill_breadth_high": "warning",
        "skill_resource_rejected": "rejection",
        "skill_content_absent": "warning",
        "skill_content_too_large": "warning",
        "skill_content_undecodable": "warning",
        "skill_frontmatter_invalid": "warning",
        "skills_corpus_budget_exhausted": "warning",
    }
)
INDEX_INCOMPLETE_CODES: frozenset[SkillIssueCode] = frozenset(
    {
        # The roster read stopped at its bound.
        "skills_roster_truncated",
        # A read raised or ran out of budget, so a skill is unknown or excluded from matching.
        "skill_build_unconfirmed",
        # An attachment contributes nothing, so the reach is understated.
        "skill_attachment_kind_unconfirmed",
        # The corpus budget was spent before a valid skill's turn.
        "skills_corpus_budget_exhausted",
    }
)
"""Codes for a skill left out or served partial. A capped hierarchy read is carried by
`SkillReach.capped` instead, since its code also covers count floors, which omit nothing.
"""


def index_may_omit_published_skills(
    issues: Iterable[SkillIssue], skills: Mapping[str, SkillEntry]
) -> bool:
    return any(issue.code in INDEX_INCOMPLETE_CODES for issue in issues) or any(
        entry.reach.capped for entry in skills.values()
    )


@dataclass(frozen=True, slots=True)
class SkillIssue:
    """`skill_id` is the roster dcid for a skill left out of the catalogue, and `None` for a corpus
    issue.
    """

    skill_id: str | None
    code: SkillIssueCode
    message: str

    @property
    def severity(self) -> SkillIssueSeverity:
        return SKILL_ISSUE_SEVERITY[self.code]


@dataclass(frozen=True, slots=True)
class SkillFile:
    path: str
    size: int
    digest: str
    content: str


@dataclass(frozen=True, slots=True)
class SkillEntry:
    """A skill in the catalogue. `files` lists `SKILL.md` first, then references in path order."""

    front_matter: SkillFrontMatter
    frontmatter: dict[str, FrontMatterValue]
    url: str | None
    attachments: tuple[Attachment, ...]
    reach: SkillReach
    statvar_count: int
    statvar_count_truncated: bool
    files: tuple[SkillFile, ...]
    frontmatter_end: int

    @property
    def content_text(self) -> str:
        return self.files[0].content

    @property
    def frontmatter_text(self) -> str:
        return self.content_text[: self.frontmatter_end]

    @property
    def attached(self) -> bool:
        return bool(self.reach.nodes) and not self.reach.excluded


@dataclass(frozen=True, slots=True)
class SkillMatch:
    """`breadth_truncated` marks `breadth` as a lower bound."""

    skill_id: str
    hop: int
    breadth: int
    breadth_truncated: bool
    via_provenance: bool = False


@dataclass(frozen=True, slots=True)
class SkillsIndex:
    """`may_omit_published_skills` is passed explicitly, to state whether completeness is known.
    `failed_reads` above zero means a rebuild can serve more.
    """

    skills: dict[str, SkillEntry]
    node_to_skills: dict[str, tuple[SkillMatch, ...]]
    issues: tuple[SkillIssue, ...]
    may_omit_published_skills: bool
    failed_reads: int = 0
