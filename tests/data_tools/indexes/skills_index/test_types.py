from __future__ import annotations

from typing import get_args

from dfo_data_tools.indexes.skills_index.types import (
    SKILL_ISSUE_SEVERITY,
    SkillIssue,
    SkillIssueCode,
)


def test_skill_issue_severity_is_total_over_skill_issue_code():
    assert frozenset(SKILL_ISSUE_SEVERITY) == frozenset(get_args(SkillIssueCode))


def test_skill_issue_severity_is_derived_from_code():
    issue = SkillIssue(
        skill_id=None,
        code="skill_reach_too_deep",
        message="reach exceeds the 6-level depth bound",
    )

    assert issue.severity == "rejection"
