"""Tests `include_skills` and skills-index warnings at the response envelope.

Hand-built results cover assembly; real indexes cover budget and rejected-resource cases.
"""

from __future__ import annotations

import dataclasses

import pytest
from pydantic import ValidationError

import dfo_data_tools.indexes.skills_index.build as build_module
from dfo_apis.search.models.doors.request import (
    ResolveOptions,
)
from dfo_apis.search.models.doors.response import (
    CandidatesPart,
    DefinitePart,
    NoDataPart,
    Skill,
    Unsupported,
    UnsupportedPart,
)
from dfo_apis.search.resolve.parts.assemble import (
    SKILLS_INDEX_UNAVAILABLE,
    SKILLS_NOT_MATCHABLE,
    build_no_data_part,
    build_unsupported_part,
    skills_index_unavailable_warning,
)
from dfo_apis.search.resolve.parts.conjoin import assemble_region
from dfo_apis.search.resolve.records.envelope import (
    SKILLS_INDEX_INCOMPLETE,
    now_ms,
    skills_index_incomplete_warning,
)
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from tests.apis.search.support._builders import conjoin_spec as _spec
from tests.apis.search.support._conjoin_fixtures import PERSON_SHAPE, region_result
from tests.data_tools.indexes.skills_index.conftest import FakeSkillsGraph, skill_node

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_EMPTY_INDEX = SkillsIndex(skills={}, node_to_skills={}, issues=(), may_omit_published_skills=False)
_INCOMPLETE_INDEX = SkillsIndex(
    skills={}, node_to_skills={}, issues=(), may_omit_published_skills=True
)


def _assemble_kwargs(**overrides):
    return {
        "query": "test query",
        "extra_warnings": [],
        "start_ms": now_ms(),
        "engine_build": "test",
        "max_candidates": 10,
    } | overrides


# ---------------------------------------------------------------------------
# ResolveOptions.include_skills round-trip
# ---------------------------------------------------------------------------


class TestIncludeSkillsOption:
    def test_absent_defaults_none(self):
        assert ResolveOptions().include_skills is None

    def test_false_round_trips(self):
        assert ResolveOptions(include_skills=False).include_skills is False

    def test_true_round_trips(self):
        assert ResolveOptions(include_skills=True).include_skills is True

    def test_misspelled_field_rejected(self):
        with pytest.raises(ValidationError):
            ResolveOptions(include_skil=True)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# skills_index_unavailable_warning (assemble.py's own pure helper)
# ---------------------------------------------------------------------------


class TestSkillsIndexUnavailableWarningHelper:
    def test_none_when_flag_false(self):
        assert skills_index_unavailable_warning(include_skills=False, skills_index=None) is None

    def test_none_when_snapshot_present(self):
        assert (
            skills_index_unavailable_warning(include_skills=True, skills_index=_EMPTY_INDEX) is None
        )

    def test_present_when_flag_true_and_snapshot_none(self):
        warning = skills_index_unavailable_warning(include_skills=True, skills_index=None)
        assert warning is not None
        assert warning.code == SKILLS_INDEX_UNAVAILABLE
        assert warning.severity == "warn"


# ---------------------------------------------------------------------------
# skills_index_unavailable on the envelope, via assemble_region
# ---------------------------------------------------------------------------


class TestSkillsIndexUnavailableOnEnvelope:
    def test_appears_when_option_set_and_snapshot_none(self):
        spec = _spec(PERSON_SHAPE, "any")
        region = region_result(spec, "population")
        response = assemble_region(
            region, **_assemble_kwargs(include_skills=True, skills_index=None)
        )
        codes = [w.code for w in response.diagnostics.warnings]
        assert SKILLS_INDEX_UNAVAILABLE in codes

    def test_absent_when_option_absent(self):
        spec = _spec(PERSON_SHAPE, "any")
        region = region_result(spec, "population")
        response = assemble_region(region, **_assemble_kwargs())
        codes = [w.code for w in response.diagnostics.warnings]
        assert SKILLS_INDEX_UNAVAILABLE not in codes

    def test_absent_when_snapshot_already_available(self):
        spec = _spec(PERSON_SHAPE, "any")
        region = region_result(spec, "population")
        response = assemble_region(
            region, **_assemble_kwargs(include_skills=True, skills_index=_EMPTY_INDEX)
        )
        codes = [w.code for w in response.diagnostics.warnings]
        assert SKILLS_INDEX_UNAVAILABLE not in codes


# ---------------------------------------------------------------------------
# skills_index_incomplete_warning (envelope.py's own pure helper)
# ---------------------------------------------------------------------------

_MATCHED = {
    "skill-a": Skill(id="skill-a", name="skill-a", description="Does things.", content_version="v")
}


class TestSkillsIndexIncompleteWarningHelper:
    @pytest.mark.parametrize(
        ("skills", "skills_index"),
        [
            pytest.param(None, _INCOMPLETE_INDEX, id="skills-not-requested"),
            pytest.param({}, _INCOMPLETE_INDEX, id="no-skill-matched"),
            pytest.param(_MATCHED, None, id="snapshot-absent"),
            pytest.param(_MATCHED, _EMPTY_INDEX, id="snapshot-complete"),
        ],
    )
    def test_none(self, skills, skills_index):
        assert skills_index_incomplete_warning(skills=skills, skills_index=skills_index) is None

    def test_present_when_skills_matched_from_an_incomplete_snapshot(self):
        warning = skills_index_incomplete_warning(skills=_MATCHED, skills_index=_INCOMPLETE_INDEX)
        assert warning is not None
        assert warning.code == SKILLS_INDEX_INCOMPLETE
        assert warning.severity == "warn"


# ---------------------------------------------------------------------------
# skills_index_incomplete on the envelope, via assemble_region: a skill matched
# from an index whose flag is set, by hand or by a budget-exhausted corpus,
# reaches the envelope, and an index whose skills match nothing, or a rejected
# resource, raises nothing. tests/data_tools/indexes/skills_index/test_build.py covers the flag
# itself; this covers only that it reaches the response envelope.
# ---------------------------------------------------------------------------


def _person_skill_index(*, may_omit: bool) -> SkillsIndex:
    """A built index whose one skill applies to `Person`, which `PERSON_SHAPE` names, with
    `may_omit_published_skills` set to `may_omit`."""
    graph = FakeSkillsGraph(
        subjects={
            ("AgentSkill", "typeOf"): ["skill/skill-a"],
            ("Person", "populationType"): ["sv-1"],
        },
        arcs={"skill/skill-a": skill_node("skill-a") | {"skillAppliesTo": ("Person",)}},
    )
    index = build_module.build_index(graph=graph)
    assert index.skills["skill-a"].reach.excluded is False
    return dataclasses.replace(index, may_omit_published_skills=may_omit)


def _envelope_codes(skills_index: SkillsIndex | None, *, include_skills: bool = True) -> list[str]:
    region = region_result(_spec(PERSON_SHAPE, "any"), "population")
    response = assemble_region(
        region, **_assemble_kwargs(include_skills=include_skills, skills_index=skills_index)
    )
    return [w.code for w in response.diagnostics.warnings]


class TestSkillsIndexIncompleteOnEnvelope:
    def test_appears_when_a_skill_matched_from_an_incomplete_snapshot(self):
        assert SKILLS_INDEX_INCOMPLETE in _envelope_codes(_person_skill_index(may_omit=True))

    def test_absent_when_no_skill_matched(self):
        """An incomplete index whose skills match nothing the answer names raises nothing:
        the warning qualifies matches, and there are none."""
        assert SKILLS_INDEX_INCOMPLETE not in _envelope_codes(_INCOMPLETE_INDEX)

    def test_absent_when_option_absent(self):
        codes = _envelope_codes(_person_skill_index(may_omit=True), include_skills=False)
        assert SKILLS_INDEX_INCOMPLETE not in codes

    def test_absent_when_snapshot_complete(self):
        assert SKILLS_INDEX_INCOMPLETE not in _envelope_codes(_person_skill_index(may_omit=False))

    def test_absent_when_snapshot_none(self):
        """skills_index_unavailable fires instead; this code never does
        without an available snapshot to read the flag off of."""
        codes = _envelope_codes(None)
        assert SKILLS_INDEX_INCOMPLETE not in codes
        assert SKILLS_INDEX_UNAVAILABLE in codes

    def test_budget_exhausted_corpus_triggers_the_warning(self, monkeypatch):
        """A valid skill left out under skills_corpus_budget_exhausted is one
        search cannot match, so a real index built off a corpus that trips the
        budget, whose served skill matches, reaches the envelope with
        skills_index_incomplete."""
        monkeypatch.setattr(build_module, "FRONT_MATTER_CHUNK_SIZE", 1)
        monkeypatch.setattr(build_module, "SKILLS_CORPUS_CONTENT_BUDGET_BYTES", 5)
        graph = FakeSkillsGraph(
            subjects={
                ("AgentSkill", "typeOf"): ["skill/skill-a", "skill/skill-b"],
                ("Person", "populationType"): ["sv-1"],
            },
            arcs={
                "skill/skill-a": skill_node("skill-a") | {"skillAppliesTo": ("Person",)},
                "skill/skill-b": skill_node("skill-b"),
            },
        )
        index = build_module.build_index(graph=graph)
        assert any(issue.code == "skills_corpus_budget_exhausted" for issue in index.issues)
        assert "skill-a" in index.skills
        assert index.may_omit_published_skills is True

        assert SKILLS_INDEX_INCOMPLETE in _envelope_codes(index)

    def test_rejected_resource_does_not_trigger_the_warning(self):
        """A rejected resource omits no skill either, so a real index
        built off a corpus with one must still reach the envelope with no
        skills_index_incomplete warning."""
        graph = FakeSkillsGraph(
            subjects={
                ("AgentSkill", "typeOf"): ["skill/skill-a"],
                ("Person", "populationType"): ["sv-1"],
            },
            arcs={
                "skill/skill-a": skill_node("skill-a")
                | {"skillAppliesTo": ("Person",), "agentSkillReferences": ("skill/skill-a/notes",)},
                "skill/skill-a/notes": {"name": ("references/notes.md",)},
            },
        )
        index = build_module.build_index(graph=graph)
        assert any(issue.code == "skill_resource_rejected" for issue in index.issues)
        assert index.may_omit_published_skills is False

        assert SKILLS_INDEX_INCOMPLETE not in _envelope_codes(index)

    def test_skill_excluded_by_a_failed_reach_read_matches_nothing_and_warns_nothing(self):
        """A reach read that stops at its page budget excludes the skill under
        skill_build_unconfirmed and sets the flag. An excluded skill matches nothing, and
        the warning qualifies the matches a response returns, so a response with none
        carries no warning. It stays out of the response cache instead
        (`test_dispositions.test_an_answer_asking_for_skills_from_an_index_that_may_omit_some_is_not_cached`),
        so the next build's index answers the repeat."""
        graph = FakeSkillsGraph(
            subjects={
                ("AgentSkill", "typeOf"): ["skill/skill-a"],
                ("Person", "populationType"): ["sv-1"],
            },
            budget_exhausted={("Person", "isPartOf")},
            arcs={"skill/skill-a": skill_node("skill-a") | {"skillAppliesTo": ("Person",)}},
        )
        index = build_module.build_index(graph=graph)
        assert index.skills["skill-a"].reach.excluded is True
        assert index.may_omit_published_skills is True

        assert SKILLS_INDEX_INCOMPLETE not in _envelope_codes(index)


# ---------------------------------------------------------------------------
# skills_not_matchable, part-scoped, on the two spec-less builders
# ---------------------------------------------------------------------------


class TestSkillsNotMatchableOnNoDataPart:
    def test_present_when_flag_set(self):
        part = build_no_data_part(
            "variable_not_resolved",
            variable_text="foo",
            warnings=[],
            include_skills=True,
        )
        codes = [w.code for w in part.warnings]
        assert SKILLS_NOT_MATCHABLE in codes

    def test_absent_when_flag_off(self):
        part = build_no_data_part(
            "variable_not_resolved",
            variable_text="foo",
            warnings=[],
            include_skills=False,
        )
        codes = [w.code for w in part.warnings]
        assert SKILLS_NOT_MATCHABLE not in codes

    def test_absent_by_default(self):
        part = build_no_data_part(
            "variable_not_resolved",
            variable_text="foo",
            warnings=[],
        )
        codes = [w.code for w in part.warnings]
        assert SKILLS_NOT_MATCHABLE not in codes


class TestSkillsNotMatchableOnUnsupportedPart:
    def test_present_when_flag_set(self):
        part = build_unsupported_part(
            "facet_binding_unsupported",
            "/identity/facets/0",
            "detail",
            {"schema_version": 1},
            variable_text="foo",
            warnings=[],
            include_skills=True,
        )
        codes = [w.code for w in part.warnings]
        assert SKILLS_NOT_MATCHABLE in codes

    def test_absent_when_flag_off(self):
        part = build_unsupported_part(
            "facet_binding_unsupported",
            "/identity/facets/0",
            "detail",
            {"schema_version": 1},
            variable_text="foo",
            warnings=[],
            include_skills=False,
        )
        codes = [w.code for w in part.warnings]
        assert SKILLS_NOT_MATCHABLE not in codes


# ---------------------------------------------------------------------------
# skills_not_matchable through the real assemble_region seam (RegionResult in,
# Part out), and its absence on a spec-bearing part under the same flag.
# ---------------------------------------------------------------------------


class TestSkillsNotMatchableThroughAssembleRegion:
    def test_no_data_part_carries_skills_not_matchable(self):
        region = region_result(
            None, "population", status="no_data", no_data_reason="variable_not_resolved"
        )
        response = assemble_region(region, **_assemble_kwargs(include_skills=True))
        part = response.parts[0]
        assert isinstance(part, NoDataPart)
        codes = [w.code for w in part.warnings]
        assert SKILLS_NOT_MATCHABLE in codes

    def test_no_data_part_omits_skills_not_matchable_when_flag_off(self):
        region = region_result(
            None, "population", status="no_data", no_data_reason="variable_not_resolved"
        )
        response = assemble_region(region, **_assemble_kwargs())
        part = response.parts[0]
        assert isinstance(part, NoDataPart)
        codes = [w.code for w in part.warnings]
        assert SKILLS_NOT_MATCHABLE not in codes

    def test_unsupported_part_carries_skills_not_matchable(self):
        region = RegionResult(
            variable_text="foo",
            status="unsupported",
            specs=(),
            no_data_reason=None,
            warnings=(),
            timing_by_step={},
            unsupported=Unsupported(
                code="facet_binding_unsupported",
                pointer="/identity/facets/0",
                detail="detail",
                definition={"schema_version": 1},
            ),
        )
        response = assemble_region(region, **_assemble_kwargs(include_skills=True))
        part = response.parts[0]
        assert isinstance(part, UnsupportedPart)
        codes = [w.code for w in part.warnings]
        assert SKILLS_NOT_MATCHABLE in codes

    def test_definite_part_never_carries_skills_not_matchable(self):
        """A definite part always answers with a spec, so it is never a
        skills_not_matchable candidate regardless of the flag."""
        spec = _spec(PERSON_SHAPE, "any")
        region = region_result(spec, "population")
        response = assemble_region(region, **_assemble_kwargs(include_skills=True))
        part = response.parts[0]
        assert isinstance(part, DefinitePart)
        codes = [w.code for w in part.warnings]
        assert SKILLS_NOT_MATCHABLE not in codes

    def test_candidates_part_never_carries_skills_not_matchable(self):
        """A candidates part's specs each carry their own bound shape, so it
        is never a skills_not_matchable candidate either."""
        spec_a = _spec(PERSON_SHAPE, "any", sv_dcid="sv_a")
        spec_b = _spec(PERSON_SHAPE, "other", sv_dcid="sv_b")
        region = RegionResult(
            variable_text="population",
            status="candidates",
            specs=(spec_a, spec_b),
            no_data_reason=None,
            warnings=(),
            timing_by_step={},
        )
        response = assemble_region(region, **_assemble_kwargs(include_skills=True))
        part = response.parts[0]
        assert isinstance(part, CandidatesPart)
        codes = [w.code for w in part.warnings]
        assert SKILLS_NOT_MATCHABLE not in codes
