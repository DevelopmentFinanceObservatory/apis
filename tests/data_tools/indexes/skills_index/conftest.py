from __future__ import annotations

import json
from collections.abc import Sequence
from enum import StrEnum

import pytest

import dfo_data_tools.indexes.skills_index.build as build_module
from dfo_data_tools.indexes.skills_index.graph import SubjectsCoverage, SubjectsPage


@pytest.fixture(autouse=True)
def _no_read_retry_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """So a fake that always fails costs no wait."""
    monkeypatch.setattr(build_module, "pause", lambda _seconds: None)


def stored(markdown: str) -> str:
    """Returns `markdown` as the publisher stores a `text` value: the inside of a
    JSON string, with quotes as `\\u0022`."""
    return json.dumps(markdown)[1:-1].replace('\\"', "\\u0022")


def skill_markdown(skill_id: str, *, description: str = "Does things.", body: str = "Body.") -> str:
    return f"---\nname: {skill_id}\ndescription: {description}\n---\n{body}\n"


def skill_node(
    skill_id: str, *, description: str = "Does things.", body: str = "Body."
) -> dict[str, tuple[str, ...]]:
    return {"text": (stored(skill_markdown(skill_id, description=description, body=body)),)}


class FakeSkillsGraph:
    """An unlisted `(dcid, property)` pair answers a complete empty page; `capped` and
    `budget_exhausted` set a page's coverage. A dcid absent from `arcs` answers `None`, a missing
    property `()`.

    `coverage_cls` defaults to the enum `build` and `expand` import. Passing the `SubjectsCoverage`
    of `dfo_apis.search.retrieval.clients.graph`, as a real graph hands back, is the only way to
    tell a by-value comparison there from a by-identity one.
    """

    def __init__(
        self,
        *,
        subjects: dict[tuple[str, str], list[str]] | None = None,
        capped: set[tuple[str, str]] | None = None,
        budget_exhausted: set[tuple[str, str]] | None = None,
        arcs: dict[str, dict[str, tuple[str, ...]]] | None = None,
        failing_arc_dcids: frozenset[str] | None = None,
        failing_subject_reads: set[tuple[str, str]] | None = None,
        coverage_cls: type[StrEnum] = SubjectsCoverage,
    ) -> None:
        self.subjects = subjects or {}
        self.capped = capped or set()
        self.budget_exhausted = budget_exhausted or set()
        self.arcs = arcs or {}
        self.failing_arc_dcids = failing_arc_dcids or frozenset()
        self.failing_subject_reads = failing_subject_reads or set()
        self.coverage_cls = coverage_cls
        self.calls: list[tuple[tuple[str, ...], str, int]] = []
        self.arc_calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def node_subjects_many(
        self, dcids: Sequence[str], *, property: str, max_results: int
    ) -> dict[str, SubjectsPage]:
        self.calls.append((tuple(dcids), property, max_results))
        if any((dcid, property) in self.failing_subject_reads for dcid in dcids):
            raise RuntimeError(f"simulated graph infra failure for {tuple(dcids)!r} <-{property}")
        result: dict[str, SubjectsPage] = {}
        for dcid in dcids:
            page_subjects = tuple(self.subjects.get((dcid, property), ()))
            if (dcid, property) in self.budget_exhausted:
                coverage = self.coverage_cls.budget_exhausted
            elif (dcid, property) in self.capped:
                coverage = self.coverage_cls.capped
            else:
                coverage = self.coverage_cls.complete
            result[dcid] = SubjectsPage(dcids=page_subjects[:max_results], coverage=coverage)
        return result

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        self.arc_calls.append((tuple(dcids), tuple(properties)))
        if self.failing_arc_dcids.intersection(dcids):
            raise RuntimeError(f"simulated graph infra failure for {tuple(dcids)!r}")
        result: dict[str, dict[str, tuple[str, ...]] | None] = {}
        for dcid in dcids:
            if dcid not in self.arcs:
                result[dcid] = None
                continue
            node = self.arcs[dcid]
            result[dcid] = {property: node.get(property, ()) for property in properties}
        return result

    def node_names_many(
        self,
        dcids: Sequence[str],
        *,
        deadline: float | None = None,
    ) -> dict[str, tuple[str, ...]]:
        result: dict[str, tuple[str, ...]] = {}
        for dcid in dict.fromkeys(dcids):
            node = self.arcs.get(dcid, {})
            result[dcid] = tuple(
                dict.fromkeys(
                    value for prop in ("name", "alternateName") for value in node.get(prop, ())
                )
            )
        return result
