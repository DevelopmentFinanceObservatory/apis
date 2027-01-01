"""The eligible corpus as one Pydantic Evals dataset. Inputs include the case id, as two files may
author one request.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Final

from pydantic import BaseModel, ConfigDict
from pydantic_evals import Case as EvalCase
from pydantic_evals import Dataset

from dfo_apis.search.models.request import ParsedPart
from dfo_apis.search.models.terms.vocab import EntryPath
from search.eval.cases import Case, Resubmit, expectation_hash, ineligibility

SUITE: Final = "apis-search"
_DIGEST_PREFIX: Final = "sha256:"


class CaseInputs(BaseModel):
    """A case's request as its case file authors it, keyed by the case id."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    query: str
    door: EntryPath
    parsed: list[ParsedPart] | None
    resubmit: Resubmit | None
    include_observations: bool


class CorpusCase(BaseModel):
    """What evaluators and run records read about a case beside its inputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case: Case
    file: str
    expectation_hash: str

    @property
    def source(self) -> str:
        """Named relative to the repository's `corpus/`, since run records tag results with it
        across runs.
        """
        return f"corpus/{self.file}.yaml"


type CorpusDataset = Dataset[CaseInputs, Any, CorpusCase]


def case_inputs(case: Case) -> CaseInputs:
    return CaseInputs(
        case_id=case.id,
        query=case.query,
        door=case.door,
        parsed=case.parsed,
        resubmit=case.resubmit,
        include_observations=case.include_observations,
    )


def corpus_dataset(
    by_file: Mapping[str, Sequence[Case]], *, implemented_checks: Collection[str]
) -> CorpusDataset:
    """Raises:
    ValueError: a case id appears twice.
    """
    cases: list[EvalCase[CaseInputs, Any, CorpusCase]] = []
    for stem, file_cases in by_file.items():
        for case in file_cases:
            if ineligibility(case, implemented_checks=implemented_checks):
                continue
            cases.append(
                EvalCase[CaseInputs, Any, CorpusCase](
                    name=case.id,
                    inputs=case_inputs(case),
                    expected_output=case.expect,
                    metadata=CorpusCase(
                        case=case, file=stem, expectation_hash=expectation_hash(case)
                    ),
                )
            )
    return Dataset[CaseInputs, Any, CorpusCase](name=SUITE, cases=cases)


def corpus_digest(dataset: CorpusDataset) -> str:
    """Known-failure checks are included because `answer` leaves them out.

    Raises:
        ValueError: a case has no metadata.
    """
    rows = []
    for eval_case in dataset.cases:
        if eval_case.metadata is None:
            raise ValueError(f"case {eval_case.name!r} has no corpus metadata")
        known = eval_case.metadata.case.known_failure
        rows.append(
            [
                eval_case.inputs.case_id,
                eval_case.metadata.file,
                eval_case.metadata.expectation_hash,
                sorted(known.checks) if known else [],
            ]
        )
    canonical = json.dumps(sorted(rows), separators=(",", ":"))
    return _DIGEST_PREFIX + hashlib.sha256(canonical.encode()).hexdigest()
