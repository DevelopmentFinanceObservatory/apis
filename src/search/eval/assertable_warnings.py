"""A warning can depend on model output through one door and not another, so assertions are
allowlisted by (code, door).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import get_args

from dfo_apis.search.models.terms.vocab import EntryPath
from search.engine.codes import WARNING_CODES
from search.eval.cases import Case

CASE_DOORS: frozenset[str] = frozenset(get_args(EntryPath))
# (code, door) pairs a case may list, each checked at its emission site as depending on request or
# graph alone.
ASSERTABLE_WARNINGS: frozenset[tuple[str, str]] = frozenset(
    {
        # `raw_text` depends on the query's reading.
        ("role_scope_defaulted", "parsed"),
        ("role_scope_defaulted", "dataset_resubmit"),
        ("binding_folded", "parsed"),
        ("binding_folded", "dataset_resubmit"),
        ("observations_omitted", "raw_text"),
        ("observations_omitted", "parsed"),
        ("observations_omitted", "dataset_resubmit"),
        ("entity_label_unresolved", "parsed"),
        ("entity_label_unresolved", "dataset_resubmit"),
        # Depends on the posted unit and window and on graph facets, and fires only with
        # `include_observations`.
        ("deflator_projected", "dataset_resubmit"),
        ("currency_unmapped_omitted", "dataset_resubmit"),
        ("deflator_missing_omitted", "dataset_resubmit"),
        # A case lists this only for an idle source exclusion, since bind can also drop a qualifier
        # on the parsed door.
        ("query_qualifier_dropped", "parsed"),
        # A case asserts this only through `exclusions`, by its params.
        ("query_qualifier_dropped", "raw_text"),
        # On `raw_text` the part's identity depends on the query's reading.
        ("stated_choice_not_applied", "parsed"),
    }
)


def _asserted_codes(case: Case) -> Iterator[tuple[str, str]]:
    expectations = case.expect.parts or [case.expect]
    for expectation in expectations:
        for status in expectation.accepted_statuses:
            block = expectation.for_status(status)
            if block is None:
                continue
            for code in block.warnings or []:
                if isinstance(code, str):
                    yield "warnings", code
            for code in block.warnings_absent or []:
                yield "warnings_absent", code
            if block.exclusions is not None and block.exclusions.organisation_warnings:
                yield "warnings", "query_qualifier_dropped"


def warning_violations(case: Case) -> list[str]:
    return [
        f"{case.id}: {field} names {code!r} on door {case.door!r}, "
        "which is not in ASSERTABLE_WARNINGS"
        for field, code in dict.fromkeys(_asserted_codes(case))
        if (code, case.door) not in ASSERTABLE_WARNINGS
    ]


def check_cases_assertable_warnings(cases: Iterable[Case]) -> list[str]:
    return [violation for case in cases for violation in warning_violations(case)]


for _code, _door in ASSERTABLE_WARNINGS:
    if _code not in WARNING_CODES:
        raise ValueError(f"ASSERTABLE_WARNINGS names {_code!r}, not in WARNING_CODES")
    if _door not in CASE_DOORS:
        raise ValueError(f"ASSERTABLE_WARNINGS names door {_door!r}, not in CASE_DOORS")
del _code, _door
