"""Allow warning assertions only where firing is deterministic for a case's door.

A case's ``warnings`` lists codes the answer must include, and its ``warnings_absent``
codes it must not: an absence is as door-dependent as a presence. The allowlist uses
``(code, door)`` because the same warning can depend on model output for one door and on
request or graph data for another. Tests check emission sites, and importing the module
checks each code against ``WARNING_CODES`` and each door against ``CASE_DOORS``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import get_args

from dfo_apis.search.models.terms.vocab import EntryPath
from search.engine.codes import WARNING_CODES
from search.eval.cases import Case

CASE_DOORS: frozenset[str] = frozenset(get_args(EntryPath))
"""The doors a case may name, the request's own input kinds."""

# (warning code, door) pairs a case may list under warnings. Each listed pair passed an
# emission-site check for request/graph-only behaviour.
ASSERTABLE_WARNINGS: frozenset[tuple[str, str]] = frozenset(
    {
        # role_scope_defaulted: parsed and dataset_resubmit read bound entities from
        # the request. raw_text depends on the query's reading.
        ("role_scope_defaulted", "parsed"),
        ("role_scope_defaulted", "dataset_resubmit"),
        # conjoin.combine_collapsed emits binding_folded when same-shape regions fold.
        # Parsed doors post each leg. raw_text depends on the query's reading.
        ("binding_folded", "parsed"),
        ("binding_folded", "dataset_resubmit"),
        # assemble.py emits observations_omitted from the request's
        # include_observations flag on candidate parts.
        ("observations_omitted", "raw_text"),
        ("observations_omitted", "parsed"),
        ("observations_omitted", "dataset_resubmit"),
        # _ground_answer resolves labels from graph content. Parsed and resubmit
        # entity dcids come from the request. raw_text depends on the query's reading.
        ("entity_label_unresolved", "parsed"),
        ("entity_label_unresolved", "dataset_resubmit"),
        # dispatch._deflator_projected_warning fires when a converted indicator has projected
        # points, and only while the request sets include_observations, which a case
        # opts into with its include_observations field. A resubmit posts the
        # identity's unit and window, and the projected rate or deflator facets come from
        # the graph, so model output does not determine it.
        ("deflator_projected", "dataset_resubmit"),
        # The bound-unit gate (convertibility.unit_coverage) emits currency_unmapped_omitted
        # when a conversion into each entity's currency leaves out entities no currency
        # names. A resubmit posts the identity's unit and roles, and nationalCurrencyOf comes
        # from the graph, which determines the result.
        ("currency_unmapped_omitted", "dataset_resubmit"),
        # The answer's deflator omission (convertibility.deflator_omissions) reads the
        # posted unit and base year and the deflator tables, which determines the result.
        ("deflator_missing_omitted", "dataset_resubmit"),
        # region.source_choice.idle_exclusion_warnings emits query_qualifier_dropped for an excluded
        # source that removes nothing, from the posted sources and the recalled shapes'
        # publishers. A case lists it only for that emission, since bind can also drop a
        # qualifier on the parsed door.
        ("query_qualifier_dropped", "parsed"),
        # region.source_choice.organisation_exclusion_warning emits query_qualifier_dropped
        # with params for an organisation an exclusion left out as a source that the answer
        # counts or may count as a party. The warning follows from the query's reading, the
        # answer's bindings and the code index. A case asserts it only through `exclusions`, by its params.
        ("query_qualifier_dropped", "raw_text"),
        # scope_decision.stated_scope_warnings emits stated_choice_not_applied where a parsed
        # part's user_message states a scope option the data cannot serve on the part. The
        # entry is read from the words by rule (`stated_scope`) and the cause from the code
        # index and coverage. On raw_text the part's identity depends on the query's reading.
        ("stated_choice_not_applied", "parsed"),
    }
)


def _asserted_codes(case: Case) -> Iterator[tuple[str, str]]:
    """Every warning code any status block of ``case`` asserts, parts included, with the
    field asserting it: its ``warnings`` and ``warnings_absent``, and
    ``query_qualifier_dropped`` where its ``exclusions`` expects an organisation warning."""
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
    """One message per asserted warning code outside the allowlist for the case's door."""
    return [
        f"{case.id}: {field} names {code!r} on door {case.door!r}, "
        "which is not in ASSERTABLE_WARNINGS"
        for field, code in dict.fromkeys(_asserted_codes(case))
        if (code, case.door) not in ASSERTABLE_WARNINGS
    ]


def check_cases_assertable_warnings(cases: Iterable[Case]) -> list[str]:
    """Every assertable-warnings violation across ``cases``, in case order."""
    return [violation for case in cases for violation in warning_violations(case)]


# Validate warning codes and doors against the search vocabularies at import time.
for _code, _door in ASSERTABLE_WARNINGS:
    if _code not in WARNING_CODES:
        raise ValueError(f"ASSERTABLE_WARNINGS names {_code!r}, not in WARNING_CODES")
    if _door not in CASE_DOORS:
        raise ValueError(f"ASSERTABLE_WARNINGS names door {_door!r}, not in CASE_DOORS")
del _code, _door
