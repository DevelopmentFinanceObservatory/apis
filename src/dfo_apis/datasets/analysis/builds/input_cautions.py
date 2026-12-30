"""What a build takes from the cautions of its input versions.

A certain fault refuses the build. The build also states the cautions that hold for the rows it
reads (`passed_on`), and takes note of a check of theirs left open.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.refusal import RefusalCode
from dfo_apis.datasets.analysis.builds.findings import (
    OWN_CHECKS,
)
from dfo_apis.datasets.analysis.builds.passed_on import passed_on
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.shared_series import (
    CertainFault,
)
from dfo_apis.datasets.analysis.builds.stored_inputs import StoredInputs
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import (
    InputVersion,
)
from dfo_apis.datasets.serving.operations.amounts_check import AmountsCheck
from dfo_apis.datasets.serving.reads.other_amounts import stored_amounts_caution
from dfo_apis.datasets.wire.warnings import (
    UNIT_NOT_AS_STATED_CODES,
)
from dfo_apis.stores.database.stored_facts import (
    Caution,
    FindingKind,
    cautions_of,
)
from dfo_apis.stores.database.v2_versions import (
    Version,
)

_WRONG_UNIT = RefusalCode.CROSS_FRAME_UNIT_MISMATCH.value
_ADDED_RATIOS = RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED.value


def certain_fault(under: Iterable[Version], *, wrong_units: bool) -> CertainFault | None:
    """The fault of the first faulty version in `under`, the versions under a calculation
    (`StoredInputs.under`). A version is faulty where it surely counts amounts twice, or is a
    calculation that adds amounts in unlike units, years of a ratio or ratios of different wholes
    (`stored_fault`). `None` where none says so. With `wrong_units`, a base version whose figures
    are not in the unit it asks for is faulty too (`stored_amounts_caution`)."""
    return next(filter(None, (_own_fault(each, wrong_units=wrong_units) for each in under)), None)


def _own_fault(version: Version, *, wrong_units: bool) -> CertainFault | None:
    if wrong_units and (caution := stored_amounts_caution(version)) is not None:
        return CertainFault(version.dataset_id, _WRONG_UNIT, str(caution["detail"]))
    for caution in cautions_of(version.facts):
        finding, warning = caution.finding, caution.warning
        if finding.passed_on:
            continue
        if finding.kind is FindingKind.SERIES_FAULT and finding.cause is not None:
            return CertainFault(
                version.dataset_id, finding.cause, warning["detail"], warning["params"]
            )
        of_units = finding.kind is FindingKind.STORED_FAULT
        if of_units or (wrong_units and warning["code"] in UNIT_NOT_AS_STATED_CODES):
            # A reader of the version is refused for all unlike units under one cause.
            cause = _ADDED_RATIOS if finding.cause == _ADDED_RATIOS else _WRONG_UNIT
            return CertainFault(version.dataset_id, cause, warning["detail"])
    return None


def follows_open(
    definition: Mapping[str, Any], versions: Mapping[str, InputVersion], *, inputs: StoredInputs
) -> bool:
    """Whether an input that `definition` follows is a calculation whose check a later build may
    settle, which would also settle the cautions it passes on. A version that an input is fixed to
    is settled by a rebuild of its own, after which the calculation is stated again where the
    cautions of that version changed."""
    return any(
        isinstance(value, str)
        and AmountsCheck.of(inputs.version(versions[name].version_id).facts).tries > 0
        for name, value in definition["inputs"].items()
    )


def cautions_passed_on(
    source: StoredVersions,
    definition: Mapping[str, Any],
    *,
    versions: Mapping[str, InputVersion],
    lines: Mapping[str, Lines],
    own: Sequence[Caution],
    sides: Sides,
    years: Mapping[str, frozenset[int]],
) -> list[Caution]:
    """The cautions of `versions`, the inputs of `definition`, that hold for a version of it
    (`passed_on.passed_on`), without those that its own checks cover. `own` are the cautions of the
    version itself, and `years` those it reads of each input."""
    rows = {name: source.version(version.version_id) for name, version in versions.items()}

    def steps_of(name: str) -> Sequence[Mapping[str, Any]]:
        return source.stored_inputs.definition(rows[name].dataset_id).get("steps") or ()

    return passed_on(
        definition,
        lines=lines,
        cautions={
            name: [
                caution
                for caution in cautions_of(row.facts)
                if not _stated_by_own(source, caution, row.version_id, own=own)
            ]
            for name, row in rows.items()
        },
        steps_of=steps_of,
        sides=sides,
        at_level=source.at_level,
        years={name: years[row.version_id] for name, row in rows.items()},
        several={
            name: source.run.several_parties.get(row.version_id, frozenset())
            for name, row in rows.items()
        },
    )


def _stated_by_own(
    source: StoredVersions, caution: Caution, version_id: str, *, own: Sequence[Caution]
) -> bool:
    """Whether the check of the calculation itself covered what `caution` of the input
    `version_id` says (`findings.OWN_CHECKS`), so that only the calculation's `own` cautions
    count."""
    match OWN_CHECKS.get(caution.finding.kind, "never"):
        case "always":
            return True
        case "measures":
            return _measures_known(source, version_id, own=own)
        case "codes":
            return version_id in source.run.codes_checked
    return False


def _measures_known(source: StoredVersions, version_id: str, *, own: Sequence[Caution]) -> bool:
    """Whether the measures that a value over the input `version_id` counts are known, so
    that the `own` cautions of the version name those it mixes. Where the bases of the input read
    one measure between them, no value of it mixes two. Where a base is then gone and no other
    names a composite, nothing was checked."""
    if not source.stored_inputs.may_mix([version_id]):
        return not source.stored_inputs.spliced(version_id).base_gone
    return version_id not in source.run.not_read_again and not any(
        each.finding.kind is FindingKind.MEASURES_MIXED and not each.finding.spans_known
        for each in own
    )


__all__ = [
    "cautions_passed_on",
    "certain_fault",
    "follows_open",
]
