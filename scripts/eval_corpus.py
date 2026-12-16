#!/usr/bin/env python3
"""Check the eval case corpus, or print its JSON schema.

`check` loads `corpus/*.yaml` with the families under `corpus/families/` and exits 1 on any
schema error (a tag outside its axis's vocabulary among them), duplicate id, unknown family,
`why` over 200 characters, `known_failure` naming an unknown check, intent whose variants
expect different answers without an `intent_delta`, or required warning code outside the
allowlist for the case's door (`dfo_apis.search.eval.assertable_warnings`). It prints each ineligible case with its reasons; ineligibility
alone does not fail, except on a `core` case, which the eval gate would silently skip.
It warns, without failing, on core cases other core cases already cover three times over
(`dfo_apis.search.eval.coverage.redundant_core`) and when one eval gate shard's estimated run time
passes half the job's timeout. `tests/apis/search/eval/test_corpus_tiers.py` fails on a coverage gap.
`--corpus-dir` points it at another corpus.

`schema` prints the JSON schema of one case file, generated from `dfo_apis.search.eval.corpus.cases.Case`.

Requires the eval extra (`uv sync --extra eval`). `just corpus-check` and
`just corpus-schema` wrap the two commands.
"""

import argparse
import importlib
import json
import math
import sys
from pathlib import Path

import yaml

from dfo_apis.search.eval.assertable_warnings import check_cases_assertable_warnings
from dfo_apis.search.eval.corpus.cases import (
    CorpusError,
    corpus_schema,
    ineligibility,
    load_cases,
)
from dfo_apis.search.eval.coverage import redundant_core

REPO = Path(__file__).parent.parent
CORPUS_DIR = REPO / "corpus"
GATE_WORKFLOW = REPO / ".github" / "workflows" / "eval-gate.yml"
MEASURED_SHARD_CASES = 179
MEASURED_SHARD_MINUTES = 15.6
"""Gate run 47687039691 (6 Dec 2026), before tiers, ran every eligible case at three
samples; its slowest shard ran 179 cases in 15.6 minutes, setup included."""
GATE_HEADROOM = 0.5
"""Share of the gate job's timeout the core run may take, leaving the rest for the cases
a pull request changes."""


def implemented_checks() -> frozenset[str]:
    """The check names importing `dfo_apis.search.eval.checks` registers in
    `dfo_apis.search.eval.checks.base.CHECKS`, or none before the package exists."""
    try:
        importlib.import_module("dfo_apis.search.eval.checks")
    except ModuleNotFoundError as exc:
        if exc.name != "dfo_apis.search.eval.checks":
            raise
        return frozenset()
    from dfo_apis.search.eval.checks.base import CHECKS

    return frozenset(CHECKS)


def check(corpus_dir: Path) -> int:
    try:
        cases = load_cases(corpus_dir)
    except CorpusError as exc:
        return _failed(exc.errors)
    violations = check_cases_assertable_warnings(cases)
    if violations:
        return _failed(violations)

    implemented = implemented_checks()
    ineligible = {
        case.id: reasons
        for case in cases
        if (reasons := ineligibility(case, implemented_checks=implemented))
    }
    core_ineligible = [
        f"core case {case.id} cannot gate: {'; '.join(ineligible[case.id])}"
        for case in cases
        if case.tier == "core" and case.id in ineligible
    ]
    if core_ineligible:
        return _failed(core_ineligible)
    for case_id, reasons in ineligible.items():
        print(f"ineligible {case_id}: {'; '.join(reasons)}")
    for case_id in redundant_core(cases, implemented_checks=implemented):
        print(f"warning: core case {case_id} is covered three times over by other core cases")
    core = sum(1 for case in cases if case.tier == "core")
    if (warning := gate_time_warning(core)) is not None:
        print(warning)
    print(
        f"CORPUS CHECK PASSED: {len(cases)} cases, "
        f"{len(cases) - len(ineligible)} eligible, {len(ineligible)} ineligible, {core} core"
    )
    return 0


def gate_time_warning(core: int, workflow_path: Path = GATE_WORKFLOW) -> str | None:
    """A warning when one gate shard's core run, at the measured minutes per case, would
    take more than ``GATE_HEADROOM`` of the gate job's timeout; None when it fits."""
    workflow = yaml.safe_load(workflow_path.read_text())
    shards = int(workflow["env"]["EVAL_SHARDS"])
    timeout_minutes = int(workflow["jobs"]["run"]["timeout-minutes"])
    minutes = MEASURED_SHARD_MINUTES * math.ceil(core / shards) / MEASURED_SHARD_CASES
    if minutes <= GATE_HEADROOM * timeout_minutes:
        return None
    return (
        f"warning: {core} core cases take about {minutes:.0f} min per gate shard, "
        f"over {GATE_HEADROOM:.0%} of its {timeout_minutes} min timeout"
    )


def _failed(errors: list[str]) -> int:
    print(f"CORPUS CHECK FAILED ({len(errors)} error(s)):")
    for error in errors:
        print(f"  - {error}")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    check_parser = sub.add_parser("check", help="validate the corpus and list ineligible cases")
    check_parser.add_argument("--corpus-dir", type=Path, default=CORPUS_DIR)
    sub.add_parser("schema", help="print the case file JSON schema")
    args = parser.parse_args(argv)
    if args.command == "schema":
        print(json.dumps(corpus_schema(), indent=2))
        return 0
    return check(args.corpus_dir)


if __name__ == "__main__":
    sys.exit(main())
