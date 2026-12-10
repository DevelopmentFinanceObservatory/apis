#!/usr/bin/env python3
"""Check the eval case corpus, or print its JSON schema.

`check` loads `corpus/*.yaml` with the families under `corpus/families/` and exits 1 on any
schema error (a tag outside its axis's vocabulary among them), duplicate id, unknown family,
`why` over 200 characters, `known_failure` naming an unknown check, intent whose variants
expect different answers without an `intent_delta`, or required warning code outside the
allowlist for the case's door (`search.eval.assertable_warnings`). It prints each ineligible case with its reasons; ineligibility
alone does not fail, except on a `core` case, which the eval gate would silently skip.
It warns, without failing, on core cases other core cases already cover three times over
(`search.eval.coverage.redundant_core`) and when one eval gate shard's estimated run time
passes half the job's timeout. `tests/eval/test_corpus_tiers.py` fails on a coverage gap.
`--corpus-dir` points it at another corpus.

`schema` prints the JSON schema of one case file, generated from `search.eval.cases.Case`.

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

from search.eval.assertable_warnings import check_cases_assertable_warnings
from search.eval.cases import (
    CorpusError,
    corpus_schema,
    ineligibility,
    load_cases,
)
from search.eval.coverage import redundant_core

REPO = Path(__file__).parent.parent
CORPUS_DIR = REPO / "corpus"
GATE_WORKFLOW = REPO / ".github" / "workflows" / "eval-gate.yml"
LATENCY_BASELINE = REPO / "baselines" / "eval-latency.json"
GATE_HEADROOM = 0.5
"""Share of the gate job's timeout the core run may take, leaving the rest for the cases
a pull request changes, setup and retries."""


def implemented_checks() -> frozenset[str]:
    """The check names `search.eval.checks.CHECKS` registers, or none before it exists."""
    try:
        checks = importlib.import_module("search.eval.checks")
    except ModuleNotFoundError as exc:
        if exc.name != "search.eval.checks":
            raise
        return frozenset()
    return frozenset(checks.CHECKS)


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


def gate_time_warning(core: int) -> str | None:
    """A warning when one gate shard's core run, at the latency baseline's mean, would take
    more than ``GATE_HEADROOM`` of the gate job's timeout; None when it fits."""
    workflow = yaml.safe_load(GATE_WORKFLOW.read_text())
    shards = int(workflow["env"]["EVAL_SHARDS"])
    concurrency = int(workflow["env"]["EVAL_CONCURRENCY"])
    timeout_minutes = int(workflow["jobs"]["run"]["timeout-minutes"])
    goldens = json.loads(LATENCY_BASELINE.read_text())["goldens"].values()
    seconds = [run["seconds"] for golden in goldens for run in golden["runs"]]
    if not seconds:
        raise ValueError(f"{LATENCY_BASELINE} holds no timed runs")
    mean_seconds = sum(seconds) / len(seconds)
    minutes = math.ceil(core / shards) / concurrency * mean_seconds / 60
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
